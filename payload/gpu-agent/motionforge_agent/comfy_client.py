from __future__ import annotations

import asyncio
import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx
import websockets


class ComfyUIError(RuntimeError):
    pass


ProgressCallback = Callable[[int, str], Awaitable[bool]]


class ComfyUIClient:
    def __init__(self, base_url: str, timeout_seconds: int = 7200):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.client_id = uuid.uuid4().hex
        self.http = httpx.AsyncClient(base_url=self.base_url, timeout=httpx.Timeout(60.0, read=300.0))

    async def close(self) -> None:
        await self.http.aclose()

    async def health(self) -> dict[str, Any]:
        response = await self.http.get("/system_stats")
        if response.is_error:
            raise ComfyUIError(f"ComfyUI 不可用：{response.status_code} {response.text}")
        return response.json()

    async def object_info(self) -> dict[str, Any]:
        response = await self.http.get("/object_info")
        if response.is_error:
            raise ComfyUIError(f"无法读取 ComfyUI 节点：{response.status_code} {response.text}")
        return response.json()

    async def ensure_nodes(self, required_nodes: list[str]) -> None:
        info = await self.object_info()
        missing = [node for node in required_nodes if node not in info]
        if missing:
            raise ComfyUIError("缺少 ComfyUI 节点：" + ", ".join(missing))

    async def upload_image(self, path: Path) -> dict[str, Any]:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as source:
            response = await self.http.post(
                "/upload/image",
                data={"overwrite": "true", "type": "input"},
                files={"image": (path.name, source, mime)},
            )
        if response.is_error:
            raise ComfyUIError(f"输入图片上传失败：{response.status_code} {response.text}")
        return response.json()

    async def queue_prompt(self, workflow: dict[str, Any]) -> str:
        response = await self.http.post("/prompt", json={"prompt": workflow, "client_id": self.client_id})
        if response.is_error:
            raise ComfyUIError(f"工作流提交失败：{response.status_code} {response.text}")
        payload = response.json()
        if payload.get("node_errors"):
            raise ComfyUIError("工作流节点校验失败：" + json.dumps(payload["node_errors"], ensure_ascii=False))
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError("ComfyUI 未返回 prompt_id")
        return str(prompt_id)

    def _ws_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws?clientId={self.client_id}"

    async def _history(self, prompt_id: str) -> dict[str, Any] | None:
        response = await self.http.get(f"/history/{prompt_id}")
        if response.is_error:
            return None
        payload = response.json()
        history = payload.get(prompt_id)
        return history if isinstance(history, dict) else None

    async def wait_for_result(self, prompt_id: str, progress: ProgressCallback) -> dict[str, Any]:
        deadline = asyncio.get_running_loop().time() + self.timeout_seconds
        ws = None
        try:
            while asyncio.get_running_loop().time() < deadline:
                if ws is None:
                    try:
                        ws = await websockets.connect(
                            self._ws_url(),
                            max_size=64 * 1024 * 1024,
                            ping_interval=20,
                            ping_timeout=30,
                        )
                    except Exception:
                        ws = None
                if ws is not None:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        if isinstance(raw, str):
                            message = json.loads(raw)
                            message_type = message.get("type", "")
                            data = message.get("data", {})
                            if message_type == "progress":
                                maximum = max(1, int(data.get("max", 1)))
                                value = int(data.get("value", 0))
                                cancel = await progress(min(96, 5 + round(value / maximum * 90)), "ComfyUI sampling")
                                if cancel:
                                    await self.interrupt()
                                    raise asyncio.CancelledError("用户取消任务")
                            elif message_type == "execution_error" and data.get("prompt_id") == prompt_id:
                                raise ComfyUIError(str(data.get("exception_message") or data))
                    except TimeoutError:
                        pass
                    except websockets.ConnectionClosed:
                        ws = None

                history = await self._history(prompt_id)
                if history:
                    status = history.get("status", {})
                    if status.get("status_str") == "error":
                        messages = status.get("messages", [])
                        raise ComfyUIError("ComfyUI 执行失败：" + json.dumps(messages, ensure_ascii=False))
                    if history.get("outputs"):
                        return history
                await asyncio.sleep(0.25)
            raise ComfyUIError("ComfyUI 任务超时")
        finally:
            if ws is not None:
                await ws.close()

    async def interrupt(self) -> None:
        try:
            await self.http.post("/interrupt")
        except Exception:
            pass

    async def free_memory(self) -> None:
        # Supported by current ComfyUI server builds. Failure is non-fatal so the
        # agent remains compatible with older installations.
        try:
            await self.http.post("/free", json={"unload_models": True, "free_memory": True})
        except Exception:
            pass

    @staticmethod
    def find_output_file(history: dict[str, Any]) -> dict[str, str]:
        outputs = history.get("outputs", {})
        candidates: list[dict[str, str]] = []
        for output in outputs.values():
            for key in ("videos", "gifs", "images", "audio"):
                for item in output.get(key, []) or []:
                    if isinstance(item, dict) and item.get("filename"):
                        candidates.append(
                            {
                                "filename": str(item["filename"]),
                                "subfolder": str(item.get("subfolder", "")),
                                "type": str(item.get("type", "output")),
                            }
                        )
        video_ext = {".mp4", ".webm", ".mov", ".mkv"}
        for item in reversed(candidates):
            if Path(item["filename"]).suffix.lower() in video_ext:
                return item
        if candidates:
            return candidates[-1]
        raise ComfyUIError("工作流完成，但未找到输出文件。请确认 SaveVideo 节点被映射。")

    async def download_output(self, descriptor: dict[str, str], destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        params = {
            "filename": descriptor["filename"],
            "subfolder": descriptor.get("subfolder", ""),
            "type": descriptor.get("type", "output"),
        }
        async with self.http.stream("GET", "/view", params=params) as response:
            if response.is_error:
                raise ComfyUIError(f"下载 ComfyUI 输出失败：{response.status_code} {response.text}")
            with destination.open("wb") as output:
                async for chunk in response.aiter_bytes(1024 * 1024):
                    output.write(chunk)
        return destination
