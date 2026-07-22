from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

from . import __version__


class ControlPlaneError(RuntimeError):
    def __init__(self, message: str, status_code: int = 0, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class ControlPlaneClient:
    def __init__(
        self,
        base_url: str,
        device_id: str = "",
        device_token: str = "",
        verify_tls: bool = True,
        timeout_seconds: int = 90,
    ):
        self.base_url = base_url.rstrip("/")
        self.device_id = device_id
        self.device_token = device_token
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            verify=verify_tls,
            timeout=httpx.Timeout(timeout_seconds, read=max(300.0, float(timeout_seconds))),
            headers={
                "User-Agent": f"MotionForge-GPU-Agent/{__version__}",
                "X-MotionForge-Agent-Version": __version__,
                "X-MotionForge-Protocol": "2",
            },
        )

    async def close(self) -> None:
        await self.client.aclose()

    def _device_headers(self) -> dict[str, str]:
        if not self.device_id or not self.device_token:
            raise ControlPlaneError("GPU Agent 尚未配对")
        return {
            "X-Device-Id": self.device_id,
            "X-Device-Token": self.device_token,
            "X-Request-Id": uuid.uuid4().hex,
        }

    @staticmethod
    async def _json(response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except httpx.ResponseNotRead:
            raw = await response.aread()
            try:
                payload = json.loads(raw)
            except Exception:
                payload = {"detail": raw.decode("utf-8", errors="replace")}
        except Exception:
            payload = {"detail": response.text}
        if response.is_error:
            detail = payload.get("detail", response.text) if isinstance(payload, dict) else response.text
            if isinstance(detail, (dict, list)):
                detail = json.dumps(detail, ensure_ascii=False)
            raise ControlPlaneError(
                f"HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
                retryable=response.status_code >= 500 or response.status_code in {408, 425, 429},
            )
        if not isinstance(payload, dict):
            raise ControlPlaneError("Control Plane returned non-object JSON")
        return payload

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retries: int = 0,
    ) -> dict[str, Any]:
        merged = self._device_headers() if headers is None else headers
        for attempt in range(retries + 1):
            try:
                response = await self.client.request(method, path, headers=merged, json=json_body)
                return await self._json(response)
            except (httpx.TransportError, ControlPlaneError) as exc:
                retryable = isinstance(exc, httpx.TransportError) or getattr(exc, "retryable", False)
                if attempt >= retries or not retryable:
                    if isinstance(exc, ControlPlaneError):
                        raise
                    raise ControlPlaneError(str(exc), retryable=True) from exc
                await asyncio.sleep(min(8.0, 0.5 * 2**attempt))
        raise AssertionError("unreachable")

    async def health(self) -> dict[str, Any]:
        response = await self.client.get("/health")
        return await self._json(response)

    async def pair(
        self,
        code: str,
        name: str,
        platform_name: str,
        architecture: str,
        public_key_b64: str,
        capabilities: dict[str, Any],
    ) -> dict[str, Any]:
        response = await self.client.post(
            "/api/v1/devices/pair",
            json={
                "code": code,
                "name": name,
                "platform": platform_name,
                "architecture": architecture,
                "public_key_b64": public_key_b64,
                "capabilities": capabilities,
            },
        )
        return await self._json(response)

    async def heartbeat(
        self,
        capabilities: dict[str, Any],
        status: str = "online",
        current_job_id: str = "",
        last_error: str = "",
    ) -> dict[str, Any]:
        return await self._request_json(
            "POST",
            "/api/v1/agent/heartbeat",
            json_body={
                "status": status,
                "capabilities": capabilities,
                "current_job_id": current_job_id,
                "last_error": last_error[:4000],
            },
            retries=2,
        )

    async def claim(self) -> tuple[dict[str, Any] | None, str]:
        payload = await self._request_json("POST", "/api/v1/agent/jobs/claim", retries=2)
        return payload.get("job"), str(payload.get("reason", ""))

    async def download_input(self, job_id: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".downloading")
        try:
            async with self.client.stream(
                "GET", f"/api/v1/agent/jobs/{job_id}/input", headers=self._device_headers()
            ) as response:
                if response.is_error:
                    await self._json(response)
                with temp.open("wb") as output:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        output.write(chunk)
            temp.replace(destination)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
        return destination

    async def iter_chunk(self, job_id: str, index: int, lease_token: str) -> AsyncIterator[bytes]:
        headers = self._device_headers() | {"Authorization": f"Bearer {lease_token}"}
        async with self.client.stream("GET", f"/api/v1/agent/jobs/{job_id}/chunks/{index}", headers=headers) as response:
            if response.is_error:
                await self._json(response)
            async for chunk in response.aiter_bytes(1024 * 1024):
                yield chunk

    async def progress(self, job_id: str, value: int, stage: str, message: str = "") -> bool:
        payload = await self._request_json(
            "POST",
            f"/api/v1/agent/jobs/{job_id}/progress",
            json_body={"progress": max(0, min(100, int(value))), "stage": stage, "message": message[:4000]},
            retries=2,
        )
        return bool(payload.get("cancel_requested"))

    async def upload_result(self, job_id: str, result_path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
        with result_path.open("rb") as source:
            response = await self.client.post(
                f"/api/v1/agent/jobs/{job_id}/result",
                headers=self._device_headers(),
                files={"file": (result_path.name, source, "video/mp4")},
                data={"metadata_json": json.dumps(metadata, ensure_ascii=False)},
                timeout=max(600.0, self.client.timeout.read or 600.0),
            )
        return await self._json(response)

    async def fail(self, job_id: str, error: str, retryable: bool = False, code: str = "") -> dict[str, Any]:
        return await self._request_json(
            "POST",
            f"/api/v1/agent/jobs/{job_id}/fail",
            json_body={"error": error[:8000], "retryable": retryable, "code": code[:80]},
            retries=2,
        )
