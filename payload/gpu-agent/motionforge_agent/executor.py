from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
from pathlib import Path
from typing import Any

from .comfy_client import ComfyUIClient, ComfyUIError
from .config import AgentConfig
from .control_plane import ControlPlaneClient, ControlPlaneError
from .device_keys import DeviceKeys
from .media_probe import probe_video
from .model_lease import ModelLease, ModelLeaseError
from .state import StateStore
from .workflow import WorkflowMappingError, patch_workflow

LOGGER = logging.getLogger("motionforge.agent.executor")


class JobCanceled(RuntimeError):
    pass


class JobExecutor:
    def __init__(self, config: AgentConfig, control: ControlPlaneClient, keys: DeviceKeys, state: StateStore):
        self.config = config
        self.control = control
        self.keys = keys
        self.state = state

    async def execute(self, job: dict[str, Any]) -> bool:
        job_id = str(job["id"])
        job_dir = self.config.work_root / job_id
        shutil.rmtree(job_dir, ignore_errors=True)
        job_dir.mkdir(parents=True, exist_ok=True)
        comfy = ComfyUIClient(self.config.comfyui_url, self.config.output_timeout_seconds)
        lease = ModelLease(self.control, self.keys, self.config, job)
        succeeded = False
        self.state.update(status="busy", current_job_id=job_id, last_error="")

        async def report(value: int, stage: str, message: str = "") -> None:
            cancel = await self.control.progress(job_id, value, stage, message)
            if cancel:
                raise JobCanceled("用户请求取消任务")

        try:
            if self.config.base_architectures and job.get("base_architecture") not in self.config.base_architectures:
                raise WorkflowMappingError(
                    f"本机未声明兼容基础模型：{job.get('base_architecture')}。"
                    "请使用 motionforge-agent configure --base-architecture 配置。"
                )
            await report(2, "preflight", "检查 ComfyUI 与工作流节点")
            await comfy.health()
            await comfy.ensure_nodes(list(job.get("required_nodes", [])))

            input_suffix = Path(job.get("input_filename", "input.png")).suffix or ".png"
            input_path = job_dir / f"input{input_suffix}"
            await self.control.download_input(job_id, input_path)
            actual_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
            if actual_hash != job["input_hash"]:
                raise RuntimeError("输入图片 SHA-256 校验失败")
            await report(7, "input_ready", "输入图片已校验")

            uploaded = await comfy.upload_image(input_path)
            await report(10, "model_authorization", "下载并验证授权 LoRA")
            async with lease as artifacts:
                patched = patch_workflow(
                    job["workflow_template"],
                    job["workflow_mapping"],
                    job["params"],
                    uploaded,
                    artifacts,
                    lease.ticket_path,
                    job_id,
                    self.config.model_aliases,
                )
                await report(22, "queue_comfyui", "提交 ComfyUI 工作流")
                prompt_id = await comfy.queue_prompt(patched.workflow)

                async def comfy_progress(value: int, stage: str) -> bool:
                    return await self.control.progress(job_id, value, "comfyui_sampling", stage)

                history = await comfy.wait_for_result(prompt_id, comfy_progress)
                descriptor = comfy.find_output_file(history)
                output_suffix = Path(descriptor["filename"]).suffix or f".{patched.output_format}"
                output_path = job_dir / f"result{output_suffix}"
                await comfy.download_output(descriptor, output_path)

            await report(97, "upload_result", "上传生成结果")
            params = job.get("params", {})
            metadata = probe_video(
                output_path,
                {
                    "width": int(params.get("width", 0)),
                    "height": int(params.get("height", 0)),
                    "frames": int(params.get("frames", 0)),
                    "fps": float(params.get("fps", 0)),
                    "effective_seed": patched.effective_seed,
                    "model_id": str(job.get("model_id", "")),
                    "model_version_id": str(job.get("model_version_id", "")),
                    "workflow_id": str(job.get("workflow_id", "")),
                    "agent_version": job.get("agent_version", ""),
                },
            )
            await self.control.upload_result(job_id, output_path, metadata)
            succeeded = True
            self.state.update(
                status="online",
                current_job_id="",
                last_success_job_id=job_id,
                last_error="",
            )
            LOGGER.info("Job %s completed", job_id)
            return True
        except (asyncio.CancelledError, JobCanceled) as exc:
            await comfy.interrupt()
            await self.control.fail(job_id, str(exc) or "任务被用户取消", retryable=False, code="USER_CANCELED")
            self.state.update(status="online", current_job_id="", last_error=str(exc))
            return False
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            retryable = isinstance(exc, (OSError, TimeoutError, ComfyUIError, ControlPlaneError)) and not isinstance(
                exc, (ModelLeaseError, WorkflowMappingError)
            )
            code = type(exc).__name__.upper()[:80]
            try:
                await self.control.fail(job_id, message, retryable=retryable, code=code)
            except Exception:
                LOGGER.exception("Unable to report failure for job %s", job_id)
            self.state.update(status="error", current_job_id="", last_error=message)
            LOGGER.exception("Job %s failed", job_id)
            return False
        finally:
            lease.cleanup()
            await comfy.free_memory()
            await comfy.close()
            if succeeded or not self.config.keep_failed_workdirs:
                shutil.rmtree(job_dir, ignore_errors=True)
