from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import suppress

from .capabilities import collect_capabilities
from .cleanup import cleanup_stale_directories
from .comfy_client import ComfyUIClient
from .config import AgentConfig
from .control_plane import ControlPlaneClient, ControlPlaneError
from .device_keys import DeviceKeys
from .executor import JobExecutor
from .instance_lock import InstanceLock
from .state import StateStore, utc_iso

LOGGER = logging.getLogger("motionforge.agent")


async def _snapshot_capabilities(config: AgentConfig) -> tuple[dict, str]:
    comfy_stats = None
    available_nodes: list[str] = []
    error = ""
    comfy = ComfyUIClient(config.comfyui_url, timeout_seconds=30)
    try:
        comfy_stats = await comfy.health()
        info = await comfy.object_info()
        available_nodes = list(info)
    except Exception as exc:
        error = str(exc)
    finally:
        await comfy.close()
    return (
        collect_capabilities(
            comfy_stats,
            config.custom_capabilities,
            config.base_architectures,
            config.model_aliases,
            config.work_root,
            available_nodes,
        ),
        error,
    )


async def run_agent(config: AgentConfig, once: bool = False) -> None:
    if not config.device_id or not config.device_token:
        raise RuntimeError("Agent 尚未配对。请先执行 motionforge-agent pair <配对码>")
    config.prepare()
    state = StateStore(config.state_file)
    control = ControlPlaneClient(
        config.control_plane_url,
        config.device_id,
        config.device_token,
        config.verify_tls,
        config.request_timeout_seconds,
    )
    keys = DeviceKeys.load_or_create(config.config_dir)
    executor = JobExecutor(config, control, keys, state)
    stop = asyncio.Event()

    with InstanceLock(config.lock_file):
        cleanup_stale_directories([config.lease_root, config.work_root], config.cleanup_stale_hours)
        state.update(status="starting", current_job_id="", started_at=utc_iso(), last_error="")
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                with suppress(NotImplementedError):
                    loop.add_signal_handler(sig, stop.set)

            last_heartbeat = 0.0
            last_comfy_error = ""
            backoff = 1.0
            while not stop.is_set():
                try:
                    now = loop.time()
                    current_job = str(state.value.get("current_job_id", ""))
                    if now - last_heartbeat >= config.heartbeat_interval_seconds:
                        capabilities, comfy_error = await _snapshot_capabilities(config)
                        last_comfy_error = comfy_error
                        status = "busy" if current_job else ("error" if comfy_error else "online")
                        await control.heartbeat(capabilities, status, current_job, comfy_error)
                        state.update(status=status, last_error=comfy_error)
                        last_heartbeat = now

                    if last_comfy_error and not current_job:
                        LOGGER.warning("ComfyUI unavailable; skipping job claim: %s", last_comfy_error)
                        if once:
                            break
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=config.poll_interval_seconds)
                        except TimeoutError:
                            pass
                        continue

                    job, reason = await control.claim()
                    if job:
                        LOGGER.info("Claimed job %s", job["id"])
                        await executor.execute(job)
                        backoff = 1.0
                        if once:
                            break
                    else:
                        if once:
                            LOGGER.info("No queued job (%s)", reason or "empty queue")
                            break
                        try:
                            await asyncio.wait_for(stop.wait(), timeout=config.poll_interval_seconds)
                        except TimeoutError:
                            pass
                except ControlPlaneError as exc:
                    state.update(status="error", last_error=str(exc))
                    LOGGER.warning("Control Plane connection failed: %s", exc)
                    if once:
                        raise
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=min(30.0, backoff))
                    except TimeoutError:
                        pass
                    backoff = min(30.0, backoff * 2)
                except Exception as exc:
                    state.update(status="error", last_error=str(exc))
                    LOGGER.exception("Agent loop iteration failed")
                    if once:
                        raise
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=min(30.0, backoff))
                    except TimeoutError:
                        pass
                    backoff = min(30.0, backoff * 2)
        finally:
            capabilities = collect_capabilities(
                extra=config.custom_capabilities,
                base_architectures=config.base_architectures,
                model_aliases=config.model_aliases,
                work_root=config.work_root,
            )
            with suppress(Exception):
                await control.heartbeat(capabilities, "offline", "", str(state.value.get("last_error", "")))
            await control.close()
            state.update(status="stopped", current_job_id="")
