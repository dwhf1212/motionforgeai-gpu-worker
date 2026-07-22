from __future__ import annotations

from pathlib import Path
from typing import Any

from .capabilities import collect_capabilities
from .comfy_client import ComfyUIClient
from .config import AgentConfig
from .control_plane import ControlPlaneClient


async def doctor(config: AgentConfig, required_nodes: list[str] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "ok": False,
        "control_plane": config.control_plane_url,
        "comfyui": config.comfyui_url,
        "paired": bool(config.device_id and config.device_token),
        "checks": {},
    }
    checks = report["checks"]
    checks["lease_root_writable"] = _writable(config.lease_root)
    checks["work_root_writable"] = _writable(config.work_root)

    control = ControlPlaneClient(
        config.control_plane_url,
        config.device_id,
        config.device_token,
        config.verify_tls,
        config.request_timeout_seconds,
    )
    try:
        health = await control.health()
        checks["control_plane"] = bool(health.get("ok"))
        report["control_plane_health"] = health
    except Exception as exc:
        checks["control_plane"] = False
        report["control_plane_error"] = str(exc)
    finally:
        await control.close()

    comfy = ComfyUIClient(config.comfyui_url, timeout_seconds=30)
    try:
        stats = await comfy.health()
        info = await comfy.object_info()
        available_nodes = list(info)
        checks["comfyui"] = True
        missing = [item for item in required_nodes or [] if item not in info]
        checks["required_nodes"] = not missing
        report["missing_nodes"] = missing
        report["capabilities"] = collect_capabilities(
            stats,
            config.custom_capabilities,
            config.base_architectures,
            config.model_aliases,
            config.work_root,
            available_nodes,
        )
    except Exception as exc:
        checks["comfyui"] = False
        checks["required_nodes"] = False
        report["comfyui_error"] = str(exc)
    finally:
        await comfy.close()
    report["ok"] = all(bool(value) for value in checks.values())
    return report


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".motionforge-write-test"
        probe.write_text("ok", "utf-8")
        probe.unlink()
        return True
    except OSError:
        return False
