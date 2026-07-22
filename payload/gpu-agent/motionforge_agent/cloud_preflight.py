from __future__ import annotations

from typing import Any

from .capabilities import collect_capabilities
from .comfy_client import ComfyUIClient
from .config import AgentConfig


def _version_tuple(value: str) -> tuple[int, int]:
    parts = value.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return 0, 0


async def cloud_preflight(
    config: AgentConfig,
    required_nodes: list[str] | None = None,
    required_model_aliases: list[str] | None = None,
    min_vram_gb: float = 80.0,
    min_free_disk_gb: float = 250.0,
) -> dict[str, Any]:
    """Check a cloud inference machine without requiring account pairing."""

    config.prepare()
    capabilities = collect_capabilities(
        extra=config.custom_capabilities,
        base_architectures=config.base_architectures,
        model_aliases=config.model_aliases,
        work_root=config.work_root,
    )
    platform_name = str(capabilities.get("os", "")).lower()
    gpus = list(capabilities.get("gpus") or [])
    max_vram_mb = max((int(item.get("memory_mb", 0)) for item in gpus), default=0)
    disk = dict(capabilities.get("work_disk") or {})
    free_disk_bytes = int(disk.get("free_bytes", 0))
    required_aliases = sorted(set(required_model_aliases or []))
    missing_aliases = [name for name in required_aliases if name not in config.model_aliases]

    checks: dict[str, bool] = {
        "cloud_os_supported": platform_name in {"linux", "windows"},
        "python_supported": _version_tuple(str(capabilities.get("python", ""))) >= (3, 11),
        "gpu_detected": bool(gpus),
        "minimum_vram": max_vram_mb >= int(min_vram_gb * 1024),
        "work_root_writable": _writable(config.work_root),
        "minimum_free_disk": free_disk_bytes >= int(min_free_disk_gb * 1024**3),
        "required_model_aliases": not missing_aliases,
    }
    report: dict[str, Any] = {
        "ok": False,
        "mode": "cloud-gpu-preflight",
        "comfyui": config.comfyui_url,
        "thresholds": {
            "min_vram_gb": min_vram_gb,
            "min_free_disk_gb": min_free_disk_gb,
        },
        "checks": checks,
        "missing_model_aliases": missing_aliases,
        "capabilities": capabilities,
    }

    comfy = ComfyUIClient(config.comfyui_url, timeout_seconds=30)
    try:
        stats = await comfy.health()
        info = await comfy.object_info()
        missing_nodes = [name for name in sorted(set(required_nodes or [])) if name not in info]
        checks["comfyui"] = True
        checks["required_nodes"] = not missing_nodes
        report["missing_nodes"] = missing_nodes
        report["capabilities"] = collect_capabilities(
            stats,
            config.custom_capabilities,
            config.base_architectures,
            config.model_aliases,
            config.work_root,
            list(info),
        )
    except Exception as exc:
        checks["comfyui"] = False
        checks["required_nodes"] = False
        report["missing_nodes"] = sorted(set(required_nodes or []))
        report["comfyui_error"] = str(exc)
    finally:
        await comfy.close()

    report["ok"] = all(checks.values())
    return report


def _writable(path: Any) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".motionforge-cloud-preflight"
        probe.write_text("ok", "utf-8")
        probe.unlink()
        return True
    except OSError:
        return False
