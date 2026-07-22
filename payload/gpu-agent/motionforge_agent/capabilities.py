from __future__ import annotations

import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import __version__


def _nvidia_smi() -> list[dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    queries = [
        "name,memory.total,memory.free,driver_version,compute_cap,uuid",
        "name,memory.total,memory.free,driver_version,uuid",
    ]
    result = None
    selected = ""
    for query in queries:
        try:
            result = subprocess.run(
                [executable, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            selected = query
            break
        except Exception:
            result = None
    if result is None:
        return []
    fields = selected.split(",")
    items: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != len(fields):
            continue
        row = dict(zip(fields, parts, strict=True))
        item: dict[str, Any] = {
            "name": row.get("name", ""),
            "memory_mb": int(float(row.get("memory.total", "0") or 0)),
            "memory_free_mb": int(float(row.get("memory.free", "0") or 0)),
            "driver": row.get("driver_version", ""),
            "uuid": row.get("uuid", ""),
        }
        if "compute_cap" in row:
            item["compute_capability"] = row["compute_cap"]
        items.append(item)
    return items


def _disk(path: Path) -> dict[str, int]:
    try:
        usage = shutil.disk_usage(path)
        return {
            "total_bytes": usage.total,
            "free_bytes": usage.free,
            "used_bytes": usage.used,
        }
    except OSError:
        return {}


def collect_capabilities(
    comfy_stats: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    base_architectures: list[str] | None = None,
    model_aliases: dict[str, str] | None = None,
    work_root: Path | None = None,
    available_nodes: list[str] | None = None,
) -> dict[str, Any]:
    capabilities: dict[str, Any] = {
        "protocol": "motionforge-agent-capabilities-v2",
        "os": platform.system(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "agent_version": __version__,
        "gpus": _nvidia_smi(),
        "base_architectures": sorted(set(base_architectures or [])),
        "model_aliases": sorted((model_aliases or {}).keys()),
        "available_nodes": sorted(set(available_nodes or [])),
        "comfyui_nodes": sorted(set(available_nodes or [])),
    }
    if work_root:
        capabilities["work_disk"] = _disk(work_root)
    if comfy_stats:
        capabilities["comfyui"] = comfy_stats
    if extra:
        capabilities.update(extra)
    return capabilities
