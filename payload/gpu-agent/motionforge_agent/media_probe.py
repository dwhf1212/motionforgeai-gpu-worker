from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def probe_video(path: Path, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = dict(fallback or {})
    metadata["filename"] = path.name
    metadata["size_bytes"] = path.stat().st_size if path.exists() else 0
    executable = shutil.which("ffprobe")
    if not executable or not path.exists():
        return metadata
    command = [
        executable,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,codec_name,avg_frame_rate,nb_frames,duration:format=duration,format_name",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        payload = json.loads(result.stdout)
        stream = (payload.get("streams") or [{}])[0]
        fmt = payload.get("format") or {}
        metadata.update(
            {
                "width": int(stream.get("width") or metadata.get("width") or 0),
                "height": int(stream.get("height") or metadata.get("height") or 0),
                "codec": str(stream.get("codec_name") or ""),
                "container": str(fmt.get("format_name") or ""),
                "duration_seconds": float(stream.get("duration") or fmt.get("duration") or 0),
            }
        )
        frames = stream.get("nb_frames")
        if frames not in (None, "N/A"):
            metadata["frames"] = int(frames)
        rate = str(stream.get("avg_frame_rate") or "")
        if "/" in rate:
            numerator, denominator = rate.split("/", 1)
            if float(denominator):
                metadata["fps"] = float(numerator) / float(denominator)
    except Exception:
        pass
    return metadata
