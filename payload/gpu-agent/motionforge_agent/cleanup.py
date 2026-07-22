from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path


def cleanup_stale_directories(roots: list[Path], older_than_hours: int, exclude_names: set[str] | None = None) -> int:
    cutoff = datetime.now(timezone.utc) - timedelta(hours=older_than_hours)
    removed = 0
    excluded = exclude_names or set()
    for root in roots:
        if not root.exists():
            continue
        for child in root.iterdir():
            if child.name in excluded or not child.is_dir():
                continue
            try:
                modified = datetime.fromtimestamp(child.stat().st_mtime, timezone.utc)
                if modified < cutoff:
                    shutil.rmtree(child, ignore_errors=True)
                    removed += 1
            except OSError:
                continue
    return removed
