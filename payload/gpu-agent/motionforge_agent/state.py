from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Small atomic runtime state file used by diagnostics and service wrappers."""

    def __init__(self, path: Path):
        self.path = path
        self.value: dict[str, Any] = {
            "format": "motionforge-agent-state-v1",
            "status": "stopped",
            "current_job_id": "",
            "last_error": "",
            "last_success_job_id": "",
            "started_at": "",
            "updated_at": utc_iso(),
        }
        self.load()

    def load(self) -> dict[str, Any]:
        try:
            parsed = json.loads(self.path.read_text("utf-8"))
            if isinstance(parsed, dict):
                self.value.update(parsed)
        except (OSError, ValueError, TypeError):
            pass
        return dict(self.value)

    def update(self, **values: Any) -> None:
        self.value.update(values)
        self.value["updated_at"] = utc_iso()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(self.value, ensure_ascii=False, indent=2), "utf-8")
        os.replace(temp, self.path)
        try:
            self.path.chmod(0o600)
        except OSError:
            pass
