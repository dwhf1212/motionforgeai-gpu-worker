from __future__ import annotations

import json
import os
from pathlib import Path


class AgentAlreadyRunning(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class InstanceLock:
    """Portable best-effort single-instance lock based on atomic file creation."""

    def __init__(self, path: Path):
        self.path = path
        self.owned = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump({"pid": os.getpid()}, handle)
                self.owned = True
                return
            except FileExistsError:
                try:
                    payload = json.loads(self.path.read_text("utf-8"))
                    pid = int(payload.get("pid", 0))
                except (OSError, ValueError, TypeError):
                    pid = 0
                if _pid_alive(pid):
                    raise AgentAlreadyRunning(f"MotionForge GPU Agent is already running (PID {pid})")
                try:
                    self.path.unlink()
                except OSError:
                    pass
        raise AgentAlreadyRunning("Unable to acquire GPU Agent lock")

    def release(self) -> None:
        if self.owned:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.owned = False

    def __enter__(self) -> "InstanceLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
