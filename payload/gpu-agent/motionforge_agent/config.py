from __future__ import annotations

import base64
import json
import os
import platform
import secrets
import socket
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir, user_config_dir, user_log_dir
from pydantic import BaseModel, Field, PrivateAttr, field_validator


class AgentConfig(BaseModel):
    """Persistent GPU Agent configuration.

    The file contains device credentials and therefore is written with owner-only
    permissions where the host operating system supports them.
    """

    control_plane_url: str = "http://127.0.0.1:8787"
    comfyui_url: str = "http://127.0.0.1:8188"
    device_name: str = Field(default_factory=lambda: socket.gethostname())
    device_id: str = ""
    device_token: str = ""
    poll_interval_seconds: float = Field(2.5, ge=0.5, le=60)
    heartbeat_interval_seconds: float = Field(15.0, ge=5, le=300)
    request_timeout_seconds: int = Field(90, ge=10, le=1800)
    output_timeout_seconds: int = Field(7200, ge=60, le=172800)
    lease_root: Path = Field(default_factory=lambda: Path(user_cache_dir("MotionForgeAI", appauthor=False)) / "leases")
    work_root: Path = Field(default_factory=lambda: Path(user_cache_dir("MotionForgeAI", appauthor=False)) / "jobs")
    log_root: Path = Field(default_factory=lambda: Path(user_log_dir("MotionForgeAI", appauthor=False)))
    verify_tls: bool = True
    base_architectures: list[str] = Field(default_factory=list)
    model_aliases: dict[str, str] = Field(default_factory=dict)
    custom_capabilities: dict[str, Any] = Field(default_factory=dict)
    trusted_model_signing_public_key_b64: str = ""
    allow_legacy_unsigned_packages: bool = False
    keep_failed_workdirs: bool = False
    cleanup_stale_hours: int = Field(24, ge=1, le=720)
    best_effort_overwrite_passes: int = Field(0, ge=0, le=2)
    ticket_hmac_key_b64: str = ""
    _config_path: Path | None = PrivateAttr(default=None)

    @field_validator("control_plane_url", "comfyui_url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return normalized

    @field_validator("trusted_model_signing_public_key_b64", "ticket_hmac_key_b64")
    @classmethod
    def validate_base64_key(cls, value: str) -> str:
        if not value:
            return value
        try:
            raw = base64.b64decode(value, validate=True)
        except Exception as exc:
            raise ValueError("key must be valid base64") from exc
        if len(raw) != 32:
            raise ValueError("key must decode to 32 bytes")
        return value

    @property
    def config_dir(self) -> Path:
        if self._config_path is not None:
            return self._config_path.parent
        return Path(user_config_dir("MotionForgeAI", appauthor=False))

    @property
    def config_file(self) -> Path:
        if self._config_path is not None:
            return self._config_path
        return self.config_dir / "agent.json"

    @property
    def state_file(self) -> Path:
        return self.config_dir / "state.json"

    @property
    def lock_file(self) -> Path:
        return self.config_dir / "agent.lock"

    @property
    def platform_name(self) -> str:
        return platform.system().lower()

    @property
    def architecture(self) -> str:
        return platform.machine().lower()

    @property
    def ticket_hmac_key(self) -> bytes:
        return base64.b64decode(self.ticket_hmac_key_b64)

    def prepare(self) -> None:
        if not self.ticket_hmac_key_b64:
            self.ticket_hmac_key_b64 = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
        for path in (self.config_dir, self.lease_root, self.work_root, self.log_root):
            path.mkdir(parents=True, exist_ok=True)

    def public_summary(self) -> dict[str, Any]:
        return {
            "control_plane_url": self.control_plane_url,
            "comfyui_url": self.comfyui_url,
            "device_name": self.device_name,
            "device_id": self.device_id,
            "paired": bool(self.device_id and self.device_token),
            "verify_tls": self.verify_tls,
            "base_architectures": self.base_architectures,
            "model_aliases": self.model_aliases,
            "lease_root": str(self.lease_root),
            "work_root": str(self.work_root),
            "allow_legacy_unsigned_packages": self.allow_legacy_unsigned_packages,
        }

    def save(self, path: Path | None = None) -> None:
        if path is not None:
            target = Path(path).expanduser().resolve()
            self._config_path = target
        else:
            target = self.config_file
        self.prepare()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        os.replace(temp, target)
        try:
            target.chmod(0o600)
        except OSError:
            pass


def load_config(path: str | Path | None = None) -> AgentConfig:
    target = (
        Path(path).expanduser().resolve()
        if path
        else Path(user_config_dir("MotionForgeAI", appauthor=False)) / "agent.json"
    )
    if target.exists():
        cfg = AgentConfig.model_validate_json(target.read_text("utf-8"))
    else:
        cfg = AgentConfig()
    cfg._config_path = target
    cfg.prepare()
    # Persist generated ticket key immediately; otherwise the ComfyUI node could
    # read a different key after a restart before the user runs `configure`.
    if not target.exists():
        cfg.save(target)
    return cfg
