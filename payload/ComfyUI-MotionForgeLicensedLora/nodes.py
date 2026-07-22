from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import comfy.sd
import comfy.utils


class MotionForgeNodeError(RuntimeError):
    pass


_HASH_CACHE: dict[tuple[str, int, int, str], bool] = {}
_HASH_CACHE_LOCK = threading.Lock()


def _agent_config_candidates() -> list[Path]:
    candidates: list[Path] = []
    explicit = os.environ.get("MOTIONFORGE_AGENT_CONFIG", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    home = Path.home()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or home)
        candidates.extend([base / "MotionForgeAI" / "agent.json", base / "MotionForge" / "agent.json"])
    elif sys.platform == "darwin":
        candidates.extend(
            [
                home / "Library" / "Application Support" / "MotionForgeAI" / "agent.json",
                home / "Library" / "Application Support" / "MotionForge" / "agent.json",
            ]
        )
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
        candidates.extend([base / "MotionForgeAI" / "agent.json", base / "MotionForge" / "agent.json"])
    return candidates


def _agent_config() -> dict:
    for config_path in _agent_config_candidates():
        try:
            payload = json.loads(config_path.read_text("utf-8"))
            if isinstance(payload, dict):
                payload["_path"] = str(config_path)
                return payload
        except (OSError, ValueError, TypeError):
            continue
    raise MotionForgeNodeError(
        "找不到 MotionForge GPU Agent 配置。请先运行 motionforge-agent pair，"
        "或设置 MOTIONFORGE_AGENT_CONFIG。"
    )


def _lease_root(config: dict | None = None) -> Path:
    raw = os.environ.get("MOTIONFORGE_LEASE_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    payload = config or _agent_config()
    configured = str(payload.get("lease_root", "")).strip()
    if not configured:
        raise MotionForgeNodeError("Agent 配置缺少 lease_root")
    return Path(configured).expanduser().resolve()


def _contained(path: Path, root: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved != root and root not in resolved.parents:
        raise MotionForgeNodeError("授权路径不在 GPU Agent 租约目录中")
    return resolved


def _canonical_ticket(payload: dict) -> bytes:
    unsigned = {name: value for name, value in payload.items() if name != "signature_hex"}
    return json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _resolve_ticket(lease_ticket: str, artifact_name: str) -> Path:
    config = _agent_config()
    root = _lease_root(config)
    ticket_path = _contained(Path(lease_ticket), root)
    if not ticket_path.is_file():
        raise MotionForgeNodeError("模型授权票据不存在或已被清理")
    try:
        payload = json.loads(ticket_path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise MotionForgeNodeError("模型授权票据无法读取") from exc
    if payload.get("format") != "motionforge-local-lease-ticket-v2":
        raise MotionForgeNodeError("不支持的模型授权票据版本")
    try:
        key = base64.b64decode(str(config.get("ticket_hmac_key_b64", "")), validate=True)
    except Exception as exc:
        raise MotionForgeNodeError("GPU Agent 票据密钥无效") from exc
    expected = hmac.new(key, _canonical_ticket(payload), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(payload.get("signature_hex", ""))):
        raise MotionForgeNodeError("模型授权票据签名无效")
    expires = str(payload.get("expires_at", ""))
    if expires:
        try:
            expires_at = datetime.fromisoformat(expires.replace("Z", "+00:00"))
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at < datetime.now(timezone.utc):
                raise MotionForgeNodeError("模型授权票据已过期")
        except ValueError as exc:
            raise MotionForgeNodeError("模型授权票据到期时间无效") from exc
    artifact = (payload.get("artifacts") or {}).get(artifact_name)
    if not isinstance(artifact, dict):
        raise MotionForgeNodeError(f"授权票据不包含模型工件：{artifact_name}")
    path = _contained(Path(str(artifact.get("path", ""))), root)
    if not path.is_file():
        raise MotionForgeNodeError("授权 LoRA 文件不存在或已被 GPU Agent 清理")
    if path.suffix.lower() not in {".safetensors", ".pt", ".pth", ".bin"}:
        raise MotionForgeNodeError("不支持的 LoRA 文件格式")
    expected_hash = str(artifact.get("sha256", ""))
    if expected_hash:
        stat = path.stat()
        cache_key = (str(path), stat.st_size, stat.st_mtime_ns, expected_hash)
        with _HASH_CACHE_LOCK:
            verified = _HASH_CACHE.get(cache_key, False)
        if not verified:
            hasher = hashlib.sha256()
            with path.open("rb") as source:
                while chunk := source.read(4 * 1024 * 1024):
                    hasher.update(chunk)
            if not hmac.compare_digest(hasher.hexdigest(), expected_hash):
                raise MotionForgeNodeError("授权 LoRA 文件校验失败")
            with _HASH_CACHE_LOCK:
                _HASH_CACHE.clear()
                _HASH_CACHE[cache_key] = True
    return path


def _legacy_allowed_path(value: str) -> Path:
    root = _lease_root()
    path = _contained(Path(value), root)
    if not path.is_file():
        raise MotionForgeNodeError(f"授权 LoRA 文件不存在：{path}")
    if path.suffix.lower() not in {".safetensors", ".pt", ".pth", ".bin"}:
        raise MotionForgeNodeError("不支持的 LoRA 文件格式")
    return path


class MotionForgeLicensedLoraLoaderV2:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lease_ticket": ("STRING", {"default": "", "multiline": False}),
                "artifact_name": ("STRING", {"default": "high_noise", "multiline": False}),
                "strength_model": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
                "strength_clip": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "load_lora"
    CATEGORY = "MotionForge/Licensed Models"

    def load_lora(self, model, clip, lease_ticket: str, artifact_name: str, strength_model: float, strength_clip: float):
        if strength_model == 0 and strength_clip == 0:
            return model, clip
        path = _resolve_ticket(lease_ticket, artifact_name)
        lora = comfy.utils.load_torch_file(str(path), safe_load=True)
        return comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)


class MotionForgeLicensedLoraLoaderModelOnlyV2:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lease_ticket": ("STRING", {"default": "", "multiline": False}),
                "artifact_name": ("STRING", {"default": "high_noise", "multiline": False}),
                "strength_model": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    CATEGORY = "MotionForge/Licensed Models"

    def load_lora(self, model, lease_ticket: str, artifact_name: str, strength_model: float):
        if strength_model == 0:
            return (model,)
        path = _resolve_ticket(lease_ticket, artifact_name)
        lora = comfy.utils.load_torch_file(str(path), safe_load=True)
        patched_model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength_model, 0.0)
        return (patched_model,)


class MotionForgeLicensedLoraLoader:
    """Legacy v1 path-based node retained for workflow migration only."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_path": ("STRING", {"default": "", "multiline": False}),
                "strength_model": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
                "strength_clip": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "load_lora"
    CATEGORY = "MotionForge/Legacy"

    def load_lora(self, model, clip, lora_path: str, strength_model: float, strength_clip: float):
        path = _legacy_allowed_path(lora_path)
        lora = comfy.utils.load_torch_file(str(path), safe_load=True)
        return comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip)


class MotionForgeLicensedLoraLoaderModelOnly:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_path": ("STRING", {"default": "", "multiline": False}),
                "strength_model": ("FLOAT", {"default": 0.85, "min": -4.0, "max": 4.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_lora"
    CATEGORY = "MotionForge/Legacy"

    def load_lora(self, model, lora_path: str, strength_model: float):
        path = _legacy_allowed_path(lora_path)
        lora = comfy.utils.load_torch_file(str(path), safe_load=True)
        patched_model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength_model, 0.0)
        return (patched_model,)


NODE_CLASS_MAPPINGS = {
    "MotionForgeLicensedLoraLoaderV2": MotionForgeLicensedLoraLoaderV2,
    "MotionForgeLicensedLoraLoaderModelOnlyV2": MotionForgeLicensedLoraLoaderModelOnlyV2,
    "MotionForgeLicensedLoraLoader": MotionForgeLicensedLoraLoader,
    "MotionForgeLicensedLoraLoaderModelOnly": MotionForgeLicensedLoraLoaderModelOnly,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MotionForgeLicensedLoraLoaderV2": "MotionForge 授权 LoRA v2（模型 + CLIP）",
    "MotionForgeLicensedLoraLoaderModelOnlyV2": "MotionForge 授权 LoRA v2（仅模型）",
    "MotionForgeLicensedLoraLoader": "MotionForge 授权 LoRA v1（兼容）",
    "MotionForgeLicensedLoraLoaderModelOnly": "MotionForge 授权 LoRA v1（仅模型兼容）",
}
