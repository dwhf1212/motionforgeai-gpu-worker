from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import os
import shutil
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .config import AgentConfig
from .control_plane import ControlPlaneClient
from .device_keys import DeviceKeys


class ModelLeaseError(RuntimeError):
    pass


def _b64(value: str) -> bytes:
    try:
        return base64.b64decode(value, validate=True)
    except Exception as exc:
        raise ModelLeaseError("模型许可证包含无效 Base64") from exc


def _canonical_manifest(manifest: dict[str, Any]) -> bytes:
    value = copy.deepcopy(manifest)
    # The server-only KEK-wrapped key is intentionally excluded so the GPU
    # Agent can verify the public manifest without receiving that field.
    value.pop("wrapped_model_key", None)
    signing = value.get("signing")
    if isinstance(signing, dict):
        signing.pop("signature_b64", None)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_manifest_signature(
    manifest: dict[str, Any],
    configured_public_key_b64: str,
    server_public_key_b64: str,
    allow_legacy_unsigned: bool,
) -> None:
    package_format = str(manifest.get("format", ""))
    if package_format == "motionforge-encrypted-model-v1":
        if not allow_legacy_unsigned:
            raise ModelLeaseError("旧版未签名模型包已被禁用")
        return
    if package_format != "motionforge-encrypted-model-v2":
        raise ModelLeaseError(f"不支持的模型包格式：{package_format or 'missing'}")

    signing = manifest.get("signing")
    if not isinstance(signing, dict) or signing.get("algorithm") != "Ed25519":
        raise ModelLeaseError("模型包缺少 Ed25519 签名")
    pinned = configured_public_key_b64.strip()
    advertised = server_public_key_b64.strip()
    embedded = str(signing.get("public_key_b64", "")).strip()
    selected = pinned or advertised
    if not selected:
        raise ModelLeaseError("未配置可信模型签名公钥")
    if pinned and advertised and not hmac.compare_digest(pinned, advertised):
        raise ModelLeaseError("服务器模型签名公钥与本机固定公钥不一致")
    if embedded and not hmac.compare_digest(selected, embedded):
        raise ModelLeaseError("模型包签名公钥与可信公钥不一致")
    public_raw = _b64(selected)
    signature = _b64(str(signing.get("signature_b64", "")))
    if len(public_raw) != 32:
        raise ModelLeaseError("Ed25519 公钥长度错误")
    try:
        Ed25519PublicKey.from_public_bytes(public_raw).verify(signature, _canonical_manifest(manifest))
    except Exception as exc:
        raise ModelLeaseError("模型包签名校验失败") from exc


def unwrap_device_key(keys: DeviceKeys, wrapped: dict[str, str], job_id: str) -> bytes:
    try:
        ephemeral = X25519PublicKey.from_public_bytes(_b64(wrapped["ephemeral_public_key_b64"]))
        shared = keys.private_key.exchange(ephemeral)
        key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=job_id.encode("utf-8"),
            info=b"motionforge-device-wrap-v1",
        ).derive(shared)
        plaintext = AESGCM(key).decrypt(
            _b64(wrapped["nonce_b64"]),
            _b64(wrapped["ciphertext_b64"]),
            wrapped["aad"].encode("utf-8"),
        )
    except Exception as exc:
        raise ModelLeaseError("无法解开本次任务的模型密钥") from exc
    if len(plaintext) != 32:
        raise ModelLeaseError("模型数据密钥长度错误")
    return plaintext


def _ticket_signature(payload: dict[str, Any], key: bytes) -> str:
    unsigned = {name: value for name, value in payload.items() if name != "signature_hex"}
    raw = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(key, raw, hashlib.sha256).hexdigest()


def _contained(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    base = root.resolve()
    if resolved != base and base not in resolved.parents:
        raise ModelLeaseError("模型租约路径越界")
    return resolved


class ModelLease:
    """Download, verify and materialize one short-lived model package.

    The design intentionally never writes plaintext chunks as a second cache.
    Each encrypted chunk is verified, decrypted in memory, and appended directly
    to its artifact's temporary file. A full LoRA still exists briefly on the
    customer machine because local inference requires it; cleanup only raises the
    extraction cost and cannot provide absolute DRM against an administrator.
    """

    def __init__(
        self,
        control: ControlPlaneClient,
        keys: DeviceKeys,
        config: AgentConfig,
        job: dict[str, Any],
    ):
        self.control = control
        self.keys = keys
        self.config = config
        self.job = job
        self.root = config.lease_root.resolve()
        self.job_dir = _contained(self.root / str(job["id"]), self.root)
        self.artifacts: dict[str, Path] = {}
        self.ticket_path = self.job_dir / "lease-ticket.json"

    def _validate_manifest(self, manifest: dict[str, Any]) -> None:
        verify_manifest_signature(
            manifest,
            self.config.trusted_model_signing_public_key_b64,
            str(self.job.get("model_signing_public_key_b64", "")),
            self.config.allow_legacy_unsigned_packages,
        )
        if str(manifest.get("model_id", "")) != str(self.job.get("model_id", "")):
            raise ModelLeaseError("模型包 model_id 与任务不一致")
        if str(manifest.get("base_architecture", "")) != str(self.job.get("base_architecture", "")):
            raise ModelLeaseError("模型包基础架构与任务不一致")
        chunks = manifest.get("chunks")
        artifacts = manifest.get("artifacts")
        if not isinstance(chunks, list) or not isinstance(artifacts, list) or not chunks or not artifacts:
            raise ModelLeaseError("模型包缺少分片或工件")
        indexes = [int(item.get("index", -1)) for item in chunks if isinstance(item, dict)]
        if indexes != list(range(len(chunks))):
            raise ModelLeaseError("模型分片索引不连续")
        names = [str(item.get("name", "")) for item in artifacts if isinstance(item, dict)]
        if not all(names) or len(names) != len(set(names)):
            raise ModelLeaseError("模型工件名称无效或重复")

    async def _download_chunk(self, index: int, expected_hash: str) -> bytes:
        temp = self.job_dir / f".chunk-{index:06d}.downloading"
        digest = hashlib.sha256()
        try:
            with temp.open("wb") as output:
                async for data in self.control.iter_chunk(str(self.job["id"]), index, self.job["lease_token"]):
                    digest.update(data)
                    output.write(data)
            if not hmac.compare_digest(digest.hexdigest(), expected_hash):
                raise ModelLeaseError(f"模型分片 {index} 密文校验失败")
            return temp.read_bytes()
        finally:
            temp.unlink(missing_ok=True)

    def _write_ticket(self, manifest: dict[str, Any]) -> None:
        payload: dict[str, Any] = {
            "format": "motionforge-local-lease-ticket-v2",
            "job_id": str(self.job["id"]),
            "model_version_id": str(self.job.get("model_version_id", "")),
            "model_id": str(self.job.get("model_id", "")),
            "expires_at": str(self.job.get("lease_expires_at", "")),
            "lease_root": str(self.root),
            "artifacts": {
                name: {
                    "path": str(path),
                    "sha256": next(
                        (str(item.get("sha256", "")) for item in manifest.get("artifacts", []) if item.get("name") == name),
                        "",
                    ),
                }
                for name, path in self.artifacts.items()
            },
        }
        payload["signature_hex"] = _ticket_signature(payload, self.config.ticket_hmac_key)
        temp = self.ticket_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")
        os.replace(temp, self.ticket_path)
        try:
            self.ticket_path.chmod(0o600)
        except OSError:
            pass

    async def materialize(self) -> dict[str, Path]:
        self.cleanup()
        self.job_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.job_dir.chmod(0o700)
        except OSError:
            pass
        manifest = self.job.get("package_manifest")
        if not isinstance(manifest, dict):
            raise ModelLeaseError("任务缺少模型包清单")
        self._validate_manifest(manifest)
        model_key = unwrap_device_key(self.keys, self.job["wrapped_model_key"], str(self.job["id"]))
        aes = AESGCM(model_key)

        artifact_defs = {str(item["name"]): item for item in manifest["artifacts"]}
        artifact_outputs: dict[str, Any] = {}
        artifact_hashers: dict[str, Any] = {}
        artifact_sizes: dict[str, int] = {}
        artifact_chunk_expected: dict[str, int] = {}
        try:
            for name, definition in artifact_defs.items():
                filename = Path(str(definition.get("filename", name + ".safetensors"))).name
                if Path(filename).suffix.lower() not in {".safetensors", ".pt", ".pth", ".bin"}:
                    raise ModelLeaseError(f"模型工件 {name} 使用了不支持的扩展名")
                destination = _contained(self.job_dir / filename, self.job_dir)
                temp = destination.with_suffix(destination.suffix + ".materializing")
                artifact_outputs[name] = temp.open("wb")
                artifact_hashers[name] = hashlib.sha256()
                artifact_sizes[name] = 0
                artifact_chunk_expected[name] = 0
                self.artifacts[name] = destination

            for index, chunk_info in enumerate(manifest["chunks"]):
                if not isinstance(chunk_info, dict):
                    raise ModelLeaseError(f"模型分片 {index} 描述无效")
                artifact_name = str(chunk_info.get("artifact", ""))
                if artifact_name not in artifact_outputs:
                    raise ModelLeaseError(f"模型分片 {index} 引用了未知工件")
                artifact_chunk = int(chunk_info.get("artifact_chunk", -1))
                if artifact_chunk != artifact_chunk_expected[artifact_name]:
                    raise ModelLeaseError(f"模型工件 {artifact_name} 的分片顺序错误")
                encrypted = await self._download_chunk(index, str(chunk_info.get("cipher_sha256", "")))
                if int(chunk_info.get("cipher_size", len(encrypted))) != len(encrypted):
                    raise ModelLeaseError(f"模型分片 {index} 密文大小不一致")
                try:
                    plaintext = aes.decrypt(
                        _b64(str(chunk_info["nonce_b64"])),
                        encrypted,
                        str(chunk_info["aad"]).encode("utf-8"),
                    )
                except Exception as exc:
                    raise ModelLeaseError(f"模型分片 {index} 解密失败") from exc
                if len(plaintext) != int(chunk_info.get("plain_size", len(plaintext))):
                    raise ModelLeaseError(f"模型分片 {index} 明文大小不一致")
                if not hmac.compare_digest(hashlib.sha256(plaintext).hexdigest(), str(chunk_info.get("plain_sha256", ""))):
                    raise ModelLeaseError(f"模型分片 {index} 明文校验失败")
                artifact_outputs[artifact_name].write(plaintext)
                artifact_hashers[artifact_name].update(plaintext)
                artifact_sizes[artifact_name] += len(plaintext)
                artifact_chunk_expected[artifact_name] += 1
                # Drop the immutable bytes reference as soon as possible.
                del plaintext
                del encrypted

            for handle in artifact_outputs.values():
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()
            artifact_outputs.clear()

            for name, definition in artifact_defs.items():
                destination = self.artifacts[name]
                temp = destination.with_suffix(destination.suffix + ".materializing")
                if artifact_sizes[name] != int(definition.get("size", -1)):
                    raise ModelLeaseError(f"模型文件 {name} 大小校验失败")
                if not hmac.compare_digest(artifact_hashers[name].hexdigest(), str(definition.get("sha256", ""))):
                    raise ModelLeaseError(f"模型文件 {name} SHA-256 校验失败")
                os.replace(temp, destination)
                try:
                    destination.chmod(0o600)
                except OSError:
                    pass
            self._write_ticket(manifest)
            return dict(self.artifacts)
        except Exception:
            for handle in artifact_outputs.values():
                try:
                    handle.close()
                except Exception:
                    pass
            self.cleanup()
            raise

    def best_effort_overwrite(self, path: Path) -> None:
        passes = self.config.best_effort_overwrite_passes
        if passes <= 0 or not path.is_file():
            return
        try:
            size = path.stat().st_size
            with path.open("r+b", buffering=0) as handle:
                block = b"\0" * (1024 * 1024)
                for pass_index in range(passes):
                    handle.seek(0)
                    remaining = size
                    while remaining:
                        length = min(len(block), remaining)
                        data = os.urandom(length) if pass_index % 2 else block[:length]
                        handle.write(data)
                        remaining -= length
                    handle.flush()
                    os.fsync(handle.fileno())
        except OSError:
            pass

    def cleanup(self) -> None:
        if self.job_dir.exists():
            for path in self.job_dir.rglob("*"):
                if path.is_file():
                    self.best_effort_overwrite(path)
            shutil.rmtree(self.job_dir, ignore_errors=True)
        self.artifacts.clear()

    async def __aenter__(self) -> dict[str, Path]:
        return await self.materialize()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.cleanup()
