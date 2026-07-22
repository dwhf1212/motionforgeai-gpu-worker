from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat


class DeviceKeys:
    def __init__(self, private_key: X25519PrivateKey):
        self.private_key = private_key

    @property
    def public_key_b64(self) -> str:
        raw = self.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return base64.b64encode(raw).decode("ascii")

    @classmethod
    def load_or_create(cls, config_dir: Path) -> "DeviceKeys":
        path = config_dir / "device-key.json"
        if path.exists():
            payload = json.loads(path.read_text("utf-8"))
            raw = base64.b64decode(payload["private_key_b64"])
            return cls(X25519PrivateKey.from_private_bytes(raw))

        key = X25519PrivateKey.generate()
        raw = key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        temp = path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"format": "motionforge-x25519-v1", "private_key_b64": base64.b64encode(raw).decode("ascii")}, indent=2),
            "utf-8",
        )
        os.replace(temp, path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
        return cls(key)
