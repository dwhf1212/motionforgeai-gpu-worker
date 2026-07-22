from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock


WORKER_PATH = Path(__file__).resolve().parents[1] / "worker.py"
SPEC = importlib.util.spec_from_file_location("motionforge_worker", WORKER_PATH)
assert SPEC and SPEC.loader
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


class WorkerKitTests(unittest.TestCase):
    def test_external_http_is_rejected(self) -> None:
        with self.assertRaises(worker.WorkerError):
            worker._validate_control_plane("http://example.com")
        self.assertEqual(worker._validate_control_plane("http://127.0.0.1:8787"), "http://127.0.0.1:8787")
        with self.assertRaises(worker.WorkerError):
            worker._validate_pip_index("http://mirrors.example.com/simple")

    def test_pair_command_has_aliases_but_no_embedded_secret(self) -> None:
        config = {
            "runtime_dir": "/tmp/motionforge-worker-test",
            "agent_config": "/tmp/motionforge-worker-test/config/agent.json",
            "control_plane_url": "https://api.example.com",
            "comfyui_url": "http://127.0.0.1:8188",
            "verify_tls": True,
            "base_architectures": ["wan2.2-i2v-a14b"],
            "model_aliases": {"wan22_vae": "wan_2.1_vae.safetensors"},
        }
        command = worker._pair_args(config, "ONE-TIME-CODE")
        self.assertIn("wan2.2-i2v-a14b", command)
        self.assertIn("wan22_vae=wan_2.1_vae.safetensors", command)
        self.assertNotIn("device_token", " ".join(command))

    def test_image_audit_passes_safe_tree(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text("safe\n", "utf-8")
            alias = root / "model.safetensors"
            alias.symlink_to("/.autodl-model/data/model.safetensors")
            self.assertEqual(worker.audit_tree(root), [])

    def test_image_audit_detects_credentials_models_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".ssh").mkdir()
            (root / ".ssh" / "id_ed25519").write_text("secret", "utf-8")
            token_key = "device" + "_token"
            (root / "agent.json").write_text(json.dumps({token_key: "real-" + "secret"}), "utf-8")
            (root / "model.safetensors").write_bytes(b"model")
            (root / "ComfyUI" / "output").mkdir(parents=True)
            (root / "ComfyUI" / "output" / "test.mp4").write_bytes(b"video")
            findings = worker.audit_tree(root)
            reasons = {item["reason"] for item in findings}
            self.assertTrue(
                {"sensitive-directory", "motionforge-machine-state", "regular-model-weight", "generated-output"} <= reasons
            )

    def test_install_writes_safe_worker_config_without_agent_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            runtime = root / "runtime"
            comfy = root / "ComfyUI"
            (comfy / "custom_nodes").mkdir(parents=True)
            (comfy / "main.py").write_text("# stub\n", "utf-8")
            node = bundle / "payload" / "ComfyUI-MotionForgeLicensedLora"
            node.mkdir(parents=True)
            (node / "nodes.py").write_text("# node\n", "utf-8")
            manifest = {
                "version": "1.1.1",
                "base_architectures": ["wan2.2-i2v-a14b"],
                "model_aliases": {},
                "required_nodes": [worker.REQUIRED_NODE],
            }
            args = Namespace(
                comfyui_dir=str(comfy),
                control_plane="https://api.example.com",
                allow_insecure_http=False,
                allow_insecure_tls=False,
                runtime=str(runtime),
                skip_agent_install=True,
                force_node=False,
                config=None,
                comfyui_url="http://127.0.0.1:8188",
                comfyui_python=None,
                comfyui_arg=[],
                pip_index_url="https://pypi.org/simple",
            )
            with (
                mock.patch.object(worker, "BUNDLE_ROOT", bundle),
                mock.patch.object(worker, "_manifest", return_value=manifest),
                mock.patch.object(worker, "_validate_python"),
            ):
                self.assertEqual(worker.cmd_install(args), 0)
            config = json.loads((runtime / "config" / "worker.json").read_text("utf-8"))
            self.assertNotIn("device_id", config)
            self.assertNotIn("device_token", config)
            self.assertFalse((runtime / "config" / "agent.json").exists())


if __name__ == "__main__":
    unittest.main()
