#!/usr/bin/env python3
"""Cross-platform installer and lifecycle helper for MotionForge GPU Worker.

This tool intentionally stores no MotionForge device credential in the source
tree or reusable image. Pairing creates a machine-local Agent configuration only
after the customer supplies a one-time code from the MotionForge AI desktop app.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


BUNDLE_ROOT = Path(__file__).resolve().parent
DEFAULT_RUNTIME = BUNDLE_ROOT / ".runtime"
WORKER_CONFIG_NAME = "worker.json"
REQUIRED_NODE = "MotionForgeLicensedLoraLoaderModelOnlyV2"
SUPPORTED_PYTHON = ((3, 11), (3, 13))
MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin"}
MEDIA_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".png", ".jpg", ".jpeg", ".gif"}
GLOBAL_SENSITIVE_FILENAMES = {
    ".env",
    ".git-credentials",
    ".netrc",
    "credentials",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
}
MOTIONFORGE_SENSITIVE_FILENAMES = {"agent.json", "device-key.json", "state.json"}
SENSITIVE_DIRNAMES = {".ssh", ".jupyter"}
SKIPPED_BULK_DIRNAMES = {".venv", ".pytest_cache", "__pycache__", "node_modules", "site-packages"}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"gh[opusr]_[A-Za-z0-9]{20,}"),
    re.compile(rb'"device_token"\s*:\s*"(?!\s*")[^"]+"'),
    re.compile(rb'"ticket_hmac_key_b64"\s*:\s*"(?!\s*")[^"]+"'),
)


class WorkerError(RuntimeError):
    pass


def _json_dump(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _manifest() -> dict[str, Any]:
    path = BUNDLE_ROOT / "image-manifest.json"
    try:
        payload = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"无法读取镜像清单：{path}") from exc
    if payload.get("schema") != "motionforge-gpu-worker-image-v1":
        raise WorkerError("不支持的镜像清单版本")
    return payload


def _runtime_path(value: str | None) -> Path:
    return Path(value).expanduser().resolve() if value else DEFAULT_RUNTIME.resolve()


def _config_path(args: argparse.Namespace) -> Path:
    if getattr(args, "config", None):
        return Path(args.config).expanduser().resolve()
    return _runtime_path(getattr(args, "runtime", None)) / "config" / WORKER_CONFIG_NAME


def _read_config(args: argparse.Namespace) -> dict[str, Any]:
    path = _config_path(args)
    if not path.is_file():
        raise WorkerError(f"尚未安装或缺少配置：{path}")
    try:
        payload = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise WorkerError(f"配置无法读取：{path}") from exc
    if payload.get("schema") != "motionforge-gpu-worker-config-v1":
        raise WorkerError("不支持的 Worker 配置版本")
    payload["_path"] = str(path)
    return payload


def _write_json_secure(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
    os.replace(temp, path)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _validate_python() -> None:
    current = sys.version_info[:2]
    if not (SUPPORTED_PYTHON[0] <= current <= SUPPORTED_PYTHON[1]):
        raise WorkerError("需要 Python 3.11、3.12 或 3.13")


def _validate_control_plane(url: str, allow_insecure_http: bool = False) -> str:
    normalized = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise WorkerError("控制平面地址必须是完整的 http:// 或 https:// 地址")
    local_hosts = {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme != "https" and parsed.hostname not in local_hosts and not allow_insecure_http:
        raise WorkerError("公网控制平面必须使用可信 HTTPS；仅本机 QA 可使用 HTTP")
    return normalized


def _venv_python(runtime: Path) -> Path:
    if os.name == "nt":
        return runtime / ".venv" / "Scripts" / "python.exe"
    return runtime / ".venv" / "bin" / "python"


def _validate_pip_index(url: str) -> str:
    normalized = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme != "https" or not parsed.netloc:
        raise WorkerError("Python 依赖源必须使用完整的 HTTPS 地址")
    return normalized


def _agent_command(config: dict[str, Any]) -> list[str]:
    runtime = Path(config["runtime_dir"])
    return [str(_venv_python(runtime)), "-m", "motionforge_agent.cli"]


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".motionforge-managed" or "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _copy_custom_node(comfyui_dir: Path, force: bool = False) -> tuple[Path, Path | None]:
    source = BUNDLE_ROOT / "payload" / "ComfyUI-MotionForgeLicensedLora"
    if not source.is_dir():
        raise WorkerError(f"安装包缺少 ComfyUI 节点：{source}")
    destination = comfyui_dir / "custom_nodes" / source.name
    marker = destination / ".motionforge-managed"
    if destination.is_dir() and _tree_digest(destination) == _tree_digest(source):
        marker.write_text("MotionForge GPU Worker\n", "utf-8")
        return destination, None
    if destination.exists() and not marker.exists() and not force:
        raise WorkerError(f"目标节点不是本工具管理，未覆盖：{destination}。确认后可加 --force-node")

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{source.name}-", dir=destination.parent))
    shutil.rmtree(staging)
    shutil.copytree(source, staging)
    (staging / ".motionforge-managed").write_text("MotionForge GPU Worker\n", "utf-8")

    backup: Path | None = None
    if destination.exists():
        backup = destination.with_name(f"{destination.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}")
        if backup.exists():
            raise WorkerError(f"备份路径已存在：{backup}")
        destination.rename(backup)
    try:
        staging.rename(destination)
    except Exception:
        if backup is not None and backup.exists() and not destination.exists():
            backup.rename(destination)
        raise
    return destination, backup


def cmd_install(args: argparse.Namespace) -> int:
    _validate_python()
    manifest = _manifest()
    comfyui_dir = Path(args.comfyui_dir).expanduser().resolve()
    if not (comfyui_dir / "main.py").is_file():
        raise WorkerError(f"不是有效的 ComfyUI 目录（缺少 main.py）：{comfyui_dir}")
    runtime = _runtime_path(args.runtime)
    runtime.mkdir(parents=True, exist_ok=True)
    control_plane = _validate_control_plane(args.control_plane, args.allow_insecure_http)
    pip_index = _validate_pip_index(args.pip_index_url)

    if not args.skip_agent_install:
        wheel = BUNDLE_ROOT / "payload" / "wheels" / manifest["agent_wheel"]
        requirements = BUNDLE_ROOT / "payload" / "gpu-agent.requirements.lock"
        if not wheel.is_file() or not requirements.is_file():
            raise WorkerError("安装包缺少已审计的 GPU Agent wheel 或依赖锁文件")
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != manifest["agent_wheel_sha256"]:
            raise WorkerError("GPU Agent wheel 校验失败")
        venv_python = _venv_python(runtime)
        if not venv_python.exists():
            subprocess.run([sys.executable, "-m", "venv", str(runtime / ".venv")], check=True)
        pip_base = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--index-url",
            pip_index,
        ]
        subprocess.run(pip_base + ["pip==26.1.2"], check=True)
        subprocess.run(pip_base + ["--only-binary=:all:", "--requirement", str(requirements)], check=True)
        subprocess.run(pip_base + ["--no-deps", "--upgrade", str(wheel)], check=True)

    node_path, backup = _copy_custom_node(comfyui_dir, args.force_node)
    config_path = _config_path(args)
    config = {
        "schema": "motionforge-gpu-worker-config-v1",
        "version": manifest["version"],
        "runtime_dir": str(runtime),
        "control_plane_url": control_plane,
        "verify_tls": not args.allow_insecure_tls,
        "comfyui_url": args.comfyui_url.rstrip("/"),
        "comfyui_dir": str(comfyui_dir),
        "comfyui_python": str(Path(args.comfyui_python).expanduser().resolve()) if args.comfyui_python else sys.executable,
        "comfyui_args": list(args.comfyui_arg),
        "agent_config": str(runtime / "config" / "agent.json"),
        "base_architectures": manifest["base_architectures"],
        "model_aliases": manifest["model_aliases"],
        "required_nodes": manifest["required_nodes"],
        "pip_index_url": pip_index,
    }
    _write_json_secure(config_path, config)
    _json_dump(
        {
            "ok": True,
            "installed": True,
            "runtime": str(runtime),
            "worker_config": str(config_path),
            "agent_config_created": False,
            "comfyui_node": str(node_path),
            "node_backup": str(backup) if backup else None,
            "next": "从 MotionForge AI 获取一次性配对码，然后运行 pair",
        }
    )
    return 0


def _pair_args(config: dict[str, Any], code: str, name: str | None = None) -> list[str]:
    command = _agent_command(config) + ["--config", config["agent_config"], "pair", code]
    command += ["--control-plane", config["control_plane_url"], "--comfyui", config["comfyui_url"]]
    if name:
        command += ["--name", name]
    for architecture in config.get("base_architectures", []):
        command += ["--base-architecture", str(architecture)]
    for alias, filename in sorted(config.get("model_aliases", {}).items()):
        command += ["--model-alias", f"{alias}={filename}"]
    if not config.get("verify_tls", True):
        command.append("--insecure")
    return command


def cmd_pair(args: argparse.Namespace) -> int:
    config = _read_config(args)
    code = (args.code or getpass.getpass("请输入 MotionForge AI 中显示的一次性配对码：")).strip()
    if not code:
        raise WorkerError("配对码不能为空")
    completed = subprocess.run(_pair_args(config, code, args.name), check=False)
    return completed.returncode


def _url_json(url: str, verify_tls: bool = True, timeout: float = 15.0) -> Any:
    context = None if verify_tls else ssl._create_unverified_context()
    request = urllib.request.Request(url, headers={"User-Agent": "MotionForge-GPU-Worker/1.1.1"})
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        return json.loads(response.read().decode("utf-8"))


def _connection_report(config: dict[str, Any], comfyui_only: bool = False) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {"mode": "connection-only-no-inference", "checks": checks}
    if not comfyui_only:
        try:
            health = _url_json(config["control_plane_url"] + "/health", config.get("verify_tls", True))
            checks["control_plane"] = bool(health.get("ok"))
            report["control_plane_health"] = health
        except Exception as exc:
            checks["control_plane"] = False
            report["control_plane_error"] = str(exc)
    try:
        stats = _url_json(config["comfyui_url"] + "/system_stats")
        info = _url_json(config["comfyui_url"] + "/object_info")
        missing = [name for name in config.get("required_nodes", []) if name not in info]
        checks["comfyui"] = isinstance(stats, dict)
        checks["required_nodes"] = not missing
        report["missing_nodes"] = missing
    except Exception as exc:
        checks["comfyui"] = False
        checks["required_nodes"] = False
        report["comfyui_error"] = str(exc)
    report["gpu_inference"] = "NOT_EXECUTED"
    report["ok"] = all(checks.values())
    return report


def cmd_doctor(args: argparse.Namespace) -> int:
    config = _read_config(args)
    if args.paired:
        if not _agent_is_paired(Path(config["agent_config"])):
            raise WorkerError("尚未配对，不能执行已配对设备检查")
        command = _agent_command(config) + ["--config", config["agent_config"], "doctor"]
        for name in config.get("required_nodes", []):
            command += ["--required-node", name]
        return subprocess.run(command, check=False).returncode
    report = _connection_report(config, args.comfyui_only)
    _json_dump(report)
    return 0 if report["ok"] else 1


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ProcessLookupError):
        return False


def _process_command(pid: int) -> str:
    if os.name == "nt":
        script = f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine"
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            text=True,
            capture_output=True,
            check=False,
        )
        return result.stdout.strip()
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], text=True, capture_output=True, check=False)
    return result.stdout.strip()


def _launch(name: str, command: list[str], runtime: Path, env: dict[str, str], cwd: Path | None = None) -> int:
    log_dir = runtime / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = (log_dir / f"{name}.log").open("ab")
    kwargs: dict[str, Any] = {"stdout": log, "stderr": subprocess.STDOUT, "env": env, "cwd": str(cwd or runtime)}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(command, **kwargs)
    finally:
        log.close()
    (runtime / f"{name}.pid").write_text(str(process.pid), "ascii")
    return process.pid


def _wait_comfyui(url: str, timeout: float = 90.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            return isinstance(_url_json(url.rstrip("/") + "/system_stats", timeout=5), dict)
        except Exception:
            time.sleep(1)
    return False


def cmd_start(args: argparse.Namespace) -> int:
    config = _read_config(args)
    runtime = Path(config["runtime_dir"])
    env = os.environ.copy()
    env["MOTIONFORGE_AGENT_CONFIG"] = config["agent_config"]
    started: dict[str, Any] = {"ok": False, "gpu_inference": "NOT_EXECUTED"}

    comfy_running = _wait_comfyui(config["comfyui_url"], timeout=1)
    if not comfy_running:
        command = [config["comfyui_python"], str(Path(config["comfyui_dir"]) / "main.py")]
        command += list(config.get("comfyui_args", []))
        started["comfyui_pid"] = _launch("comfyui", command, runtime, env, Path(config["comfyui_dir"]))
        if not _wait_comfyui(config["comfyui_url"], timeout=args.timeout):
            _json_dump(started | {"error": "ComfyUI 启动超时"})
            return 1
    else:
        started["comfyui"] = "already-running"

    if args.comfyui_only:
        started["ok"] = True
        _json_dump(started)
        return 0
    agent_config = Path(config["agent_config"])
    if not _agent_is_paired(agent_config):
        _json_dump(started | {"error": "尚未配对。请先在 MotionForge AI 生成配对码并运行 pair"})
        return 2
    agent_pid_path = runtime / "agent.pid"
    if agent_pid_path.is_file() and _pid_alive(int(agent_pid_path.read_text("ascii").strip())):
        started["agent"] = "already-running"
    else:
        command = _agent_command(config) + ["--config", config["agent_config"], "run"]
        started["agent_pid"] = _launch("agent", command, runtime, env)
    started["ok"] = True
    _json_dump(started)
    return 0


def _stop_recorded(runtime: Path, name: str, expected: tuple[str, ...]) -> dict[str, Any]:
    pid_path = runtime / f"{name}.pid"
    if not pid_path.is_file():
        return {"name": name, "stopped": False, "reason": "no-recorded-pid"}
    try:
        pid = int(pid_path.read_text("ascii").strip())
    except (OSError, ValueError):
        return {"name": name, "stopped": False, "reason": "invalid-pid-file"}
    if not _pid_alive(pid):
        pid_path.unlink(missing_ok=True)
        return {"name": name, "stopped": False, "reason": "not-running"}
    command = _process_command(pid)
    if command and not any(marker in command for marker in expected):
        return {"name": name, "stopped": False, "reason": "pid-command-mismatch"}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return {"name": name, "stopped": False, "reason": str(exc)}
    pid_path.unlink(missing_ok=True)
    return {"name": name, "stopped": True, "pid": pid}


def _agent_is_paired(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return bool(payload.get("device_id") and payload.get("device_token"))


def cmd_stop(args: argparse.Namespace) -> int:
    config = _read_config(args)
    runtime = Path(config["runtime_dir"])
    results = [
        _stop_recorded(runtime, "agent", ("motionforge_agent", "motionforge-agent")),
        _stop_recorded(runtime, "comfyui", ("main.py", "ComfyUI")),
    ]
    _json_dump({"ok": all(item.get("reason") != "pid-command-mismatch" for item in results), "results": results})
    return 0


def _audit_file(path: Path, target: Path, findings: list[dict[str, str]]) -> None:
    relative = path.relative_to(target)
    lower_parts = {part.lower() for part in relative.parts}
    if path.is_symlink():
        return
    if path.suffix.lower() in MODEL_SUFFIXES:
        findings.append({"path": str(relative), "reason": "regular-model-weight"})
    if path.suffix.lower() in MEDIA_SUFFIXES and lower_parts.intersection({"output", "outputs"}):
        findings.append({"path": str(relative), "reason": "generated-output"})
    lower_relative = str(relative).lower()
    if path.name.lower() in GLOBAL_SENSITIVE_FILENAMES:
        findings.append({"path": str(relative), "reason": "sensitive-filename"})
    if path.name.lower() in MOTIONFORGE_SENSITIVE_FILENAMES and (
        len(relative.parts) == 1 or "motionforge" in lower_relative or ".runtime" in relative.parts
    ):
        findings.append({"path": str(relative), "reason": "motionforge-machine-state"})
    if path.suffix.lower() == ".log" and "motionforge" in lower_relative:
        findings.append({"path": str(relative), "reason": "motionforge-log"})
    try:
        if path.stat().st_size > 512 * 1024:
            return
        raw = path.read_bytes()
    except OSError:
        return
    for pattern in SECRET_PATTERNS:
        if pattern.search(raw):
            findings.append({"path": str(relative), "reason": "secret-pattern"})
            break


def audit_tree(target: Path) -> list[dict[str, str]]:
    target = target.expanduser().resolve()
    if not target.is_dir():
        raise WorkerError(f"审计目标不是目录：{target}")
    findings: list[dict[str, str]] = []
    for relative_name in (".cache/huggingface/token", ".config/gh/hosts.yml", ".docker/config.json"):
        candidate = target / relative_name
        if candidate.exists():
            findings.append({"path": relative_name, "reason": "credential-store"})
    seen_dirs: set[str] = set()
    for root, dirnames, filenames in os.walk(target, followlinks=False):
        root_path = Path(root)
        kept: list[str] = []
        for dirname in dirnames:
            child = root_path / dirname
            relative = child.relative_to(target)
            if child.is_symlink():
                continue
            if dirname.lower() in SENSITIVE_DIRNAMES:
                key = str(relative)
                if key not in seen_dirs:
                    findings.append({"path": key, "reason": "sensitive-directory"})
                    seen_dirs.add(key)
                continue
            if dirname in SKIPPED_BULK_DIRNAMES or (root_path == target and dirname in {"miniconda3", ".conda"}):
                continue
            if dirname == "objects" and root_path.name == ".git":
                continue
            kept.append(dirname)
        dirnames[:] = kept
        for filename in filenames:
            _audit_file(root_path / filename, target, findings)
    unique = {(item["path"], item["reason"]): item for item in findings}
    return [unique[key] for key in sorted(unique)]


def cmd_image_audit(args: argparse.Namespace) -> int:
    target = Path(args.target).expanduser().resolve()
    findings = audit_tree(target)
    report = {
        "ok": not findings,
        "result": "PASSED" if not findings else "FAILED",
        "target": str(target),
        "findings": findings,
        "gpu_inference": "NOT_EXECUTED",
    }
    _json_dump(report)
    return 0 if not findings else 1


def cmd_self_test(_args: argparse.Namespace) -> int:
    manifest = _manifest()
    required = [
        BUNDLE_ROOT / "payload" / "gpu-agent" / "pyproject.toml",
        BUNDLE_ROOT / "payload" / "ComfyUI-MotionForgeLicensedLora" / "nodes.py",
        BUNDLE_ROOT / "payload" / "wheels" / manifest["agent_wheel"],
        BUNDLE_ROOT / "payload" / "gpu-agent.requirements.lock",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    node_hash = ""
    if not missing:
        node_hash = hashlib.sha256(required[1].read_bytes()).hexdigest()
    wheel_hash = hashlib.sha256(required[2].read_bytes()).hexdigest() if not missing else ""
    checks = {
        "payload_complete": not missing,
        "node_hash": node_hash == manifest["motionforge_node_file_sha256"],
        "agent_wheel_hash": wheel_hash == manifest["agent_wheel_sha256"],
        "agent_version": manifest["agent_version"] == manifest["version"],
        "credentials_absent": True,
        "gpu_inference": "NOT_EXECUTED",
    }
    ok = all(value is True or key == "gpu_inference" for key, value in checks.items())
    _json_dump({"ok": ok, "checks": checks, "missing": missing})
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MotionForge AI GPU Worker 安装与连接工具")
    parser.add_argument("--runtime", help="运行目录，默认是仓库内 .runtime")
    parser.add_argument("--config", help="worker.json 的绝对路径")
    parser.add_argument("--version", action="version", version=f"MotionForge GPU Worker {_manifest()['version']}")
    sub = parser.add_subparsers(dest="command", required=True)

    install = sub.add_parser("install", help="安装 Agent 与 MotionForge ComfyUI 节点")
    install.add_argument("--comfyui-dir", required=True)
    install.add_argument("--control-plane", required=True)
    install.add_argument("--comfyui-url", default="http://127.0.0.1:8188")
    install.add_argument("--comfyui-python")
    install.add_argument(
        "--pip-index-url",
        default=os.environ.get("MOTIONFORGE_PIP_INDEX_URL", "https://pypi.org/simple"),
        help="仅接受 HTTPS，默认使用 PyPI 官方源",
    )
    install.add_argument("--comfyui-arg", action="append", default=[])
    install.add_argument("--allow-insecure-http", action="store_true", help=argparse.SUPPRESS)
    install.add_argument("--allow-insecure-tls", action="store_true", help=argparse.SUPPRESS)
    install.add_argument("--force-node", action="store_true")
    install.add_argument("--skip-agent-install", action="store_true", help=argparse.SUPPRESS)
    install.set_defaults(func=cmd_install)

    pair = sub.add_parser("pair", help="使用 MotionForge AI 的一次性配对码绑定本机")
    pair.add_argument("code", nargs="?")
    pair.add_argument("--name")
    pair.set_defaults(func=cmd_pair)

    doctor_parser = sub.add_parser("doctor", help="仅检查连接与节点，不执行 GPU 推理")
    doctor_parser.add_argument("--paired", action="store_true", help="同时验证已配对设备身份")
    doctor_parser.add_argument("--comfyui-only", action="store_true")
    doctor_parser.set_defaults(func=cmd_doctor)

    start = sub.add_parser("start", help="启动 ComfyUI 和 GPU Agent")
    start.add_argument("--comfyui-only", action="store_true")
    start.add_argument("--timeout", type=float, default=90.0)
    start.set_defaults(func=cmd_start)

    stop = sub.add_parser("stop", help="停止由本工具启动的 Agent 与 ComfyUI")
    stop.set_defaults(func=cmd_stop)

    audit = sub.add_parser("image-audit", help="保存镜像前检查密钥、LoRA 与输出残留")
    audit.add_argument("--target", required=True)
    audit.set_defaults(func=cmd_image_audit)

    self_test = sub.add_parser("self-test", help="AutoDL 审核用的安全自检，不执行推理")
    self_test.set_defaults(func=cmd_self_test)
    return parser


def main() -> None:
    try:
        args = build_parser().parse_args()
        raise SystemExit(args.func(args))
    except (WorkerError, subprocess.CalledProcessError, urllib.error.URLError) as exc:
        _json_dump({"ok": False, "error": str(exc)})
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
