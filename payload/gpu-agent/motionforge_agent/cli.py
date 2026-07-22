from __future__ import annotations

import argparse
import asyncio
import json
import shutil
from pathlib import Path

from . import __version__
from .capabilities import collect_capabilities
from .cleanup import cleanup_stale_directories
from .cloud_preflight import cloud_preflight
from .config import AgentConfig, load_config
from .control_plane import ControlPlaneClient
from .device_keys import DeviceKeys
from .doctor import doctor
from .logging_setup import configure_logging
from .runner import run_agent
from .state import StateStore


def parse_alias(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("model alias must use NAME=LOCAL_COMFYUI_FILENAME")
    name, filename = value.split("=", 1)
    if not name.strip() or not filename.strip():
        raise argparse.ArgumentTypeError("model alias name and value are required")
    return name.strip(), filename.strip()


def apply_common_config(config: AgentConfig, args: argparse.Namespace) -> None:
    if getattr(args, "control_plane", None):
        config.control_plane_url = args.control_plane
    if getattr(args, "comfyui", None):
        config.comfyui_url = args.comfyui
    if getattr(args, "name", None):
        config.device_name = args.name
    if getattr(args, "base_architecture", None):
        config.base_architectures = sorted(set(config.base_architectures + list(args.base_architecture)))
    for name, value in getattr(args, "model_alias", []) or []:
        config.model_aliases[name] = value
    if getattr(args, "trusted_model_key", None):
        config.trusted_model_signing_public_key_b64 = args.trusted_model_key


async def _pair(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    apply_common_config(config, args)
    keys = DeviceKeys.load_or_create(config.config_dir)
    client = ControlPlaneClient(
        config.control_plane_url,
        verify_tls=not args.insecure,
        timeout_seconds=config.request_timeout_seconds,
    )
    try:
        result = await client.pair(
            args.code,
            config.device_name,
            config.platform_name,
            config.architecture,
            keys.public_key_b64,
            collect_capabilities(
                extra=config.custom_capabilities,
                base_architectures=config.base_architectures,
                model_aliases=config.model_aliases,
                work_root=config.work_root,
            ),
        )
    finally:
        await client.close()
    config.device_id = result["device_id"]
    config.device_token = result["device_token"]
    config.verify_tls = not args.insecure
    server_key = str(result.get("model_signing_public_key_b64", ""))
    if server_key and not config.trusted_model_signing_public_key_b64:
        config.trusted_model_signing_public_key_b64 = server_key
    config.save(Path(args.config).expanduser() if args.config else None)
    print(
        json.dumps(
            {
                "paired": True,
                "device_id": config.device_id,
                "config": str(Path(args.config).expanduser() if args.config else config.config_file),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _configure(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    apply_common_config(config, args)
    for name in args.clear_alias:
        config.model_aliases.pop(name, None)
    if args.allow_legacy_unsigned:
        config.allow_legacy_unsigned_packages = True
    if args.disallow_legacy_unsigned:
        config.allow_legacy_unsigned_packages = False
    if args.keep_failed_workdirs:
        config.keep_failed_workdirs = True
    if args.discard_failed_workdirs:
        config.keep_failed_workdirs = False
    config.save(Path(args.config).expanduser() if args.config else None)
    print(json.dumps(config.public_summary(), ensure_ascii=False, indent=2))


async def _doctor(args: argparse.Namespace) -> None:
    report = await doctor(load_config(args.config), args.required_node)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report.get("ok"):
        raise SystemExit(1)


async def _cloud_preflight(args: argparse.Namespace) -> None:
    report = await cloud_preflight(
        load_config(args.config),
        required_nodes=args.required_node,
        required_model_aliases=args.required_model_alias,
        min_vram_gb=args.min_vram_gb,
        min_free_disk_gb=args.min_free_disk_gb,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report.get("ok"):
        raise SystemExit(1)


def _status(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    payload = {
        "version": __version__,
        "configuration": config.public_summary(),
        "runtime": StateStore(config.state_file).load(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _cleanup(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    if args.all:
        shutil.rmtree(config.lease_root, ignore_errors=True)
        shutil.rmtree(config.work_root, ignore_errors=True)
        config.prepare()
        removed = "all"
    else:
        removed = cleanup_stale_directories([config.lease_root, config.work_root], args.older_than_hours)
    print(json.dumps({"removed": removed}, ensure_ascii=False, indent=2))


def _unpair(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    config.device_id = ""
    config.device_token = ""
    config.save(Path(args.config).expanduser() if args.config else None)
    print(json.dumps({"paired": False, "config": str(config.config_file)}, ensure_ascii=False, indent=2))


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--control-plane")
    parser.add_argument("--comfyui")
    parser.add_argument("--name")
    parser.add_argument("--trusted-model-key", help="Base64 Ed25519 public key used to pin signed LoRA packages")
    parser.add_argument(
        "--base-architecture",
        action="append",
        default=[],
        help="Installed compatible base architecture; repeatable",
    )
    parser.add_argument(
        "--model-alias",
        action="append",
        type=parse_alias,
        default=[],
        help="Logical workflow model alias to local ComfyUI filename; repeatable",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MotionForge customer-owned GPU agent")
    parser.add_argument("--config", help="agent.json path")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--version", action="version", version=f"MotionForge GPU Agent {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pair = sub.add_parser("pair", help="Pair this GPU machine with an account")
    pair.add_argument("code", help="Pairing code shown by MotionForge AI")
    add_common_options(pair)
    pair.add_argument("--insecure", action="store_true", help="Disable TLS verification for local development only")

    configure = sub.add_parser("configure", help="Update ComfyUI/model aliases without re-pairing")
    add_common_options(configure)
    configure.add_argument("--clear-alias", action="append", default=[])
    configure.add_argument("--allow-legacy-unsigned", action="store_true")
    configure.add_argument("--disallow-legacy-unsigned", action="store_true")
    configure.add_argument("--keep-failed-workdirs", action="store_true")
    configure.add_argument("--discard-failed-workdirs", action="store_true")

    sub.add_parser("run", help="Run the polling worker")
    sub.add_parser("run-once", help="Claim at most one queued job, then exit")
    sub.add_parser("status", help="Print configuration and runtime state")
    sub.add_parser("unpair", help="Remove local device credentials")

    clean = sub.add_parser("cleanup", help="Remove stale temporary model/job files")
    clean.add_argument("--older-than-hours", type=int, default=24)
    clean.add_argument("--all", action="store_true")

    check = sub.add_parser("doctor", help="Check Control Plane, ComfyUI and hardware")
    check.add_argument("--required-node", action="append", default=[])

    cloud = sub.add_parser(
        "cloud-preflight",
        help="Check a Windows/Linux cloud GPU and ComfyUI before account pairing",
    )
    cloud.add_argument("--required-node", action="append", default=[])
    cloud.add_argument("--required-model-alias", action="append", default=[])
    cloud.add_argument("--min-vram-gb", type=float, default=80.0)
    cloud.add_argument("--min-free-disk-gb", type=float, default=250.0)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.log_root, args.verbose)
    if args.command == "pair":
        asyncio.run(_pair(args))
    elif args.command == "configure":
        _configure(args)
    elif args.command == "doctor":
        asyncio.run(_doctor(args))
    elif args.command == "cloud-preflight":
        asyncio.run(_cloud_preflight(args))
    elif args.command == "status":
        _status(args)
    elif args.command == "cleanup":
        _cleanup(args)
    elif args.command == "unpair":
        _unpair(args)
    else:
        if not config.device_id or not config.device_token:
            parser.error("Agent 尚未配对。请先执行 motionforge-agent pair <配对码>")
        asyncio.run(run_agent(config, once=args.command == "run-once"))


if __name__ == "__main__":
    main()
