from __future__ import annotations

import copy
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class WorkflowMappingError(RuntimeError):
    pass


@dataclass(frozen=True)
class PatchTarget:
    node_id: str
    input_name: str


@dataclass(frozen=True)
class PatchedWorkflow:
    workflow: dict[str, Any]
    effective_seed: int
    output_format: str


def _target(mapping: dict[str, Any], name: str) -> PatchTarget | None:
    value = mapping.get("bindings", {}).get(name)
    if value is None:
        return None
    if not isinstance(value, dict) or "node" not in value or "input" not in value:
        raise WorkflowMappingError(f"映射 {name} 格式错误")
    return PatchTarget(str(value["node"]), str(value["input"]))


def _set(workflow: dict[str, Any], target: PatchTarget | None, value: Any, name: str, required: bool = False) -> None:
    if target is None:
        if required:
            raise WorkflowMappingError(f"缺少必需映射：{name}")
        return
    node = workflow.get(target.node_id)
    if not isinstance(node, dict):
        raise WorkflowMappingError(f"工作流不存在节点 {target.node_id}（{name}）")
    inputs = node.setdefault("inputs", {})
    if not isinstance(inputs, dict):
        raise WorkflowMappingError(f"节点 {target.node_id} 的 inputs 不是对象")
    inputs[target.input_name] = value


def validate_mapping(template: dict[str, Any], mapping: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if str(mapping.get("format", "")) not in {
        "motionforge-workflow-mapping-v1",
        "motionforge-workflow-mapping-v2",
    }:
        errors.append("unsupported mapping format")
    for section in ("bindings", "artifact_bindings", "local_model_bindings"):
        value = mapping.get(section, {})
        if not isinstance(value, dict):
            errors.append(f"{section} must be an object")
            continue
        for name, binding in value.items():
            if not isinstance(binding, dict):
                errors.append(f"{section}.{name} must be an object")
                continue
            node = str(binding.get("node", ""))
            if node and node not in template:
                errors.append(f"{section}.{name} references missing node {node}")
    return errors


def patch_workflow(
    template: dict[str, Any],
    mapping: dict[str, Any],
    params: dict[str, Any],
    uploaded_image: dict[str, Any],
    artifacts: dict[str, Path],
    lease_ticket: Path,
    job_id: str,
    local_model_aliases: dict[str, str] | None = None,
) -> PatchedWorkflow:
    """Apply logical product values to a ComfyUI API-format workflow.

    Mapping v2 supports lease-ticket inputs so the ComfyUI node never accepts an
    arbitrary path from a remotely supplied workflow. Mapping v1 remains usable
    for controlled migration and receives the temporary absolute path.
    """

    workflow = copy.deepcopy(template)
    errors = validate_mapping(workflow, mapping)
    if errors:
        raise WorkflowMappingError("; ".join(errors))
    image_name = uploaded_image.get("name") or uploaded_image.get("filename")
    if not image_name:
        raise WorkflowMappingError("ComfyUI 图片上传结果缺少 name")

    effective_seed = int(params.get("seed", -1))
    if effective_seed < 0:
        effective_seed = secrets.randbelow(2**63 - 1)
    values: dict[str, Any] = {
        "input_image": image_name,
        "prompt": params.get("prompt", ""),
        "negative_prompt": params.get("negative_prompt", ""),
        "width": int(params.get("width", 832)),
        "height": int(params.get("height", 480)),
        "frames": int(params.get("frames", 81)),
        "fps": int(params.get("fps", 16)),
        "steps": int(params.get("steps", 20)),
        "seed": effective_seed,
        "lora_strength": float(params.get("lora_strength", 0.85)),
        "job_id": job_id,
        "output_format": str(params.get("output_format", "mp4")),
    }
    required = set(mapping.get("required_bindings", ["input_image", "prompt"]))
    for logical_name, value in values.items():
        _set(workflow, _target(mapping, logical_name), value, logical_name, logical_name in required)

    artifact_bindings = mapping.get("artifact_bindings", {})
    for logical_name, binding in artifact_bindings.items():
        if not isinstance(binding, dict):
            raise WorkflowMappingError(f"artifact binding {logical_name} 格式错误")
        if logical_name not in artifacts:
            if binding.get("required", True):
                raise WorkflowMappingError(f"LoRA 包缺少工作流需要的文件：{logical_name}")
            continue
        node = str(binding.get("node", ""))
        if not node:
            raise WorkflowMappingError(f"artifact binding {logical_name} 缺少 node")
        if "ticket_input" in binding and "artifact_input" in binding:
            _set(workflow, PatchTarget(node, str(binding["ticket_input"])), str(lease_ticket.resolve()), f"ticket:{logical_name}", True)
            _set(workflow, PatchTarget(node, str(binding["artifact_input"])), logical_name, f"artifact:{logical_name}", True)
        else:
            input_name = str(binding.get("input", "lora_path"))
            _set(workflow, PatchTarget(node, input_name), str(artifacts[logical_name].resolve()), f"artifact:{logical_name}", True)

    aliases = local_model_aliases or {}
    model_bindings = mapping.get("local_model_bindings", {})
    for alias, binding in model_bindings.items():
        configured = aliases.get(alias, "")
        if not configured:
            if binding.get("required", True):
                raise WorkflowMappingError(f"GPU Agent 未配置本地模型别名：{alias}")
            continue
        _set(
            workflow,
            PatchTarget(str(binding["node"]), str(binding["input"])),
            configured,
            f"local_model:{alias}",
            True,
        )

    for override in mapping.get("constant_overrides", []):
        if not isinstance(override, dict):
            raise WorkflowMappingError("constant_overrides item must be an object")
        _set(
            workflow,
            PatchTarget(str(override["node"]), str(override["input"])),
            override.get("value"),
            "constant_override",
            True,
        )

    return PatchedWorkflow(workflow, effective_seed, str(params.get("output_format", "mp4")))
