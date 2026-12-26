#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import os
import random
import shlex
import shutil
import subprocess
import sys
import time
from array import array
from pathlib import Path
from typing import Any, Sequence

try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is optional at import time.
    Image = None


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
BUILD_DIR = REPO_ROOT / "build"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from gguf_tokenizer import GGUFTokenizer  # type: ignore  # noqa: E402
from vision_bridge_runtime_v8 import (  # type: ignore  # noqa: E402
    copy_vision_rows,
    declare_named_activation_api,
    resolve_vision_bridge_contract,
    try_named_activation_view,
)


def _load_module(name: str, path: Path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


convert_gguf_to_bump_v8 = _load_module("convert_gguf_to_bump_v8_bridge", SCRIPT_DIR / "convert_gguf_to_bump_v8.py")
build_ir_v8 = _load_module("build_ir_v8_bridge", SCRIPT_DIR / "build_ir_v8.py")
codegen_v8 = _load_module("codegen_v8_bridge", SCRIPT_DIR / "codegen_v8.py")


_CHAT_TEMPLATE_ALIASES = {
    "qwen": "qwen2",
    "gemma": "gemma3",
}

_CHAT_TEMPLATE_CHOICES = [
    "auto",
    "none",
    "qwen",
    "qwen2",
    "qwen3",
    "qwen35",
    "qwen3vl",
    "gemma",
    "gemma3",
    "gemma4",
    "glm4",
    "llama",
]


def _vision_bridge_contract(layout_cfg: dict[str, Any]) -> dict[str, Any]:
    contract = layout_cfg.get("contract")
    if isinstance(contract, dict):
        bridge = contract.get("multimodal_bridge")
        if isinstance(bridge, dict):
            return bridge
    bridge = layout_cfg.get("multimodal_bridge")
    if isinstance(bridge, dict):
        return bridge
    return {}


def _load_explicit_composition_circuit(name: str | None) -> dict[str, Any] | None:
    circuit_name = str(name or "").strip().lower()
    if not circuit_name:
        return None
    circuit = build_ir_v8._load_builtin_template_doc(circuit_name)
    if not isinstance(circuit, dict):
        raise RuntimeError(f"explicit composition circuit is unavailable: {circuit_name!r}")
    components = circuit.get("resolved_components")
    stitch = circuit.get("stitch")
    if not isinstance(components, dict) or len(components) < 2:
        raise RuntimeError(
            f"explicit composition circuit {circuit_name!r} must resolve at least two components"
        )
    if not isinstance(stitch, list) or len(stitch) != 1:
        raise RuntimeError(
            f"explicit composition circuit {circuit_name!r} must declare exactly one bridge stitch"
        )
    return circuit


def _prebuilt_runtime_template_name(runtime_dir: Path) -> str:
    manifest_path = runtime_dir.resolve() / "weights_manifest.json"
    if not manifest_path.is_file():
        return ""
    manifest = _json_read(manifest_path)
    template = manifest.get("template") if isinstance(manifest, dict) else None
    if not isinstance(template, dict):
        return ""
    return str(template.get("name") or "").strip().lower()


def _infer_prebuilt_composition_circuit(
    *,
    encoder_runtime: Path | None,
    decoder_runtime: Path | None,
) -> dict[str, Any] | None:
    if encoder_runtime is None or decoder_runtime is None:
        return None
    runtime_templates = {
        "encoder": _prebuilt_runtime_template_name(encoder_runtime),
        "decoder": _prebuilt_runtime_template_name(decoder_runtime),
    }
    if not all(runtime_templates.values()):
        return None

    matches: list[dict[str, Any]] = []
    circuits_dir = SCRIPT_DIR.parent / "circuits"
    for path in sorted(circuits_dir.glob("*.json")):
        raw = _json_read(path)
        if str(raw.get("family") or "").strip().lower() != "multimodal_composition":
            continue
        candidate = _load_explicit_composition_circuit(path.stem)
        if candidate is None:
            continue
        component_templates: dict[str, str] = {}
        for ref in dict(candidate.get("resolved_components") or {}).values():
            if not isinstance(ref, dict):
                continue
            role = str(ref.get("runtime_role") or "").strip().lower()
            circuit = str(ref.get("circuit") or "").strip().lower()
            if role in runtime_templates and circuit:
                component_templates[role] = circuit
        if component_templates == runtime_templates:
            matches.append(candidate)

    if len(matches) > 1:
        names = sorted(str(candidate.get("name") or "") for candidate in matches)
        raise RuntimeError(
            "prebuilt encoder/decoder runtimes match multiple multimodal compositions: "
            + ", ".join(names)
        )
    return matches[0] if matches else None


def _validate_composition_encoder_source(
    circuit: dict[str, Any] | None,
    *,
    encoder_gguf: Path | None,
    encoder_runtime: Path | None,
    synthetic_prefix_tokens: int = 0,
) -> None:
    if (
        circuit is not None
        and encoder_gguf is None
        and encoder_runtime is None
        and synthetic_prefix_tokens <= 0
    ):
        raise RuntimeError(
            "explicit multimodal composition requires --encoder-gguf or "
            "--encoder-runtime, unless an explicit --synthetic-prefix-tokens "
            "diagnostic is requested"
        )


def _composition_exported_contract(
    circuit: dict[str, Any], export_name: str
) -> dict[str, Any]:
    components = circuit.get("resolved_components")
    matches: list[tuple[str, dict[str, Any], str]] = []
    for component_name, candidate in dict(components or {}).items():
        if not isinstance(candidate, dict):
            continue
        exports = candidate.get("exports")
        path = exports.get(export_name) if isinstance(exports, dict) else None
        if isinstance(path, str) and path.strip():
            matches.append((str(component_name), candidate, path.strip()))
    if len(matches) != 1:
        raise RuntimeError(
            f"composition {circuit.get('name')!r} must export {export_name!r} exactly once; "
            f"found {len(matches)}"
        )
    component_name, ref, export_path = matches[0]
    component = build_ir_v8._load_builtin_template_doc(str(ref.get("circuit") or ""))
    selected: Any = component
    for part in export_path.split("."):
        selected = selected.get(part) if isinstance(selected, dict) else None
    if not isinstance(selected, dict):
        raise RuntimeError(
            f"composition component {component_name!r} export {export_name!r} "
            f"does not resolve to an object at {export_path!r}"
        )
    return copy.deepcopy(selected)


def _composition_bridge_contract(circuit: dict[str, Any]) -> dict[str, Any]:
    stitch = circuit.get("stitch")
    edge = stitch[0] if isinstance(stitch, list) and len(stitch) == 1 else None
    contract = edge.get("required_contract") if isinstance(edge, dict) else None
    if not isinstance(contract, dict):
        raise RuntimeError(
            f"composition {circuit.get('name')!r} bridge stitch has no required_contract"
        )
    return build_ir_v8.resolve_stitch_contract_providers(contract)


def _validate_composition_runtime(
    circuit: dict[str, Any],
    *,
    encoder_config: dict[str, Any],
    decoder_config: dict[str, Any],
) -> dict[str, Any]:
    role_configs = {"encoder": encoder_config, "decoder": decoder_config}
    components = circuit.get("resolved_components")
    runtime_configs: dict[str, dict[str, Any]] = {}
    seen_roles: set[str] = set()
    for component_name, ref in dict(components or {}).items():
        if not isinstance(ref, dict):
            raise RuntimeError(
                f"composition {circuit.get('name')!r} has invalid component {component_name!r}"
            )
        role = str(ref.get("runtime_role") or "").strip().lower()
        if role not in role_configs or role in seen_roles:
            raise RuntimeError(
                f"composition {circuit.get('name')!r} component {component_name!r} has "
                f"invalid or duplicate runtime_role {role!r}"
            )
        seen_roles.add(role)
        runtime_config = role_configs[role]
        runtime_configs[str(component_name)] = runtime_config
        for key, expected in dict(ref.get("config_requires") or {}).items():
            actual = runtime_config.get(str(key))
            if actual != expected:
                raise RuntimeError(
                    f"composition {circuit.get('name')!r} requires {component_name}.{key}="
                    f"{expected!r}, got {actual!r}"
                )
    if seen_roles != set(role_configs):
        raise RuntimeError(
            f"composition {circuit.get('name')!r} must explicitly bind encoder and decoder roles; "
            f"found {sorted(seen_roles)!r}"
        )

    bridge = _composition_bridge_contract(circuit)
    for equality in list(bridge.get("dimension_equality") or []):
        if not isinstance(equality, dict):
            raise RuntimeError("composition dimension_equality entries must be objects")
        resolved: list[tuple[str, int]] = []
        for side in ("left", "right"):
            path = str(equality.get(side, "") or "")
            component_name, separator, key = path.partition(".")
            cfg = runtime_configs.get(component_name)
            if not separator or not key or not isinstance(cfg, dict) or key not in cfg:
                raise RuntimeError(f"composition dimension reference is unavailable: {path!r}")
            resolved.append((path, int(cfg[key])))
        if resolved[0][1] != resolved[1][1]:
            raise RuntimeError(
                f"composition dimension mismatch: {resolved[0][0]}={resolved[0][1]} "
                f"!= {resolved[1][0]}={resolved[1][1]}"
            )
    return {
        "name": str(circuit.get("name") or ""),
        "version": int(circuit.get("version", 0) or 0),
        "components": copy.deepcopy(circuit.get("resolved_components", {})),
        "stitch": copy.deepcopy(circuit.get("stitch", [])),
        "status": "validated",
    }


def _vision_prefix_position_policy(layout_cfg: dict[str, Any]) -> str:
    """Return how visual prefix rows advance decoder text positions."""
    bridge = _vision_bridge_contract(layout_cfg)
    policy = str(bridge.get("position_policy") or "").strip().lower()
    if policy:
        return policy
    model = str(layout_cfg.get("model", layout_cfg.get("arch", "")) or "").lower()
    if model in {"qwen3_vl_vision", "qwen2_vl_vision"}:
        return "mrope_2d"
    return "linear"


def _vision_prefix_decode_policy(layout_cfg: dict[str, Any]) -> str:
    """Return how decoder should replay encoder-produced visual prefix rows."""
    bridge = _vision_bridge_contract(layout_cfg)
    policy = str(bridge.get("decode_policy") or "").strip().lower()
    model = str(layout_cfg.get("model", layout_cfg.get("arch", "")) or "").lower()
    if model == "gemma4_vision":
        projector_out_dim = layout_cfg.get("projector_out_dim")
        if type(projector_out_dim) is not int or projector_out_dim <= 0:
            raise ValueError("Gemma4 vision artifact requires a positive projector_out_dim")
        expected = convert_gguf_to_bump_v8.gemma4_vision_prefix_decode_policy(
            projector_out_dim
        )
        if policy != expected:
            raise ValueError(
                "Gemma4 vision artifact has missing or stale visual decode policy; "
                "regenerate the encoder bundle"
            )
        return expected
    if policy:
        return policy
    if model == "gemma3_vision":
        return "non_causal_visual_chunk"
    return "causal_mixed_prefix"


def _local_prefix_text_pos_for_policy(
    policy: str,
    prefix_tokens: int,
    grid_x: int,
    grid_y: int,
) -> int:
    if policy == "mrope_2d" and grid_x > 0 and grid_y > 0:
        return max(int(grid_x), int(grid_y))
    return max(0, int(prefix_tokens))


def _resolved_encoder_prefix_policy(
    encoder_report: dict[str, Any],
    report_key: str,
    declared_policy: str,
    *,
    composition_owned: bool,
) -> str:
    if composition_owned:
        return declared_policy
    return str(encoder_report.get(report_key, declared_policy) or declared_policy)


def _parse_activation_preference_overrides(values: list[str] | None) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for raw in list(values or []):
        item = str(raw or "").strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"invalid activation preference override '{item}'; expected op=dtype"
            )
        op_name, pref = item.split("=", 1)
        op_name = op_name.strip()
        pref = pref.strip().lower()
        if not op_name or not pref:
            raise ValueError(
                f"invalid activation preference override '{item}'; expected op=dtype"
            )
        overrides[op_name] = pref
    return overrides


def _clean_activation_preference_baseline(config: dict[str, Any]) -> dict[str, Any]:
    updated = dict(config)
    model = str(updated.get("model", updated.get("arch", "")) or "").strip().lower()
    if model == "qwen3_vl_vision":
        updated.setdefault("prefer_q8_0_contract", True)
        updated["activation_preference_by_op"] = {
            "mlp_down": "fp32",
            "out_proj": "q8_0",
            "branch_fc1": "fp32",
            "branch_fc2": "fp32",
        }
    return updated


def _apply_activation_preference_overrides(
    config: dict[str, Any],
    overrides: dict[str, str] | None,
) -> dict[str, Any]:
    updated = _clean_activation_preference_baseline(config)
    if not overrides:
        return updated
    prefs = updated.get("activation_preference_by_op")
    if not isinstance(prefs, dict):
        prefs = {}
    else:
        prefs = dict(prefs)
    for op_name, pref in overrides.items():
        prefs[str(op_name)] = str(pref)
    updated["activation_preference_by_op"] = prefs
    return updated


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _log_progress(message: str) -> None:
    print(f"[v8-bridge] {message}", file=sys.stderr, flush=True)


def _read_int_file(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not value or value == "max":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _memory_snapshot() -> dict[str, int | str | None]:
    """Return compact process/cgroup memory evidence for staged-runtime audits."""
    current = _read_int_file(Path("/sys/fs/cgroup/memory.current"))
    limit = _read_int_file(Path("/sys/fs/cgroup/memory.max"))
    source = "cgroup_v2"
    if current is None:
        current = _read_int_file(Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
        limit = _read_int_file(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
        source = "cgroup_v1"
    rss_bytes: int | None = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_bytes = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    return {
        "source": source if current is not None else "process_only",
        "cgroup_current_bytes": current,
        "cgroup_limit_bytes": limit,
        "process_rss_bytes": rss_bytes,
    }


def _path_filesystem_type(path: Path) -> str:
    """Resolve the filesystem type owning path using Linux mount metadata."""
    resolved = path.resolve(strict=False)
    best_mount = Path("/")
    best_type = "unknown"
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return best_type
    for line in lines:
        fields = line.split()
        try:
            separator = fields.index("-")
            mount_point = Path(fields[4].replace("\\040", " ").replace("\\011", "\t"))
            fs_type = fields[separator + 1]
            resolved.relative_to(mount_point)
        except (ValueError, IndexError):
            continue
        if len(mount_point.parts) >= len(best_mount.parts):
            best_mount = mount_point
            best_type = fs_type
    return best_type


def _weight_storage_evidence(path: Path) -> dict[str, int | str | bool]:
    resolved = path.resolve(strict=False)
    fs_type = _path_filesystem_type(resolved)
    try:
        size = int(resolved.stat().st_size)
    except OSError:
        size = 0
    return {
        "path": str(path),
        "resolved_path": str(resolved),
        "size_bytes": size,
        "filesystem_type": fs_type,
        "memory_backed": fs_type in {"tmpfs", "ramfs"},
    }


def _runtime_weight_storage_evidence(runtime: dict[str, Any]) -> dict[str, int | str | bool]:
    weights_bump = runtime.get("weights_bump")
    if not weights_bump:
        return {
            "path": "",
            "resolved_path": "",
            "size_bytes": 0,
            "filesystem_type": "unknown",
            "memory_backed": False,
        }
    return _weight_storage_evidence(Path(str(weights_bump)))


def _release_python_heap() -> None:
    """Release dead image-preprocessing containers before the decoder starts."""
    gc.collect()
    try:
        libc = ctypes.CDLL(None)
        malloc_trim = libc.malloc_trim
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        malloc_trim(0)
    except (AttributeError, OSError):
        pass


def _json_write(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == encoded:
                return
        except Exception:
            pass
    path.write_text(encoded, encoding="utf-8")


def _json_load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _payload_ops(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    ops = payload.get("ops")
    if isinstance(ops, list):
        return [op for op in ops if isinstance(op, dict)]
    ops = payload.get("operations")
    if isinstance(ops, list):
        return [op for op in ops if isinstance(op, dict)]
    return []


def _int_or(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _stage_layer_identity(stage_key: str, stage_label: str, section: str, layer: int) -> tuple[str, str]:
    sec = str(section or "body").strip().lower() or "body"
    if sec == "header":
        return (f"{stage_key}:header", f"{stage_label} / Header")
    if sec == "footer":
        return (f"{stage_key}:footer", f"{stage_label} / Footer")
    if sec == "bridge":
        return (f"{stage_key}:bridge", f"{stage_label} / Prefix Stitch")
    if layer >= 0:
        return (f"{stage_key}:layer:{layer}", f"{stage_label} / Layer {layer}")
    return (f"{stage_key}:misc", f"{stage_label} / Misc")


def _decorate_unified_op(op: dict[str, Any], *, stage_key: str, stage_label: str) -> None:
    section = str(op.get("section", "body") or "body")
    stage_layer = _int_or(op.get("layer"), -1)
    layer_key, layer_label = _stage_layer_identity(stage_key, stage_label, section, stage_layer)
    op["network_stage"] = stage_key
    op["network_stage_label"] = stage_label
    op["stage_layer"] = stage_layer
    op["unified_layer_key"] = layer_key
    op["unified_layer_label"] = layer_label


def _append_ir_segment(
    merged_ops: list[dict[str, Any]],
    raw_ops: list[dict[str, Any]],
    *,
    stage_key: str,
    stage_label: str,
    forced_from_ops: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    local_ops: list[dict[str, Any]] = []
    op_id_map: dict[int, int] = {}
    base = len(merged_ops)
    for local_idx, raw in enumerate(raw_ops):
        op = copy.deepcopy(raw)
        old_id = _int_or(op.get("op_id"), local_idx)
        new_id = base + local_idx
        op_id_map[old_id] = new_id
        op["source_op_id"] = old_id
        op["op_id"] = new_id
        _decorate_unified_op(op, stage_key=stage_key, stage_label=stage_label)
        local_ops.append(op)

    forced = dict(forced_from_ops or {})
    for op in local_ops:
        dataflow = op.get("dataflow")
        if not isinstance(dataflow, dict):
            continue
        inputs = dataflow.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for info in inputs.values():
            if not isinstance(info, dict) or "from_op" not in info:
                continue
            old_from = _int_or(info.get("from_op"), -1)
            if old_from in forced:
                info["from_op"] = int(forced[old_from])
            elif old_from in op_id_map:
                info["from_op"] = int(op_id_map[old_from])

    merged_ops.extend(local_ops)
    return local_ops, op_id_map


def _append_call_segment(
    merged_ops: list[dict[str, Any]],
    raw_ops: list[dict[str, Any]],
    *,
    stage_key: str,
    stage_label: str,
) -> list[dict[str, Any]]:
    local_ops: list[dict[str, Any]] = []
    base = len(merged_ops)
    for local_idx, raw in enumerate(raw_ops):
        op = copy.deepcopy(raw)
        old_idx = _int_or(op.get("idx"), local_idx)
        op["source_idx"] = old_idx
        op["idx"] = base + local_idx
        _decorate_unified_op(op, stage_key=stage_key, stage_label=stage_label)
        local_ops.append(op)
    merged_ops.extend(local_ops)
    return local_ops


def _count_nonnegative_layers(ops: list[dict[str, Any]]) -> int:
    layers = {
        _int_or(op.get("layer"), -1)
        for op in ops
        if _int_or(op.get("layer"), -1) >= 0
    }
    return len(layers)


def _find_output_ref(
    ops: list[dict[str, Any]],
    *,
    preferred_names: list[str] | None = None,
) -> dict[str, Any] | None:
    preferred = {str(name).strip().lower() for name in list(preferred_names or []) if str(name).strip()}
    fallback: dict[str, Any] | None = None
    for op in reversed(ops):
        outputs = ((op.get("dataflow") or {}).get("outputs") or {})
        if not isinstance(outputs, dict):
            continue
        for output_name, output_info in outputs.items():
            if not isinstance(output_info, dict):
                continue
            entry = {
                "op_id": _int_or(op.get("op_id"), -1),
                "output_name": str(output_name),
                "slot": str(output_info.get("slot") or output_name),
                "tensor": str(output_info.get("tensor") or output_info.get("slot") or output_name),
                "dtype": str(output_info.get("dtype") or "fp32"),
            }
            if fallback is None:
                fallback = entry
            candidates = {
                str(output_name).strip().lower(),
                str(output_info.get("slot") or "").strip().lower(),
                str(output_info.get("tensor") or "").strip().lower(),
            }
            if preferred and any(candidate in preferred for candidate in candidates if candidate):
                return entry
    return fallback


def _build_unified_bridge_ir_op(
    bridge_op_id: int,
    *,
    bridge_report: dict[str, Any],
    encoder_output: dict[str, Any] | None,
    decoder_header_output: dict[str, Any] | None,
) -> dict[str, Any]:
    prefix_source = str(bridge_report.get("prefix_source") or "none")
    output_slot = str((decoder_header_output or {}).get("slot") or "main_stream")
    bridge_op = {
        "op_id": int(bridge_op_id),
        "kernel": "encoder_decoder_bridge",
        "op": "multimodal_bridge",
        "template_op_id": "multimodal_bridge",
        "section": "bridge",
        "layer": -1,
        "instance": 0,
        "params": {
            "prefix_source": prefix_source,
            "prefix_tokens": _int_or(bridge_report.get("prefix_tokens"), 0),
            "prefix_embed_dim": _int_or(bridge_report.get("prefix_embed_dim"), 0),
            "decoder_embed_dim": _int_or(bridge_report.get("decoder_embed_dim"), 0),
            "decoder_input_embed_dim": _int_or(bridge_report.get("decoder_input_embed_dim"), 0),
            "prompt_tokens_before_image": len(list(bridge_report.get("prompt_tokens_before_image") or [])),
            "prompt_tokens_after_image": len(list(bridge_report.get("prompt_tokens_after_image") or [])),
        },
        "dataflow": {
            "inputs": {},
            "outputs": {
                "out": {
                    "dtype": "fp32",
                    "slot": output_slot,
                    "tensor": "bridge.mixed_embeddings",
                }
            },
        },
        "weights": {},
    }
    inputs = bridge_op["dataflow"]["inputs"]
    if isinstance(decoder_header_output, dict) and _int_or(decoder_header_output.get("op_id"), -1) >= 0:
        inputs["text_embeddings"] = {
            "from_op": _int_or(decoder_header_output.get("op_id"), -1),
            "from_output": str(decoder_header_output.get("output_name") or "out"),
            "dtype": str(decoder_header_output.get("dtype") or "fp32"),
            "tensor": str(decoder_header_output.get("tensor") or "decoder.prefill.text_embeddings"),
            "slot": str(decoder_header_output.get("slot") or "main_stream"),
        }
    else:
        inputs["text_embeddings"] = {
            "from": "external:text_embeddings",
            "dtype": "fp32",
            "tensor": "external:text_embeddings",
            "slot": "external:text_embeddings",
        }
    if isinstance(encoder_output, dict) and _int_or(encoder_output.get("op_id"), -1) >= 0:
        inputs["vision_prefix"] = {
            "from_op": _int_or(encoder_output.get("op_id"), -1),
            "from_output": str(encoder_output.get("output_name") or "out"),
            "dtype": str(encoder_output.get("dtype") or "fp32"),
            "tensor": str(encoder_output.get("tensor") or "encoder.vision_output"),
            "slot": str(encoder_output.get("slot") or "vision_output"),
        }
    else:
        inputs["vision_prefix"] = {
            "from": f"external:{prefix_source or 'prefix'}",
            "dtype": "fp32",
            "tensor": f"external:{prefix_source or 'prefix'}",
            "slot": f"external:{prefix_source or 'prefix'}",
        }
    _decorate_unified_op(bridge_op, stage_key="bridge", stage_label="Bridge")
    return bridge_op


def _build_unified_bridge_call_op(
    bridge_idx: int,
    *,
    bridge_report: dict[str, Any],
    encoder_bridge_name: str,
    decoder_output_buffer: str,
) -> dict[str, Any]:
    op = {
        "idx": int(bridge_idx),
        "function": "encoder_decoder_bridge",
        "op": "multimodal_bridge",
        "layer": -1,
        "section": "bridge",
        "args": [
            {
                "name": "vision_prefix",
                "source": "bridge:encoder_prefix",
                "expr": encoder_bridge_name or "external:prefix_embeddings",
                "buffer_ref": encoder_bridge_name or "external_prefix",
            },
            {
                "name": "text_embeddings",
                "source": "bridge:text_embeddings",
                "expr": decoder_output_buffer or "decoder_prefill::embedded_input",
                "buffer_ref": decoder_output_buffer or "embedded_input",
            },
            {
                "name": "output",
                "source": "output:mixed",
                "expr": decoder_output_buffer or "decoder_prefill::embedded_input",
                "buffer_ref": decoder_output_buffer or "embedded_input",
            },
            {
                "name": "prefix_tokens",
                "source": "dim:prefix_tokens",
                "expr": str(_int_or(bridge_report.get("prefix_tokens"), 0)),
            },
            {
                "name": "prefix_embed_dim",
                "source": "dim:prefix_embed_dim",
                "expr": str(_int_or(bridge_report.get("prefix_embed_dim"), 0)),
            },
            {
                "name": "decoder_input_embed_dim",
                "source": "dim:decoder_input_embed_dim",
                "expr": str(_int_or(bridge_report.get("decoder_input_embed_dim"), 0)),
            },
        ],
        "warnings": [],
        "errors": [],
    }
    _decorate_unified_op(op, stage_key="bridge", stage_label="Bridge")
    return op


def _prefixed_name(stage_key: str, name: Any) -> str:
    raw = str(name or "").strip()
    return f"{stage_key}::{raw}" if raw else stage_key


def _merge_layout_segment_records(
    entries: list[dict[str, Any]],
    *,
    stage_key: str,
    stage_label: str,
    offset_shift: int,
    record_kind: str,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for raw in entries:
        if not isinstance(raw, dict):
            continue
        item = copy.deepcopy(raw)
        item["network_stage"] = stage_key
        item["network_stage_label"] = stage_label
        item["name"] = _prefixed_name(stage_key, item.get("name"))
        if isinstance(item.get("define"), str) and str(item["define"]).strip():
            item["define"] = f"{stage_key.upper()}__{str(item['define']).strip()}"
        item["offset"] = _int_or(item.get("offset"), 0) + int(offset_shift)
        if "abs_offset" in item:
            item["abs_offset"] = _int_or(item.get("abs_offset"), _int_or(item.get("offset"), 0)) + int(offset_shift)
        elif record_kind == "activations":
            item["abs_offset"] = int(item["offset"])
        if record_kind == "activations":
            usage = str(item.get("usage") or "").strip()
            item["usage"] = f"{stage_label} / {usage}" if usage else stage_label
        merged.append(item)
    return merged


def _build_full_network_layout(
    encoder_layout: dict[str, Any] | None,
    decoder_layout: dict[str, Any] | None,
    *,
    bridge_report: dict[str, Any],
) -> dict[str, Any]:
    merged_weight_entries: list[dict[str, Any]] = []
    merged_activation_buffers: list[dict[str, Any]] = []
    weight_offset = 0
    activation_offset = 0
    segments: list[dict[str, Any]] = []

    def add_segment(stage_key: str, stage_label: str, payload: dict[str, Any] | None) -> None:
        nonlocal weight_offset, activation_offset
        if not isinstance(payload, dict):
            return
        memory = payload.get("memory")
        if not isinstance(memory, dict):
            return
        weights = memory.get("weights") if isinstance(memory.get("weights"), dict) else {}
        activations = memory.get("activations") if isinstance(memory.get("activations"), dict) else {}
        weight_entries = _merge_layout_segment_records(
            list(weights.get("entries") or []),
            stage_key=stage_key,
            stage_label=stage_label,
            offset_shift=weight_offset,
            record_kind="weights",
        )
        activation_buffers = _merge_layout_segment_records(
            list(activations.get("buffers") or []),
            stage_key=stage_key,
            stage_label=stage_label,
            offset_shift=activation_offset,
            record_kind="activations",
        )
        weight_size = _int_or(weights.get("size"), 0)
        activation_size = _int_or(activations.get("size"), 0)
        merged_weight_entries.extend(weight_entries)
        merged_activation_buffers.extend(activation_buffers)
        segments.append(
            {
                "stage": stage_key,
                "label": stage_label,
                "weight_offset": int(weight_offset),
                "weight_size": int(weight_size),
                "activation_offset": int(activation_offset),
                "activation_size": int(activation_size),
                "weight_entries": len(weight_entries),
                "activation_buffers": len(activation_buffers),
            }
        )
        weight_offset += weight_size
        activation_offset += activation_size

    add_segment("encoder", "Encoder", encoder_layout)
    add_segment("decoder_prefill", "Decoder Prefill", decoder_layout)

    decoder_cfg = dict((decoder_layout or {}).get("config", {}) or {})
    encoder_cfg = dict((encoder_layout or {}).get("config", {}) or {})
    prefix_tokens = _int_or(bridge_report.get("prefix_tokens"), 0)
    prefix_embed_dim = _int_or(bridge_report.get("prefix_embed_dim"), 0)
    bridge_external_bytes = max(0, prefix_tokens * prefix_embed_dim * ctypes.sizeof(ctypes.c_float))
    config = {
        "model": "multimodal_full_network",
        "arch": "bridge_full_network",
        "mode": "prefill",
        "embed_dim": _int_or(bridge_report.get("decoder_embed_dim"), _int_or(decoder_cfg.get("embed_dim"), 0)),
        "input_embed_dim": _int_or(
            bridge_report.get("decoder_input_embed_dim"),
            _int_or(decoder_cfg.get("input_embed_dim"), 0),
        ),
        "num_layers": _int_or(decoder_cfg.get("num_layers"), 0),
        "num_heads": _int_or(decoder_cfg.get("num_heads"), 0),
        "num_kv_heads": _int_or(decoder_cfg.get("num_kv_heads"), 0),
        "head_dim": _int_or(decoder_cfg.get("head_dim"), 0),
        "intermediate_size": _int_or(decoder_cfg.get("intermediate_size"), 0),
        "context_length": _int_or(bridge_report.get("decoder_context_len"), _int_or(decoder_cfg.get("context_length"), 0)),
        "vocab_size": _int_or(decoder_cfg.get("vocab_size"), 0),
        "vision_embed_dim": _int_or((bridge_report.get("encoder_report") or {}).get("embed_dim"), _int_or(encoder_cfg.get("embed_dim"), 0)),
        "vision_prefix_tokens": prefix_tokens,
        "vision_prefix_embed_dim": prefix_embed_dim,
        "vision_grid_x": _int_or(bridge_report.get("prefix_grid_x"), 0),
        "vision_grid_y": _int_or(bridge_report.get("prefix_grid_y"), 0),
        "bridge_external_prefix_bytes": bridge_external_bytes,
        "encoder_layers": _int_or(encoder_cfg.get("num_layers"), _int_or(encoder_cfg.get("num_hidden_layers"), 0)),
        "decoder_prefill_layers": _int_or(decoder_cfg.get("num_layers"), 0),
    }
    return {
        "format": "ck.layout.multimodal_full_network.v1",
        "version": 1,
        "mode": "prefill",
        "config": config,
        "memory": {
            "weights": {
                "size": int(weight_offset),
                "bump_size": int(weight_offset),
                "base_offset": 0,
                "entries": merged_weight_entries,
            },
            "activations": {
                "size": int(activation_offset),
                "buffers": merged_activation_buffers,
            },
            "arena": {
                "mode": "segmented",
                "weights_base": 0,
                "activations_base": int(weight_offset),
                "total_size": int(weight_offset + activation_offset),
            },
            "segments": segments,
            "bridge": {
                "prefix_source": str(bridge_report.get("prefix_source") or "none"),
                "prefix_tokens": prefix_tokens,
                "prefix_embed_dim": prefix_embed_dim,
                "external_prefix_bytes": bridge_external_bytes,
            },
        },
    }


def _build_full_network_graph(
    *,
    workdir: Path,
    bridge_report: dict[str, Any],
    encoder_dir: Path,
    decoder_dir: Path,
) -> dict[str, Any]:
    def _first_existing(directory: Path, names: tuple[str, ...]) -> Path:
        for name in names:
            path = directory / name
            if path.is_file():
                return path
        return directory / names[0]

    encoder_ir1 = _json_load(encoder_dir / "ir1.json")
    encoder_call = _json_load(encoder_dir / "call.json")
    encoder_layout = _json_load(encoder_dir / "layout.json")
    decoder_ir1 = _json_load(decoder_dir / "ir1_prefill.json")
    decoder_call_path = _first_existing(
        decoder_dir,
        ("call_prefill.json", "lowered_prefill_call.json"),
    )
    decoder_call = _json_load(decoder_call_path)
    decoder_layout = _json_load(decoder_dir / "layout_prefill.json")

    encoder_ir_ops = _payload_ops(encoder_ir1)
    decoder_ir_ops = _payload_ops(decoder_ir1)
    encoder_call_ops = _payload_ops(encoder_call)
    decoder_call_ops = _payload_ops(decoder_call)
    decoder_header_ir = [op for op in decoder_ir_ops if str(op.get("section") or "").lower() == "header"]
    decoder_tail_ir = [op for op in decoder_ir_ops if str(op.get("section") or "").lower() != "header"]
    decoder_header_call = [op for op in decoder_call_ops if str(op.get("section") or "").lower() == "header"]
    decoder_tail_call = [op for op in decoder_call_ops if str(op.get("section") or "").lower() != "header"]

    merged_ir_ops: list[dict[str, Any]] = []
    merged_call_ops: list[dict[str, Any]] = []

    encoder_ir_segment, _ = _append_ir_segment(
        merged_ir_ops,
        encoder_ir_ops,
        stage_key="encoder",
        stage_label="Encoder",
    )
    decoder_header_segment, decoder_header_map = _append_ir_segment(
        merged_ir_ops,
        decoder_header_ir,
        stage_key="decoder_prefill",
        stage_label="Decoder Prefill",
    )
    encoder_bridge_name = str(((bridge_report.get("encoder_report") or {}).get("bridge_activation")) or "vision_output")
    encoder_output = _find_output_ref(
        encoder_ir_segment,
        preferred_names=[
            encoder_bridge_name,
            "vision_output",
            "vision_bridge_output",
            "embedded_input",
        ],
    )
    decoder_header_output = _find_output_ref(decoder_header_segment)
    decoder_header_terminal_old_id = None
    if decoder_header_ir:
        decoder_header_terminal_old_id = max(_int_or(op.get("op_id"), -1) for op in decoder_header_ir)

    bridge_op_id = len(merged_ir_ops)
    bridge_ir_op = _build_unified_bridge_ir_op(
        bridge_op_id,
        bridge_report=bridge_report,
        encoder_output=encoder_output,
        decoder_header_output=decoder_header_output,
    )
    merged_ir_ops.append(bridge_ir_op)

    forced_from_ops = (
        {int(decoder_header_terminal_old_id): int(bridge_op_id)}
        if decoder_header_terminal_old_id is not None and decoder_header_terminal_old_id >= 0
        else {}
    )
    _append_ir_segment(
        merged_ir_ops,
        decoder_tail_ir,
        stage_key="decoder_prefill",
        stage_label="Decoder Prefill",
        forced_from_ops=forced_from_ops,
    )

    _append_call_segment(
        merged_call_ops,
        encoder_call_ops,
        stage_key="encoder",
        stage_label="Encoder",
    )
    decoder_header_call_segment = _append_call_segment(
        merged_call_ops,
        decoder_header_call,
        stage_key="decoder_prefill",
        stage_label="Decoder Prefill",
    )
    decoder_output_buffer = "decoder_prefill::embedded_input"
    for op in reversed(decoder_header_call_segment):
        args = op.get("args")
        if not isinstance(args, list):
            continue
        preferred_buffer = None
        for arg in args:
            if not isinstance(arg, dict):
                continue
            buffer_ref = str(arg.get("buffer_ref") or "").strip()
            if not buffer_ref:
                continue
            source = str(arg.get("source") or "").lower()
            name = str(arg.get("name") or "").lower()
            if source.startswith("output:") or name in {"output", "out", "c", "dst"}:
                preferred_buffer = buffer_ref
                break
            if preferred_buffer is None:
                preferred_buffer = buffer_ref
        if preferred_buffer:
            decoder_output_buffer = f"decoder_prefill::{preferred_buffer}"
            break
    merged_call_ops.append(
        _build_unified_bridge_call_op(
            len(merged_call_ops),
            bridge_report=bridge_report,
            encoder_bridge_name=f"encoder::{encoder_bridge_name}",
            decoder_output_buffer=decoder_output_buffer,
        )
    )
    _append_call_segment(
        merged_call_ops,
        decoder_tail_call,
        stage_key="decoder_prefill",
        stage_label="Decoder Prefill",
    )

    merged_layout = _build_full_network_layout(
        encoder_layout,
        decoder_layout,
        bridge_report=bridge_report,
    )
    merged_ir1 = {
        "format": "ck.ir1.multimodal_full_network.v1",
        "version": _int_or((decoder_ir1 or {}).get("version"), _int_or((encoder_ir1 or {}).get("version"), 1)),
        "mode": "prefill",
        "ops": merged_ir_ops,
        "segments": [
            {
                "stage": "encoder",
                "label": "Encoder",
                "ops": len(encoder_ir_segment),
                "body_layers": _count_nonnegative_layers(encoder_ir_segment),
            },
            {
                "stage": "bridge",
                "label": "Bridge",
                "ops": 1,
                "body_layers": 0,
            },
            {
                "stage": "decoder_prefill",
                "label": "Decoder Prefill",
                "ops": len(decoder_header_segment) + len(decoder_tail_ir),
                "body_layers": _count_nonnegative_layers(decoder_tail_ir),
            },
        ],
        "bridge": {
            "prefix_source": str(bridge_report.get("prefix_source") or "none"),
            "prefix_tokens": _int_or(bridge_report.get("prefix_tokens"), 0),
            "prefix_embed_dim": _int_or(bridge_report.get("prefix_embed_dim"), 0),
        },
    }
    merged_call = {
        "format": "ck.call.multimodal_full_network.v1",
        "version": 1,
        "mode": "prefill",
        "config": dict(merged_layout.get("config", {}) or {}),
        "memory": dict((merged_layout.get("memory") or {})),
        "operations": merged_call_ops,
        "errors": [],
    }
    return {
        "format": "ck.full_network_graph.v1",
        "version": 1,
        "mode": "prefill",
        "bridge_mode": "encoder_decoder" if encoder_ir_ops else "decoder_only",
        "config": dict(merged_layout.get("config", {}) or {}),
        "layout": merged_layout,
        "call": merged_call,
        "ir1": merged_ir1,
        "sources": {
            "bridge_report": str(workdir / "bridge_report.json"),
            "encoder_ir1": str(encoder_dir / "ir1.json"),
            "encoder_call": str(encoder_dir / "call.json"),
            "encoder_layout": str(encoder_dir / "layout.json"),
            "decoder_ir1_prefill": str(decoder_dir / "ir1_prefill.json"),
            "decoder_call_prefill": str(decoder_call_path),
            "decoder_layout_prefill": str(decoder_dir / "layout_prefill.json"),
        },
    }


def _json_read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path_identity(path: Path, *, hash_content: bool = False) -> dict[str, Any]:
    stat = path.stat()
    payload: dict[str, Any] = {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if hash_content:
        payload["sha256"] = _sha256_path(path)
    return payload


def _artifacts_match_fingerprint(
    stamp_path: Path,
    fingerprint: dict[str, Any],
    required_paths: list[Path],
) -> bool:
    if not all(path.exists() for path in required_paths):
        return False
    return _json_read(stamp_path) == fingerprint


def _converter_fingerprint(gguf_path: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "gguf": _path_identity(gguf_path),
        "converter_script": _path_identity(SCRIPT_DIR / "convert_gguf_to_bump_v8.py", hash_content=True),
    }


def _source_set_fingerprint(
    paths: list[Path], *, suffixes: frozenset[str] = frozenset({".py", ".json"})
) -> dict[str, Any]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file() and candidate.suffix in suffixes
            )
        elif path.is_file():
            files.append(path)
    files = sorted(set(path.resolve() for path in files), key=str)
    digest = hashlib.sha256()
    for path in files:
        try:
            identity = str(path.relative_to(REPO_ROOT.resolve()))
        except ValueError:
            identity = str(path)
        digest.update(identity.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "file_count": len(files)}


def _compiler_source_fingerprint() -> dict[str, Any]:
    return _source_set_fingerprint(
        [
            SCRIPT_DIR,
            SCRIPT_DIR.parent / "dsl_compiler",
            SCRIPT_DIR.parent / "circuits",
            SCRIPT_DIR.parent / "kernel_maps",
            SCRIPT_DIR.parent / "schemas",
        ]
    )


def _compiled_runtime_support_fingerprint() -> dict[str, Any]:
    """Hash support code compiled or included directly by generated runtimes."""
    return _source_set_fingerprint(
        [REPO_ROOT / "version" / "v8" / "src", REPO_ROOT / "include"],
        suffixes=frozenset({".c", ".h"}),
    )


def _runtime_fingerprint(
    *,
    manifest_path: Path,
    mode: str,
    context_override: int | None = None,
    parity_dump: bool = False,
    profile: bool = False,
) -> dict[str, Any]:
    return {
        "version": 3,
        "mode": str(mode),
        "manifest": _path_identity(manifest_path, hash_content=True),
        "context_override": int(context_override) if context_override is not None else None,
        "parity_dump": bool(parity_dump),
        "profile": bool(profile),
        "build_ir_script": _path_identity(SCRIPT_DIR / "build_ir_v8.py", hash_content=True),
        "codegen_script": _path_identity(SCRIPT_DIR / "codegen_v8.py", hash_content=True),
        "codegen_prefill_script": _path_identity(SCRIPT_DIR / "codegen_prefill_v8.py", hash_content=True),
        "bridge_script": _path_identity(SCRIPT_DIR / "run_multimodal_bridge_v8.py", hash_content=True),
        "compiler_source_set": _compiler_source_fingerprint(),
    }


def _normalize_chat_template_choice(mode: str | None) -> str:
    value = str(mode or "auto").strip().lower()
    if not value:
        return "auto"
    return _CHAT_TEMPLATE_ALIASES.get(value, value)


def _read_gguf_metadata(
    gguf_path: Path,
    wanted_keys: set[str],
    *,
    wanted_suffixes: tuple[str, ...] = (),
    strict: bool = False,
) -> dict[str, Any]:
    if not wanted_keys and not wanted_suffixes:
        return {}
    try:
        with open(gguf_path, "rb") as f:
            r = convert_gguf_to_bump_v8.GGUFReader(f)
            magic = r._read_exact(4)
            if magic != b"GGUF":
                raise ValueError(f"invalid GGUF magic: {gguf_path}")
            version = r.u32()
            if version >= 2:
                n_tensors = r.u64()
                n_kv = r.u64()
            else:
                n_tensors = r.u32()
                n_kv = r.u32()
            if n_tensors > 1_000_000 or n_kv > 1_000_000:
                raise ValueError(f"GGUF header counts look corrupt: {gguf_path}")

            data: dict[str, Any] = {}
            for _ in range(int(n_kv)):
                key = r.key_str()
                vtype = r.u32()
                if key in wanted_keys or key.endswith(wanted_suffixes):
                    data[key] = convert_gguf_to_bump_v8._gguf_read_value(r, vtype)
                else:
                    convert_gguf_to_bump_v8._gguf_skip_value(r, vtype)
            return data
    except Exception:
        if strict:
            raise
        return {}


def _load_builtin_chat_contract(template_name: str | None) -> dict[str, Any] | None:
    doc = build_ir_v8._load_builtin_template_doc(_normalize_chat_template_choice(template_name))
    if not isinstance(doc, dict):
        return None
    contract_doc = doc.get("contract") if isinstance(doc.get("contract"), dict) else None
    if not isinstance(contract_doc, dict):
        return None
    chat_contract = contract_doc.get("chat_contract")
    if not isinstance(chat_contract, dict):
        return None
    return chat_contract


def _load_builtin_bridge_contract(template_name: str | None) -> dict[str, Any] | None:
    doc = build_ir_v8._load_builtin_template_doc(_normalize_chat_template_choice(template_name))
    if not isinstance(doc, dict):
        return None
    contract_doc = doc.get("contract") if isinstance(doc.get("contract"), dict) else None
    if not isinstance(contract_doc, dict):
        return None
    bridge_contract = contract_doc.get("multimodal_bridge")
    if not isinstance(bridge_contract, dict):
        return None
    return bridge_contract


def _bridge_runtime_from_policy(contract: dict[str, Any] | None, fallback: str = "prefill") -> str:
    bridge = contract if isinstance(contract, dict) else {}
    runtime_policy = str(bridge.get("runtime_policy") or "").strip().lower().replace("-", "_")
    generation_policy = str(bridge.get("generation_policy") or "").strip().lower().replace("-", "_")
    cache_policy = str(bridge.get("cache_policy") or "").strip().lower().replace("-", "_")
    if runtime_policy in {"decode_staged", "decode", "staged"}:
        return "decode-staged"
    if generation_policy == "incremental_decode_after_prefill" and cache_policy == "persistent_decoder_kv":
        return "decode-staged"
    return fallback


def _bridge_generation_mode_from_policy(contract: dict[str, Any] | None, fallback: str = "mixed-replay") -> str:
    bridge = contract if isinstance(contract, dict) else {}
    generation_policy = str(bridge.get("generation_policy") or "").strip().lower().replace("-", "_")
    if generation_policy == "incremental_decode_after_prefill":
        return "incremental-decode"
    if generation_policy in {"mixed_replay", "replay_mixed_prefix"}:
        return "mixed-replay"
    return fallback


def _resolve_bridge_execution_policy(
    contract: dict[str, Any] | None,
    runtime_override: str | None = None,
    generation_override: str | None = None,
) -> tuple[str, str]:
    runtime = str(runtime_override or _bridge_runtime_from_policy(contract)).strip().lower().replace("_", "-")
    generation = str(generation_override or _bridge_generation_mode_from_policy(contract)).strip().lower().replace("_", "-")
    if runtime in {"decode", "staged"}:
        runtime = "decode-staged"
    if runtime not in {"prefill", "decode-staged"}:
        raise ValueError(f"unsupported bridge runtime {runtime!r}")
    if generation not in {"mixed-replay", "incremental-decode"}:
        raise ValueError(f"unsupported bridge generation mode {generation!r}")
    if generation == "incremental-decode" and runtime != "decode-staged":
        raise ValueError("incremental decode requires the decode-staged runtime")
    if runtime == "decode-staged" and generation != "incremental-decode":
        raise ValueError("decode-staged runtime requires incremental decode")
    return runtime, generation


def _resolve_decoder_bridge_contract(
    decoder_gguf: Path,
    *,
    chat_template_mode: str = "auto",
) -> dict[str, Any]:
    resolved_mode = _normalize_chat_template_choice(chat_template_mode)
    if resolved_mode not in {"", "auto", "none"}:
        explicit = _load_builtin_bridge_contract(resolved_mode)
        if explicit is not None:
            return dict(explicit)

    meta = _read_gguf_metadata(decoder_gguf, {"general.architecture"})
    arch = str(meta.get("general.architecture") or "").strip().lower()
    if arch:
        contract = _load_builtin_bridge_contract(arch)
        if contract is not None:
            return dict(contract)
    return {}


def _fallback_chat_contract_from_template_text(chat_template: str | None) -> dict[str, Any] | None:
    template = str(chat_template or "")
    if "<|im_start|>" in template and "<|im_end|>" in template:
        template_markers = ["<|im_start|>", "<|im_end|>"]
        image_begin_marker = ""
        image_end_marker = ""
        if "<|vision_start|>" in template and "<|vision_end|>" in template:
            image_begin_marker = "<|vision_start|>"
            image_end_marker = "<|vision_end|>"
            template_markers.extend(["<|vision_start|>", "<|vision_end|>"])
        return {
            "version": 1,
            "name": "chatml_auto",
            "raw_prompt_allowed": False,
            "turn_prefix": "<|im_start|>{role}\n",
            "turn_suffix": "<|im_end|>\n",
            "assistant_generation_prefix": "<|im_start|>assistant\n",
            "role_labels": {"system": "system", "user": "user", "assistant": "assistant"},
            "system_prompt_mode": "dedicated_turn",
            "system_prompt_separator": "\n\n",
            "default_system_prompt": "",
            "inject_default_system_prompt": False,
            "force_bos_text_if_tokenizer_add_bos_false": "",
            "last_user_prefix": "",
            "last_user_prefix_suppression_markers": [],
            "thinking_mode_default": "",
            "assistant_generation_prefix_by_thinking_mode": {},
            "last_user_prefix_by_thinking_mode": {},
            "stop_text_markers": ["<|im_end|>"],
            "token_stop_markers": ["<|im_end|>"],
            "image_begin_marker": image_begin_marker,
            "image_end_marker": image_end_marker,
            "template_markers": template_markers,
            "min_response_tokens": 8,
        }
    if "<start_of_turn>" in template and "<end_of_turn>" in template:
        return {
            "version": 1,
            "name": "gemma_auto",
            "raw_prompt_allowed": False,
            "turn_prefix": "<start_of_turn>{role}\n",
            "turn_suffix": "<end_of_turn>\n",
            "assistant_generation_prefix": "<start_of_turn>model\n",
            "role_labels": {"system": "system", "user": "user", "assistant": "model"},
            "system_prompt_mode": "dedicated_turn",
            "system_prompt_separator": "\n\n",
            "default_system_prompt": "",
            "inject_default_system_prompt": False,
            "force_bos_text_if_tokenizer_add_bos_false": "",
            "last_user_prefix": "",
            "last_user_prefix_suppression_markers": [],
            "thinking_mode_default": "",
            "assistant_generation_prefix_by_thinking_mode": {},
            "last_user_prefix_by_thinking_mode": {},
            "stop_text_markers": ["<end_of_turn>"],
            "token_stop_markers": ["<end_of_turn>"],
            "template_markers": ["<start_of_turn>", "<end_of_turn>"],
            "min_response_tokens": 8,
        }
    return None


def _compose_compatible_auto_chat_contracts(
    gguf_contract: dict[str, Any],
    architecture_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    """Preserve GGUF framing while restoring compatible semantic policy.

    The compact fallback parser intentionally extracts only structural markers
    from a GGUF Jinja template.  Architecture contracts additionally describe
    runtime policy such as visible/suppressed thinking.  Those policies are
    safe to compose only when both contracts describe the same chat framing.
    """
    if not isinstance(architecture_contract, dict):
        return dict(gguf_contract)

    framing_keys = (
        "turn_prefix",
        "turn_suffix",
        "assistant_generation_prefix",
        "role_labels",
    )
    if any(gguf_contract.get(key) != architecture_contract.get(key) for key in framing_keys):
        return dict(gguf_contract)

    composed = dict(gguf_contract)
    semantic_keys = (
        "last_user_prefix",
        "last_user_prefix_suppression_markers",
        "thinking_mode_default",
        "system_prompt_prefix_by_thinking_mode",
        "assistant_generation_prefix_by_thinking_mode",
        "last_user_prefix_by_thinking_mode",
    )
    for key in semantic_keys:
        if key in architecture_contract:
            composed[key] = architecture_contract[key]

    markers = list(composed.get("template_markers") or [])
    for marker in list(architecture_contract.get("template_markers") or []):
        if marker not in markers:
            markers.append(marker)
    composed["template_markers"] = markers
    composed["semantic_contract_name"] = str(architecture_contract.get("name") or "")
    return composed


def _resolve_decoder_chat_contract(
    decoder_gguf: Path,
    *,
    chat_template_mode: str = "auto",
) -> dict[str, Any] | None:
    resolved_mode = _normalize_chat_template_choice(chat_template_mode)
    if resolved_mode == "none":
        return None

    explicit = None
    if resolved_mode != "auto":
        explicit = _load_builtin_chat_contract(resolved_mode)
        if explicit is not None and resolved_mode != "qwen3vl":
            return explicit

    meta = _read_gguf_metadata(
        decoder_gguf,
        {"general.architecture", "general.name", "tokenizer.chat_template",
         "tokenizer.ggml.add_bos_token"},
    )
    template = meta.get("tokenizer.chat_template")
    gguf_template_contract = _fallback_chat_contract_from_template_text(template)
    arch = str(meta.get("general.architecture") or "").strip().lower()
    # The Instruct checkpoint shares the Thinking architecture and vocabulary.
    # Its template has no reasoning turn, and even a one-token answer may end.
    if (arch == "qwen3vl" and resolved_mode in {"auto", "qwen3vl"}
            and "instruct" in str(meta.get("general.name") or "").lower()
            and gguf_template_contract and gguf_template_contract["name"] == "chatml_auto"
            and "think" not in str(template).lower()):
        return {
            **gguf_template_contract,
            "semantic_contract_name": "qwen3vl_instruct",
            "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False)),
            "min_response_tokens": 0,
            "token_stop_markers": ["<|im_end|>", "<|endoftext|>"],
            "stop_text_markers": ["<|im_end|>", "<|endoftext|>"],
        }
    if explicit is not None:
        return explicit
    architecture_contract = _load_builtin_chat_contract(arch) if arch else None
    if resolved_mode == "auto" and gguf_template_contract is not None:
        return _compose_compatible_auto_chat_contracts(
            gguf_template_contract,
            architecture_contract,
        )
    if arch:
        if architecture_contract is not None:
            return architecture_contract

    return gguf_template_contract


def _resolve_contract_thinking_overrides(
    contract: dict[str, Any],
    thinking_mode: str | None,
) -> tuple[str, str]:
    assistant_generation_prefix = str(contract.get("assistant_generation_prefix") or "")
    last_user_prefix = str(contract.get("last_user_prefix") or "")
    requested_mode = str(thinking_mode or "auto").strip().lower()
    default_mode = str(contract.get("thinking_mode_default") or "").strip().lower()
    resolved_mode = default_mode if requested_mode in {"", "auto"} else requested_mode

    assistant_by_mode = contract.get("assistant_generation_prefix_by_thinking_mode")
    if isinstance(assistant_by_mode, dict):
        override = assistant_by_mode.get(resolved_mode)
        if isinstance(override, str):
            assistant_generation_prefix = override

    last_user_prefix_by_mode = contract.get("last_user_prefix_by_thinking_mode")
    if isinstance(last_user_prefix_by_mode, dict):
        override = last_user_prefix_by_mode.get(resolved_mode)
        if isinstance(override, str):
            last_user_prefix = override

    return assistant_generation_prefix, last_user_prefix


def _format_prompt_with_chat_contract(
    prompt: str,
    contract: dict[str, Any] | None,
    *,
    thinking_mode: str = "auto",
    system_prompt: str | None = None,
) -> str:
    if not isinstance(contract, dict):
        return str(prompt or "")

    role_labels = contract.get("role_labels") if isinstance(contract.get("role_labels"), dict) else {}
    turn_prefix = str(contract.get("turn_prefix") or "")
    turn_suffix = str(contract.get("turn_suffix") or "")
    conversation_prefix = str(contract.get("conversation_prefix") or "")
    turn_prefix_by_role = (
        contract.get("turn_prefix_by_role")
        if isinstance(contract.get("turn_prefix_by_role"), dict)
        else {}
    )
    turn_suffix_by_role = (
        contract.get("turn_suffix_by_role")
        if isinstance(contract.get("turn_suffix_by_role"), dict)
        else {}
    )
    system_prompt_mode = str(contract.get("system_prompt_mode") or "disabled").strip().lower()
    system_prompt_separator = str(contract.get("system_prompt_separator") or "\n\n")
    default_system_prompt = str(contract.get("default_system_prompt") or "")
    requested_mode = str(thinking_mode or "auto").strip().lower()
    default_mode = str(contract.get("thinking_mode_default") or "").strip().lower()
    resolved_mode = default_mode if requested_mode in {"", "auto"} else requested_mode
    system_prefix_by_mode = contract.get("system_prompt_prefix_by_thinking_mode")
    system_prefix = ""
    if isinstance(system_prefix_by_mode, dict):
        override = system_prefix_by_mode.get(resolved_mode)
        if isinstance(override, str):
            system_prefix = override
    inject_default_system_prompt = bool(contract.get("inject_default_system_prompt"))
    render_empty_system_turn = bool(contract.get("render_empty_system_turn"))
    bos_prefix = str(contract.get("force_bos_text_if_tokenizer_add_bos_false") or "")
    suppression_markers = [
        str(marker).lower()
        for marker in list(contract.get("last_user_prefix_suppression_markers") or [])
        if str(marker or "").strip()
    ]
    assistant_generation_prefix, last_user_prefix = _resolve_contract_thinking_overrides(contract, thinking_mode)

    user_text = str(prompt or "")
    if last_user_prefix:
        lowered = user_text.lower()
        if last_user_prefix.lower() not in lowered and not any(marker in lowered for marker in suppression_markers):
            user_text = f"{last_user_prefix}{user_text}"

    system_text = str(system_prompt or "")
    if not system_text and inject_default_system_prompt:
        system_text = default_system_prompt
    system_text = f"{system_prefix}{system_text}"

    if system_text and system_prompt_mode == "prepend_first_user":
        user_text = f"{system_text}{system_prompt_separator}{user_text}" if user_text else system_text
        system_text = ""

    def _render_turn(role: str, content: str) -> str:
        label = str(role_labels.get(role) or role)
        prefix = str(turn_prefix_by_role.get(role, turn_prefix)).replace("{role}", label)
        suffix = str(turn_suffix_by_role.get(role, turn_suffix))
        return f"{prefix}{content}{suffix}"

    formatted = ""
    if bos_prefix:
        formatted += bos_prefix
    formatted += conversation_prefix
    if (system_text or render_empty_system_turn) and system_prompt_mode == "dedicated_turn":
        formatted += _render_turn("system", system_text)
    formatted += _render_turn("user", user_text)
    formatted += assistant_generation_prefix
    return formatted if formatted else user_text


def _resolve_multimodal_image_markers(contract: dict[str, Any] | None) -> tuple[str, str, bool] | None:
    if not isinstance(contract, dict):
        return None
    image_begin = str(contract.get("image_begin_marker") or "")
    image_end = str(contract.get("image_end_marker") or "")
    if image_begin and image_end:
        return image_begin, image_end, False
    single_marker = str(contract.get("image_marker") or contract.get("image_placeholder_marker") or "")
    if single_marker:
        return single_marker, "", True
    return None


def _format_multimodal_prompt_segments(
    prompt: str,
    contract: dict[str, Any] | None,
    *,
    include_image: bool,
    thinking_mode: str = "auto",
    system_prompt: str | None = None,
) -> dict[str, Any]:
    if not include_image:
        formatted = _format_prompt_with_chat_contract(
            prompt,
            contract,
            thinking_mode=thinking_mode,
            system_prompt=system_prompt,
        )
        return {
            "formatted_prompt": formatted,
            "before_text": "",
            "after_text": formatted,
            "uses_image_chunks": False,
            "image_begin_marker": "",
            "image_end_marker": "",
        }

    markers = _resolve_multimodal_image_markers(contract)
    if markers is None:
        formatted = _format_prompt_with_chat_contract(
            prompt,
            contract,
            thinking_mode=thinking_mode,
            system_prompt=system_prompt,
        )
        return {
            "formatted_prompt": formatted,
            "before_text": "",
            "after_text": formatted,
            "uses_image_chunks": False,
            "image_begin_marker": "",
            "image_end_marker": "",
        }

    image_begin, image_end, single_image_marker = markers
    sentinel = "<<CK_IMAGE_EMBED_CHUNK>>"
    if sentinel in str(prompt or ""):
        raise ValueError("prompt contains reserved multimodal bridge sentinel")
    prompt_with_image = (
        f"{sentinel}{str(prompt or '')}"
        if single_image_marker
        else f"{image_begin}{sentinel}{image_end}{str(prompt or '')}"
    )
    formatted = _format_prompt_with_chat_contract(
        prompt_with_image,
        contract,
        thinking_mode=thinking_mode,
        system_prompt=system_prompt,
    )
    if sentinel not in formatted:
        return {
            "formatted_prompt": formatted,
            "before_text": "",
            "after_text": formatted,
            "uses_image_chunks": False,
            "image_begin_marker": image_begin,
            "image_end_marker": image_end,
        }
    before_text, after_text = formatted.split(sentinel, 1)
    return {
        "formatted_prompt": formatted.replace(sentinel, "<image_embeds>"),
        "before_text": before_text,
        "after_text": after_text,
        "uses_image_chunks": True,
        "image_begin_marker": image_begin,
        "image_end_marker": image_end,
    }


def _segment_text_has_bos_prefix(text: str) -> bool:
    stripped = str(text or "").lstrip().lower()
    return stripped.startswith(
        ("<bos>", "<bos_token>", "<s>", "<|begin_of_text|>")
    )


def _encode_prompt_segment(tokenizer: Any, text: str, *, add_bos: bool) -> list[int]:
    if not text:
        return []
    try:
        return [int(tok) for tok in tokenizer.encode(text, add_bos=bool(add_bos))]
    except TypeError:
        ids = [int(tok) for tok in tokenizer.encode(text)]
        bos_id = int(getattr(tokenizer, "bos_id", -1) or -1)
        if not add_bos and bos_id >= 0 and ids and int(ids[0]) == bos_id:
            ids = ids[1:]
        return ids


def _ensure_engine_lib(openmp: bool = False) -> None:
    cmd = ["make"]
    requested_compiler = (
        os.environ.get("CK_V8_COMPILER", "")
        or os.environ.get("CK_V7_COMPILER", "")
    ).strip()
    compiler = requested_compiler or "gcc"
    if not shutil.which(compiler):
        raise RuntimeError(
            f"Requested CK_V8_COMPILER not found in PATH: {compiler}"
        )
    # The generated model and the core engine must use one compiler family.
    # GCC is the parity-certified default; ICX remains an explicit experiment.
    cmd.append(f"CC={compiler}")
    if openmp:
        # BUILD_STAMP tracks compiler flags, so toggling CK_ENABLE_OPENMP only
        # rebuilds when the cached engine library was built for the wrong mode.
        cmd.append("CK_ENABLE_OPENMP=1")
    # Decoder runtimes link both shared libraries. Build them together before
    # any expensive model conversion/encoder execution so a clean checkout
    # cannot fail only when the decoder is finally loaded.
    cmd.extend(("build/libckernel_engine.so", "build/libckernel_tokenizer.so"))
    _run(cmd)


def _refresh_manifest_circuit_snapshot(
    manifest: dict[str, Any],
    manifest_path: Path,
) -> dict[str, Any]:
    template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    circuit_name = str(template.get("name") or "").strip().lower()
    if not circuit_name:
        return manifest
    circuit_path = SCRIPT_DIR.parent / "circuits" / f"{circuit_name}.json"
    if not circuit_path.is_file():
        return manifest
    current = _json_read(circuit_path)
    if not isinstance(current, dict):
        raise RuntimeError(f"versioned circuit is not a JSON object: {circuit_path}")
    if template != current:
        manifest = dict(manifest)
        manifest["template"] = current
        _json_write(manifest_path, manifest)
        _log_progress(
            f"refreshed cached manifest circuit={circuit_name} source={circuit_path}"
        )
    return manifest


def _run_converter(
    gguf_path: Path,
    output_dir: Path,
    context_override: int | None = None,
) -> tuple[dict[str, Any], Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    bump_path = output_dir / "weights.bump"
    manifest_path = output_dir / "weights_manifest.json"
    config_path = output_dir / "config.json"
    stamp_path = output_dir / "convert.cache.json"
    fingerprint = _converter_fingerprint(gguf_path)

    if _artifacts_match_fingerprint(stamp_path, fingerprint, [bump_path, manifest_path, config_path]):
        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        manifest = _refresh_manifest_circuit_snapshot(manifest, manifest_path)
        return manifest, manifest_path, bump_path, config_path

    old_argv = sys.argv[:]
    try:
        sys.argv = [
            str(SCRIPT_DIR / "convert_gguf_to_bump_v8.py"),
            "--gguf",
            str(gguf_path),
            "--output",
            str(bump_path),
            "--manifest-out",
            str(manifest_path),
            "--config-out",
            str(config_path),
        ]
        # Keep conversion artifact metadata model-native. Decoder context overrides
        # are enforced later during IR/layout generation, not by mutating config.json.
        _ = context_override
        convert_gguf_to_bump_v8.main()
    finally:
        sys.argv = old_argv

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    manifest = _refresh_manifest_circuit_snapshot(manifest, manifest_path)
    _json_write(stamp_path, fingerprint)
    return manifest, manifest_path, bump_path, config_path


def _round_by_factor(x: float, factor: int, rounding_policy: str = "ties_to_even") -> int:
    scaled = float(x) / float(factor)
    if rounding_policy == "ties_to_even":
        rounded = round(scaled)
    elif rounding_policy == "half_away_from_zero":
        rounded = math.floor(scaled + 0.5)
    else:
        raise ValueError(f"unsupported image resize rounding policy: {rounding_policy}")
    return int(rounded) * int(factor)


def _ceil_by_factor(x: float, factor: int) -> int:
    return int(math.ceil(float(x) / float(factor))) * int(factor)


def _floor_by_factor(x: float, factor: int) -> int:
    return int(math.floor(float(x) / float(factor))) * int(factor)


def _calc_qwen_vl_smart_resize(
    width: int, height: int, align_size: int, min_pixels: int, max_pixels: int,
    *, rounding_policy: str = "ties_to_even",
) -> tuple[int, int]:
    if width <= 0 or height <= 0 or align_size <= 0:
        raise ValueError(f"invalid smart-resize inputs width={width} height={height} align={align_size}")
    w_bar = max(align_size, _round_by_factor(width, align_size, rounding_policy))
    h_bar = max(align_size, _round_by_factor(height, align_size, rounding_policy))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt(float(width * height) / float(max_pixels))
        w_bar = max(align_size, _floor_by_factor(width / beta, align_size))
        h_bar = max(align_size, _floor_by_factor(height / beta, align_size))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(width * height))
        w_bar = _ceil_by_factor(width * beta, align_size)
        h_bar = _ceil_by_factor(height * beta, align_size)
    return int(w_bar), int(h_bar)


def _qwen_vl_resize_rounding_policy(config: dict[str, Any]) -> str:
    policy = config.get("image_resize_rounding_policy")
    if policy not in ("ties_to_even", "half_away_from_zero"):
        raise ValueError(
            "Qwen vision image_resize_rounding_policy is missing or invalid; "
            "regenerate the encoder artifact with the current converter, or explicitly "
            "migrate its config after verifying the source processor's rounding rule"
        )
    return policy


def _coerce_float_triplet(values: Any, default: list[float]) -> list[float]:
    if isinstance(values, (list, tuple)) and len(values) >= 3:
        out: list[float] = []
        for item in list(values)[:3]:
            try:
                out.append(float(item))
            except (TypeError, ValueError):
                return [float(v) for v in default]
        return out
    return [float(v) for v in default]


def _ppm_skip_ws_and_comments(data: bytes, idx: int) -> int:
    n = len(data)
    while idx < n:
        byte = data[idx]
        if byte in b" \t\r\n":
            idx += 1
            continue
        if byte == ord("#"):
            idx += 1
            while idx < n and data[idx] not in b"\r\n":
                idx += 1
            continue
        break
    return idx


def _ppm_next_token(data: bytes, idx: int) -> tuple[str, int]:
    idx = _ppm_skip_ws_and_comments(data, idx)
    start = idx
    n = len(data)
    while idx < n and data[idx] not in b" \t\r\n#":
        idx += 1
    if start == idx:
        raise RuntimeError("invalid PPM header: unexpected end of token stream")
    return data[start:idx].decode("ascii"), idx


def _read_ppm_rgb8(path: Path) -> tuple[int, int, bytes]:
    data = path.read_bytes()
    magic, idx = _ppm_next_token(data, 0)
    width_s, idx = _ppm_next_token(data, idx)
    height_s, idx = _ppm_next_token(data, idx)
    maxval_s, idx = _ppm_next_token(data, idx)
    try:
        width = int(width_s)
        height = int(height_s)
        maxval = int(maxval_s)
    except ValueError as exc:
        raise RuntimeError(f"invalid PPM header in {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise RuntimeError(f"invalid PPM dimensions in {path}: {width}x{height}")
    if maxval <= 0 or maxval > 255:
        raise RuntimeError(f"unsupported PPM maxval in {path}: {maxval}")
    sample_count = width * height * 3
    if magic == "P6":
        if idx >= len(data) or data[idx] not in b" \t\r\n":
            raise RuntimeError(f"invalid PPM header terminator in {path}")
        idx += 1
        payload = data[idx:]
        if len(payload) != sample_count:
            raise RuntimeError(
                f"invalid PPM payload size in {path}: expected {sample_count} bytes, got {len(payload)}"
            )
        return width, height, payload
    if magic == "P3":
        samples: list[int] = []
        while len(samples) < sample_count:
            token, idx = _ppm_next_token(data, idx)
            try:
                value = int(token)
            except ValueError as exc:
                raise RuntimeError(f"invalid PPM sample in {path}: {exc}") from exc
            if value < 0 or value > maxval:
                raise RuntimeError(f"PPM sample out of range in {path}: {value}")
            samples.append(int(round((float(value) / float(maxval)) * 255.0)))
        return width, height, bytes(samples)
    raise RuntimeError(f"unsupported PPM magic in {path}: {magic}")


def _image_source_size(path: Path) -> tuple[int, int]:
    suffix = path.suffix.lower()
    if suffix == ".ppm":
        width, height, _ = _read_ppm_rgb8(path)
        return width, height
    if Image is None:
        raise RuntimeError(f"Pillow is required for non-PPM image input: {path.name}")
    with Image.open(path) as src:
        width, height = src.size
    return int(width), int(height)


def _resize_rgb8_bilinear(
    src_rgb: bytes,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> list[tuple[int, int, int]]:
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise RuntimeError(
            f"invalid resize dimensions src={src_width}x{src_height} dst={dst_width}x{dst_height}"
        )
    if src_width == dst_width and src_height == dst_height:
        return [
            (
                int(src_rgb[i]),
                int(src_rgb[i + 1]),
                int(src_rgb[i + 2]),
            )
            for i in range(0, len(src_rgb), 3)
        ]

    out: list[tuple[int, int, int]] = []
    # Match llama.cpp mtmd's Qwen-VL preprocessing exactly. It intentionally
    # uses dst size in the denominator rather than align-corners semantics.
    x_ratio = float(src_width - 1) / float(dst_width)
    y_ratio = float(src_height - 1) / float(dst_height)
    for y in range(dst_height):
        src_y = float(y) * y_ratio
        y0 = max(0, min(src_height - 1, int(src_y)))
        y1 = max(0, min(src_height - 1, y0 + 1))
        wy = max(0.0, min(1.0, src_y - float(y0)))
        for x in range(dst_width):
            src_x = float(x) * x_ratio
            x0 = max(0, min(src_width - 1, int(src_x)))
            x1 = max(0, min(src_width - 1, x0 + 1))
            wx = max(0.0, min(1.0, src_x - float(x0)))

            def _pix(px: int, py: int) -> tuple[float, float, float]:
                base = (py * src_width + px) * 3
                return (
                    float(src_rgb[base]),
                    float(src_rgb[base + 1]),
                    float(src_rgb[base + 2]),
                )

            p00 = _pix(x0, y0)
            p10 = _pix(x1, y0)
            p01 = _pix(x0, y1)
            p11 = _pix(x1, y1)

            def _blend(c00: float, c10: float, c01: float, c11: float) -> int:
                top = c00 * (1.0 - wx) + c10 * wx
                bot = c01 * (1.0 - wx) + c11 * wx
                value = top * (1.0 - wy) + bot * wy
                return int(max(0, min(255, value)))

            out.append(
                (
                    _blend(p00[0], p10[0], p01[0], p11[0]),
                    _blend(p00[1], p10[1], p01[1], p11[1]),
                    _blend(p00[2], p10[2], p01[2], p11[2]),
                )
            )
    return out


def _qwen3vl_geometry_overrides(
    config: dict[str, Any],
    image_path: Path,
    *,
    image_min_tokens: int | None = None,
    image_max_tokens: int | None = None,
) -> dict[str, Any]:
    source_width, source_height = _image_source_size(image_path)
    patch_size = int(config.get("patch_size", 0) or 0)
    merge_size = int(config.get("spatial_merge_size", 2) or 2)
    align_size = patch_size * merge_size
    if patch_size <= 0 or align_size <= 0:
        raise RuntimeError(f"invalid Qwen3-VL patch/merge config patch={patch_size} merge={merge_size}")
    patch_area = patch_size * patch_size * merge_size * merge_size
    # Keep runtime geometry deterministic even if a previous bridge run wrote
    # resized image fields into the cached manifest. Qwen3-VL GGUF metadata uses
    # 8..4096 merged visual tokens as the native smart-resize envelope.
    min_pixels = 8 * patch_area
    max_pixels = 4096 * patch_area
    if image_min_tokens is not None and int(image_min_tokens) > 0:
        min_pixels = int(image_min_tokens) * patch_area
    if image_max_tokens is not None and int(image_max_tokens) > 0:
        max_pixels = int(image_max_tokens) * patch_area
    if max_pixels < min_pixels:
        max_pixels = min_pixels
    rounding_policy = _qwen_vl_resize_rounding_policy(config)
    image_width, image_height = _calc_qwen_vl_smart_resize(
        int(source_width),
        int(source_height),
        int(align_size),
        int(min_pixels),
        int(max_pixels),
        rounding_policy=rounding_policy,
    )
    if image_width % patch_size != 0 or image_height % patch_size != 0:
        raise RuntimeError(
            f"Qwen3-VL smart-resize produced non-divisible size {image_width}x{image_height} for patch_size={patch_size}"
        )
    vision_grid_w = image_width // patch_size
    vision_grid_h = image_height // patch_size
    if vision_grid_w % merge_size != 0 or vision_grid_h % merge_size != 0:
        raise RuntimeError(
            f"Qwen3-VL grid not divisible by merge_size: grid={vision_grid_w}x{vision_grid_h} merge={merge_size}"
        )
    vision_num_patches = vision_grid_w * vision_grid_h
    spatial_merge_factor = merge_size * merge_size
    vision_merged_tokens = vision_num_patches // spatial_merge_factor
    merged_grid_x = vision_grid_w // merge_size
    merged_grid_y = vision_grid_h // merge_size
    return {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "vision_grid_w": int(vision_grid_w),
        "vision_grid_h": int(vision_grid_h),
        "vision_num_patches": int(vision_num_patches),
        "vision_merged_tokens": int(vision_merged_tokens),
        "context_length": int(vision_num_patches),
        "max_seq_len": int(vision_num_patches),
        "merged_grid_x": int(merged_grid_x),
        "merged_grid_y": int(merged_grid_y),
        "image_source_width": int(source_width),
        "image_source_height": int(source_height),
        "image_min_pixels": int(min_pixels),
        "image_max_pixels": int(max_pixels),
        "image_min_tokens": int(min_pixels // patch_area),
        "image_max_tokens": int(max_pixels // patch_area),
        "image_resize_algorithm": "bicubic",
        "image_resize_padding": "center_ceil",
        "image_resize_rounding_policy": rounding_policy,
    }


def _cohere_compass_geometry_overrides(
    config: dict[str, Any], image_path: Path
) -> dict[str, Any]:
    source_width, source_height = _image_source_size(image_path)
    patch_size = int(config.get("patch_size", 0) or 0)
    merge_size = int(config.get("spatial_merge_size", 2) or 2)
    align_size = int(config.get("image_resize_factor", 0) or patch_size * merge_size)
    min_pixels = int(config.get("image_min_pixels", 0) or 0)
    max_pixels = int(config.get("image_max_pixels", 0) or 0)
    if patch_size <= 0 or merge_size <= 0 or align_size <= 0:
        raise RuntimeError(
            "invalid Cohere Compass patch/merge geometry: "
            f"patch={patch_size} merge={merge_size} factor={align_size}"
        )
    if min_pixels <= 0 or max_pixels <= 0:
        raise RuntimeError(
            "Cohere Compass runtime is missing native resize bounds; "
            "reconvert it from the checkpoint preprocessor_config.json"
        )
    aspect_ratio = max(source_width, source_height) / float(
        min(source_width, source_height)
    )
    if aspect_ratio > 200.0:
        raise RuntimeError(
            f"Cohere Compass image aspect ratio must not exceed 200, got {aspect_ratio}"
        )
    image_width, image_height = _calc_qwen_vl_smart_resize(
        source_width,
        source_height,
        align_size,
        min_pixels,
        max_pixels,
    )
    vision_grid_w = image_width // patch_size
    vision_grid_h = image_height // patch_size
    if image_width % patch_size or image_height % patch_size:
        raise RuntimeError(
            "Cohere Compass smart resize produced a non-patch-aligned image: "
            f"{image_width}x{image_height} patch={patch_size}"
        )
    if vision_grid_w % merge_size or vision_grid_h % merge_size:
        raise RuntimeError(
            "Cohere Compass patch grid is not merge-aligned: "
            f"{vision_grid_w}x{vision_grid_h} merge={merge_size}"
        )
    merge_factor = merge_size * merge_size
    vision_num_patches = vision_grid_w * vision_grid_h
    return {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "vision_grid_w": int(vision_grid_w),
        "vision_grid_h": int(vision_grid_h),
        "vision_num_patches": int(vision_num_patches),
        "vision_merged_tokens": int(vision_num_patches // merge_factor),
        "context_length": int(vision_num_patches),
        "max_seq_len": int(vision_num_patches),
        "merged_grid_x": int(vision_grid_w // merge_size),
        "merged_grid_y": int(vision_grid_h // merge_size),
        "image_source_width": int(source_width),
        "image_source_height": int(source_height),
        "image_min_pixels": int(min_pixels),
        "image_max_pixels": int(max_pixels),
        "image_resize_factor": int(align_size),
        "image_resize_preserve_aspect": True,
    }


def _gemma4_resize_policy(config: dict[str, Any]) -> None:
    min_pixels = config.get("image_min_pixels")
    max_pixels = config.get("image_max_pixels")
    if (type(min_pixels) is not int or type(max_pixels) is not int
            or min_pixels <= 0 or max_pixels < min_pixels):
        raise RuntimeError(
            "Gemma4 vision pixel limits are missing or invalid; regenerate the encoder artifact"
        )
    if config.get("image_resize_algorithm") != "bicubic" or config.get("image_resize_padding") != "center_ceil":
        raise RuntimeError(
            "Gemma4 vision resize contract is missing or invalid; regenerate the encoder artifact"
        )
    if config.get("image_resize_rounding_policy") != "half_away_from_zero":
        raise RuntimeError(
            "Gemma4 vision rounding contract is missing or invalid; regenerate the encoder artifact"
        )


def _gemma4_geometry_overrides(config: dict[str, Any], image_path: Path) -> dict[str, Any]:
    _gemma4_resize_policy(config)
    source_width, source_height = _image_source_size(image_path)
    patch_size = int(config.get("patch_size", 0) or 0)
    merge_size = int(config.get("spatial_merge_size", 3) or 3)
    if patch_size <= 0 or merge_size <= 0:
        raise RuntimeError(f"invalid Gemma4V patch/merge config patch={patch_size} merge={merge_size}")
    min_pixels = config["image_min_pixels"]
    max_pixels = config["image_max_pixels"]
    align_size = patch_size * merge_size
    image_width, image_height = _calc_qwen_vl_smart_resize(
        source_width, source_height, align_size, min_pixels, max_pixels,
        rounding_policy="half_away_from_zero",
    )
    vision_grid_w = image_width // patch_size
    vision_grid_h = image_height // patch_size
    pooled_w = vision_grid_w // merge_size
    pooled_h = vision_grid_h // merge_size
    vision_num_patches = vision_grid_w * vision_grid_h
    vision_merged_tokens = pooled_w * pooled_h
    merge_factor = merge_size * merge_size
    return {
        "image_width": int(image_width),
        "image_height": int(image_height),
        "vision_grid_w": int(vision_grid_w),
        "vision_grid_h": int(vision_grid_h),
        "vision_num_patches": int(vision_num_patches),
        "vision_merged_tokens": int(vision_merged_tokens),
        "spatial_merge_size": int(merge_size),
        "spatial_merge_factor": int(merge_factor),
        "context_length": int(vision_num_patches),
        "max_seq_len": int(vision_num_patches),
        "merged_grid_x": int(pooled_w),
        "merged_grid_y": int(pooled_h),
        "image_source_width": int(source_width),
        "image_source_height": int(source_height),
        "image_min_pixels": int(min_pixels),
        "image_max_pixels": int(max_pixels),
        "image_min_tokens": int(math.ceil(min_pixels / float(align_size * align_size))),
        "image_max_tokens": int(max_pixels // (align_size * align_size)),
    }


def _sync_runtime_engine(engine_path: Path, model_so: Path) -> Path:
    source = engine_path.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"CK engine library is missing: {source}")
    destination = model_so.resolve().parent / "libckernel_engine.so"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if destination != source and (
        not destination.is_file()
        or hashlib.sha256(destination.read_bytes()).hexdigest() != source_hash
    ):
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    source_metadata = _json_load(source.with_suffix(source.suffix + ".build.json"))
    compiler = (
        source_metadata.get("compiler")
        if isinstance(source_metadata, dict) and isinstance(source_metadata.get("compiler"), dict)
        else _engine_compiler_descriptor()
        if source == (BUILD_DIR / "libckernel_engine.so").resolve()
        else {"command": [], "version": "unknown; use ELF compiler evidence"}
    )
    _json_write(
        destination.with_suffix(destination.suffix + ".build.json"),
        {
            "version": 1,
            "compiler": compiler,
            "source_path": str(source),
            "sha256": source_hash,
        },
    )
    return destination


def _dynamic_symbols(path: Path, *, defined: bool) -> set[str]:
    mode = "--defined-only" if defined else "--undefined-only"
    probe = subprocess.run(
        ["nm", "-D", mode, str(path)], text=True, capture_output=True, check=False
    )
    if probe.returncode != 0:
        raise RuntimeError(f"cannot inspect generated runtime symbols in {path}: {probe.stderr.strip()}")
    return {line.split()[-1].split("@", 1)[0] for line in probe.stdout.splitlines() if line.split()}


def _select_prebuilt_encoder_engine(
    encoder_runtime: dict[str, Any], decoder_runtime: dict[str, Any]
) -> Path:
    selected = Path(encoder_runtime["engine_so"]).resolve()
    decoder_sos = [Path(decoder_runtime[name]).resolve() for name in ("so_path", "prefill_so_path")]
    original = Path(
        decoder_runtime.get("engine_so") or decoder_sos[0].parent / "libckernel_engine.so"
    ).resolve()
    original_exports = _dynamic_symbols(original, defined=True)
    selected_exports = _dynamic_symbols(selected, defined=True)
    for model_so in decoder_sos:
        required = _dynamic_symbols(model_so, defined=False) & original_exports
        missing = sorted(required - selected_exports)
        if missing:
            raise RuntimeError(
                "prebuilt encoder engine is incompatible with generated decoder: "
                f"engine={selected} model={model_so} missing_symbols={missing[:8]}; "
                "rebuild both components against a compatible CK engine"
            )
    for model_so in decoder_sos:
        _sync_runtime_engine(selected, model_so)
    decoder_runtime["engine_so"] = str(selected)
    return selected


def _engine_compiler_argv(stamp_path: Path | None = None) -> list[str]:
    stamp = stamp_path or (BUILD_DIR / ".ck_build_flags")
    if not stamp.is_file():
        raise FileNotFoundError(
            f"CK engine build stamp is missing: {stamp}; build libckernel_engine.so first"
        )
    for line in stamp.read_text(encoding="utf-8").splitlines():
        if line.startswith("CC="):
            argv = shlex.split(line[3:].strip())
            if argv:
                return argv
    raise RuntimeError(f"CK engine build stamp does not declare CC: {stamp}")


def _engine_compiler_descriptor(
    stamp_path: Path | None = None, *, argv: list[str] | None = None,
) -> dict[str, Any]:
    argv = _engine_compiler_argv(stamp_path) if argv is None else argv
    probe = subprocess.run(
        [*argv, "--version"], text=True, capture_output=True, check=False
    )
    version = (
        probe.stdout.splitlines()[0]
        if probe.returncode == 0 and probe.stdout
        else f"compiler probe failed rc={probe.returncode}"
    )
    return {"command": argv, "version": version}


def _compile_generated_model(
    c_path: Path, so_path: Path, *, profile: bool = False, runtime_dependencies: Path | None = None,
) -> Path:
    stamp_path = so_path.with_suffix(so_path.suffix + ".build.json")
    dependency_dir = runtime_dependencies if runtime_dependencies is not None else BUILD_DIR
    engine_path = (dependency_dir / "libckernel_engine.so").resolve()
    if not engine_path.is_file():
        raise FileNotFoundError(f"CK engine library is missing: {engine_path}")
    engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    tokenizer_path = (dependency_dir / "libckernel_tokenizer.so").resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"CK tokenizer library is missing: {tokenizer_path}")
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()

    def sync_tokenizer() -> None:
        destination = so_path.resolve().parent / tokenizer_path.name
        if destination != tokenizer_path and (not destination.is_file() or
                hashlib.sha256(destination.read_bytes()).hexdigest() != tokenizer_hash):
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copy2(tokenizer_path, temporary)
            os.replace(temporary, destination)

    source_hash = hashlib.sha256(c_path.read_bytes()).hexdigest()
    source_size = int(c_path.stat().st_size)
    if runtime_dependencies is None:
        compiler_argv = _engine_compiler_argv()
    else:
        inputs = _json_read(dependency_dir / ".ck_runtime_bundle.json")["inputs"]
        compiler_argv = [inputs["compiler"]["path"]]
    compiler = _engine_compiler_descriptor(argv=compiler_argv)
    build_fingerprint = {
        "version": 6,
        "source_path": str(c_path.resolve()),
        "source_sha256": source_hash,
        "source_size": source_size,
        "profile": bool(profile),
        "compiler": compiler,
        "runtime_dependency": {
            "name": "libckernel_engine.so",
            "sha256": engine_hash,
            "runpath": "$ORIGIN",
        },
        "tokenizer_dependency": {"name": tokenizer_path.name, "sha256": tokenizer_hash},
        "compiled_support_source_set": _compiled_runtime_support_fingerprint(),
    }
    if so_path.exists():
        cached = _json_read(stamp_path)
        if cached == build_fingerprint:
            _sync_runtime_engine(engine_path, so_path)
            sync_tokenizer()
            return so_path
    cmd = [
        *compiler_argv,
        "-shared",
        "-fPIC",
        "-O3",
        *( ["-DCK_PROFILE=1"] if profile else [] ),
        "-Iinclude",
        "-Iversion/v8/src",
        str(c_path),
        "version/v8/src/ckernel_model_load_v8.c",
        "version/v8/src/ck_parallel_decode_v8.c",
        "version/v8/src/ck_parallel_prefill_v8.c",
        "-Lbuild" if runtime_dependencies is None else f"-L{dependency_dir.resolve()}",
        # Match ck_run_v8. The legacy engine exports an incompatible tokenizer ABI.
        "-lckernel_tokenizer",
        "-lckernel_engine",
        "-Wl,-rpath,$ORIGIN",
        "-o",
        str(so_path),
        "-lm",
        "-lpthread",
    ]
    _run(cmd)
    _sync_runtime_engine(engine_path, so_path)
    sync_tokenizer()
    _json_write(stamp_path, build_fingerprint)
    return so_path


def _load_layout(layout_path: Path) -> dict[str, Any]:
    with layout_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_activation_offsets(layout_path: Path) -> dict[str, dict[str, Any]]:
    layout = _load_layout(layout_path)
    return {
        str(buf["name"]): buf
        for buf in layout["memory"]["activations"]["buffers"]
    }


def _activation_runtime_base(layout: dict[str, Any]) -> int:
    memory = layout.get("memory", {})
    arena = memory.get("arena", {})
    if "activations_base" in arena:
        return int(arena["activations_base"])
    weights = memory.get("weights", {})
    return int(weights.get("base_offset", 0)) + int(weights.get("size", 0))


def _activation_runtime_offset(layout: dict[str, Any], buf: dict[str, Any]) -> int:
    return _activation_runtime_base(layout) + int(buf["offset"])


def _buffer_nbytes(buf: dict[str, Any]) -> int:
    return int(buf.get("size_bytes", buf.get("size", 0)))


def _build_test_image(height: int, width: int, mode: str) -> tuple[list[float], list[float]]:
    interleaved = [0.0] * (height * width * 3)
    planar = [0.0] * (height * width * 3)
    for y in range(height):
        yf = y / max(1, height - 1)
        for x in range(width):
            xf = x / max(1, width - 1)
            idx = y * width + x
            if mode == "gray":
                rgb = (0.5, 0.5, 0.5)
            elif mode == "checker":
                v = 0.8 if ((x // 32) + (y // 32)) % 2 == 0 else 0.2
                rgb = (v, 1.0 - v * 0.5, 0.3 + 0.4 * yf)
            else:
                rgb = (
                    0.15 + 0.7 * xf,
                    0.10 + 0.6 * yf,
                    0.05 + 0.45 * (0.5 * xf + 0.5 * yf),
                )
            base_i = idx * 3
            interleaved[base_i + 0] = rgb[0]
            interleaved[base_i + 1] = rgb[1]
            interleaved[base_i + 2] = rgb[2]
            planar[idx] = rgb[0]
            planar[height * width + idx] = rgb[1]
            planar[2 * height * width + idx] = rgb[2]
    return interleaved, planar


def _load_image_file(
    image_path: Path,
    height: int,
    width: int,
    *,
    image_mean: list[float] | None = None,
    image_std: list[float] | None = None,
    resize_algorithm: str = "bilinear",
    resize_padding: str = "none",
) -> dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"image file not found: {image_path}")
    mean = _coerce_float_triplet(image_mean, [0.5, 0.5, 0.5])
    std = _coerce_float_triplet(image_std, [0.5, 0.5, 0.5])
    source_sha256 = _sha256_path(image_path)

    suffix = image_path.suffix.lower()
    if suffix == ".ppm":
        source_width, source_height, src_rgb = _read_ppm_rgb8(image_path)
    else:
        if Image is None:
            raise RuntimeError("Pillow is required for non-PPM --image-path support")
        with Image.open(image_path) as src:
            source_width, source_height = src.size
            rgb = src.convert("RGB")
            src_rgb = rgb.tobytes()
    if _sha256_path(image_path) != source_sha256:
        raise RuntimeError("image file changed during preprocessing")
    if resize_algorithm == "bilinear" and resize_padding == "none":
        pixels = _resize_rgb8_bilinear(src_rgb, source_width, source_height, width, height)
    elif resize_algorithm == "bicubic" and resize_padding in ("none", "center_ceil"):
        if Image is None:
            raise RuntimeError("Pillow is required for bicubic image preprocessing")
        if resize_padding == "center_ceil":
            scale = min(width / source_width, height / source_height)
            resized_width = min(math.ceil(source_width * scale), width)
            resized_height = min(math.ceil(source_height * scale), height)
        else:
            resized_width, resized_height = width, height
        resized = Image.frombytes("RGB", (source_width, source_height), src_rgb).resize(
            (resized_width, resized_height), Image.Resampling.BICUBIC
        )
        if resize_padding == "center_ceil":
            padded = Image.new("RGB", (width, height), (0, 0, 0))
            padded.paste(resized, ((width - resized_width) // 2, (height - resized_height) // 2))
            resized_rgb = padded.tobytes()
        else:
            resized_rgb = resized.tobytes()
        pixels = [tuple(resized_rgb[idx:idx + 3]) for idx in range(0, len(resized_rgb), 3)]
    else:
        raise RuntimeError(f"unsupported image resize contract: {resize_algorithm}/{resize_padding}")
    preprocess_prefix = f"{suffix.removeprefix('.')}_rgb_{resize_algorithm}_{resize_padding}_resize"

    interleaved = [0.0] * (height * width * 3)
    planar = [0.0] * (height * width * 3)
    for idx, (r, g, b) in enumerate(pixels):
        rf = (float(r) / 255.0 - mean[0]) / max(std[0], 1.0e-12)
        gf = (float(g) / 255.0 - mean[1]) / max(std[1], 1.0e-12)
        bf = (float(b) / 255.0 - mean[2]) / max(std[2], 1.0e-12)
        base_i = idx * 3
        interleaved[base_i + 0] = rf
        interleaved[base_i + 1] = gf
        interleaved[base_i + 2] = bf
        planar[idx] = rf
        planar[height * width + idx] = gf
        planar[2 * height * width + idx] = bf
    return {
        "interleaved": interleaved,
        "planar": planar,
        "image_source": "file",
        "image_path": str(image_path.resolve()),
        "image_sha256": source_sha256,
        "decoded_rgb8_sha256": hashlib.sha256(src_rgb).hexdigest(),
        "source_image_size": [source_width, source_height],
        "preprocess": f"{preprocess_prefix}_{width}x{height}_normalize_mean_std",
    }


def _apply_encoder_geometry(
    manifest: dict[str, Any], config: dict[str, Any], geometry: dict[str, Any]
) -> None:
    # Reject inconsistent source metadata before replacing a valid declared capacity.
    build_ir_v8._resolve_declared_context(manifest)
    config.update(geometry)
    manifest["context_length"] = geometry["context_length"]
    if "context_len" in config:
        config["context_len"] = geometry["context_length"]


def _prepare_encoder_runtime(
    gguf_path: Path,
    output_dir: Path,
    image_path: Path | None = None,
    *,
    activation_overrides: dict[str, str] | None = None,
    image_min_tokens: int | None = None,
    image_max_tokens: int | None = None,
    profile: bool = False,
) -> dict[str, Any]:
    manifest, manifest_path, bump_path, config_path = _run_converter(gguf_path, output_dir)
    return _compile_encoder_runtime(
        gguf_path, output_dir, manifest, manifest_path, bump_path, config_path, image_path,
        activation_overrides=activation_overrides, image_min_tokens=image_min_tokens,
        image_max_tokens=image_max_tokens, profile=profile,
    )


def _compile_encoder_runtime(
    gguf_path: Path | None, output_dir: Path, manifest: dict[str, Any],
    manifest_path: Path, bump_path: Path, config_path: Path, image_path: Path | None,
    *, activation_overrides: dict[str, str] | None = None,
    image_min_tokens: int | None = None, image_max_tokens: int | None = None,
    profile: bool = False,
) -> dict[str, Any]:
    """Compile a converted encoder, including standalone safetensors conversions."""
    config = dict(manifest.get("config", {}) or {})
    encoder_model = str(config.get("model", config.get("arch", ""))).lower()
    if encoder_model == "qwen3_vl_vision":
        base_image = int(config.get("image_size", 0) or 0)
        config.setdefault("image_height", base_image)
        config.setdefault("image_width", base_image)
        if image_path is not None:
            _apply_encoder_geometry(
                manifest, config,
                _qwen3vl_geometry_overrides(
                    config,
                    image_path,
                    image_min_tokens=image_min_tokens,
                    image_max_tokens=image_max_tokens,
                )
            )
    elif encoder_model == "gemma4_vision":
        config.setdefault("spatial_merge_size", 3)
        config.setdefault("spatial_merge_factor", int(config.get("spatial_merge_size", 3) or 3) ** 2)
        if image_path is not None:
            _apply_encoder_geometry(manifest, config, _gemma4_geometry_overrides(config, image_path))
    config = _apply_activation_preference_overrides(config, activation_overrides)
    manifest["config"] = config
    _json_write(manifest_path, manifest)
    _json_write(config_path, config)
    layout_path = output_dir / "layout.json"
    call_path = output_dir / "call.json"
    lowered_path = output_dir / "lowered.json"
    ir1_path = output_dir / "ir1.json"
    manifest_map = output_dir / "weights_manifest.map"
    suffix = "_profile" if profile else ""
    c_path = output_dir / f"encoder_v8{suffix}.c"
    so_path = output_dir / f"libencoder_v8{suffix}.so"
    runtime_stamp = output_dir / f"encoder_runtime{suffix}.cache.json"
    runtime_fingerprint = _runtime_fingerprint(
        manifest_path=manifest_path,
        mode="encoder_prefill",
        profile=profile,
    )
    reusable_outputs = [
        manifest_path,
        config_path,
        bump_path,
        layout_path,
        call_path,
        lowered_path,
        ir1_path,
        c_path,
    ]

    if _artifacts_match_fingerprint(runtime_stamp, runtime_fingerprint, reusable_outputs):
        _log_progress(f"encoder runtime reuse workdir={output_dir} profile={int(bool(profile))}")
        _compile_generated_model(c_path, so_path, profile=profile)
        layout = _load_layout(layout_path)
        return {
            "gguf": str(gguf_path) if gguf_path else None,
            "manifest": manifest,
            "weights_bump": bump_path,
            "manifest_map": manifest_map,
            "config_path": config_path,
            "layout_path": layout_path,
            "c_path": c_path,
            "so_path": so_path,
            "embed_dim": int(layout.get("config", {}).get("embed_dim", 0)),
        }

    rc = build_ir_v8.main(
        [
            "--manifest",
            str(manifest_path),
            "--mode",
            "prefill",
            "--output",
            str(ir1_path),
            "--layout-output",
            str(layout_path),
            "--lowered-output",
            str(lowered_path),
            "--call-output",
            str(call_path),
            "--manifest-map-output",
            str(manifest_map),
        ]
    )
    if rc != 0:
        raise RuntimeError(f"build_ir_v8 encoder failed with rc={rc}")

    old_argv = sys.argv[:]
    try:
        sys.argv = [
            str(SCRIPT_DIR / "codegen_v8.py"),
            "--ir",
            str(call_path),
            "--layout",
            str(layout_path),
            "--output",
            str(c_path),
        ]
        if profile:
            sys.argv.append("--profile")
        codegen_rc = codegen_v8.main()
    finally:
        sys.argv = old_argv
    if codegen_rc != 0:
        raise RuntimeError(f"codegen_v8 encoder failed with rc={codegen_rc}")

    _compile_generated_model(c_path, so_path, profile=profile)
    _json_write(runtime_stamp, runtime_fingerprint)
    layout = _load_layout(layout_path)
    return {
        "gguf": str(gguf_path) if gguf_path else None,
        "manifest": manifest,
        "weights_bump": bump_path,
        "manifest_map": manifest_map,
        "config_path": config_path,
        "layout_path": layout_path,
        "c_path": c_path,
        "so_path": so_path,
        "embed_dim": int(layout.get("config", {}).get("embed_dim", 0)),
    }


def _load_prebuilt_encoder_runtime(runtime_dir: Path) -> dict[str, Any]:
    """Load a provenance-complete encoder runtime without regenerating it.

    This is useful for private corpus gates and BF16 safetensors encoders where
    conversion is intentionally performed once, outside the per-image loop.
    The runtime remains geometry-specific; callers must use the dimensions in
    its layout rather than silently applying smart-resize overrides.
    """
    runtime_dir = runtime_dir.resolve()
    if not runtime_dir.is_dir():
        raise FileNotFoundError(f"prebuilt encoder runtime is missing: {runtime_dir}")
    libraries = sorted(
        path for path in runtime_dir.glob("lib*encoder*.so")
        if path.name != "libckernel_engine.so"
    )
    if len(libraries) != 1:
        raise RuntimeError(
            "prebuilt encoder runtime must contain exactly one encoder library: "
            f"dir={runtime_dir} candidates={[path.name for path in libraries]}"
        )
    required = {
        "weights_bump": runtime_dir / "weights.bump",
        "manifest_map": runtime_dir / "weights_manifest.map",
        "layout_path": runtime_dir / "layout.json",
        "engine_so": runtime_dir / "libckernel_engine.so",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"prebuilt encoder runtime is incomplete: missing={missing}")
    layout = _load_layout(required["layout_path"])
    config = dict(layout.get("config", {}) or {})
    if str(config.get("model") or config.get("arch") or "").lower() == "qwen3_vl_vision":
        _qwen_vl_resize_rounding_policy(config)
    if str(config.get("model") or config.get("arch") or "").lower() == "gemma4_vision":
        _gemma4_resize_policy(config)
    return {
        "gguf": None,
        "runtime_dir": runtime_dir,
        "weights_bump": required["weights_bump"],
        "manifest_map": required["manifest_map"],
        "layout_path": required["layout_path"],
        "so_path": libraries[0],
        "engine_so": required["engine_so"],
        "embed_dim": int(config.get("embed_dim", 0) or 0),
    }


def _prepare_prebuilt_encoder_geometry_runtime(
    runtime_dir: Path,
    cache_root: Path,
    image_path: Path,
) -> dict[str, Any]:
    source = _load_prebuilt_encoder_runtime(runtime_dir)
    source_manifest_path = runtime_dir.resolve() / "weights_manifest.json"
    if not source_manifest_path.is_file():
        raise RuntimeError(
            "geometry-adapted encoder runtime requires weights_manifest.json: "
            f"{source_manifest_path}"
        )
    manifest = _json_read(source_manifest_path)
    if not isinstance(manifest, dict):
        raise RuntimeError(f"invalid encoder manifest: {source_manifest_path}")
    config = dict(manifest.get("config", {}) or {})
    encoder_model = str(config.get("model", config.get("arch", ""))).lower()
    if encoder_model != "cohere_compass_vision":
        raise RuntimeError(
            "prebuilt geometry adaptation currently supports only the declared "
            f"Cohere Compass native-resolution contract, got {encoder_model!r}"
        )
    circuit = build_ir_v8._load_builtin_template_doc(encoder_model)
    if not isinstance(circuit, dict):
        raise RuntimeError(
            f"geometry-adapted encoder circuit is unavailable: {encoder_model!r}"
        )
    manifest["template"] = circuit
    _apply_encoder_geometry(manifest, config, _cohere_compass_geometry_overrides(config, image_path))
    geometry_identity = {
        "source_manifest_sha256": hashlib.sha256(
            source_manifest_path.read_bytes()
        ).hexdigest(),
        "image_width": int(config["image_width"]),
        "image_height": int(config["image_height"]),
        "vision_num_patches": int(config["vision_num_patches"]),
        "circuit_sha256": hashlib.sha256(
            json.dumps(circuit, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    cache_key = hashlib.sha256(
        json.dumps(geometry_identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    output_dir = cache_root.resolve() / (
        f"{encoder_model}-{config['image_width']}x{config['image_height']}-{cache_key}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest["config"] = config
    manifest_path = output_dir / "weights_manifest.json"
    config_path = output_dir / "config.json"
    _json_write(manifest_path, manifest)
    _json_write(config_path, config)

    weights_bump = output_dir / "weights.bump"
    if not weights_bump.exists():
        weights_bump.symlink_to(Path(source["weights_bump"]).resolve())
    ir1_path = output_dir / "ir1.json"
    layout_path = output_dir / "layout.json"
    lowered_path = output_dir / "lowered.json"
    call_path = output_dir / "call.json"
    manifest_map = output_dir / "weights_manifest.map"
    c_path = output_dir / "encoder_v8.c"
    so_path = output_dir / "libencoder_v8.so"
    stamp_path = output_dir / "geometry_runtime.json"
    reusable = all(
        path.is_file()
        for path in (ir1_path, layout_path, lowered_path, call_path, manifest_map, c_path)
    )
    if _json_read(stamp_path) != geometry_identity or not reusable:
        rc = build_ir_v8.main(
            [
                "--manifest",
                str(manifest_path),
                "--mode",
                "prefill",
                "--output",
                str(ir1_path),
                "--layout-output",
                str(layout_path),
                "--lowered-output",
                str(lowered_path),
                "--call-output",
                str(call_path),
                "--manifest-map-output",
                str(manifest_map),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"geometry-adapted encoder IR build failed with rc={rc}")
        old_argv = sys.argv[:]
        try:
            sys.argv = [
                str(SCRIPT_DIR / "codegen_v8.py"),
                "--ir",
                str(call_path),
                "--layout",
                str(layout_path),
                "--output",
                str(c_path),
            ]
            codegen_rc = codegen_v8.main()
        finally:
            sys.argv = old_argv
        if codegen_rc != 0:
            raise RuntimeError(
                f"geometry-adapted encoder codegen failed with rc={codegen_rc}"
            )
        _json_write(stamp_path, geometry_identity)
    _compile_generated_model(c_path, so_path)
    engine_so = so_path.parent / "libckernel_engine.so"
    layout = _load_layout(layout_path)
    return {
        "gguf": None,
        "runtime_dir": output_dir,
        "weights_bump": weights_bump,
        "manifest_map": manifest_map,
        "layout_path": layout_path,
        "so_path": so_path,
        "engine_so": engine_so,
        "embed_dim": int(layout.get("config", {}).get("embed_dim", 0) or 0),
    }


def _prepare_decoder_runtime(
    gguf_path: Path,
    output_dir: Path,
    parity_dump: bool = False,
    context_override: int | None = None,
    profile: bool = False,
    runtime_config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest, manifest_path, bump_path, config_path = _run_converter(
        gguf_path,
        output_dir,
        context_override=context_override,
    )
    if runtime_config_overrides:
        runtime_config = manifest.get("config")
        if not isinstance(runtime_config, dict):
            raise RuntimeError("decoder manifest has no runtime config for explicit composition")
        for key, value in runtime_config_overrides.items():
            runtime_config[str(key)] = copy.deepcopy(value)
        _json_write(manifest_path, manifest)
    prefill_ir1 = output_dir / "ir1_prefill.json"
    prefill_layout = output_dir / "layout_prefill.json"
    prefill_lowered = output_dir / "lowered_prefill.json"
    prefill_call = output_dir / "call_prefill.json"
    decode_ir1 = output_dir / "ir1_decode.json"
    decode_layout = output_dir / "layout_decode.json"
    decode_lowered = output_dir / "lowered_decode.json"
    decode_call = output_dir / "call_decode.json"
    init_ir = output_dir / "init.json"
    init_call = output_dir / "init_call.json"
    manifest_map = output_dir / "weights_manifest.map"
    suffix = "_parity_dump" if parity_dump else ""
    prefill_c_path = output_dir / f"decoder_v8_prefill{suffix}.c"
    prefill_so_path = output_dir / f"libdecoder_v8_prefill{suffix}.so"
    c_path = output_dir / f"decoder_v8{suffix}.c"
    so_path = output_dir / f"libdecoder_v8{suffix}.so"
    runtime_stamp = output_dir / f"decoder_runtime{suffix}.cache.json"
    runtime_fingerprint = _runtime_fingerprint(
        manifest_path=manifest_path,
        mode="decoder_hybrid",
        context_override=context_override,
        parity_dump=parity_dump,
        profile=profile,
    )
    reusable_outputs = [
        manifest_path,
        config_path,
        bump_path,
        prefill_ir1,
        prefill_layout,
        prefill_lowered,
        prefill_call,
        decode_ir1,
        decode_layout,
        decode_lowered,
        decode_call,
        init_ir,
        init_call,
        manifest_map,
        prefill_c_path,
        c_path,
    ]

    if _artifacts_match_fingerprint(runtime_stamp, runtime_fingerprint, reusable_outputs):
        _log_progress(
            f"decoder runtime reuse workdir={output_dir} parity_dump={int(bool(parity_dump))}"
        )
        _compile_generated_model(c_path, so_path, profile=profile)
        _compile_generated_model(prefill_c_path, prefill_so_path, profile=profile)
        layout = _load_layout(decode_layout)
        if context_override is not None:
            decode_cfg = layout.get("config", {}) if isinstance(layout.get("config"), dict) else {}
            effective_context = int(decode_cfg.get("context_length", decode_cfg.get("context_len", 0)) or 0)
            if effective_context != int(context_override):
                raise RuntimeError(
                    "decoder runtime layout context mismatch: "
                    f"requested={int(context_override)} effective={effective_context}"
                )
        cfg = dict(layout.get("config", {}) or {})
        embed_dim = int(cfg.get("embed_dim", 0) or 0)
        num_deepstack_layers = int(cfg.get("num_deepstack_layers", 0) or 0)
        input_embed_dim = int(cfg.get("input_embed_dim", 0) or 0)
        if input_embed_dim <= 0 and embed_dim > 0 and num_deepstack_layers > 0:
            input_embed_dim = embed_dim * (1 + num_deepstack_layers)
        if input_embed_dim <= 0:
            input_embed_dim = embed_dim
        return {
            "gguf": str(gguf_path),
            "manifest": manifest,
            "weights_bump": bump_path,
            "manifest_map": manifest_map,
            "config_path": config_path,
            "prefill_layout_path": prefill_layout,
            "decode_layout_path": decode_layout,
            "prefill_c_path": prefill_c_path,
            "prefill_so_path": prefill_so_path,
            "c_path": c_path,
            "so_path": so_path,
            "embed_dim": embed_dim,
            "input_embed_dim": input_embed_dim,
            "num_deepstack_layers": num_deepstack_layers,
            "context_length": effective_context,
            "vocab_size": int(cfg.get("vocab_size", 0)),
        }

    prefill_args = [
        "--manifest",
        str(manifest_path),
        "--mode",
        "prefill",
        "--logits-layout",
        "last",
        "--output",
        str(prefill_ir1),
        "--layout-output",
        str(prefill_layout),
        "--lowered-output",
        str(prefill_lowered),
        "--call-output",
        str(prefill_call),
    ]
    if context_override is not None:
        prefill_args.extend(["--context-len", str(int(context_override))])
    rc = build_ir_v8.main(prefill_args)
    if rc != 0:
        raise RuntimeError(f"build_ir_v8 decoder prefill failed with rc={rc}")

    decode_args = [
        "--manifest",
        str(manifest_path),
        "--mode",
        "decode",
        "--output",
        str(decode_ir1),
        "--layout-output",
        str(decode_layout),
        "--lowered-output",
        str(decode_lowered),
        "--call-output",
        str(decode_call),
        "--manifest-map-output",
        str(manifest_map),
        "--init-output",
        str(init_ir),
    ]
    if context_override is not None:
        decode_args.extend(["--context-len", str(int(context_override))])
    rc = build_ir_v8.main(decode_args)
    if rc != 0:
        raise RuntimeError(f"build_ir_v8 decoder decode failed with rc={rc}")

    old_argv = sys.argv[:]
    try:
        # Build the staged decoder runtime on the decode layout. This keeps
        # multimodal replay on the faster decode path and allows decode-only KV
        # cache contracts to evolve without coupling them to prefill layout.
        sys.argv = [
            str(SCRIPT_DIR / "codegen_v8.py"),
            "--ir",
            str(decode_call),
            "--prefill",
            str(prefill_call),
            "--layout",
            str(decode_layout),
            "--prefill-layout",
            str(prefill_layout),
            "--output",
            str(c_path),
            "--init",
            str(init_call),
        ]
        if parity_dump:
            sys.argv.append("--parity-dump")
        if profile:
            sys.argv.append("--profile")
        codegen_rc = codegen_v8.main()
    finally:
        sys.argv = old_argv
    if codegen_rc != 0:
        raise RuntimeError(f"codegen_v8 decoder failed with rc={codegen_rc}")

    _compile_generated_model(c_path, so_path, profile=profile)
    old_argv = sys.argv[:]
    try:
        sys.argv = [
            str(SCRIPT_DIR / "codegen_v8.py"),
            "--ir",
            str(prefill_call),
            "--layout",
            str(prefill_layout),
            "--output",
            str(prefill_c_path),
            "--init",
            str(init_call),
        ]
        if parity_dump:
            sys.argv.append("--parity-dump")
        if profile:
            sys.argv.append("--profile")
        prefill_codegen_rc = codegen_v8.main()
    finally:
        sys.argv = old_argv
    if prefill_codegen_rc != 0:
        raise RuntimeError(f"codegen_v8 decoder prefill bridge failed with rc={prefill_codegen_rc}")

    _compile_generated_model(prefill_c_path, prefill_so_path, profile=profile)
    _json_write(runtime_stamp, runtime_fingerprint)
    layout = _load_layout(decode_layout)
    if context_override is not None:
        decode_cfg = layout.get("config", {}) if isinstance(layout.get("config"), dict) else {}
        effective_context = int(decode_cfg.get("context_length", decode_cfg.get("context_len", 0)) or 0)
        if effective_context != int(context_override):
            raise RuntimeError(
                "decoder runtime layout context mismatch: "
                f"requested={int(context_override)} effective={effective_context}"
            )
    cfg = dict(layout.get("config", {}) or {})
    embed_dim = int(cfg.get("embed_dim", 0) or 0)
    num_deepstack_layers = int(cfg.get("num_deepstack_layers", 0) or 0)
    input_embed_dim = int(cfg.get("input_embed_dim", 0) or 0)
    if input_embed_dim <= 0 and embed_dim > 0 and num_deepstack_layers > 0:
        input_embed_dim = embed_dim * (1 + num_deepstack_layers)
    if input_embed_dim <= 0:
        input_embed_dim = embed_dim
    return {
        "gguf": str(gguf_path),
        "manifest": manifest,
        "weights_bump": bump_path,
        "manifest_map": manifest_map,
        "config_path": config_path,
        "prefill_layout_path": prefill_layout,
        "decode_layout_path": decode_layout,
        "prefill_c_path": prefill_c_path,
        "prefill_so_path": prefill_so_path,
        "c_path": c_path,
        "so_path": so_path,
        "embed_dim": embed_dim,
        "input_embed_dim": input_embed_dim,
        "num_deepstack_layers": num_deepstack_layers,
        "context_length": int(cfg.get("context_length", cfg.get("context_len", 0)) or 0),
        "vocab_size": int(cfg.get("vocab_size", 0)),
    }


def _load_prebuilt_decoder_runtime(
    runtime_dir: Path,
    *,
    required_context: int | None = None,
) -> dict[str, Any]:
    """Load a generated text runtime for multimodal bridge execution."""
    runtime_dir = runtime_dir.resolve()
    if not runtime_dir.is_dir():
        raise FileNotFoundError(f"prebuilt decoder runtime is missing: {runtime_dir}")
    required = {
        "weights_bump": runtime_dir / "weights.bump",
        "manifest_path": runtime_dir / "weights_manifest.json",
        "manifest_map": runtime_dir / "weights_manifest.map",
        "prefill_layout_path": runtime_dir / "layout_prefill.json",
        "decode_layout_path": runtime_dir / "layout_decode.json",
        "so_path": runtime_dir / "libmodel.so",
        "engine_so": runtime_dir / "libckernel_engine.so",
        "tokenizer_so": runtime_dir / "libckernel_tokenizer.so",
        "tokenizer_json": runtime_dir / "tokenizer.json",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"prebuilt decoder runtime is incomplete: missing={missing}")

    manifest = _json_read(required["manifest_path"])
    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"prebuilt decoder manifest is not valid JSON: {required['manifest_path']}"
        )
    decode_layout = _load_layout(required["decode_layout_path"])
    cfg = dict(decode_layout.get("config", {}) or {})
    prefill_layout = _load_layout(required["prefill_layout_path"])

    def context_limit(config: dict[str, Any], source: str, *, optional: bool = False) -> int | None:
        aliases = ("context_length", "context_len", "max_seq_len")
        present = [(key, config[key]) for key in aliases if key in config]
        if not present and optional:
            return None
        if not present:
            raise RuntimeError(f"prebuilt decoder {source} has no positive context limit")
        for key, value in present:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RuntimeError(
                    f"prebuilt decoder {source} has invalid {key}: expected a positive integer"
                )
        limit = present[0][1]
        if any(value != limit for _, value in present[1:]):
            raise RuntimeError(
                f"prebuilt decoder {source} has conflicting context limits: "
                + ", ".join(f"{key}={value}" for key, value in present)
            )
        return limit

    context_length = context_limit(cfg, "decode layout")
    prefill_context = context_limit(
        dict(prefill_layout.get("config", {}) or {}), "prefill layout"
    )
    if prefill_context != context_length:
        raise RuntimeError(
            "prebuilt decoder prefill/decode context mismatch: "
            f"prefill={prefill_context} decode={context_length}"
        )
    manifest_config = manifest.get("config")
    if manifest_config is not None and not isinstance(manifest_config, dict):
        raise RuntimeError("prebuilt decoder manifest config must be an object")
    model_context_limit = context_limit(
        manifest_config or {}, "model manifest", optional=True
    )
    if model_context_limit is not None and context_length > model_context_limit:
        raise RuntimeError(
            "prebuilt decoder compiled context exceeds the model manifest: "
            f"compiled={context_length} model={model_context_limit}"
        )
    if required_context is not None and context_length < int(required_context):
        raise RuntimeError(
            "prebuilt decoder context is too small for the requested bridge run: "
            f"required={int(required_context)} available={context_length}"
        )
    embed_dim = int(cfg.get("embed_dim", 0) or 0)
    num_deepstack_layers = int(cfg.get("num_deepstack_layers", 0) or 0)
    input_embed_dim = int(cfg.get("input_embed_dim", 0) or 0)
    if input_embed_dim <= 0 and embed_dim > 0 and num_deepstack_layers > 0:
        input_embed_dim = embed_dim * (1 + num_deepstack_layers)
    if input_embed_dim <= 0:
        input_embed_dim = embed_dim

    return {
        "gguf": None,
        "runtime_dir": runtime_dir,
        "manifest": manifest,
        "weights_bump": required["weights_bump"],
        "manifest_map": required["manifest_map"],
        "config_path": runtime_dir / "config.json",
        "prefill_layout_path": required["prefill_layout_path"],
        "decode_layout_path": required["decode_layout_path"],
        "prefill_c_path": runtime_dir / "model_v8.c",
        "prefill_so_path": required["so_path"],
        "c_path": runtime_dir / "model_v8.c",
        "so_path": required["so_path"],
        "engine_so": required["engine_so"],
        "embed_dim": embed_dim,
        "input_embed_dim": input_embed_dim,
        "num_deepstack_layers": num_deepstack_layers,
        "context_length": context_length,
        "model_context_limit": model_context_limit,
        "vocab_size": int(cfg.get("vocab_size", 0) or 0),
    }


def _planned_encoder_prefix_shape(runtime: dict[str, Any]) -> tuple[int, int]:
    """Derive the encoder's logical (rows, width) from its generated layout."""
    layout_path = Path(runtime["layout_path"])
    layout = _load_layout(layout_path)
    offsets = _load_activation_offsets(layout_path)
    bridge = resolve_vision_bridge_contract(
        layout,
        offsets,
        prefer_total_output=True,
    )
    embed_dim = int(bridge.get("embed_dim", 0) or 0)
    output_nbytes = int(bridge.get("used_nbytes", 0) or 0)
    row_nbytes = embed_dim * int(bridge.get("itemsize", 4))
    if embed_dim <= 0 or output_nbytes <= 0 or output_nbytes % row_nbytes:
        raise RuntimeError(
            "invalid planned encoder bridge output: "
            f"output_nbytes={output_nbytes} embed_dim={embed_dim}"
        )
    return output_nbytes // row_nbytes, embed_dim


def _planned_encoder_prefix_tokens(runtime: dict[str, Any]) -> int:
    return _planned_encoder_prefix_shape(runtime)[0]


def _load_prebuilt_decoder_tokenizer(runtime_dir: Path) -> _TokenizerJSONAdapter:
    runtime_dir = runtime_dir.resolve()
    manifest_path = runtime_dir / "weights_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"prebuilt decoder runtime has no weights manifest: {runtime_dir}"
        )
    manifest = _json_read(manifest_path)
    if not isinstance(manifest, dict):
        raise RuntimeError(f"prebuilt decoder manifest is not valid JSON: {manifest_path}")
    return _TokenizerJSONAdapter(runtime_dir, manifest)


def _load_encoder_lib(model_so: Path, *, engine_so: Path | None = None) -> ctypes.CDLL:
    requested_engine = (engine_so if engine_so is not None else BUILD_DIR / "libckernel_engine.so").resolve()
    adjacent_engine = model_so.resolve().parent / "libckernel_engine.so"
    if adjacent_engine.is_file():
        requested_hash = hashlib.sha256(requested_engine.read_bytes()).hexdigest()
        adjacent_hash = hashlib.sha256(adjacent_engine.read_bytes()).hexdigest()
        if adjacent_hash != requested_hash:
            raise RuntimeError(
                "generated encoder has a different adjacent CK engine than requested: "
                f"requested={requested_engine} adjacent={adjacent_engine}"
            )
    ctypes.CDLL(str(requested_engine), mode=ctypes.RTLD_LOCAL)
    lib = ctypes.CDLL(str(model_so))
    lib.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.ck_model_init_with_manifest.restype = ctypes.c_int
    lib.ck_model_decode.argtypes = [ctypes.c_int32, ctypes.c_void_p]
    lib.ck_model_decode.restype = ctypes.c_int
    lib.ck_model_get_base_ptr.argtypes = []
    lib.ck_model_get_base_ptr.restype = ctypes.c_uint64
    lib.ck_model_free.argtypes = []
    lib.ck_model_free.restype = None
    declare_named_activation_api(lib)
    return lib


class _DlInfo(ctypes.Structure):
    _fields_ = [
        ("dli_fname", ctypes.c_char_p),
        ("dli_fbase", ctypes.c_void_p),
        ("dli_sname", ctypes.c_char_p),
        ("dli_saddr", ctypes.c_void_p),
    ]


class _TokenizerJSONAdapter:
    """Expose the bridge tokenizer ABI for a staged HuggingFace tokenizer."""

    def __init__(self, runtime_dir: Path, manifest: dict[str, Any]):
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - dependency gate
            raise RuntimeError(
                "prebuilt decoder runtimes require the tokenizers package"
            ) from exc

        tokenizer_path = runtime_dir / "tokenizer.json"
        if not tokenizer_path.is_file():
            raise RuntimeError(
                f"prebuilt decoder runtime has no tokenizer.json: {runtime_dir}"
            )
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.token_to_id = {
            str(token): int(token_id)
            for token, token_id in self._tokenizer.get_vocab(with_added_tokens=True).items()
        }
        special = manifest.get("special_tokens")
        if not isinstance(special, dict):
            special = {}
        self.bos_id = int(special.get("bos_token_id", -1) or -1)
        self.eos_id = int(special.get("eos_token_id", -1) or -1)

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        token_ids = [
            int(token_id)
            for token_id in self._tokenizer.encode(
                str(text or ""), add_special_tokens=False
            ).ids
        ]
        if add_bos and self.bos_id >= 0 and (
            not token_ids or token_ids[0] != self.bos_id
        ):
            token_ids.insert(0, self.bos_id)
        return token_ids

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = True) -> str:
        return str(
            self._tokenizer.decode(
                [int(token_id) for token_id in token_ids],
                skip_special_tokens=bool(skip_special),
            )
        )


def _resolved_symbol_library(lib: ctypes.CDLL, symbol: str) -> Path:
    function = getattr(lib, symbol)
    dladdr = ctypes.CDLL(None).dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DlInfo)]
    dladdr.restype = ctypes.c_int
    info = _DlInfo()
    if dladdr(ctypes.cast(function, ctypes.c_void_p), ctypes.byref(info)) == 0 or not info.dli_fname:
        raise RuntimeError(f"dladdr could not resolve generated-runtime symbol {symbol}")
    return Path(os.fsdecode(info.dli_fname)).resolve()


def _configure_gemm_schedule(lib: ctypes.CDLL, schedule: str) -> None:
    try:
        setter = lib.ck_set_gemm_schedule
    except AttributeError as exc:
        raise RuntimeError("generated runtime lacks the typed GEMM scheduling ABI") from exc
    setter.argtypes = [ctypes.c_int]
    setter.restype = ctypes.c_int
    schedule_id = {"auto": 0, "static": 1, "dynamic": 2}[schedule]
    if setter(schedule_id) != 0:
        raise RuntimeError(f"generated runtime rejected GEMM schedule {schedule}")


def _load_decoder_lib(model_so: Path, *, engine_so: Path | None = None) -> ctypes.CDLL:
    requested_engine = (engine_so if engine_so is not None else BUILD_DIR / "libckernel_engine.so").resolve()
    adjacent_engine = model_so.resolve().parent / "libckernel_engine.so"
    if adjacent_engine.is_file():
        requested_hash = hashlib.sha256(requested_engine.read_bytes()).hexdigest()
        adjacent_hash = hashlib.sha256(adjacent_engine.read_bytes()).hexdigest()
        if adjacent_hash != requested_hash:
            raise RuntimeError(
                "generated decoder has a different adjacent CK engine than requested: "
                f"requested={requested_engine} adjacent={adjacent_engine}"
            )
    # Use one canonical engine object for the process. Generated runtimes keep
    # a byte-identical $ORIGIN copy for standalone deployment; the engine
    # SONAME makes their dependency resolve to this explicitly selected object.
    ctypes.CDLL(str(requested_engine), mode=ctypes.RTLD_LOCAL)
    tokenizer_candidates = [
        model_so.resolve().parent / "libckernel_tokenizer.so",
        BUILD_DIR / "libckernel_tokenizer.so",
    ]
    tokenizer_path = next((path for path in tokenizer_candidates if path.is_file()), None)
    if tokenizer_path is None:
        raise FileNotFoundError(
            "generated decoder requires libckernel_tokenizer.so; checked "
            + ", ".join(str(path) for path in tokenizer_candidates)
        )
    ctypes.CDLL(str(tokenizer_path), mode=ctypes.RTLD_LOCAL)
    # Already-loaded global plugins may still interpose the legacy symbols.
    lib = ctypes.CDLL(str(model_so), mode=getattr(os, "RTLD_DEEPBIND", 0))
    resolved_tokenizer = _resolved_symbol_library(lib, "ck_tokenizer_lookup")
    if resolved_tokenizer == requested_engine or _sha256_path(resolved_tokenizer) != _sha256_path(tokenizer_path):
        raise RuntimeError("decoder uses the legacy tokenizer ABI, rebuild the generated library")
    resolved_engine = _resolved_symbol_library(lib, "ck_set_num_threads")
    if resolved_engine != requested_engine:
        raise RuntimeError(
            "generated decoder resolved a different CK engine than the parity report requested: "
            f"requested={requested_engine} loaded={resolved_engine}; "
            "rebuild libckernel_engine.so with its canonical SONAME"
        )
    lib.ck_model_init_with_manifest.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.ck_model_init_with_manifest.restype = ctypes.c_int
    lib.ck_model_decode.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
    lib.ck_model_decode.restype = ctypes.c_int
    lib.ck_model_forward_mixed.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.ck_model_forward_mixed.restype = ctypes.c_int
    try:
        lib.ck_model_forward_mixed_ex.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ck_model_forward_mixed_ex.restype = ctypes.c_int
    except AttributeError:
        pass
    try:
        lib.ck_model_forward_mixed_grid_ex.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ck_model_forward_mixed_grid_ex.restype = ctypes.c_int
    except AttributeError:
        pass
    try:
        lib.ck_model_forward_segments_grid_ex.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ck_model_forward_segments_grid_ex.restype = ctypes.c_int
    except AttributeError:
        pass
    lib.ck_model_get_vocab_size.argtypes = []
    lib.ck_model_get_vocab_size.restype = ctypes.c_int
    lib.ck_set_strict_parity.argtypes = [ctypes.c_int]
    lib.ck_set_strict_parity.restype = None
    lib.ck_model_free.argtypes = []
    lib.ck_model_free.restype = None
    declare_named_activation_api(lib)
    if hasattr(lib, "ck_model_forward_visual_spans"):
        lib.ck_model_forward_visual_spans.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.ck_model_forward_visual_spans.restype = ctypes.c_int
    return lib


class _ResidentBridgeModels:
    """Keep checked generated libraries initialized for one synchronous caller."""

    def __init__(self):
        self.libraries = {}
        self.initialized = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for lib in reversed(self.initialized):
            lib.ck_model_free()
        self.initialized.clear()
        self.libraries.clear()

    def load(self, loader, model_so, engine_so):
        key = (model_so, engine_so)
        if key not in self.libraries:
            self.libraries[key] = loader(model_so, engine_so=engine_so)
        return self.libraries[key]

    def initialize(self, lib, runtime):
        identity = (runtime["weights_bump"], runtime["manifest_map"])
        if lib not in self.initialized:
            rc = _initialize_bridge_model(lib, runtime)
            if rc == 0:
                self.initialized[lib] = identity
            return rc, False
        if self.initialized[lib] != identity:
            raise RuntimeError("cannot replace weights in a resident bridge model")
        return 0, True


def _load_bridge_model(loader, model_so, runtime, resident):
    engine = Path(runtime["engine_so"]) if runtime.get("engine_so") else None
    if resident is not None:
        return resident.load(loader, model_so, engine)
    return loader(model_so, engine_so=engine) if engine else loader(model_so)


def _initialize_bridge_model(lib, runtime):
    return lib.ck_model_init_with_manifest(
        str(runtime["weights_bump"]).encode(),
        str(runtime["manifest_map"]).encode(),
    )


def _run_encoder(
    runtime: dict[str, Any],
    image_mode: str,
    image_path: Path | None = None,
    profile_csv_path: Path | None = None,
    planar_override: Sequence[float] | None = None,
    gemm_schedule: str = "auto",
    resident: _ResidentBridgeModels | None = None,
) -> dict[str, Any]:
    encoder_t0 = time.perf_counter()
    layout = _load_layout(Path(runtime["layout_path"]))
    layout_cfg = dict(layout.get("config", {}) or {})
    _vision_prefix_decode_policy(layout_cfg)
    if str(layout_cfg.get("model") or layout_cfg.get("arch") or "").lower() == "qwen3_vl_vision":
        _qwen_vl_resize_rounding_policy(layout_cfg)
    if str(layout_cfg.get("model") or layout_cfg.get("arch") or "").lower() == "gemma4_vision":
        _gemma4_resize_policy(layout_cfg)
    memory_evidence = {"before_load": _memory_snapshot()}
    weight_storage = _runtime_weight_storage_evidence(runtime)
    if bool(weight_storage["memory_backed"]) and int(weight_storage["size_bytes"]) >= 1 << 30:
        _log_progress(
            "encoder warning: large weights are memory-backed and count against the cgroup "
            f"size_bytes={weight_storage['size_bytes']} path={weight_storage['resolved_path']}"
        )
    report: dict[str, Any] | None = None
    old_profile_csv_env = os.environ.get("CK_PROFILE_CSV")
    old_profile_json_env = os.environ.get("CK_PROFILE_JSON")
    if profile_csv_path is not None:
        profile_csv_path.parent.mkdir(parents=True, exist_ok=True)
        profile_csv_path.unlink(missing_ok=True)
        os.environ["CK_PROFILE_CSV"] = str(profile_csv_path)
        os.environ.pop("CK_PROFILE_JSON", None)
    lib_load_t0 = time.perf_counter()
    model_library_sha256 = _sha256_path(Path(runtime["so_path"]))
    lib = _load_bridge_model(_load_encoder_lib, Path(runtime["so_path"]), runtime, resident)
    _configure_gemm_schedule(lib, gemm_schedule)
    lib_load_ms = (time.perf_counter() - lib_load_t0) * 1000.0
    _log_progress("encoder: init start")
    init_t0 = time.perf_counter()
    rc, reused = (resident.initialize(lib, runtime) if resident is not None
                  else (_initialize_bridge_model(lib, runtime), False))
    if reused:
        reset = lib.ck_model_kv_cache_reset
        reset.argtypes = []
        reset.restype = None
        reset()
    if rc != 0:
        raise RuntimeError(f"encoder init failed with rc={rc}")
    init_ms = (time.perf_counter() - init_t0) * 1000.0
    memory_evidence["after_init"] = _memory_snapshot()
    try:
        _log_progress("encoder: init done")
        offsets = _load_activation_offsets(runtime["layout_path"])
        bridge = resolve_vision_bridge_contract(layout, offsets, prefer_total_output=True)
        image_buf = offsets["image_input"]
        base_ptr = int(lib.ck_model_get_base_ptr())
        if base_ptr == 0:
            raise RuntimeError("encoder base ptr is null")
        image_height = int(layout_cfg.get("image_height", layout_cfg.get("image_size", 0)) or 0)
        image_width = int(layout_cfg.get("image_width", layout_cfg.get("image_size", 0)) or 0)
        if image_height <= 0 or image_width <= 0:
            raise RuntimeError("encoder image dimensions missing from layout")
        image_mean = _coerce_float_triplet(layout_cfg.get("image_mean"), [0.5, 0.5, 0.5])
        image_std = _coerce_float_triplet(layout_cfg.get("image_std"), [0.5, 0.5, 0.5])
        merge_size = int(layout_cfg.get("spatial_merge_size", 1) or 1)
        merged_grid_x = int(layout_cfg.get("merged_grid_x", 0) or 0)
        merged_grid_y = int(layout_cfg.get("merged_grid_y", 0) or 0)
        prefix_position_policy = _vision_prefix_position_policy(layout_cfg)
        prefix_decode_policy = _vision_prefix_decode_policy(layout_cfg)

        image_prepare_t0 = time.perf_counter()
        if planar_override is not None:
            planar = (planar_override if isinstance(planar_override, array) and planar_override.typecode == "f"
                      else [float(value) for value in planar_override])
            interleaved = []
            image_report = {
                "image_source": "processor-planar",
                "image_mode": image_mode,
                "image_path": str(image_path.resolve()) if image_path is not None else None,
                "source_image_size": [image_width, image_height],
                "preprocess": "caller_supplied_planar",
            }
        elif image_path is not None:
            image_report = _load_image_file(
                image_path,
                image_height,
                image_width,
                image_mean=image_mean,
                image_std=image_std,
                resize_algorithm=str(layout_cfg.get("image_resize_algorithm", "bilinear")),
                resize_padding=str(layout_cfg.get("image_resize_padding", "none")),
            )
            # The native encoder consumes planar input only.  Retaining the
            # interleaved list used to keep millions of boxed Python floats
            # alive throughout decoder prefill and generation.
            planar = image_report.pop("planar")
            image_report.pop("interleaved", None)
        else:
            _, planar = _build_test_image(image_height, image_width, image_mode)
            image_report = {
                "image_source": "synthetic",
                "image_mode": image_mode,
                "image_path": None,
                "source_image_size": [image_width, image_height],
                "preprocess": "synthetic_generator",
            }
        image_prepare_ms = (time.perf_counter() - image_prepare_t0) * 1000.0
        image_len = _buffer_nbytes(image_buf) // ctypes.sizeof(ctypes.c_float)
        if len(planar) != image_len:
            raise RuntimeError(f"encoder planar image length mismatch: {len(planar)} != {image_len}")

        image_copy_t0 = time.perf_counter()
        image_arr = (ctypes.c_float * image_len).from_address(
            base_ptr + _activation_runtime_offset(layout, image_buf)
        )
        if isinstance(planar, array):
            ctypes.memmove(image_arr, planar.buffer_info()[0], image_len * ctypes.sizeof(ctypes.c_float))
        else:
            image_arr[:] = planar
        image_copy_ms = (time.perf_counter() - image_copy_t0) * 1000.0
        _log_progress(
            f"encoder: decode start image={image_width}x{image_height} prefix_activation={bridge.get('fallback_buffer_name')}"
        )
        decode_t0 = time.perf_counter()
        rc = lib.ck_model_decode(0, None)
        if rc != 0:
            raise RuntimeError(f"encoder decode failed with rc={rc}")
        decode_ms = (time.perf_counter() - decode_t0) * 1000.0
        _log_progress(f"encoder: decode done elapsed={decode_ms / 1000.0:.2f}s")

        embed_dim = int(bridge["embed_dim"])
        if embed_dim <= 0:
            raise RuntimeError("encoder bridge embed_dim is not available")

        output_copy_t0 = time.perf_counter()
        output_ptr = 0
        output_nbytes = 0
        bridge_name = str(bridge.get("named_activation") or "")
        if bridge_name:
            named_view = try_named_activation_view(lib, bridge_name)
            if named_view is not None:
                output_ptr, output_nbytes = named_view
        if output_ptr == 0 or output_nbytes <= 0:
            output_buf = offsets[str(bridge["fallback_buffer_name"])]
            output_ptr = base_ptr + _activation_runtime_offset(layout, output_buf)
            output_nbytes = int(bridge["used_nbytes"])

        embeddings = copy_vision_rows(output_ptr, output_nbytes, bridge)
        prefix_tokens = len(embeddings) // embed_dim
        prefix_grid_x = int(merged_grid_x or max(1, int(layout_cfg.get("vision_grid_w", 0) or 0) // max(1, merge_size)))
        prefix_grid_y = int(merged_grid_y or max(1, int(layout_cfg.get("vision_grid_h", 0) or 0) // max(1, merge_size)))
        local_prefix_text_pos = _local_prefix_text_pos_for_policy(
            prefix_position_policy,
            prefix_tokens,
            prefix_grid_x,
            prefix_grid_y,
        )
        output_copy_ms = (time.perf_counter() - output_copy_t0) * 1000.0
        memory_evidence["after_output_copy"] = _memory_snapshot()
        # The copied prefix is the encoder's only cross-stage payload.  Drop
        # the large preprocessing/native views before ck_model_free() records
        # release evidence and before decoder preparation can begin.
        planar = None
        image_arr = None
        report = {
            "embed_dim": embed_dim,
            "prefix_tokens": prefix_tokens,
            "embeddings": embeddings,
            "prefix_grid_x": prefix_grid_x,
            "prefix_grid_y": prefix_grid_y,
            "prefix_text_pos": int(local_prefix_text_pos),
            "prefix_position_policy": prefix_position_policy,
            "prefix_decode_policy": prefix_decode_policy,
            "bridge_activation": bridge_name or str(bridge["fallback_buffer_name"]),
            "bridge_reason": str(bridge["reason"]),
            "image_source": str(image_report["image_source"]),
            "model_library_sha256": model_library_sha256,
            "image_mode": image_report.get("image_mode"),
            "image_path": image_report.get("image_path"),
            "image_sha256": image_report.get("image_sha256"),
            "decoded_rgb8_sha256": image_report.get("decoded_rgb8_sha256"),
            "source_image_size": image_report.get("source_image_size"),
            "preprocess": str(image_report["preprocess"]),
            "image_height": image_height,
            "image_width": image_width,
            "profile_csv_path": None if profile_csv_path is None else str(profile_csv_path),
            "memory": memory_evidence,
            "weight_storage": weight_storage,
            "timings": {
                "lib_load_ms": lib_load_ms,
                "init_ms": init_ms,
                "model_reused": reused,
                "image_prepare_ms": image_prepare_ms,
                "image_copy_ms": image_copy_ms,
                "decode_ms": decode_ms,
                "output_copy_ms": output_copy_ms,
                "total_ms": (time.perf_counter() - encoder_t0) * 1000.0,
            },
        }
        if _sha256_path(Path(runtime["so_path"])) != model_library_sha256:
            raise RuntimeError("generated encoder library changed during execution")
        return report
    finally:
        release_t0 = time.perf_counter()
        if resident is None:
            lib.ck_model_free()
            _release_python_heap()
            memory_evidence["after_free"] = _memory_snapshot()
            if report is not None:
                report["timings"]["release_ms"] = (time.perf_counter() - release_t0) * 1000.0
        if profile_csv_path is not None:
            if old_profile_csv_env is None:
                os.environ.pop("CK_PROFILE_CSV", None)
            else:
                os.environ["CK_PROFILE_CSV"] = old_profile_csv_env
            if old_profile_json_env is None:
                os.environ.pop("CK_PROFILE_JSON", None)
            else:
                os.environ["CK_PROFILE_JSON"] = old_profile_json_env


def _summarize_profile_csv(path: Path, *, top_n: int = 12) -> dict[str, Any]:
    if not path.exists() or path.stat().st_size <= 0:
        return {"path": str(path), "total_ms": 0.0, "by_op": [], "by_kernel_op": []}
    by_op: dict[str, float] = {}
    by_kernel_op: dict[tuple[str, str], float] = {}
    total_us = 0.0
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                time_us = float(row.get("time_us") or 0.0)
            except (TypeError, ValueError):
                time_us = 0.0
            op = str(row.get("op") or "")
            kernel = str(row.get("kernel") or "")
            total_us += time_us
            by_op[op] = by_op.get(op, 0.0) + time_us
            key = (kernel, op)
            by_kernel_op[key] = by_kernel_op.get(key, 0.0) + time_us

    def top_map(values: dict[Any, float], *, kernel_op: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, time_us in sorted(values.items(), key=lambda item: -item[1])[:top_n]:
            if kernel_op:
                kernel, op = key
                rows.append({"kernel": kernel, "op": op, "time_ms": time_us / 1000.0})
            else:
                rows.append({"op": str(key), "time_ms": time_us / 1000.0})
        return rows

    return {
        "path": str(path),
        "total_ms": total_us / 1000.0,
        "by_op": top_map(by_op),
        "by_kernel_op": top_map(by_kernel_op, kernel_op=True),
    }


def _replay_text_ids(lib, tokens, logits):
    """Validate the causal position after reset and each generated decode step."""
    if not tokens:
        raise ValueError("empty sequential replay")
    reset = lib.ck_model_kv_cache_reset
    reset.argtypes, reset.restype = [], None
    reset()
    if lib.ck_model_get_active_tokens() != 0:
        raise RuntimeError("decoder cache reset left active tokens")
    for pos, token in enumerate(tokens):
        rc = lib.ck_model_decode(ctypes.c_int32(token), logits)
        if rc or lib.ck_model_get_active_tokens() != pos + 1:
            raise RuntimeError(f"decoder failed at position {pos} with rc={rc}")
    return 0


def _run_decoder(
    runtime: dict[str, Any],
    prefix_embeddings: array,
    prefix_tokens: int,
    token_ids: list[int],
    *,
    tokens_before: list[int] | None = None,
    prefix_embed_dim: int | None = None,
    prefix_grid: tuple[int, int] | None = None,
    prefix_text_pos: int | None = None,
    prefix_decode_policy: str = "causal_mixed_prefix",
    bridge_runtime: str = "prefill",
    bridge_generation_mode: str = "mixed-replay",
    strict_parity: bool = False,
    gemm_schedule: str = "auto",
    tokenizer: GGUFTokenizer | Any | None = None,
    stop_token_ids: list[int] | None = None,
    max_tokens: int = 0,
    temperature: float = 0.0,
    sample_top_k: int = 40,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repeat_penalty: float = 1.0,
    repeat_last_n: int = 64,
    min_response_tokens: int = 0,
    stream_output: bool = False,
    generation_progress_every: int = 0,
    profile_csv_path: Path | None = None,
    forced_generation_token_ids: list[int] | None = None,
    generation_trace_top_k: int = 0,
    visual_spans: list[tuple[int, int, int]] | None = None,
    sequential_text: bool = False,
    resident: _ResidentBridgeModels | None = None,
) -> dict[str, Any]:
    # Mixed image/text prefill normally uses the prefill-capable staged decoder:
    # decode IR plus prefill-sized activations.  That gives one model instance
    # for batched bridge prefill followed by safe incremental ck_model_decode.
    # The standalone prefill runtime remains available for diagnostics.
    bridge_runtime_name = str(bridge_runtime or "prefill").strip().lower()
    generation_mode = str(bridge_generation_mode or "mixed-replay").strip().lower().replace("-", "_")
    if generation_mode not in {"incremental_decode", "mixed_replay"}:
        raise ValueError(f"unsupported bridge_generation_mode={bridge_generation_mode!r}")
    if sequential_text and (prefix_tokens or tokens_before or visual_spans is not None or max_tokens):
        raise ValueError("sequential replay requires a single text prompt without generation")
    if sequential_text or bridge_runtime_name in {"decode", "staged", "decode-staged"}:
        model_so = Path(runtime["so_path"])
    else:
        model_so = Path(runtime.get("prefill_so_path") or runtime["so_path"])
    lib = _load_bridge_model(_load_decoder_lib, model_so, runtime, resident)
    if runtime.get("runtime_dir") is not None:
        context_query = getattr(lib, "ck_model_get_context_window", None)
        if context_query is None:
            raise RuntimeError("prebuilt decoder library has no context-window ABI")
        context_query.restype = ctypes.c_int
        loaded_context = int(context_query())
        packaged_context = int(runtime["context_length"])
        if loaded_context != packaged_context:
            raise RuntimeError(
                "prebuilt decoder library context disagrees with packaged layout: "
                f"loaded={loaded_context} packaged={packaged_context}"
            )
    if visual_spans is not None:
        if not visual_spans or tokens_before or prefix_grid or prefix_text_pos:
            raise ValueError("visual spans use a full token sequence and explicit grids")
        if any(len(span) != 3 for span in visual_spans):
            raise ValueError("a visual span requires a token start, width, and height")
        if generation_mode != "incremental_decode" or prefix_decode_policy != "causal_mixed_prefix":
            raise ValueError("visual spans require causal mixed prefill followed by incremental decode")
        if not hasattr(lib, "ck_model_forward_visual_spans"):
            raise ValueError("the generated decoder lacks unified visual-span prefill")
    _configure_gemm_schedule(lib, gemm_schedule)
    _log_progress("decoder: init start")
    memory_evidence = {"before_init": _memory_snapshot()}
    weight_storage = _runtime_weight_storage_evidence(runtime)
    if bool(weight_storage["memory_backed"]) and int(weight_storage["size_bytes"]) >= 1 << 30:
        _log_progress(
            "decoder warning: large weights are memory-backed and count against the cgroup "
            f"size_bytes={weight_storage['size_bytes']} path={weight_storage['resolved_path']}"
        )
    report: dict[str, Any] | None = None
    rc, reused = (resident.initialize(lib, runtime) if resident is not None
                  else (_initialize_bridge_model(lib, runtime), False))
    if rc != 0:
        raise RuntimeError(f"decoder init failed with rc={rc}")
    try:
        memory_evidence["after_init"] = _memory_snapshot()
        _log_progress("decoder: init done")
        if hasattr(lib, "ck_set_strict_parity"):
            lib.ck_set_strict_parity(1 if strict_parity else 0)
        old_bridge_noncausal_env = os.environ.get("CK_BRIDGE_NONCAUSAL_VISUAL_CHUNK")
        old_bridge_visual_start_env = os.environ.get("CK_BRIDGE_VISUAL_START")
        old_bridge_visual_tokens_env = os.environ.get("CK_BRIDGE_VISUAL_TOKENS")
        if str(prefix_decode_policy or "").strip().lower() == "non_causal_visual_chunk":
            os.environ["CK_BRIDGE_NONCAUSAL_VISUAL_CHUNK"] = "1"
            os.environ["CK_BRIDGE_VISUAL_START"] = str(len(tokens_before or []))
            os.environ["CK_BRIDGE_VISUAL_TOKENS"] = str(int(prefix_tokens))
        else:
            os.environ.pop("CK_BRIDGE_NONCAUSAL_VISUAL_CHUNK", None)
            os.environ.pop("CK_BRIDGE_VISUAL_START", None)
            os.environ.pop("CK_BRIDGE_VISUAL_TOKENS", None)
        vocab_size = int(lib.ck_model_get_vocab_size())
        if vocab_size <= 0:
            vocab_size = int(runtime["vocab_size"])
        logits = (ctypes.c_float * vocab_size)()
        before_token_ids = [int(tok) for tok in list(tokens_before or [])]
        after_token_ids = [int(tok) for tok in list(token_ids or [])]
        resolved_prefix_dim = int(prefix_embed_dim or runtime.get("embed_dim", 0) or 0)
        prefix_ptr: ctypes.Array[ctypes.c_float] | None
        if prefix_tokens > 0:
            if resolved_prefix_dim <= 0 and len(prefix_embeddings) % prefix_tokens == 0:
                resolved_prefix_dim = len(prefix_embeddings) // prefix_tokens
            if resolved_prefix_dim <= 0:
                raise RuntimeError("decoder prefix embed_dim must be positive when prefix rows are present")
            expected = prefix_tokens * resolved_prefix_dim
            if len(prefix_embeddings) != expected:
                raise RuntimeError(
                    f"prefix float count mismatch: got={len(prefix_embeddings)} expected={expected} "
                    f"(tokens={prefix_tokens} row_dim={resolved_prefix_dim})"
                )
            # Keep one owned array for the bridge and expose it to ctypes as a
            # zero-copy view.  The previous constructor duplicated the full
            # visual prefix immediately before the decoder's peak allocation.
            prefix_ptr = (ctypes.c_float * len(prefix_embeddings)).from_buffer(prefix_embeddings)
        else:
            prefix_ptr = None
        before_token_arr = (ctypes.c_int32 * len(before_token_ids))(*before_token_ids) if before_token_ids else None
        after_token_arr = (ctypes.c_int32 * len(after_token_ids))(*after_token_ids) if after_token_ids else None
        _log_progress(
            "decoder: forward_mixed start "
            f"prefix_tokens={prefix_tokens} prefix_dim={resolved_prefix_dim} "
            f"prompt_tokens_before={len(before_token_ids)} prompt_tokens_after={len(after_token_ids)} "
            f"grid={prefix_grid} prefix_decode_policy={prefix_decode_policy}"
        )
        old_profile_csv_env = os.environ.get("CK_PROFILE_CSV")
        old_profile_json_env = os.environ.get("CK_PROFILE_JSON")
        profile_summary: dict[str, Any] | None = None
        if profile_csv_path is not None:
            profile_csv_path.parent.mkdir(parents=True, exist_ok=True)
            profile_csv_path.unlink(missing_ok=True)
            os.environ["CK_PROFILE_CSV"] = str(profile_csv_path)
            os.environ.pop("CK_PROFILE_JSON", None)
        forward_t0 = time.perf_counter()
        try:
            if sequential_text:
                rc = _replay_text_ids(lib, after_token_ids, logits)
            elif visual_spans is not None:
                span_values = [value for span in visual_spans for value in span]
                span_array = (ctypes.c_int32 * len(span_values))(*span_values)
                rc = lib.ck_model_forward_visual_spans(
                    after_token_arr, len(after_token_ids), prefix_ptr, prefix_tokens,
                    resolved_prefix_dim, span_array, len(visual_spans), logits,
                )
            elif before_token_ids and hasattr(lib, "ck_model_forward_segments_grid_ex"):
                grid_x, grid_y = prefix_grid if prefix_grid is not None else (0, 0)
                default_text_pos = (
                    len(before_token_ids) + max(int(grid_x), int(grid_y))
                    if prefix_grid is not None
                    else len(before_token_ids) + max(0, int(prefix_tokens))
                )
                resolved_text_pos = int(prefix_text_pos or default_text_pos)
                rc = lib.ck_model_forward_segments_grid_ex(
                    before_token_arr,
                    len(before_token_ids),
                    prefix_ptr,
                    prefix_tokens,
                    resolved_prefix_dim,
                    int(grid_x),
                    int(grid_y),
                    resolved_text_pos,
                    after_token_arr,
                    len(after_token_ids),
                    logits,
                )
            elif hasattr(lib, "ck_model_forward_mixed_grid_ex") and prefix_grid is not None:
                grid_x, grid_y = prefix_grid
                resolved_text_pos = int(prefix_text_pos or max(int(grid_x), int(grid_y), int(prefix_tokens)))
                rc = lib.ck_model_forward_mixed_grid_ex(
                    prefix_ptr,
                    prefix_tokens,
                    resolved_prefix_dim,
                    int(grid_x),
                    int(grid_y),
                    resolved_text_pos,
                    after_token_arr,
                    len(after_token_ids),
                    logits,
                )
            elif hasattr(lib, "ck_model_forward_mixed_ex"):
                rc = lib.ck_model_forward_mixed_ex(prefix_ptr, prefix_tokens, resolved_prefix_dim, after_token_arr, len(after_token_ids), logits)
            else:
                rc = lib.ck_model_forward_mixed(prefix_ptr, prefix_tokens, after_token_arr, len(after_token_ids), logits)
            if rc != 0:
                raise RuntimeError(f"decoder forward_mixed failed with rc={rc}")
            if profile_csv_path is not None:
                if hasattr(lib, "ck_model_profile_dump"):
                    lib.ck_model_profile_dump()
                profile_summary = _summarize_profile_csv(profile_csv_path)
        finally:
            if profile_csv_path is not None:
                if old_profile_csv_env is None:
                    os.environ.pop("CK_PROFILE_CSV", None)
                else:
                    os.environ["CK_PROFILE_CSV"] = old_profile_csv_env
                if old_profile_json_env is None:
                    os.environ.pop("CK_PROFILE_JSON", None)
                else:
                    os.environ["CK_PROFILE_JSON"] = old_profile_json_env
        forward_elapsed = time.perf_counter() - forward_t0
        memory_evidence["after_forward_mixed"] = _memory_snapshot()
        _log_progress(f"decoder: forward_mixed done elapsed={forward_elapsed:.2f}s")
        logits_arr = array("f", logits)
        stop_ids = {int(token_id) for token_id in list(stop_token_ids or [])}
        generated_token_ids: list[int] = []
        teacher_forced_input_ids: list[int] = []
        generation_logit_trace: list[dict[str, Any]] = []
        generation_stop_reason = "disabled"
        generation_stop_token_id = None
        if max_tokens > 0:
            runtime_context_len = int(runtime.get("context_length", 0) or 0)
            prefill_tokens_total = len(after_token_ids)
            if visual_spans is None:
                prefill_tokens_total += len(before_token_ids) + prefix_tokens
            available_generation_budget = max(0, runtime_context_len - prefill_tokens_total) if runtime_context_len > 0 else int(max_tokens)
            effective_max_tokens = min(int(max_tokens), int(available_generation_budget))
            if effective_max_tokens == 0:
                raise RuntimeError(
                    "decoder context has no generation capacity: "
                    f"context={runtime_context_len} prefill_tokens={prefill_tokens_total} "
                    f"requested_generation={int(max_tokens)}"
                )
            if effective_max_tokens < int(max_tokens):
                _log_progress(
                    "decoder: generation clamp "
                    f"requested={int(max_tokens)} effective={int(effective_max_tokens)} "
                    f"context={runtime_context_len} prefill_tokens={prefill_tokens_total}"
                )
            _log_progress(
                "decoder: generation start "
                f"max_tokens={int(effective_max_tokens)} stop_ids={sorted(stop_ids)} "
                f"temp={float(temperature):.3f} sample_top_k={int(sample_top_k)} "
                f"top_p={float(top_p):.3f} min_p={float(min_p):.3f} "
                f"repeat_penalty={float(repeat_penalty):.3f} repeat_last_n={int(repeat_last_n)}"
            )
            gen_t0 = time.perf_counter()
            generation_stop_reason = "max_tokens"
            current_logits: array | ctypes.Array[Any] = logits_arr
            streamed_text = ""
            for step in range(int(effective_max_tokens)):
                if int(generation_trace_top_k) > 0:
                    generation_logit_trace.append({
                        "step": int(step),
                        "top_k": [
                            {"token_id": int(token_id), "logit": float(logit)}
                            for token_id, logit in _topk(
                                array("f", current_logits), int(generation_trace_top_k)
                            )
                        ],
                    })
                banned_ids = stop_ids if len(generated_token_ids) < int(min_response_tokens) else set()
                if forced_generation_token_ids is not None and step < len(forced_generation_token_ids):
                    next_token = int(forced_generation_token_ids[step])
                    teacher_forced_input_ids.append(next_token)
                else:
                    next_token = _sample_next_token(
                        current_logits,
                        temperature=float(temperature),
                        sample_top_k=int(sample_top_k),
                        top_p=float(top_p),
                        min_p=float(min_p),
                        recent_tokens=generated_token_ids,
                        repeat_penalty=float(repeat_penalty),
                        repeat_last_n=int(repeat_last_n),
                        banned_ids=banned_ids,
                    )
                if int(next_token) in stop_ids:
                    generation_stop_reason = "stop_token"
                    generation_stop_token_id = next_token
                    break
                generated_token_ids.append(int(next_token))
                if stream_output:
                    streamed_text = _emit_stream_delta(tokenizer, generated_token_ids, streamed_text)
                if int(generation_progress_every) > 0 and (step + 1) % int(generation_progress_every) == 0:
                    _log_progress(f"decoder: generation progress tokens={len(generated_token_ids)}")
                if step + 1 >= int(effective_max_tokens):
                    break
                if model_so == Path(runtime.get("prefill_so_path") or "") and generation_mode == "mixed_replay":
                    replay_after_ids = after_token_ids + generated_token_ids
                    replay_after_arr = (ctypes.c_int32 * len(replay_after_ids))(*replay_after_ids) if replay_after_ids else None
                    if before_token_ids and hasattr(lib, "ck_model_forward_segments_grid_ex"):
                        grid_x, grid_y = prefix_grid if prefix_grid is not None else (0, 0)
                        default_text_pos = (
                            len(before_token_ids) + max(int(grid_x), int(grid_y))
                            if prefix_grid is not None
                            else len(before_token_ids) + max(0, int(prefix_tokens))
                        )
                        resolved_text_pos = int(prefix_text_pos or default_text_pos)
                        rc = lib.ck_model_forward_segments_grid_ex(
                            before_token_arr,
                            len(before_token_ids),
                            prefix_ptr,
                            prefix_tokens,
                            resolved_prefix_dim,
                            int(grid_x),
                            int(grid_y),
                            resolved_text_pos,
                            replay_after_arr,
                            len(replay_after_ids),
                            logits,
                        )
                    elif hasattr(lib, "ck_model_forward_mixed_grid_ex") and prefix_grid is not None:
                        grid_x, grid_y = prefix_grid
                        resolved_text_pos = int(prefix_text_pos or max(int(grid_x), int(grid_y), int(prefix_tokens)))
                        rc = lib.ck_model_forward_mixed_grid_ex(
                            prefix_ptr,
                            prefix_tokens,
                            resolved_prefix_dim,
                            int(grid_x),
                            int(grid_y),
                            resolved_text_pos,
                            replay_after_arr,
                            len(replay_after_ids),
                            logits,
                        )
                    elif hasattr(lib, "ck_model_forward_mixed_ex"):
                        rc = lib.ck_model_forward_mixed_ex(prefix_ptr, prefix_tokens, resolved_prefix_dim, replay_after_arr, len(replay_after_ids), logits)
                    else:
                        rc = lib.ck_model_forward_mixed(prefix_ptr, prefix_tokens, replay_after_arr, len(replay_after_ids), logits)
                    if rc != 0:
                        raise RuntimeError(f"decoder mixed replay failed with rc={rc} at generated_step={step}")
                else:
                    rc = lib.ck_model_decode(ctypes.c_int32(int(next_token)), logits)
                    if rc != 0:
                        raise RuntimeError(f"decoder decode failed with rc={rc} at generated_step={step}")
                current_logits = logits
            if stream_output and generated_token_ids:
                print("", flush=True)
            generation_elapsed = time.perf_counter() - gen_t0
            _log_progress(
                "decoder: generation done "
                f"elapsed={generation_elapsed:.2f}s generated_tokens={len(generated_token_ids)} "
                f"stop={generation_stop_reason}"
            )
        else:
            generation_elapsed = 0.0
        generated_text = ""
        generated_text_raw = ""
        if tokenizer is not None and generated_token_ids:
            generated_text = str(tokenizer.decode(generated_token_ids, skip_special=True))
            generated_text_raw = str(tokenizer.decode(generated_token_ids, skip_special=False))
        report = {
            "vocab_size": vocab_size,
            "logits": logits_arr,
            "runtime_mode": "decode",
            "generated_token_ids": generated_token_ids,
            "teacher_forced_input_ids": teacher_forced_input_ids,
            "generation_logit_trace": generation_logit_trace,
            "generated_text": generated_text,
            "generated_text_raw": generated_text_raw,
            "generation_stop_reason": generation_stop_reason,
            "generation_stop_token_id": generation_stop_token_id,
            "streamed_output": bool(stream_output and tokenizer is not None and max_tokens > 0),
            "decoder_profile": profile_summary or {},
            "memory": memory_evidence,
            "weight_storage": weight_storage,
            "timings": {
                "model_reused": reused,
                "decoder_forward_mixed_ms": float(forward_elapsed * 1000.0),
                "decoder_generation_ms": float(generation_elapsed * 1000.0),
                "decoder_generated_tokens": int(len(generated_token_ids)),
                "decoder_generation_tok_s": (
                    float(len(generated_token_ids) / generation_elapsed)
                    if generation_elapsed > 0.0 and generated_token_ids
                    else 0.0
                ),
                "decoder_bridge_generation_mode": generation_mode,
            },
        }
        return report
    finally:
        if 'old_bridge_noncausal_env' in locals():
            if old_bridge_noncausal_env is None:
                os.environ.pop("CK_BRIDGE_NONCAUSAL_VISUAL_CHUNK", None)
            else:
                os.environ["CK_BRIDGE_NONCAUSAL_VISUAL_CHUNK"] = old_bridge_noncausal_env
            if old_bridge_visual_start_env is None:
                os.environ.pop("CK_BRIDGE_VISUAL_START", None)
            else:
                os.environ["CK_BRIDGE_VISUAL_START"] = old_bridge_visual_start_env
            if old_bridge_visual_tokens_env is None:
                os.environ.pop("CK_BRIDGE_VISUAL_TOKENS", None)
            else:
                os.environ["CK_BRIDGE_VISUAL_TOKENS"] = old_bridge_visual_tokens_env
        if hasattr(lib, "ck_set_strict_parity"):
            lib.ck_set_strict_parity(0)
        if resident is None:
            lib.ck_model_free()
            _release_python_heap()
            memory_evidence["after_free"] = _memory_snapshot()


def _topk(values: array, k: int) -> list[tuple[int, float]]:
    return heapq.nlargest(k, enumerate(values), key=lambda item: float(item[1]))


def _argmax(values: array | ctypes.Array[Any]) -> int:
    if len(values) <= 0:
        raise ValueError("cannot argmax empty logits")
    best_idx = 0
    best_val = float(values[0])
    for idx in range(1, len(values)):
        cur = float(values[idx])
        if cur > best_val:
            best_idx = idx
            best_val = cur
    return int(best_idx)


def _masked_argmax(values: array | ctypes.Array[Any] | list[float], banned_ids: set[int] | None = None) -> int:
    if len(values) <= 0:
        raise ValueError("cannot argmax empty logits")
    banned = banned_ids or set()
    best_idx = -1
    best_val = float("-inf")
    for idx in range(len(values)):
        if idx in banned:
            continue
        cur = float(values[idx])
        if best_idx < 0 or cur > best_val:
            best_idx = idx
            best_val = cur
    if best_idx >= 0:
        return int(best_idx)
    return _argmax(values)


def _sample_next_token(
    logits: array | ctypes.Array[Any],
    *,
    temperature: float,
    sample_top_k: int,
    top_p: float,
    min_p: float,
    recent_tokens: list[int] | None = None,
    repeat_penalty: float = 1.0,
    repeat_last_n: int = 64,
    banned_ids: set[int] | None = None,
) -> int:
    if len(logits) <= 0:
        raise ValueError("cannot sample empty logits")

    adjusted = [float(v) for v in logits]
    banned = banned_ids or set()

    history = list(recent_tokens or [])
    if repeat_penalty > 1.0 and history:
        if repeat_last_n > 0:
            history = history[-int(repeat_last_n):]
        for token_id in set(int(tok) for tok in history):
            if 0 <= token_id < len(adjusted):
                value = adjusted[token_id]
                adjusted[token_id] = value / repeat_penalty if value > 0.0 else value * repeat_penalty

    if temperature <= 0.0:
        return _masked_argmax(adjusted, banned)

    live_indices = [idx for idx in range(len(adjusted)) if idx not in banned]
    if not live_indices:
        return _argmax(logits)

    max_logit = max(adjusted[idx] for idx in live_indices)
    probs: list[tuple[int, float]] = []
    inv_temp = 1.0 / max(float(temperature), 1.0e-6)
    for idx in live_indices:
        probs.append((idx, math.exp((adjusted[idx] - max_logit) * inv_temp)))
    probs.sort(key=lambda row: row[1], reverse=True)

    if sample_top_k > 0 and sample_top_k < len(probs):
        probs = probs[: int(sample_top_k)]

    if probs and min_p > 0.0:
        threshold = probs[0][1] * float(min_p)
        filtered = [row for row in probs if row[1] >= threshold]
        if filtered:
            probs = filtered

    if probs and 0.0 < top_p < 1.0:
        total = sum(prob for _, prob in probs)
        if total > 0.0:
            nucleus: list[tuple[int, float]] = []
            cumulative = 0.0
            for token_id, prob in probs:
                nucleus.append((token_id, prob))
                cumulative += prob / total
                if cumulative >= top_p:
                    break
            if nucleus:
                probs = nucleus

    total = sum(prob for _, prob in probs)
    if total <= 0.0:
        return _masked_argmax(adjusted, banned)

    draw = random.random() * total
    cumulative = 0.0
    for token_id, prob in probs:
        cumulative += prob
        if cumulative >= draw:
            return int(token_id)
    return int(probs[-1][0])


def _emit_stream_delta(
    tokenizer: GGUFTokenizer | Any | None,
    generated_token_ids: list[int],
    rendered_text: str,
) -> str:
    if tokenizer is None or not generated_token_ids:
        return rendered_text
    current_text = str(tokenizer.decode(generated_token_ids, skip_special=True))
    if not current_text:
        return rendered_text
    if current_text.startswith(rendered_text):
        delta = current_text[len(rendered_text):]
    else:
        delta = current_text
    if delta:
        print(delta, end="", flush=True)
    return current_text


def _lookup_single_token_id(tokenizer: GGUFTokenizer | Any, text: str) -> int:
    value = str(text or "")
    if not value:
        return -1

    token_to_id = getattr(tokenizer, "token_to_id", None)
    if isinstance(token_to_id, dict) and value in token_to_id:
        try:
            return int(token_to_id[value])
        except Exception:
            pass

    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        try:
            vocab = get_vocab()
        except Exception:
            vocab = None
        if isinstance(vocab, dict) and value in vocab:
            try:
                return int(vocab[value])
            except Exception:
                pass

    lookup = getattr(tokenizer, "lookup_token_id", None)
    if callable(lookup):
        try:
            token_id = int(lookup(value))
        except Exception:
            token_id = -1
        if token_id >= 0:
            return token_id
    return -1


def _resolve_stop_token_policy(
    tokenizer: GGUFTokenizer | Any,
    chat_contract: dict[str, Any] | None,
) -> dict[str, Any]:
    stop_ids: set[int] = set()
    stop_markers: list[str] = []

    eos_id = int(getattr(tokenizer, "eos_id", -1) or -1)
    if eos_id >= 0:
        stop_ids.add(eos_id)

    if isinstance(chat_contract, dict):
        for marker in list(chat_contract.get("token_stop_markers") or []):
            marker_text = str(marker or "")
            if not marker_text:
                continue
            token_id = _lookup_single_token_id(tokenizer, marker_text)
            if token_id >= 0:
                stop_ids.add(int(token_id))
                stop_markers.append(marker_text)

    return {
        "eos_id": eos_id,
        "stop_ids": sorted(stop_ids),
        "stop_markers": stop_markers,
    }


def _derive_decoder_context_len(
    prompt_token_count: int,
    prefix_tokens: int,
    requested: int | None = None,
    slack_tokens: int = 16,
    minimum_context: int = 32,
    maximum_context: int | None = None,
) -> int:
    needed = max(1, int(prompt_token_count) + max(0, int(prefix_tokens)))
    required = needed + max(1, int(slack_tokens))
    selected = max(minimum_context, required)
    if requested is not None and int(requested) > 0:
        selected = max(int(requested), required)
    if maximum_context is not None and selected > int(maximum_context):
        raise ValueError(
            "decoder context exceeds the declared limit: "
            f"prompt={prompt_token_count} visual_prefix={prefix_tokens} "
            f"continuation={max(1, int(slack_tokens))} requested={requested} "
            f"required={selected} limit={maximum_context}"
        )
    return selected


def _gguf_declared_context_limit(path: Path) -> int:
    """Read the source model's context contract before allocating a runtime."""
    gguf = convert_gguf_to_bump_v8
    metadata = _read_gguf_metadata(
        path,
        {"general.architecture"},
        wanted_suffixes=(".context_length",),
        strict=True,
    )
    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str) or not architecture:
        raise ValueError("decoder GGUF has no general.architecture")
    gguf.gguf_ck_arch_contract(architecture)
    key = gguf.gguf_ck_metadata_key(architecture, "context_length") or f"{architecture}.context_length"
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"decoder GGUF has no positive declared context length at {key!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Explicit v8 multimodal bridge runner")
    decoder_source = ap.add_mutually_exclusive_group(required=True)
    decoder_source.add_argument("--decoder-gguf", type=Path, help="Decoder GGUF to lower/codegen")
    decoder_source.add_argument(
        "--decoder-runtime",
        type=Path,
        help="Provenance-complete prebuilt decoder runtime directory",
    )
    encoder_source = ap.add_mutually_exclusive_group()
    encoder_source.add_argument("--encoder-gguf", type=Path, default=None, help="Optional vision encoder/mmproj GGUF")
    encoder_source.add_argument(
        "--encoder-runtime",
        type=Path,
        default=None,
        help="Optional provenance-complete prebuilt vision encoder runtime directory",
    )
    ap.add_argument(
        "--encoder-geometry-cache-dir",
        type=Path,
        default=None,
        help=(
            "Recompile a geometry-specific prebuilt encoder layout in this shared cache; "
            "currently used by native-resolution Cohere Compass vision runtimes"
        ),
    )
    ap.add_argument(
        "--composition-circuit",
        default=None,
        help=(
            "Explicit multi-component circuit (for example qwen36vl). When set, chat, bridge, "
            "component, and stitch policy come only from that circuit and are validated fail-closed."
        ),
    )
    ap.add_argument("--workdir", type=Path, required=True, help="Artifact/output directory")
    ap.add_argument("--prompt", type=str, default="Describe the image.", help="Prompt text for decoder tokenization")
    ap.add_argument("--chat-template", choices=_CHAT_TEMPLATE_CHOICES, default="auto")
    ap.add_argument("--no-chat-template", action="store_true")
    ap.add_argument("--allow-raw-prompt", action="store_true", help="Acknowledge raw prompt formatting when chat templates are disabled")
    ap.add_argument("--thinking-mode", choices=["auto", "visible", "suppressed"], default="auto")
    ap.add_argument("--image-mode", choices=["checker", "gradient", "gray"], default="checker", help="Synthetic image generator to use when --image-path is not provided")
    ap.add_argument("--image-path", type=Path, default=None, help="Optional real image path for encoder input; overrides --image-mode")
    ap.add_argument("--image-min-tokens", type=int, default=None, help="Minimum merged visual tokens for smart-resized Qwen3-VL images")
    ap.add_argument("--image-max-tokens", type=int, default=None, help="Maximum merged visual tokens for smart-resized Qwen3-VL images")
    ap.add_argument("--synthetic-prefix-tokens", type=int, default=0, help="Use zero prefix embeddings when a real encoder bridge is unavailable")
    ap.add_argument("--decoder-context-len", type=int, default=None, help="Minimum decoder context length; reserves prompt, visual prefix, and requested generation budget")
    ap.add_argument("--reserve-generation-tokens", type=int, default=0,
                    help="Reserve continuation capacity without generating tokens in this invocation")
    ap.add_argument(
        "--decoder-context-cap",
        type=int,
        default=None,
        help="Deployment context cap; requests above this or the GGUF-declared limit fail before encoder execution or decoder allocation",
    )
    ap.add_argument("--dump-prefix-f32", type=Path, default=None, help="Optional output path for resolved float32 prefix embeddings")
    ap.add_argument("--dump-logits-f32", type=Path, default=None, help="Optional output path for first mixed-prefill logits as float32")
    ap.add_argument("--max-tokens", type=int, default=0, help="Generate up to N tokens after multimodal prefill; 0 reports first-token logits only")
    ap.add_argument("--report-top-k", "--top-k", dest="report_top_k", type=int, default=8, help="How many top logits to report in bridge_report.json")
    ap.add_argument("--print-json-report", action="store_true", help="Print the full bridge_report.json payload to stdout instead of concise operator output")
    ap.add_argument("--generation-progress-every", type=int, default=0, help="Emit generation heartbeat every N tokens; 0 disables periodic progress logs")
    ap.add_argument("--no-stream-output", action="store_true", help="Disable live text streaming during generation and print only the final response")
    ap.add_argument("--strict-parity", action="store_true", help="Enable strict/reference parity paths in bridge decoder kernels")
    ap.add_argument("--profile-decoder", action="store_true", help="Compile decoder with CK_PROFILE and include mixed-prefill per-op timings")
    ap.add_argument("--profile-encoder", action="store_true", help="Compile encoder with CK_PROFILE and include encoder per-op timings")
    ap.add_argument(
        "--gemm-schedule",
        choices=["auto", "static", "dynamic"],
        default="auto",
        help="Independent GEMM tile scheduling policy (default: auto/dynamic)",
    )
    ap.add_argument("--bridge-runtime", choices=["prefill", "decode-staged"], default=None, help="Override template multimodal bridge runtime; decode-staged enables incremental generation after mixed prefill")
    ap.add_argument(
        "--bridge-generation-mode",
        choices=["incremental-decode", "mixed-replay"],
        default=None,
        help="Override template multimodal bridge generation policy after mixed visual/text prefill",
    )
    ap.add_argument("--temperature", type=float, default=0.0, help="Decode temperature; 0 keeps greedy generation")
    ap.add_argument("--sample-top-k", type=int, default=40, help="Top-k sampling cutoff used during bridge generation")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p used during bridge generation")
    ap.add_argument("--min-p", type=float, default=0.0, help="Relative min-p floor used during bridge generation")
    ap.add_argument("--repeat-penalty", type=float, default=1.0, help="Penalty applied to recently generated tokens")
    ap.add_argument("--repeat-last-n", type=int, default=64, help="How many recent tokens the repetition penalty should inspect")
    ap.add_argument(
        "--vision-activation-pref",
        action="append",
        default=[],
        help="Optional vision encoder activation override(s) in op=dtype form, e.g. out_proj=q8",
    )
    args = ap.parse_args(argv)
    if args.reserve_generation_tokens < 0:
        ap.error("--reserve-generation-tokens must be nonnegative")
    if args.decoder_context_cap is not None and args.decoder_context_cap <= 0:
        ap.error("--decoder-context-cap must be positive")
    prebuilt_decoder_contract = (
        _load_prebuilt_decoder_runtime(args.decoder_runtime)
        if args.decoder_runtime is not None
        else None
    )
    model_context_limit = (
        _gguf_declared_context_limit(args.decoder_gguf.resolve())
        if args.decoder_gguf is not None
        else prebuilt_decoder_contract["model_context_limit"]
    )
    compiled_runtime_limit = (
        prebuilt_decoder_contract["context_length"]
        if prebuilt_decoder_contract is not None
        else None
    )
    context_limits = [
        limit for limit in (model_context_limit, compiled_runtime_limit, args.decoder_context_cap)
        if limit is not None
    ]
    decoder_context_cap = min(context_limits) if context_limits else None

    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    encoder_dir = workdir / "encoder"
    decoder_dir = workdir / "decoder"
    vision_activation_overrides = _parse_activation_preference_overrides(args.vision_activation_pref)
    if args.encoder_runtime is not None and vision_activation_overrides:
        ap.error("--vision-activation-pref cannot modify a prebuilt --encoder-runtime")
    if args.encoder_runtime is not None and args.profile_encoder:
        ap.error("--profile-encoder requires --encoder-gguf so a profile runtime can be compiled")
    if args.decoder_runtime is not None and args.profile_decoder:
        ap.error("--profile-decoder requires --decoder-gguf so a profile runtime can be compiled")

    _log_progress(f"start workdir={workdir}")
    has_encoder = bool(args.encoder_gguf is not None or args.encoder_runtime is not None)
    _ensure_engine_lib(openmp=has_encoder)
    _log_progress(f"engine ready openmp={'on' if has_encoder else 'off'}")

    if args.decoder_runtime is not None:
        tokenizer = _load_prebuilt_decoder_tokenizer(args.decoder_runtime)
    else:
        tokenizer = GGUFTokenizer.from_gguf(str(args.decoder_gguf.resolve()))
    chat_template_mode = "none" if args.no_chat_template else args.chat_template
    composition_circuit = _load_explicit_composition_circuit(args.composition_circuit)
    if composition_circuit is None:
        composition_circuit = _infer_prebuilt_composition_circuit(
            encoder_runtime=args.encoder_runtime,
            decoder_runtime=args.decoder_runtime,
        )
        if composition_circuit is not None:
            _log_progress(
                "composition circuit auto-resolved "
                f"name={composition_circuit.get('name')}"
            )
    _validate_composition_encoder_source(
        composition_circuit,
        encoder_gguf=args.encoder_gguf,
        encoder_runtime=args.encoder_runtime,
        synthetic_prefix_tokens=args.synthetic_prefix_tokens,
    )
    if composition_circuit is not None:
        chat_contract = _composition_exported_contract(composition_circuit, "chat_contract")
        bridge_contract = _composition_bridge_contract(composition_circuit)
        chat_contract["image_begin_marker"] = str(bridge_contract["image_begin_marker"])
        chat_contract["image_end_marker"] = str(bridge_contract["image_end_marker"])
        markers = list(chat_contract.get("template_markers") or [])
        for marker in (chat_contract["image_begin_marker"], chat_contract["image_end_marker"]):
            if marker not in markers:
                markers.append(marker)
        chat_contract["template_markers"] = markers
        chat_template_mode = str(composition_circuit.get("name") or args.composition_circuit)
    else:
        if args.decoder_runtime is not None:
            runtime_manifest = _json_read(
                args.decoder_runtime.resolve() / "weights_manifest.json"
            )
            runtime_template = (
                runtime_manifest.get("template")
                if isinstance(runtime_manifest, dict)
                and isinstance(runtime_manifest.get("template"), dict)
                else {}
            )
            runtime_contract = (
                runtime_template.get("contract")
                if isinstance(runtime_template.get("contract"), dict)
                else {}
            )
            chat_contract = copy.deepcopy(runtime_contract.get("chat_contract"))
            bridge_contract = copy.deepcopy(
                runtime_contract.get("multimodal_bridge_contract")
                or runtime_contract.get("multimodal_bridge")
                or {}
            )
        else:
            chat_contract = _resolve_decoder_chat_contract(
                args.decoder_gguf.resolve(),
                chat_template_mode=chat_template_mode,
            )
            bridge_contract = _resolve_decoder_bridge_contract(
                args.decoder_gguf.resolve(),
                chat_template_mode=chat_template_mode,
            )
    resolved_bridge_runtime, resolved_bridge_generation_mode = _resolve_bridge_execution_policy(
        bridge_contract,
        args.bridge_runtime,
        args.bridge_generation_mode,
    )
    include_image_chunks = bool(has_encoder or int(args.synthetic_prefix_tokens) > 0)
    prompt_segments = _format_multimodal_prompt_segments(
        args.prompt,
        chat_contract,
        include_image=include_image_chunks,
        thinking_mode=args.thinking_mode,
    )
    formatted_prompt = str(prompt_segments["formatted_prompt"])
    prompt_before_text = str(prompt_segments["before_text"])
    prompt_after_text = str(prompt_segments["after_text"])
    add_bos = bool((chat_contract or {}).get("add_bos_token", True))
    before_add_bos = add_bos and not _segment_text_has_bos_prefix(prompt_before_text)
    prompt_prefix_token_ids = _encode_prompt_segment(
        tokenizer,
        prompt_before_text,
        add_bos=bool(before_add_bos),
    ) if prompt_before_text else []
    after_add_bos = add_bos and not bool(prompt_prefix_token_ids or prompt_segments["uses_image_chunks"])
    if after_add_bos and _segment_text_has_bos_prefix(prompt_after_text):
        after_add_bos = False
    token_ids = _encode_prompt_segment(
        tokenizer,
        prompt_after_text,
        add_bos=bool(after_add_bos),
    ) if prompt_after_text else []
    total_text_prompt_tokens = len(prompt_prefix_token_ids) + len(token_ids)
    contract_name = str((chat_contract or {}).get("name") or "none")
    _log_progress(
        "tokenizer ready "
        f"prompt_tokens_before={len(prompt_prefix_token_ids)} prompt_tokens_after={len(token_ids)} "
        f"chat_template={chat_template_mode} contract={contract_name}"
    )

    prefix_source = "none"
    prefix_tokens = 0
    prefix_embeddings = array("f")
    prefix_grid: tuple[int, int] | None = None
    prefix_text_pos: int | None = None
    prefix_position_policy = str(bridge_contract.get("position_policy") or "linear").strip().lower() or "linear"
    prefix_decode_policy = str(bridge_contract.get("decode_policy") or "causal_mixed_prefix").strip().lower() or "causal_mixed_prefix"
    encoder_report: dict[str, Any] | None = None
    encoder_runtime: dict[str, Any] | None = None
    dim_mismatch: dict[str, int] | None = None
    timing_t0 = time.perf_counter()
    timings: dict[str, float | int] = {
        "prompt_tokens_before": int(len(prompt_prefix_token_ids)),
        "prompt_tokens_after": int(len(token_ids)),
        "text_prompt_tokens": int(total_text_prompt_tokens),
    }

    encoder_runtime: dict[str, Any] | None = None
    if args.encoder_runtime is not None:
        _log_progress(f"encoder runtime load start dir={args.encoder_runtime.resolve()}")
        encoder_prep_t0 = time.perf_counter()
        if args.encoder_geometry_cache_dir is not None:
            if args.image_path is None:
                ap.error("--encoder-geometry-cache-dir requires --image-path")
            encoder_runtime = _prepare_prebuilt_encoder_geometry_runtime(
                args.encoder_runtime,
                args.encoder_geometry_cache_dir,
                args.image_path.resolve(),
            )
        else:
            encoder_runtime = _load_prebuilt_encoder_runtime(args.encoder_runtime)
        encoder_prepare_elapsed = time.perf_counter() - encoder_prep_t0
        timings["encoder_prepare_ms"] = encoder_prepare_elapsed * 1000.0
        _log_progress(f"encoder runtime load done elapsed={encoder_prepare_elapsed:.2f}s")
    elif args.encoder_gguf is not None:
        _log_progress(f"encoder runtime prepare start gguf={args.encoder_gguf.resolve()}")
        encoder_prep_t0 = time.perf_counter()
        encoder_runtime = _prepare_encoder_runtime(
            args.encoder_gguf.resolve(),
            encoder_dir,
            image_path=args.image_path.resolve() if args.image_path is not None else None,
            activation_overrides=vision_activation_overrides,
            image_min_tokens=args.image_min_tokens,
            image_max_tokens=args.image_max_tokens,
            profile=bool(args.profile_encoder),
        )
        encoder_prepare_elapsed = time.perf_counter() - encoder_prep_t0
        timings["encoder_prepare_ms"] = encoder_prepare_elapsed * 1000.0
        _log_progress(f"encoder runtime prepare done elapsed={encoder_prepare_elapsed:.2f}s")

    planned_prefix_tokens = max(
        _planned_encoder_prefix_tokens(encoder_runtime) if encoder_runtime is not None else 0,
        max(0, int(args.synthetic_prefix_tokens)),
    )
    planned_decoder_context = _derive_decoder_context_len(
        prompt_token_count=total_text_prompt_tokens,
        prefix_tokens=planned_prefix_tokens,
        requested=args.decoder_context_len,
        slack_tokens=max(16, int(args.max_tokens or 0), args.reserve_generation_tokens),
        maximum_context=decoder_context_cap,
    )
    preflight_decoder_runtime: dict[str, Any] | None = None
    if encoder_runtime is not None and args.decoder_runtime is not None:
        _log_progress(
            "decoder context preflight "
            f"runtime={args.decoder_runtime.resolve()} "
            f"required={planned_decoder_context} prefix_budget={planned_prefix_tokens}"
        )
        preflight_decoder_runtime = _load_prebuilt_decoder_runtime(
            args.decoder_runtime,
            required_context=planned_decoder_context,
        )

    if encoder_runtime is not None:
        _log_progress("encoder execution start")
        encoder_exec_t0 = time.perf_counter()
        encoder_profile_csv_path = (encoder_dir / "encoder_profile_current.csv") if bool(args.profile_encoder) else None
        encoder_report = _run_encoder(
            encoder_runtime,
            args.image_mode,
            image_path=args.image_path.resolve() if args.image_path is not None else None,
            profile_csv_path=encoder_profile_csv_path,
            gemm_schedule=args.gemm_schedule,
        )
        timings["encoder_execute_ms"] = (time.perf_counter() - encoder_exec_t0) * 1000.0
        _log_progress(
            "encoder execution done "
            f"prefix_tokens={int(encoder_report['prefix_tokens'])} embed_dim={int(encoder_report['embed_dim'])}"
        )

    decoder_prefix_budget = max(
        int(encoder_report["prefix_tokens"]) if encoder_report is not None else 0,
        max(0, int(args.synthetic_prefix_tokens)),
    )
    decoder_context_len = _derive_decoder_context_len(
        prompt_token_count=total_text_prompt_tokens,
        prefix_tokens=decoder_prefix_budget,
        requested=args.decoder_context_len,
        slack_tokens=max(16, int(args.max_tokens or 0), args.reserve_generation_tokens),
        maximum_context=decoder_context_cap,
    )
    decoder_source_label = (
        f"runtime={args.decoder_runtime.resolve()}"
        if args.decoder_runtime is not None
        else f"gguf={args.decoder_gguf.resolve()}"
    )
    _log_progress(
        "decoder runtime prepare start "
        f"{decoder_source_label} context={decoder_context_len} prefix_budget={decoder_prefix_budget}"
    )
    decoder_prep_t0 = time.perf_counter()
    decoder_runtime_overrides = {"multimodal_bridge_contract": bridge_contract}
    if composition_circuit is not None:
        declared_decoder_config = bridge_contract.get("decoder_runtime_config")
        if declared_decoder_config is not None:
            if not isinstance(declared_decoder_config, dict):
                raise RuntimeError(
                    "composition decoder_runtime_config must be an object"
                )
            decoder_runtime_overrides.update(declared_decoder_config)
    if args.decoder_runtime is not None:
        if (
            preflight_decoder_runtime is not None
            and int(preflight_decoder_runtime.get("context_length", 0) or 0)
            >= decoder_context_len
        ):
            decoder_runtime = preflight_decoder_runtime
        else:
            decoder_runtime = _load_prebuilt_decoder_runtime(
                args.decoder_runtime,
                required_context=decoder_context_len,
            )
    else:
        decoder_runtime = _prepare_decoder_runtime(
            args.decoder_gguf.resolve(),
            decoder_dir,
            context_override=decoder_context_len,
            profile=bool(args.profile_decoder),
            runtime_config_overrides=(
                decoder_runtime_overrides if composition_circuit is not None else None
            ),
        )
    decoder_prepare_elapsed = time.perf_counter() - decoder_prep_t0
    timings["decoder_prepare_ms"] = decoder_prepare_elapsed * 1000.0
    _log_progress(f"decoder runtime prepare done elapsed={decoder_prepare_elapsed:.2f}s")
    if args.encoder_runtime is not None and encoder_runtime is not None:
        # A BF16 prebuilt encoder can require a superset engine (oneDNN/MKL and
        # exact storage-boundary providers).  Both generated objects share the
        # canonical engine SONAME, so select that superset engine explicitly
        # for the decoder as well.  The adjacent copy keeps standalone native
        # replay byte-identical to the in-process bridge.
        canonical_engine = _select_prebuilt_encoder_engine(encoder_runtime, decoder_runtime)
        _log_progress(f"decoder runtime selected prebuilt encoder engine={canonical_engine}")

    composition_evidence: dict[str, Any] | None = None
    if composition_circuit is not None:
        if encoder_runtime is None:
            if args.synthetic_prefix_tokens <= 0:
                raise RuntimeError("explicit multimodal composition did not produce an encoder runtime")
            composition_evidence = {
                "name": str(composition_circuit.get("name") or ""),
                "synthetic_prefix_diagnostic": True,
                "encoder_runtime_validated": False,
            }
        else:
            encoder_layout = _load_layout(Path(encoder_runtime["layout_path"]))
            decoder_layout = _load_layout(Path(decoder_runtime["decode_layout_path"]))
            composition_evidence = _validate_composition_runtime(
                composition_circuit,
                encoder_config=dict(encoder_layout.get("config", {}) or {}),
                decoder_config=dict(decoder_layout.get("config", {}) or {}),
            )

    prefix_embed_dim = int(decoder_runtime["embed_dim"])
    if encoder_report is not None:
        encoder_embed_dim = int(encoder_report["embed_dim"])
        decoder_input_embed_dim = int(decoder_runtime.get("input_embed_dim", decoder_runtime["embed_dim"]))
        if encoder_embed_dim in {int(decoder_runtime["embed_dim"]), decoder_input_embed_dim}:
            prefix_source = "encoder"
            prefix_tokens = int(encoder_report["prefix_tokens"])
            prefix_embeddings = encoder_report["embeddings"]
            prefix_embed_dim = encoder_embed_dim
            grid_x = int(encoder_report.get("prefix_grid_x", 0) or 0)
            grid_y = int(encoder_report.get("prefix_grid_y", 0) or 0)
            if grid_x > 0 and grid_y > 0:
                composition_owned = composition_circuit is not None
                policy = _resolved_encoder_prefix_policy(
                    encoder_report,
                    "prefix_position_policy",
                    prefix_position_policy,
                    composition_owned=composition_owned,
                )
                prefix_position_policy = policy
                prefix_decode_policy = _resolved_encoder_prefix_policy(
                    encoder_report,
                    "prefix_decode_policy",
                    prefix_decode_policy,
                    composition_owned=composition_owned,
                )
                if policy == "mrope_2d":
                    prefix_grid = (grid_x, grid_y)
                default_local_text_pos = _local_prefix_text_pos_for_policy(
                    policy,
                    prefix_tokens,
                    grid_x,
                    grid_y,
                )
                local_prefix_text_pos = default_local_text_pos
                if not composition_owned:
                    local_prefix_text_pos = int(
                        encoder_report.get("prefix_text_pos", default_local_text_pos)
                        or default_local_text_pos
                    )
                prefix_text_pos = len(prompt_prefix_token_ids) + local_prefix_text_pos
        else:
            dim_mismatch = {
                "encoder_embed_dim": encoder_embed_dim,
                "decoder_embed_dim": int(decoder_runtime["embed_dim"]),
                "decoder_input_embed_dim": decoder_input_embed_dim,
            }

    if prefix_source != "encoder" and args.synthetic_prefix_tokens > 0:
        prefix_source = "synthetic_zero"
        prefix_tokens = args.synthetic_prefix_tokens
        prefix_embed_dim = int(decoder_runtime.get("input_embed_dim", decoder_runtime["embed_dim"]) or decoder_runtime["embed_dim"])
        prefix_embeddings = array("f", [0.0] * (prefix_tokens * prefix_embed_dim))
        side = int(math.isqrt(int(prefix_tokens)))
        if prefix_tokens > 0 and side > 0 and side * side == int(prefix_tokens):
            if prefix_position_policy == "mrope_2d":
                prefix_grid = (side, side)
            local_prefix_text_pos = _local_prefix_text_pos_for_policy(
                prefix_position_policy,
                prefix_tokens,
                side,
                side,
            )
            prefix_text_pos = len(prompt_prefix_token_ids) + local_prefix_text_pos

    if prefix_source == "none":
        raise SystemExit(
            "No usable prefix source: encoder/decode dims do not match and no --synthetic-prefix-tokens was provided"
        )
    _log_progress(
        f"bridge ready prefix_source={prefix_source} prefix_tokens={prefix_tokens} prefix_dim={prefix_embed_dim}"
    )
    stop_policy = _resolve_stop_token_policy(tokenizer, chat_contract)
    min_response_tokens = max(0, int((chat_contract or {}).get("min_response_tokens", 0) or 0))

    dumped_prefix_path: str | None = None
    if args.dump_prefix_f32 is not None:
        dump_path = args.dump_prefix_f32.resolve()
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_bytes(prefix_embeddings.tobytes())
        dumped_prefix_path = str(dump_path)

    decoder_report = _run_decoder(
        decoder_runtime,
        prefix_embeddings,
        prefix_tokens,
        token_ids,
        tokens_before=prompt_prefix_token_ids,
        prefix_embed_dim=prefix_embed_dim,
        prefix_grid=prefix_grid,
        prefix_text_pos=prefix_text_pos,
        prefix_decode_policy=prefix_decode_policy,
        bridge_runtime=resolved_bridge_runtime,
        bridge_generation_mode=resolved_bridge_generation_mode,
        strict_parity=bool(args.strict_parity),
        gemm_schedule=args.gemm_schedule,
        tokenizer=tokenizer,
        stop_token_ids=list(stop_policy["stop_ids"]),
        max_tokens=max(0, int(args.max_tokens)),
        temperature=float(args.temperature),
        sample_top_k=int(args.sample_top_k),
        top_p=float(args.top_p),
        min_p=float(args.min_p),
        repeat_penalty=float(args.repeat_penalty),
        repeat_last_n=int(args.repeat_last_n),
        min_response_tokens=min_response_tokens,
        stream_output=bool(args.max_tokens) and not bool(args.no_stream_output),
        generation_progress_every=int(args.generation_progress_every),
        profile_csv_path=(decoder_dir / "decoder_mixed_prefill_profile.csv") if bool(args.profile_decoder) else None,
    )
    if args.dump_logits_f32 is not None:
        args.dump_logits_f32.parent.mkdir(parents=True, exist_ok=True)
        with args.dump_logits_f32.open("wb") as f:
            decoder_report["logits"].tofile(f)
    decoder_timings = decoder_report.get("timings")
    if isinstance(decoder_timings, dict):
        timings.update({str(k): v for k, v in decoder_timings.items()})
    timings["prefix_tokens"] = int(prefix_tokens)
    timings["total_prefill_tokens"] = int(len(prompt_prefix_token_ids) + prefix_tokens + len(token_ids))
    timings["runner_total_ms"] = (time.perf_counter() - timing_t0) * 1000.0
    _log_progress("report assembly start")
    top = _topk(decoder_report["logits"], max(1, args.report_top_k))
    top_tokens = [
        {
            "token_id": int(tok_id),
            "logit": float(logit),
            "token_text": tokenizer.decode([int(tok_id)], skip_special=False),
        }
        for tok_id, logit in top
    ]

    report = {
        "status": "ok",
        "prefix_source": prefix_source,
        "prompt": args.prompt,
        "formatted_prompt": formatted_prompt,
        "chat_template_mode": chat_template_mode,
        "chat_contract_name": None if chat_contract is None else str(chat_contract.get("name") or ""),
        "eos_token_id": int(stop_policy["eos_id"]),
        "stop_token_ids": [int(tok) for tok in stop_policy["stop_ids"]],
        "stop_token_markers": [str(marker) for marker in stop_policy["stop_markers"]],
        "prompt_token_count": total_text_prompt_tokens,
        "prompt_tokens": [int(tok) for tok in (prompt_prefix_token_ids + token_ids)],
        "prompt_tokens_before_image": [int(tok) for tok in prompt_prefix_token_ids],
        "prompt_tokens_after_image": [int(tok) for tok in token_ids],
        "multimodal_prompt_segmented": bool(prompt_segments["uses_image_chunks"]),
        "decoder_embed_dim": int(decoder_runtime["embed_dim"]),
        "decoder_input_embed_dim": int(decoder_runtime.get("input_embed_dim", decoder_runtime["embed_dim"])),
        "decoder_context_len": int(decoder_context_len),
        "decoder_context_budget": {
            "requested_minimum": args.decoder_context_len,
            "reserved_generation_tokens": args.reserve_generation_tokens,
            "model_limit": model_context_limit,
            "compiled_runtime_limit": compiled_runtime_limit,
            "deployment_cap": args.decoder_context_cap,
            "planned_prefix_tokens": planned_prefix_tokens,
            "planned_context": planned_decoder_context,
            "effective_context": decoder_context_len,
        },
        "prefix_tokens": prefix_tokens,
        "prefix_embed_dim": int(prefix_embed_dim),
        "prefix_grid_x": None if prefix_grid is None else int(prefix_grid[0]),
        "prefix_grid_y": None if prefix_grid is None else int(prefix_grid[1]),
        "prefix_text_pos": None if prefix_text_pos is None else int(prefix_text_pos),
        "prefix_decode_policy": str(prefix_decode_policy),
        "bridge_runtime": resolved_bridge_runtime,
        "bridge_generation_mode": resolved_bridge_generation_mode,
        "bridge_contract": dict(bridge_contract),
        "composition_circuit": composition_evidence,
        "bridge_runtime_policy": resolved_bridge_runtime,
        "decoder_profile": decoder_report.get("decoder_profile") or {},
        "memory": {
            "encoder": dict(encoder_report.get("memory", {}) or {}) if encoder_report is not None else {},
            "decoder": dict(decoder_report.get("memory", {}) or {}),
        },
        "weight_storage": {
            "encoder": dict(encoder_report.get("weight_storage", {}) or {}) if encoder_report is not None else {},
            "decoder": dict(decoder_report.get("weight_storage", {}) or {}),
        },
        "prefix_dump_path": dumped_prefix_path,
        "prefix_dump_sha256": _sha256_path(Path(dumped_prefix_path)) if dumped_prefix_path else None,
        "total_prefill_tokens": len(prompt_prefix_token_ids) + prefix_tokens + len(token_ids),
        "decoder_runtime": {
            "source": "prebuilt" if args.decoder_runtime is not None else "gguf",
            "gguf": None if args.decoder_gguf is None else str(args.decoder_gguf.resolve()),
            "workdir": str(
                args.decoder_runtime.resolve()
                if args.decoder_runtime is not None
                else decoder_dir
            ),
            "so_path": str(decoder_runtime["so_path"]),
            "c_path": str(decoder_runtime["c_path"]),
        },
        "encoder_runtime": (
            {
                "source": "prebuilt",
                "gguf": None,
                "workdir": str(args.encoder_runtime.resolve()),
                "so_path": str(encoder_runtime["so_path"]),
            }
            if args.encoder_runtime is not None and encoder_runtime is not None
            else (
                {
                    "source": "gguf",
                    "gguf": str(args.encoder_gguf.resolve()),
                    "workdir": str(encoder_dir),
                    "so_path": str(encoder_runtime["so_path"]),
                }
                if args.encoder_gguf is not None and encoder_runtime is not None
                else None
            )
        ),
        "encoder_report": {
            "embed_dim": int(encoder_report["embed_dim"]),
            "prefix_tokens": int(encoder_report["prefix_tokens"]),
            "bridge_activation": str(encoder_report["bridge_activation"]),
            "bridge_reason": str(encoder_report["bridge_reason"]),
            "image_source": str(encoder_report["image_source"]),
            "image_mode": None if encoder_report["image_mode"] is None else str(encoder_report["image_mode"]),
            "image_path": encoder_report["image_path"],
            "model_library_sha256": encoder_report.get("model_library_sha256"),
            "image_sha256": encoder_report.get("image_sha256"),
            "decoded_rgb8_sha256": encoder_report.get("decoded_rgb8_sha256"),
            "source_image_size": encoder_report["source_image_size"],
            "preprocess": str(encoder_report["preprocess"]),
            "image_size": int(
                encoder_report.get(
                    "image_size",
                    max(
                        int(encoder_report.get("image_height", 0) or 0),
                        int(encoder_report.get("image_width", 0) or 0),
                    ),
                )
                or 0
            ),
            "image_height": int(encoder_report.get("image_height", 0) or 0),
            "image_width": int(encoder_report.get("image_width", 0) or 0),
            "prefix_grid_x": int(encoder_report.get("prefix_grid_x", 0) or 0),
            "prefix_grid_y": int(encoder_report.get("prefix_grid_y", 0) or 0),
            "prefix_text_pos": int(encoder_report.get("prefix_text_pos", 0) or 0),
            "prefix_position_policy": str(encoder_report.get("prefix_position_policy", "") or ""),
            "prefix_decode_policy": str(encoder_report.get("prefix_decode_policy", "") or ""),
            "activation_preference_overrides": dict(vision_activation_overrides),
            "timings": dict(encoder_report.get("timings", {}) or {}),
            "memory": dict(encoder_report.get("memory", {}) or {}),
            "weight_storage": dict(encoder_report.get("weight_storage", {}) or {}),
            "profile": _summarize_profile_csv(Path(str(encoder_report.get("profile_csv_path"))))
            if encoder_report.get("profile_csv_path") else {},
        } if encoder_report is not None else None,
        "dim_mismatch": dim_mismatch,
        "logits_dump_path": str(args.dump_logits_f32.resolve()) if args.dump_logits_f32 is not None else None,
        "top_logits": top_tokens,
        "generated_token_ids": [int(tok) for tok in decoder_report.get("generated_token_ids", [])],
        "generated_token_count": int(len(decoder_report.get("generated_token_ids", []) or [])),
        "generated_text": str(decoder_report.get("generated_text") or ""),
        "generated_text_raw": str(decoder_report.get("generated_text_raw") or ""),
        "generation_stop_token_id": decoder_report.get("generation_stop_token_id"),
        "generation_stop_reason": str(decoder_report.get("generation_stop_reason") or "disabled"),
        "timings": {
            str(k): (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else str(v))
            for k, v in timings.items()
        },
        "generation_config": {
            "temperature": float(args.temperature),
            "sample_top_k": int(args.sample_top_k),
            "top_p": float(args.top_p),
            "min_p": float(args.min_p),
            "repeat_penalty": float(args.repeat_penalty),
            "repeat_last_n": int(args.repeat_last_n),
            "min_response_tokens": int(min_response_tokens),
        },
        "notes": [
            "This runner keeps the encoder->decoder bridge in orchestration instead of baking a multimodal special-case into templates.",
            "Synthetic-prefix mode only validates the decoder bridge seam; it is not a substitute for real multimodal parity.",
            "Real-image mode follows the Qwen3-VL smart-resize contract and replays explicit merged-grid positions into the decoder bridge.",
        ],
    }
    report_path = workdir / "bridge_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    full_network_graph = _build_full_network_graph(
        workdir=workdir,
        bridge_report=report,
        encoder_dir=(
            args.encoder_runtime.resolve()
            if args.encoder_runtime is not None
            else encoder_dir
        ),
        decoder_dir=(
            args.decoder_runtime.resolve()
            if args.decoder_runtime is not None
            else decoder_dir
        ),
    )
    full_network_path = workdir / "full_network_graph.json"
    _json_write(full_network_path, full_network_graph)
    _log_progress(f"done report={report_path}")
    if args.print_json_report:
        print(
            json.dumps(
                {
                    **report,
                    "full_network_graph": str(full_network_path),
                },
                indent=2,
            )
        )
    else:
        generated_text = str(report.get("generated_text") or "").strip()
        streamed_output = bool(decoder_report.get("streamed_output"))
        if generated_text and not streamed_output:
            print(generated_text)
        else:
            print(
                json.dumps(
                    {
                        "status": report["status"],
                        "top_logits": report["top_logits"],
                        "report_path": str(report_path),
                        "full_network_graph": str(full_network_path),
                    },
                    indent=2,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
