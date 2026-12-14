"""Circuit hydration, branches, stitching and shape calculations."""

import ast
import copy
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from strict_json_v8 import load_unique_json
from runtime_extent_contract_v8 import SIZE_MAX
from template_operation_normalization_v8 import _extract_template_ops, _normalize_template_op_items, _template_item_is_active

from .configuration import (
    BuildDiagnosticError,
    V8_ROOT,
    _apply_circuit_runtime_defaults,
    _contract_selector_matches,
    _dtype_size_bytes,
    _load_builtin_template_doc,
    _merge_template_defaults,
    _raise_on_forbidden_template_metadata,
    _resolve_kv_cache_dtype,
    _template_block_def,
    _template_sequence,
    _validate_declared_activation_slots,
    _validate_segmented_prefill_contract,
)
from .dataflow import OP_DATAFLOW
from .kernel_maps import (
    PRE_NORM_OP_NAMES,
    RESIDUAL_SOURCE_BRANCH_STARTERS,
    WEIGHT_PATTERNS,
    _dedupe_preserve_order,
    _resolve_config_layer_kind,
)


def _manifest_circuit_name(template_doc: Optional[Dict[str, Any]], cfg: Dict[str, Any]) -> str:
    """Prefer the declared circuit. Older manifests store its lookup name in config."""
    if template_doc is not None:
        name = str(template_doc.get("name", "") or "").strip().lower()
        if name:
            return name
    return str(cfg.get("model", "") or "").strip().lower()


def _hydrate_manifest_template(manifest: Dict[str, Any]) -> Dict[str, Any]:
    template_doc = manifest.get("template") if isinstance(manifest.get("template"), dict) else None
    cfg = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    template_name = _manifest_circuit_name(template_doc, cfg)
    built_in = _load_builtin_template_doc(template_name)
    if built_in and isinstance(template_doc, dict):
        manifest["template"] = _merge_template_defaults(built_in, template_doc)
    elif built_in:
        manifest["template"] = copy.deepcopy(built_in)
    if cfg.get("decision_attention") == "block_bidirectional":
        if not cfg.get("decision_readout") or type(cfg.get("decision_slot_capacity")) is not int:
            raise RuntimeError(
                "decision manifest lacks its readout declaration or slot capacity; "
                "reconvert the checkpoint with its readout metadata"
            )
        template = manifest.get("template") or {}
        contracts = template.get("block_bidirectional_contracts")
        if not isinstance(contracts, dict) or cfg.get("decode_kv_cache_dtype") != "bf16":
            raise RuntimeError("block-bidirectional decision prefill requires a circuit contract and BF16 KV cache")
        manifest["template"] = _merge_template_defaults(template, contracts)
        if not cfg.get("decision_readout") or type(cfg.get("decision_slot_capacity")) is not int:
            raise RuntimeError("decision checkpoint lacks a readout kind or slot capacity; reconvert safetensors")
    _validate_segmented_prefill_contract(
        manifest.get("template") if isinstance(manifest.get("template"), dict) else None,
        source=f"manifest:{template_name or '<embedded>'}",
    )
    _raise_on_forbidden_template_metadata(
        manifest.get("template") if isinstance(manifest.get("template"), dict) else None,
        source=f"manifest:{template_name or '<embedded>'}",
    )
    hydrated_config = _apply_circuit_runtime_defaults(
        dict(cfg),
        manifest.get("template") if isinstance(manifest.get("template"), dict) else None,
        source=f"manifest:{template_name or '<embedded>'}",
    )
    _validate_declared_activation_slots(
        manifest.get("template") if isinstance(manifest.get("template"), dict) else None,
        hydrated_config,
        source=f"manifest:{template_name or '<embedded>'}",
    )
    hydrated_template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    hydrated_contract = hydrated_template.get("contract") if isinstance(hydrated_template.get("contract"), dict) else {}
    required_contracts = hydrated_template.get("required_contracts") if isinstance(hydrated_template.get("required_contracts"), dict) else {}
    attention_candidates = []
    for operation, operation_doc in required_contracts.items():
        if not isinstance(operation_doc, dict) or operation_doc.get("op") != "attention":
            continue
        if "attn" not in (operation_doc.get("template_ops") or []):
            continue
        phases = operation_doc.get("phases") if isinstance(operation_doc.get("phases"), dict) else {}
        if "decode" not in phases:
            continue
        if _contract_selector_matches(operation_doc.get("selector"), hydrated_config, str(operation)):
            attention_candidates.append((str(operation), operation_doc))
    if attention_candidates and len(attention_candidates) != 1:
        names = [name for name, _ in attention_candidates]
        raise RuntimeError(
            "HARD CONTRACT FAULT: decoder circuit must resolve exactly one attention contract; "
            f"resolved={names} in manifest:{template_name or '<embedded>'}."
        )
    attention_contract = attention_candidates[0][1] if attention_candidates else {}
    attention_phases = attention_contract.get("phases") if isinstance(attention_contract.get("phases"), dict) else {}
    decode_attention = attention_phases.get("decode") if isinstance(attention_phases.get("decode"), dict) else {}
    decode_requires = decode_attention.get("requires") if isinstance(decode_attention.get("requires"), dict) else {}
    resolved_kv_dtype = str(decode_requires.get("tensor.kv.dtype", "") or "").strip().lower()
    if hydrated_config.get("decode_kv_cache_dtype"):
        _resolve_kv_cache_dtype(hydrated_config)
    if resolved_kv_dtype:
        if resolved_kv_dtype not in {"bf16", "fp16", "fp32"}:
            raise RuntimeError(
                "HARD CONTRACT FAULT: decoder attention tensor.kv.dtype must be bf16, fp16, or fp32; "
                f"got {resolved_kv_dtype!r} in manifest:{template_name or '<embedded>'}."
            )
        hydrated_config["decode_kv_cache_dtype"] = resolved_kv_dtype
    bridge_contract = hydrated_contract.get("multimodal_bridge")
    if isinstance(bridge_contract, dict):
        resolved_bridge = copy.deepcopy(bridge_contract)
        if resolved_bridge.get("providers") is not None:
            resolved_bridge = resolve_stitch_contract_providers(resolved_bridge)
        schedules = resolved_bridge.pop("prefill_schedules", None)
        prefill_attention = (
            attention_phases.get("prefill")
            if isinstance(attention_phases.get("prefill"), dict)
            else {}
        )
        prefill_requires = (
            prefill_attention.get("requires")
            if isinstance(prefill_attention.get("requires"), dict)
            else {}
        )
        batching = str(
            prefill_requires.get("execution.prefill_batching", "") or ""
        ).strip()

        def resolve_prefill_transforms(schedule: Dict[str, Any]) -> None:
            registry = load_kernel_registry()
            for transform_name in ("position_transform", "deepstack_injection"):
                transform = schedule.get(transform_name)
                if transform is None:
                    continue
                if not isinstance(transform, dict):
                    raise RuntimeError(
                        f"HARD CONTRACT FAULT: mixed-prefill {transform_name} must be an object."
                    )
                kernel_id = str(transform.get("kernel_id", "") or "").strip()
                contract_id = str(transform.get("contract_id", "") or "").strip()
                if not kernel_id or not contract_id:
                    raise RuntimeError(
                        f"HARD CONTRACT FAULT: mixed-prefill {transform_name} requires exact "
                        "kernel_id and contract_id."
                    )
                matches = [
                    kernel for kernel in registry.get("kernels", [])
                    if isinstance(kernel, dict) and kernel.get("id") == kernel_id
                ]
                if len(matches) != 1:
                    raise RuntimeError(
                        f"HARD CONTRACT FAULT: mixed-prefill {transform_name} must resolve "
                        f"exactly one kernel; kernel_id={kernel_id!r} matches={len(matches)}."
                    )
                kernel = matches[0]
                capabilities = [
                    capability for capability in kernel.get("numerical_capabilities", [])
                    if isinstance(capability, dict)
                    and capability.get("contract_id") == contract_id
                ]
                if len(capabilities) != 1:
                    raise RuntimeError(
                        f"HARD CONTRACT FAULT: mixed-prefill {transform_name} must resolve "
                        f"exactly one numerical capability; kernel_id={kernel_id!r} "
                        f"contract_id={contract_id!r} matches={len(capabilities)}."
                    )
                function = str(capabilities[0].get("function", "") or "").strip()
                implementation_function = str(
                    (kernel.get("impl") or {}).get("function", "") or ""
                ).strip()
                if not function or function != implementation_function:
                    raise RuntimeError(
                        f"HARD CONTRACT FAULT: mixed-prefill {transform_name} capability and "
                        f"kernel implementation disagree for {kernel_id!r}."
                    )
                transform["resolved_function"] = function

        if schedules is not None:
            if not isinstance(schedules, dict) or not batching or batching not in schedules:
                raise RuntimeError(
                    "HARD CONTRACT FAULT: multimodal bridge cannot resolve the active "
                    f"prefill batching contract {batching!r} in "
                    f"manifest:{template_name or '<embedded>'}."
                )
            resolved_schedule = copy.deepcopy(schedules[batching])
            resolve_prefill_transforms(resolved_schedule)
            resolved_bridge["prefill_schedule"] = resolved_schedule
            resolved_bridge["prefill_batching"] = batching
        elif isinstance(resolved_bridge.get("prefill_schedule"), dict):
            resolve_prefill_transforms(resolved_bridge["prefill_schedule"])
        hydrated_config["multimodal_bridge_contract"] = resolved_bridge
    if "positioned_feature_prefill" in hydrated_contract:
        hydrated_config["positioned_feature_prefill"] = copy.deepcopy(
            hydrated_contract["positioned_feature_prefill"]
        )
    manifest["config"] = hydrated_config
    return manifest


def should_insert_residual_save(
    layer_ops: List[str],
    op_idx: int,
    op_item: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Insert residual_save only when the current norm starts a branch whose later
    residual_add must still see the branch input.

    This keeps the rule graph-driven instead of family-specific:
    - attn_norm -> q/k/v branch should preserve layer input
    - ffn_norm  -> MLP branch should preserve sa_out / ffn_inp
    - post_attention_norm must NOT overwrite the saved residual, because the
      following residual_add still needs the original layer input
    """
    if isinstance(op_item, dict) and op_item.get("auto_residual_save") is False:
        return False
    if op_idx < 0 or op_idx >= len(layer_ops):
        return False
    if layer_ops[op_idx] not in PRE_NORM_OP_NAMES:
        return False
    if op_idx + 1 >= len(layer_ops):
        return False
    if op_idx > 0 and layer_ops[op_idx - 1] == "residual_save":
        return False
    return layer_ops[op_idx + 1] in RESIDUAL_SOURCE_BRANCH_STARTERS


def _body_variants(body_def: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "ops_by_kind" not in body_def:
        return None
    variants = body_def["ops_by_kind"]
    if not isinstance(variants, dict) or not variants:
        raise RuntimeError("HARD CIRCUIT OP FAULT: ops_by_kind requires a nonempty mapping")
    for kind, ops in variants.items():
        if not isinstance(kind, str) or not kind or kind != kind.strip().lower() or not isinstance(ops, list):
            raise RuntimeError(f"HARD CIRCUIT OP FAULT: invalid ops_by_kind entry {kind!r}")
    return variants


def _resolve_body_items_for_layer(
    body_def: Dict[str, Any],
    config: Dict[str, Any],
    layer_idx: int,
    include_inactive: bool = False,
) -> List[Dict[str, Any]]:
    ops_by_kind = _body_variants(body_def)
    if ops_by_kind is None:
        return _normalize_template_op_items(
            body_def.get("ops", []),
            include_inactive=include_inactive,
            config=config,
        )

    # Contract note:
    #   Do not hard-code family-specific graph stitching here.
    #   The template must declare the per-kind body graph explicitly.
    #   The lowerer is only allowed to select the declared variant and then
    #   lower those explicit ops one by one.
    #   This function should not care whether a kind represents dense, MoE,
    #   DeepStack, SSM, or some future block family. It only resolves the
    #   declared operation list for the current layer.
    layer_kind = _resolve_config_layer_kind(
        config,
        layer_idx,
        kind_key=str(body_def.get("kind_config_key", "layer_kinds") or "layer_kinds"),
        interval_key=str(body_def.get("interval_config_key", "") or "") or None,
        periodic_kind=str(body_def.get("periodic_kind", "") or "") or None,
        default_kind=str(body_def.get("default_kind", "") or "").strip().lower(),
    )
    if not layer_kind:
        raise RuntimeError(
            f"Template body with ops_by_kind could not classify layer {layer_idx}. "
            "Declare kind_config_key/layer kinds or interval_config_key/periodic_kind/default_kind in the template."
        )

    ops = ops_by_kind.get(layer_kind)
    if not isinstance(ops, list):
        raise RuntimeError(
            f"Template body missing ops_by_kind['{layer_kind}'] for layer {layer_idx}."
        )
    return _normalize_template_op_items(
        ops,
        include_inactive=include_inactive,
        config=config,
    )


def _resolve_body_ops_for_layer(
    body_def: Dict[str, Any],
    config: Dict[str, Any],
    layer_idx: int,
    include_inactive: bool = False,
) -> List[str]:
    return [
        item["op"]
        for item in _resolve_body_items_for_layer(
            body_def,
            config,
            layer_idx,
            include_inactive=include_inactive,
        )
    ]


def _collect_body_items_for_validation(
    body_def: Any,
    config: Dict[str, Any],
    include_inactive: bool = False,
) -> List[Dict[str, Any]]:
    if not isinstance(body_def, dict):
        return _normalize_template_op_items(
            body_def,
            include_inactive=include_inactive,
            config=config,
        )

    ops_by_kind = _body_variants(body_def)
    if ops_by_kind is None:
        return _normalize_template_op_items(
            body_def.get("ops", []),
            include_inactive=include_inactive,
            config=config,
        )

    kinds: List[str] = []
    configured_kinds = config.get(str(body_def.get("kind_config_key", "layer_kinds") or "layer_kinds"))
    if isinstance(configured_kinds, list):
        for raw_kind in configured_kinds:
            kind = str(raw_kind or "").strip().lower()
            if kind and kind in ops_by_kind and kind not in kinds:
                kinds.append(kind)

    if not kinds:
        kinds = [str(k).strip().lower() for k in ops_by_kind.keys()]

    # Validate dormant declarations without exposing them to provider selection.
    for kind in sorted(ops_by_kind.keys() - set(kinds)):
        _normalize_template_op_items(ops_by_kind[kind], include_inactive=True, config=config)
    collected: List[Dict[str, Any]] = []
    for kind in kinds:
        collected.extend(
            _normalize_template_op_items(
                ops_by_kind.get(kind, []),
                include_inactive=include_inactive,
                config=config,
            )
        )

    seen: set[Tuple[str, str]] = set()
    out: List[Dict[str, Any]] = []
    for item in collected:
        key = (
            str(item.get("id", "") or ""),
            str(item.get("op", "") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _collect_body_ops_for_validation(
    body_def: Any,
    config: Dict[str, Any],
    include_inactive: bool = False,
) -> List[str]:
    return [
        item["op"]
        for item in _collect_body_items_for_validation(
            body_def,
            config,
            include_inactive=include_inactive,
        )
    ]


def _normalize_block_branches(
    block_def: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
    *,
    include_inactive: bool = False,
) -> List[Dict[str, Any]]:
    raw = block_def.get("branches", [])
    if not isinstance(raw, list):
        raise RuntimeError("HARD CIRCUIT BRANCH FAULT: branches must be a list")
    out: List[Dict[str, Any]] = []
    names = set()
    for index, item in enumerate(raw):
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip() or name != name.strip() or "." in name:
            raise RuntimeError(f"HARD CIRCUIT BRANCH FAULT: invalid name at index {index}")
        if name in names:
            raise RuntimeError(f"HARD CIRCUIT BRANCH FAULT: duplicate name {name!r}")
        names.add(name)
        if _template_item_is_active(item, config) or include_inactive:
            out.append(copy.deepcopy(item))
    return out


def _normalize_block_footer_items(
    block_def: Dict[str, Any],
    config: Dict[str, Any],
    *,
    include_inactive: bool = False,
) -> List[Dict[str, Any]]:
    """Return footer operations whose declared branch inputs are available.

    Branch activation is circuit data, just like ordinary operation activation.
    A stitch that consumes ``branch.<name>`` is inactive when that named branch
    is inactive; lowering must not invent a substitute producer.
    """
    items = _normalize_template_op_items(
        block_def.get("footer", []),
        include_inactive=True,
        config=config,
    )
    branches = _normalize_block_branches(block_def, config, include_inactive=True)
    declared = {branch["name"] for branch in branches}
    active_branches = {branch["name"] for branch in branches if _template_item_is_active(branch, config)}
    out: List[Dict[str, Any]] = []
    for item in items:
        inputs = item.get("inputs")
        if "inputs" in item and not isinstance(inputs, list):
            raise RuntimeError(f"HARD CIRCUIT BRANCH FAULT: footer {item['op']!r} requires an inputs list")
        required_branches = {
            value.strip().split(".", 2)[1]
            for value in inputs or [] if isinstance(value, str) and value.strip().startswith("branch.")
        }
        missing = required_branches - declared
        if missing:
            raise RuntimeError(
                f"HARD CIRCUIT BRANCH FAULT: footer {item['op']!r} reads undeclared branches {sorted(missing)}"
            )
        if include_inactive or (_template_item_is_active(item, config) and required_branches.issubset(active_branches)):
            out.append(item)
    return out


def _template_section_id_map(section: Any, include_inactive: bool = True) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for item in _normalize_template_op_items(section, include_inactive=include_inactive):
        op_id = str(item.get("id", "") or "").strip()
        if not op_id:
            continue
        out[op_id] = copy.deepcopy(item)
    return out


def _parse_template_value_ref(ref: Any) -> Optional[Dict[str, str]]:
    if not isinstance(ref, str):
        return None
    raw = ref.strip()
    if not raw:
        return None
    parts = raw.split(".")
    if len(parts) < 2:
        return None
    section = str(parts[0] or "").strip().lower()
    if section not in {"header", "body", "footer"}:
        return None
    op_id = str(parts[1] or "").strip()
    if not op_id:
        return None
    output_name = str(parts[2] or "").strip() if len(parts) >= 3 else "out"
    return {
        "section": section,
        "op_id": op_id,
        "output": output_name or "out",
        "ref": raw,
    }


def _lookup_template_output_slot(op_name: str, output_name: str = "out") -> Optional[str]:
    dataflow = OP_DATAFLOW.get(str(op_name or "").strip(), {})
    outputs = dataflow.get("outputs", {}) if isinstance(dataflow, dict) else {}
    info = outputs.get(output_name)
    if isinstance(info, dict):
        return str(info.get("slot", "") or "").strip() or None
    if isinstance(info, str):
        return info.strip() or None
    if outputs:
        first = next(iter(outputs.values()))
        if isinstance(first, dict):
            return str(first.get("slot", "") or "").strip() or None
        if isinstance(first, str):
            return first.strip() or None
    return None


def _resolve_branch_layers(branch_def: Dict[str, Any], config: Dict[str, Any]) -> List[int]:
    tap = branch_def.get("tap") if isinstance(branch_def.get("tap"), dict) else {}
    explicit_layers = tap.get("layers")
    if isinstance(explicit_layers, list):
        out = []
        for raw in explicit_layers:
            try:
                out.append(int(raw))
            except Exception:
                continue
        return sorted({layer for layer in out if layer >= 0})

    cfg_key = str(tap.get("layers_from_config", "") or "").strip()
    if not cfg_key:
        return []
    cfg_value = config.get(cfg_key)
    if isinstance(cfg_value, list):
        if cfg_value and all(isinstance(v, bool) for v in cfg_value):
            return [idx for idx, enabled in enumerate(cfg_value) if enabled]
        out = []
        for raw in cfg_value:
            try:
                out.append(int(raw))
            except Exception:
                continue
        return sorted({layer for layer in out if layer >= 0})
    return []


def _template_int_param(
    params: Dict[str, Any],
    key: str,
    config: Dict[str, Any],
    default: int = 0,
) -> int:
    if not isinstance(params, dict):
        return int(default)
    raw = params.get(key)
    if raw is not None:
        try:
            return int(raw)
        except Exception:
            pass
    cfg_key = str(params.get(f"{key}_from_config", "") or "").strip()
    if cfg_key:
        try:
            return int(config.get(cfg_key, default) or 0)
        except Exception:
            return int(default)
    return int(default)


def _materialize_template_config_params(
    params: Optional[Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Resolve declarative ``*_from_config`` parameters without family logic."""
    resolved = copy.deepcopy(params) if isinstance(params, dict) else {}
    for source_key, config_key_raw in list(resolved.items()):
        if not str(source_key).endswith("_from_config"):
            continue
        target_key = str(source_key)[:-len("_from_config")]
        config_key = str(config_key_raw or "").strip()
        if not target_key or not config_key:
            continue
        if config_key in config:
            resolved[target_key] = copy.deepcopy(config[config_key])
    return resolved


def _required_template_int_param(
    params: Dict[str, Any],
    key: str,
    config: Dict[str, Any],
    op_name: str,
) -> int:
    if not isinstance(params, dict):
        raise RuntimeError(
            f"Template op '{op_name}' must declare '{key}' or '{key}_from_config'."
        )

    raw = params.get(key)
    if raw is not None:
        try:
            value = int(raw)
        except Exception as exc:
            raise RuntimeError(
                f"Template op '{op_name}' has invalid '{key}' value: {raw!r}"
            ) from exc
    else:
        cfg_key = str(params.get(f"{key}_from_config", "") or "").strip()
        if not cfg_key:
            raise RuntimeError(
                f"Template op '{op_name}' must declare '{key}' or '{key}_from_config'."
            )
        if cfg_key not in config or config.get(cfg_key) is None:
            raise RuntimeError(
                f"Template op '{op_name}' requires config['{cfg_key}'] to resolve '{key}'."
            )
        try:
            value = int(config.get(cfg_key))
        except Exception as exc:
            raise RuntimeError(
                f"Template op '{op_name}' could not parse config['{cfg_key}'] for '{key}'."
            ) from exc

    if value <= 0:
        raise RuntimeError(
            f"Template op '{op_name}' requires positive '{key}', got {value}."
        )
    return value


def _template_str_param(
    params: Dict[str, Any],
    key: str,
    config: Dict[str, Any],
    default: str = "",
) -> str:
    if not isinstance(params, dict):
        return str(default)
    raw = params.get(key)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    cfg_key = str(params.get(f"{key}_from_config", "") or "").strip()
    if cfg_key:
        cfg_value = config.get(cfg_key, default)
        if cfg_value is None:
            return str(default)
        return str(cfg_value)
    return str(default)


def _validated_runtime_scalar_bindings(op: Dict[str, Any], kernel_map: Dict[str, Any]) -> Dict[str, str]:
    """Bind checked runtime lengths to compatible scalar arguments of a selected map."""
    raw = op.get("runtime_scalar_bindings", {})
    if not isinstance(raw, dict):
        raise RuntimeError("HARD RUNTIME SCALAR FAULT: bindings must be an object")
    if not raw:
        return {}
    lengths = (op.get("runtime_extent_contract") or {}).get("runtime_lengths", {})
    consumed = op.get("consumes_runtime_lengths", [])
    declaration = str((kernel_map.get("impl") or {}).get("c_declaration", ""))
    signature = re.search(r"\((.*)\)\s*;\s*$", declaration)
    declared_args = signature.group(1).split(",") if signature else []
    abi_args = (kernel_map.get("call_abi") or {}).get("params", [])
    if len(declared_args) != len(abi_args):
        raise RuntimeError("HARD RUNTIME SCALAR FAULT: map ABI and C declaration disagree")
    typed = {}
    for index, arg in enumerate(abi_args):
        source = str(arg.get("source", ""))
        if source.startswith("runtime:"):
            typed[source.split(":", 1)[1]] = (arg, declared_args[index].strip())
    params = op.get("params") or {}
    constants = params.get("call_constants", {}) if isinstance(params, dict) else None
    if not isinstance(constants, dict):
        raise RuntimeError("HARD RUNTIME SCALAR FAULT: call constants must be an object")
    for name, length in raw.items():
        arg, declared = typed.get(name, ({}, ""))
        c_name = re.escape(str(arg.get("name", "")))
        scalar = re.fullmatch(r"(size_t|int|int32_t)\s+" + c_name, declared)
        if (not isinstance(name, str) or not name.isidentifier()
                or not isinstance(length, str) or length not in lengths
                or length not in consumed or name in constants
                or name in lengths or scalar is None or arg.get("ports")
                or arg.get("cast") or arg.get("value_type") not in
                    (None, scalar.group(1))):
            raise RuntimeError(f"HARD RUNTIME SCALAR FAULT: invalid {name!r} binding")
    return raw


def _validated_call_constants(op: Dict[str, Any], kernel_map: Dict[str, Any]) -> Dict[str, int]:
    """Check circuit scalar ABI bindings before memory planning consumes them."""
    params = op.get("params") or {}
    if not isinstance(params, dict):
        raise RuntimeError("HARD CALL CONSTANT FAULT: operation params must be an object")
    raw = params.get("call_constants", {})
    if not isinstance(raw, dict):
        raise RuntimeError("HARD CALL CONSTANT FAULT: params.call_constants must be an object")
    bindings = _validated_runtime_scalar_bindings(op, kernel_map)
    if not raw and not bindings:
        return {}
    contract = kernel_map.get("call_constant_contract")
    if not isinstance(contract, dict):
        raise RuntimeError("HARD CALL CONSTANT FAULT: selected map has no call-constant contract")
    abi = kernel_map.get("call_abi") or {}
    declaration = str((kernel_map.get("impl") or {}).get("c_declaration", ""))
    signature = re.search(r"\((.*)\)\s*;\s*$", declaration)
    declared_args = signature.group(1).split(",") if signature else []
    abi_args = abi.get("params", [])
    if len(declared_args) != len(abi_args):
        raise RuntimeError("HARD CALL CONSTANT FAULT: map ABI and C declaration disagree")
    typed = {}
    for index, arg in enumerate(abi_args):
        source = str(arg.get("source", ""))
        if source.startswith("runtime:"):
            typed[source.split(":", 1)[1]] = (arg, declared_args[index])
    lengths = (op.get("runtime_extent_contract") or {}).get("runtime_lengths", {})
    values = {}
    for name, value in raw.items():
        arg, declared_type = typed.get(name, ({}, ""))
        if (not isinstance(name, str) or not name.isidentifier()
                or arg.get("value_type") != "size_t"
                or not re.search(r"\bsize_t\s+" + re.escape(str(arg.get("name", "")))
                                 + r"\s*$", declared_type.strip())
                or "*" in str(arg.get("cast", "")) or arg.get("ports")
                or name in lengths):
            raise RuntimeError(f"HARD CALL CONSTANT FAULT: {name!r} is not an overridable size_t scalar")
        if (not isinstance(value, int) or isinstance(value, bool)
                or value < 0 or value > SIZE_MAX):
            raise RuntimeError(f"HARD CALL CONSTANT FAULT: {name!r} is outside size_t")
        values[name] = value
    for name, length in bindings.items():
        values[name] = lengths[length]["capacity"]
    for symbol, abi_name in (contract.get("shape_symbols") or {}).items():
        declared = params.get(symbol)
        if (not isinstance(declared, int) or isinstance(declared, bool)
                or declared < 0 or declared > SIZE_MAX or abi_name not in values
                or declared != values[abi_name]):
            raise RuntimeError(
                f"HARD CALL CONSTANT FAULT: shape {symbol} disagrees with ABI {abi_name}")
    for span in contract.get("buffer_spans", []):
        count_name = span.get("elements")
        row_name = span.get("rows")
        width_name = span.get("width")
        stride_name = span.get("stride")
        count = values.get(count_name)
        rows = values.get(row_name) if isinstance(row_name, str) else row_name
        width = values.get(width_name) if isinstance(width_name, str) else width_name
        stride = values.get(stride_name) if stride_name else width
        if (not all(isinstance(v, int) and not isinstance(v, bool) for v in
                    (count, rows, width, stride))
                or rows <= 0 or width <= 0 or stride < width or count < 0
                or rows - 1 > (SIZE_MAX - width) // stride
                or (rows - 1) * stride + width > count):
            raise RuntimeError(
                f"HARD CALL CONSTANT FAULT: {span.get('pointer')} span exceeds claimed capacity")
        product_names = span.get("exact_elements_product")
        if product_names is not None:
            if not isinstance(product_names, list) or not product_names:
                raise RuntimeError("HARD CALL CONSTANT FAULT: invalid exact element product")
            expected = 1
            for factor_name in product_names:
                factor = values.get(factor_name) if isinstance(factor_name, str) else factor_name
                if (not isinstance(factor, int) or isinstance(factor, bool)
                        or factor <= 0 or expected > SIZE_MAX // factor):
                    raise RuntimeError(
                        f"HARD CALL CONSTANT FAULT: {span.get('pointer')} element product overflows")
                expected *= factor
            if count != expected:
                raise RuntimeError(
                    f"HARD CALL CONSTANT FAULT: {span.get('pointer')} capacity disagrees with logical dimensions")
    return values


def _validate_planned_call_constant_spans(
    values: Dict[str, int], kernel_map: Dict[str, Any], args: List[Dict[str, Any]],
    memory: Dict[str, Any],
) -> None:
    """Reject claimed buffer capacities larger than planner-owned storage."""
    if not values:
        return
    contract = kernel_map["call_constant_contract"]
    by_arg = {arg.get("name"): arg for arg in args}
    activations = {item.get("name"): item for item in
                   (memory.get("activations") or {}).get("buffers", [])}
    weights = {item.get("name"): item for item in
               (memory.get("weights") or {}).get("entries", [])}
    for span in contract["buffer_spans"]:
        pointer = by_arg.get(span["pointer"], {})
        ref = pointer.get("buffer_ref") or pointer.get("weight_ref")
        planned = activations.get(ref) or weights.get(ref)
        element_bytes = span.get("element_bytes")
        claimed = values.get(span["elements"])
        if (not isinstance(element_bytes, int) or element_bytes <= 0
                or not isinstance(claimed, int) or planned is None
                or claimed > SIZE_MAX // element_bytes
                or claimed * element_bytes > int(planned.get("size", -1))):
            raise RuntimeError(
                f"HARD CALL CONSTANT FAULT: {span['pointer']} capacity exceeds planned storage")
        expected_dtype = span.get("storage_dtype")
        if expected_dtype is not None:
            normalize = {"fp32": "f32", "fp16": "f16"}
            actual_dtype = str(planned.get("dtype", "")).lower()
            expected_dtype = str(expected_dtype).lower()
            if normalize.get(actual_dtype, actual_dtype) != normalize.get(expected_dtype, expected_dtype):
                raise RuntimeError(
                    f"HARD CALL CONSTANT FAULT: {span['pointer']} storage dtype disagrees with planned layout")
        if span.get("physical_row_stride") is True:
            try:
                physical_shape = ast.literal_eval(str(planned.get("shape", "")))
                physical_stride = int(physical_shape[-1])
            except (ValueError, TypeError, SyntaxError, IndexError):
                raise RuntimeError(
                    f"HARD CALL CONSTANT FAULT: {span['pointer']} has no planned physical stride")
            if values.get(span.get("stride")) != physical_stride:
                raise RuntimeError(
                    f"HARD CALL CONSTANT FAULT: {span['pointer']} stride disagrees with planned layout")


def _kernel_port_size_bytes(
    port: Dict[str, Any], params: Dict[str, Any], config: Dict[str, Any]
) -> Optional[int]:
    """Resolve the physical byte extent of a mapped activation port."""
    shape = port.get("shape")
    if not isinstance(shape, list) or not shape:
        return None

    extent_contract = config.get("runtime_extent_contract", {})
    runtime_constants = (
        extent_contract.get("runtime_constants", {})
        if isinstance(extent_contract, dict) else {}
    )
    values = dict(config)
    values.update(runtime_constants)
    values.update(params)
    if isinstance(params.get("call_constants"), dict):
        values.update(params["call_constants"])
    symbols = {
        **values,
        "M": values.get("M", values.get("_m", values.get("seq_len"))),
        "N": values.get("N", values.get("_n", values.get("_output_dim"))),
        "K": values.get("K", values.get("_k", values.get("_input_dim"))),
        "R": values.get("R", values.get("_m", values.get("seq_len"))),
        "H": values.get("H", values.get("embed_dim", values.get("hidden_size"))),
        "I": values.get(
            "I", values.get("moe_intermediate_size", values.get("intermediate_size"))
        ),
        "E": values.get("E", values.get("n_routed_experts", values.get("num_experts"))),
        "T": values.get("T", values.get("seq_len")),
        "Tq": values.get("Tq", values.get("query_tokens", values.get("seq_len"))),
        "Tk": values.get("Tk", values.get("key_tokens", values.get("seq_len"))),
        "D": values.get("D", values.get("head_dim")),
        "KV": values.get("KV", values.get("num_kv_heads")),
    }

    def _evaluate(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name):
            value = symbols.get(node.id)
            if value is None:
                raise ValueError(node.id)
            return int(value)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
        ):
            left = _evaluate(node.left)
            right = _evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0:
                raise RuntimeError("HARD PORT EXTENT FAULT: division by zero")
            return left // right
        raise RuntimeError(
            "HARD PORT EXTENT FAULT: unsupported shape expression node "
            f"{type(node).__name__}"
        )

    extents: List[int] = []
    for raw_extent in shape:
        if isinstance(raw_extent, bool):
            return None
        if isinstance(raw_extent, int):
            extent = int(raw_extent)
        else:
            text = str(raw_extent).strip()
            try:
                extent = _evaluate(ast.parse(text, mode="eval"))
            except (SyntaxError, TypeError, ValueError):
                return None
        if extent <= 0:
            raise RuntimeError(
                f"HARD PORT EXTENT FAULT: port {port.get('name', '<unnamed>')} "
                f"resolved non-positive extent {extent} from {raw_extent!r}"
            )
        extents.append(extent)

    elements = 1
    for extent in extents:
        elements *= extent

    block_elements = port.get("block_elements")
    block_bytes = port.get("block_bytes")
    if block_elements is not None or block_bytes is not None:
        if not isinstance(block_elements, int) or block_elements <= 0:
            raise RuntimeError("HARD PORT EXTENT FAULT: block_elements must be positive")
        if not isinstance(block_bytes, int) or block_bytes <= 0:
            raise RuntimeError("HARD PORT EXTENT FAULT: block_bytes must be positive")
        if extents[-1] % block_elements != 0:
            raise RuntimeError(
                "HARD PORT EXTENT FAULT: innermost extent is not block aligned"
            )
        outer = elements // extents[-1]
        return outer * (extents[-1] // block_elements) * block_bytes

    return elements * _dtype_size_bytes(str(port.get("dtype", "fp32")))


def _projection_write_bytes(op: Dict, kernel: Dict, layout: Dict, legacy_bindings: Dict) -> Dict[str, int]:
    """Resolve contiguous FP32 projection outputs using the provider's ABI dimensions."""
    if kernel.get("op") not in ("gemm", "gemv"):
        return {}
    abi = kernel.get("call_abi")
    # Match Lower 3. Governed providers must never use compatibility bindings.
    if abi is None and "resolved_contract" not in op and "resolved_execution" not in op:
        abi = legacy_bindings.get(op.get("function", op.get("kernel")))
    if not abi:
        return {}
    dimensions = {
        arg["name"]: arg["source"][4:]
        for arg in abi.get("params", [])
        if str(arg.get("source", "")).startswith("dim:")
    }
    sizes = {}
    params = op.get("params") or {}
    for port in kernel.get("outputs", []):
        name = port["name"]
        if name not in op.get("outputs", {}) or port.get("dtype") != "fp32":
            continue
        shape = port.get("shape")
        if shape not in (["M"], ["M", "N"]):
            continue
        # GEMV's M is usually output width. GEMM's M is usually token count.
        if any(dimensions.get(axis) not in params for axis in shape):
            continue
        resolved = {axis: params[dimensions[axis]] for axis in shape}
        if (op.get("op") == "logits" and shape == ["M", "N"]
                and layout.get("config", {}).get("logits_layout") == "last"):
            resolved["M"] = 1
        sizes[name] = _kernel_port_size_bytes(port, resolved, {})
        if not sizes[name]:
            raise RuntimeError(f"HARD ACTIVATION EXTENT FAULT: unknown projection size for {name}")
    return sizes


def _validate_lowered_activation_memory(
    lowered_ir: Dict[str, Any], layout: Dict[str, Any], registry: Optional[Dict] = None,
    legacy_bindings: Optional[Dict] = None,
) -> Dict[str, Any]:
    """Fail closed when a lowered write can exceed its physical allocation."""
    memory = layout.get("memory", {})
    activation_memory = memory.get("activations", {})
    arena = memory.get("arena", {})
    buffers = activation_memory.get("buffers", [])
    def extent(value: Any, label: str) -> int:
        if type(value) is not int or not 0 <= value <= SIZE_MAX:
            raise RuntimeError(f"HARD ACTIVATION LAYOUT FAULT: invalid {label} {value!r}")
        return value

    activation_bytes = extent(activation_memory.get("size", 0), "activation size")
    mode = arena.get("mode", "region")
    if mode not in ("region", "packed"):
        raise RuntimeError(f"HARD ACTIVATION LAYOUT FAULT: invalid mode {mode!r}")
    # Packed offsets already include the weight prefix. Region offsets are local.
    prefix = extent(arena.get("activations_base", 0), "activation base")
    activation_base = prefix if mode == "packed" else 0
    activation_limit = activation_base + activation_bytes
    if "total_size" in arena and prefix + activation_bytes > extent(arena["total_size"], "arena size"):
        raise RuntimeError("HARD ACTIVATION LAYOUT FAULT: activations exceed physical arena")
    weights = memory.get("weights", {})
    if "activations_base" in arena and weights:
        base = extent(weights.get("base_offset", arena.get("weights_base", 0)), "weight base")
        if base != arena.get("weights_base", base) or base + extent(weights["size"], "weight size") > prefix:
            raise RuntimeError("HARD ACTIVATION LAYOUT FAULT: inconsistent weight prefix")

    by_name = {}
    previous_end = activation_base
    previous_name = "<activation-base>"
    for buf in sorted(buffers, key=lambda item: extent(item.get("offset"), "buffer offset")):
        name = buf.get("name")
        if not isinstance(name, str) or not name or name in by_name:
            raise RuntimeError(f"HARD ACTIVATION LAYOUT FAULT: invalid or duplicate buffer {name!r}")
        by_name[name] = buf
        offset = buf["offset"]
        size = extent(buf.get("size"), f"{name} size")
        if "abs_offset" in buf and extent(buf["abs_offset"], f"{name} absolute offset") != prefix + offset - activation_base:
            raise RuntimeError(f"HARD ACTIVATION LAYOUT FAULT: inconsistent absolute offset for {name}")
        end = offset + size
        if offset < activation_base or size < 0 or end > activation_limit:
            raise RuntimeError(
                f"HARD ACTIVATION LAYOUT FAULT: {name} interval [{offset}, {end}) "
                f"is outside arena [{activation_base}, {activation_limit})"
            )
        if offset < previous_end:
            raise RuntimeError(
                f"HARD ACTIVATION LAYOUT FAULT: {name} starts at {offset} before "
                f"{previous_name} ends at {previous_end}"
            )
        previous_end = end
        previous_name = name

    kernels = {kernel["id"]: kernel for kernel in (registry or {}).get("kernels", [])}
    projection_writes: List[Dict[str, Any]] = []

    def check_write(op: Dict, layer: int, port: str, required: int) -> Dict:
        binding = op["outputs"][port]
        name = binding["buffer"]
        allocation = by_name[name]
        relative = binding["activation_offset"] - allocation["offset"]
        available = allocation["size"] - relative
        if not 0 < required <= available:
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('op')} layer={layer} "
                f"provider={op.get('kernel')} writes {required} bytes to {name} "
                f"at relative offset {relative}, but only {available} bytes are available"
            )
        return {
            "op": str(op.get("op", "")), "layer": layer,
            "provider": str(op.get("kernel", "")), "port": port,
            "buffer": name, "relative_offset": relative,
            "required_bytes": required, "available_bytes": available,
        }

    write_contracts: List[Dict[str, Any]] = []
    copy_write_contracts: List[Dict[str, Any]] = []
    scratch_contracts: List[Dict[str, Any]] = []
    external_runtime_scratch: List[Dict[str, Any]] = []
    operations = lowered_ir.get("operations", []) if isinstance(lowered_ir, dict) else []
    binding_counts = {"activations": 0, "outputs": 0}
    for op in operations:
        layer = op.get("layer")
        layer = -1 if layer is None else int(layer)
        # Validate each bound address, even when the kernel has no byte-size rule.
        for field in binding_counts:
            for port, binding in (op.get(field) or {}).items():
                name = binding.get("buffer")
                owner = by_name.get(name)
                address = binding.get("activation_offset")
                if (owner is None or type(address) is not int
                        or not owner["offset"] <= address < owner["offset"] + owner["size"]):
                    raise RuntimeError(
                        f"HARD ACTIVATION EXTENT FAULT: {op.get('op')} layer={layer} "
                        f"{field}.{port} offset {address!r} outside owner {name!r}"
                    )
                binding_counts[field] += 1
        for scratch in op.get("scratch", []) or []:
            if not isinstance(scratch, dict):
                continue
            if scratch.get("runtime_expr"):
                external_runtime_scratch.append({
                    "op": str(op.get("op", "")),
                    "layer": layer,
                    "provider": str(op.get("kernel", "")),
                    "scratch": str(scratch.get("name", "")),
                    "storage": "external_runtime",
                })
                continue
            owner_name = str(scratch.get("buffer", "") or "").strip()
            if not owner_name:
                raise RuntimeError(
                    "HARD SCRATCH OWNERSHIP FAULT: "
                    f"{op.get('kernel')}:{scratch.get('name', '<unnamed>')} "
                    "does not declare its activation buffer"
                )
            owner = by_name.get(owner_name)
            if owner is None:
                raise RuntimeError(
                    "HARD SCRATCH OWNERSHIP FAULT: "
                    f"{op.get('kernel')}:{scratch.get('name', '<unnamed>')} "
                    f"references unknown activation buffer {owner_name!r}"
                )
            scratch_offset = int(scratch.get("scratch_offset", 0) or 0)
            scratch_size = int(scratch.get("size", 0) or 0)
            scratch_end = scratch_offset + scratch_size
            if (
                scratch_offset < activation_base
                or scratch_size < 0
                or scratch_end > activation_limit
            ):
                raise RuntimeError(
                    "HARD SCRATCH LAYOUT FAULT: "
                    f"{op.get('kernel')}:{scratch.get('name', '<unnamed>')} interval "
                    f"[{scratch_offset}, {scratch_end}) is outside activation arena "
                    f"[{activation_base}, {activation_limit})"
                )
            owner_offset = int(owner.get("offset", 0) or 0)
            owner_end = owner_offset + int(owner.get("size", 0) or 0)
            if scratch_offset < owner_offset or scratch_end > owner_end:
                raise RuntimeError(
                    "HARD SCRATCH OWNERSHIP FAULT: "
                    f"{op.get('kernel')}:{scratch.get('name', '<unnamed>')} interval "
                    f"[{scratch_offset}, {scratch_end}) exceeds {owner_name} "
                    f"[{owner_offset}, {owner_end})"
                )
            disjoint_from = scratch.get("disjoint_from", []) or []
            for live in disjoint_from:
                if not isinstance(live, dict):
                    continue
                live_offset = int(live.get("offset", 0) or 0)
                live_size = int(live.get("size", 0) or 0)
                live_end = live_offset + live_size
                if max(scratch_offset, live_offset) < min(scratch_end, live_end):
                    raise RuntimeError(
                        "HARD SCRATCH ALIAS FAULT: "
                        f"{op.get('kernel')}:{scratch.get('name', '<unnamed>')} interval "
                        f"[{scratch_offset}, {scratch_end}) overlaps live "
                        f"{live.get('kind', 'port')}:{live.get('name', '<unnamed>')} "
                        f"[{live_offset}, {live_end})"
                    )
            scratch_contracts.append({
                "op": str(op.get("op", "")),
                "layer": layer,
                "provider": str(op.get("kernel", "")),
                "scratch": str(scratch.get("name", "")),
                "buffer": owner_name,
                "offset": scratch_offset,
                "required_bytes": scratch_size,
                "disjoint_port_count": len(disjoint_from),
            })

        if op.get("op") == "residual_save":
            params = op.get("params") or {}
            required = int(params.get("_memcpy_bytes", 0) or 0)
            output = (op.get("outputs") or {}).get("dst")
            if required <= 0 or not isinstance(output, dict):
                raise RuntimeError(
                    f"HARD ACTIVATION EXTENT FAULT: residual_save layer={op.get('layer')} "
                    "has no positive copy extent or concrete destination"
                )
            source = (op.get("activations") or {}).get("src")
            if not source:
                raise RuntimeError("HARD ACTIVATION EXTENT FAULT: residual_save missing src")
            src = by_name[source["buffer"]]
            available = src["offset"] + src["size"] - source["activation_offset"]
            if required > available:
                raise RuntimeError(
                    f"HARD ACTIVATION EXTENT FAULT: residual_save layer={layer} "
                    f"src reads {required} bytes from {source['buffer']}, but only {available} bytes are available"
                )
            copy_write_contracts.append(check_write(op, layer, "dst", required))

        kernel = kernels.get(op.get("kernel"), {})
        for port, size in _projection_write_bytes(op, kernel, layout, legacy_bindings or {}).items():
            projection_writes.append(check_write(op, layer, port, size))

        capability = op.get("resolved_codegen_capability") or {}
        if capability.get("operator_family") != "activation_quantization":
            continue
        storage = capability.get("output_storage") or {}
        fmt = str(storage.get("format", "") or "").lower()
        block_elements = int(storage.get("block_elements", 0) or 0)
        block_bytes = int(storage.get("block_bytes", 0) or 0)
        if fmt not in {"q8_0", "q8_k"} or block_elements <= 0 or block_bytes <= 0:
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('kernel')} has incomplete "
                f"quantized output storage metadata: {storage}"
            )
        canonical_elements = {"q8_k": 256, "q8_0": 32}[fmt]
        if block_elements != canonical_elements:
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('kernel')} declares "
                f"block_elements={block_elements} for {fmt}, expected {canonical_elements}"
            )
        canonical_block_bytes = _dtype_size_bytes(f"{fmt}_block")
        if block_bytes != canonical_block_bytes:
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('kernel')} declares "
                f"block_bytes={block_bytes} for {fmt}, but the canonical ABI requires "
                f"{canonical_block_bytes}"
            )
        params = op.get("params") or {}
        rows = int(
            params.get(
                "rows",
                params.get("_m", params.get("m", params.get("seq_len", 0))),
            )
            or 0
        )
        width = int(
            params.get("_input_dim", params.get("k", params.get("K", 0))) or 0
        )
        if rows <= 0 or width <= 0 or width % block_elements != 0:
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('op')} layer={op.get('layer')} "
                f"cannot resolve quantized extent rows={rows}, width={width}, block={block_elements}"
            )
        output = (op.get("outputs") or {}).get("output")
        if not isinstance(output, dict):
            raise RuntimeError(
                f"HARD ACTIVATION EXTENT FAULT: {op.get('op')} layer={op.get('layer')} "
                "has no concrete output allocation"
            )
        required = rows * (width // block_elements) * block_bytes
        write_contracts.append(check_write(op, layer, "output", required))

    return {
        "status": "PASS",
        "activation_buffer_count": len(buffers),
        "input_address_count": binding_counts["activations"],
        "output_address_count": binding_counts["outputs"],
        "projection_write_count": len(projection_writes),
        "quantized_write_count": len(write_contracts),
        "copy_write_count": len(copy_write_contracts),
        "scratch_contract_count": len(scratch_contracts),
        "external_runtime_scratch_count": len(external_runtime_scratch),
        "arena_bytes": activation_bytes,
        "arena_base": activation_base,
        "writes": copy_write_contracts + write_contracts + projection_writes,
        "scratch": scratch_contracts,
        "external_runtime_scratch": external_runtime_scratch,
    }


def _bind_farskip_shared_width(
    params: Dict[str, Any], config: Dict[str, Any]
) -> None:
    """Bind FarSkip scratch I to the shared expert, never the routed expert."""
    names = ("moe_shared_expert_intermediate_size", "moe_shared_intermediate_size")
    declared = [config[name] for name in names if name in config]
    if len(declared) == 2 and declared[0] != declared[1]:
        raise RuntimeError(
            "HARD SCRATCH CONTRACT FAULT: conflicting shared expert intermediate widths"
        )
    shared_width = declared[0] if declared else None
    if (not isinstance(shared_width, int) or isinstance(shared_width, bool)
            or shared_width <= 0):
        raise RuntimeError(
            "HARD SCRATCH CONTRACT FAULT: shared FarSkip requires "
            "an explicit positive shared expert intermediate width"
        )
    params.update({
        "R": int(params["_m"]),
        "H": int(config.get("embed_dim", config.get("hidden_size", 0)) or 0),
        "I": shared_width,
    })


def _kernel_scratch_size_bytes(
    scratch: Dict[str, Any], params: Dict[str, Any], config: Dict[str, Any]
) -> Optional[int]:
    """Resolve a kernel-map scratch shape using the operation's concrete dimensions."""
    extent_contract = config.get("runtime_extent_contract", {})
    runtime_constants = (
        extent_contract.get("runtime_constants", {})
        if isinstance(extent_contract, dict) else {}
    )
    values = dict(config)
    values.update(runtime_constants)
    values.update(params)

    size_expression = scratch.get("size_bytes")
    if isinstance(size_expression, int):
        return int(size_expression) if size_expression >= 0 else None
    if isinstance(size_expression, str) and size_expression.strip():
        symbols = {
            **{
                str(key): value
                for key, value in values.items()
                if str(key).isidentifier()
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
            },
            "R": values.get("R", values.get("_m", values.get("seq_len"))),
            "H": values.get(
                "H", values.get("embed_dim", values.get("hidden_size"))
            ),
            "I": values.get(
                "I",
                values.get("moe_intermediate_size", values.get("intermediate_size")),
            ),
            "E": values.get(
                "E", values.get("n_routed_experts", values.get("num_experts"))
            ),
            "K": values.get(
                "K", values.get("experts_per_tok", values.get("num_experts_per_tok"))
            ),
            "S": values.get("S", values.get("hc_count")),
            "X": values.get("X", values.get("hc_lowrank")),
        }

        def _row_bytes(extent: int, block_elements: int, block_bytes: int) -> int:
            if extent <= 0 or extent % block_elements != 0:
                raise RuntimeError(
                    "HARD SCRATCH CONTRACT FAULT: quantized row extent "
                    f"{extent} is not divisible by {block_elements}"
                )
            return (extent // block_elements) * block_bytes

        functions = {
            "align64": lambda value: (value + 63) & ~63,
            "q8_k_row_bytes": lambda value: _row_bytes(value, 256, 292),
            "q8_0_row_bytes": lambda value: _row_bytes(value, 32, 34),
            "q4_k_packed_meta_x8_bytes": lambda output_dim, input_dim: (
                (
                    ((int(output_dim) + 7) // 8)
                    * (int(input_dim) // 256)
                    * 1192
                    + 63
                )
                & ~63
            ),
        }

        def _evaluate(node: ast.AST) -> int:
            if isinstance(node, ast.Expression):
                return _evaluate(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, int):
                return int(node.value)
            if isinstance(node, ast.Name):
                value = symbols.get(node.id)
                if value is None:
                    raise ValueError(node.id)
                return int(value)
            if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv)
            ):
                left = _evaluate(node.left)
                right = _evaluate(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if right == 0:
                    raise RuntimeError("HARD SCRATCH CONTRACT FAULT: division by zero")
                return left // right
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in functions
                and node.args
                and not node.keywords
            ):
                return int(
                    functions[node.func.id](
                        *(_evaluate(argument) for argument in node.args)
                    )
                )
            raise RuntimeError(
                "HARD SCRATCH CONTRACT FAULT: unsupported size_bytes expression node "
                f"{type(node).__name__}"
            )

        try:
            resolved_size = _evaluate(ast.parse(size_expression, mode="eval"))
        except ValueError:
            return None
        except RuntimeError:
            if scratch.get("size_resolution") != "required":
                return None
            raise
        except (SyntaxError, TypeError) as exc:
            raise RuntimeError(
                f"HARD SCRATCH CONTRACT FAULT: invalid size_bytes expression {size_expression!r}"
            ) from exc
        if resolved_size < 0:
            raise RuntimeError("HARD SCRATCH CONTRACT FAULT: scratch size must be non-negative")
        return resolved_size

    shape = scratch.get("shape")
    if not isinstance(shape, list) or not shape:
        raw_size = scratch.get("size")
        return int(raw_size) if isinstance(raw_size, int) else None
    k_extent = values.get("_k", values.get("_input_dim"))
    if "K_blocks" in shape and k_extent is not None and int(k_extent) % 256 != 0:
        raise RuntimeError(
            f"HARD SCRATCH CONTRACT FAULT: Q8_K extent must be divisible by 256 ({k_extent})"
        )
    symbols = {
        "H": values.get("num_heads", values.get("num_attention_heads")),
        "KV": values.get("num_kv_heads"),
        "Tq": values.get("query_tokens", values.get("seq_len")),
        "Tk": values.get("key_tokens", values.get("seq_len")),
        "D": values.get("head_dim"),
        "M": values.get("_m", values.get("seq_len")),
        "N": values.get("_n", values.get("_output_dim")),
        "K": values.get("_k", values.get("_input_dim")),
        "K_blocks": int(k_extent) // 256 if k_extent is not None else None,
        "T": values.get("seq_len"),
        "C": values.get(
            "context_length", values.get("context_len", values.get("max_seq_len"))
        ),
        "S": values.get(
            "max_seq_len", values.get("context_length", values.get("context_len"))
        ),
        "num_seqs": values.get("num_seqs"),
        "conv_total_tokens": (
            int(values.get("ssm_conv_history", 0) or 0)
            + int(values.get("seq_len", 0) or 0)
        ),
        "ssm_conv_channels": values.get("ssm_conv_channels"),
    }
    extents = []
    for extent in shape:
        if isinstance(extent, int):
            value = extent
        else:
            text = str(extent).strip()
            value = int(text) if text.isdigit() else symbols.get(text)
        if value is None or int(value) <= 0:
            return None
        extents.append(int(value))

    block_elements = scratch.get("block_elements")
    block_bytes = scratch.get("block_bytes")
    if block_elements is not None or block_bytes is not None:
        if not isinstance(block_elements, int) or block_elements <= 0:
            raise RuntimeError("HARD SCRATCH CONTRACT FAULT: block_elements must be positive")
        if not isinstance(block_bytes, int) or block_bytes <= 0:
            raise RuntimeError("HARD SCRATCH CONTRACT FAULT: block_bytes must be positive")
        if extents[-1] % block_elements != 0:
            raise RuntimeError(
                "HARD SCRATCH CONTRACT FAULT: innermost extent must be divisible by "
                f"block_elements ({extents[-1]} % {block_elements})"
            )
        outer_elements = 1
        for value in extents[:-1]:
            outer_elements *= value
        return outer_elements * (extents[-1] // block_elements) * block_bytes

    elements = 1
    for value in extents:
        elements *= value
    return elements * _dtype_size_bytes(str(scratch.get("dtype", "fp32")))


def _required_kernel_call_storage_bytes(
    ir_lower_1_ops: List[Dict[str, Any]],
    config: Dict[str, Any],
    seq_len: int,
) -> Tuple[int, int]:
    """Return the largest workspace and live-plus-workspace arena extents."""
    scratch_config = dict(config)
    scratch_config["seq_len"] = int(seq_len)
    scratch_config["context_length"] = int(
        config.get("context_length", config.get("context_len", seq_len)) or seq_len
    )

    maximum_workspace = 0
    maximum_arena = 0
    for op in ir_lower_1_ops:
        params = dict(op.get("params", {}) or {})
        params["seq_len"] = int(seq_len)
        params["_m"] = int(seq_len)
        op_name = str(op.get("op", "") or "")
        output_dim, input_dim = compute_matmul_dims(op_name, scratch_config)
        if output_dim is not None:
            params.setdefault("_output_dim", int(output_dim))
        if input_dim is not None:
            params.setdefault("_input_dim", int(input_dim))

        raw_layer = op.get("layer", -1)
        layer = int(raw_layer) if raw_layer is not None else -1
        apply_layer_attention_dims(op_name, params, layer, scratch_config)
        scratch_items = [
            scratch
            for scratch in (op.get("scratch", []) or [])
            if isinstance(scratch, dict)
        ]
        required_scratch_contract = any(
            scratch.get("size_resolution") == "required"
            for scratch in scratch_items
        )
        live_prefix = 0
        if scratch_items:
            dataflow = op.get("dataflow", {})
            if not isinstance(dataflow, dict):
                dataflow = {}
            for port_kind, logical_ports in (
                ("inputs", op.get("inputs", {})),
                ("outputs", op.get("outputs", {})),
            ):
                if not isinstance(logical_ports, dict):
                    continue
                flow_ports = dataflow.get(port_kind, {})
                if not isinstance(flow_ports, dict):
                    flow_ports = {}
                for port_name, logical in logical_ports.items():
                    if not isinstance(logical, dict):
                        continue
                    flow_port = flow_ports.get(port_name, {})
                    if not isinstance(flow_port, dict):
                        flow_port = {}
                    slot = logical.get("slot", flow_port.get("slot"))
                    if slot != "mlp_scratch":
                        continue
                    required_bytes = _kernel_port_size_bytes(logical, params, scratch_config)
                    if required_bytes is None:
                        if required_scratch_contract:
                            raise RuntimeError(
                                "HARD SCRATCH CONTRACT FAULT: planner cannot resolve live "
                                f"mlp_scratch port for {op.get('kernel')}:{port_name}"
                            )
                        continue
                    live_prefix = max(live_prefix, int(required_bytes))

        workspace_cursor = 0
        arena_cursor = live_prefix
        scratch_budget = None
        for scratch in scratch_items:
            declared_budget = scratch.get("aggregate_budget_bytes")
            if declared_budget is not None:
                declared_budget = int(declared_budget)
                scratch_budget = (
                    declared_budget
                    if scratch_budget is None
                    else min(scratch_budget, declared_budget)
                )
            size = _kernel_scratch_size_bytes(scratch, params, scratch_config)
            if size is None:
                if scratch.get("size_resolution") == "required":
                    raise RuntimeError(
                        "HARD SCRATCH CONTRACT FAULT: planner cannot resolve required "
                        f"workspace for {op.get('kernel')}:{scratch.get('name', '<unnamed>')}"
                    )
                continue
            alignment = max(64, int(scratch.get("alignment", 64) or 64))
            if alignment & (alignment - 1):
                raise RuntimeError(
                    "HARD SCRATCH CONTRACT FAULT: workspace alignment must be a power of two"
                )
            workspace_cursor = (workspace_cursor + alignment - 1) & ~(alignment - 1)
            workspace_cursor += int(size)
            arena_cursor = (arena_cursor + alignment - 1) & ~(alignment - 1)
            arena_cursor += int(size)
        if scratch_budget is not None and workspace_cursor > scratch_budget:
            raise RuntimeError(
                "HARD SCRATCH BUDGET FAULT: selected bounded provider "
                f"{op.get('kernel')} requires {workspace_cursor} bytes, exceeding "
                f"its declared {scratch_budget}-byte call-workspace budget"
            )
        maximum_workspace = max(maximum_workspace, workspace_cursor)
        maximum_arena = max(maximum_arena, arena_cursor)
    return maximum_workspace, maximum_arena


def _required_kernel_call_scratch_bytes(
    ir_lower_1_ops: List[Dict[str, Any]],
    config: Dict[str, Any],
    seq_len: int,
) -> int:
    """Return the largest planner-owned call workspace selected by the IR."""
    return _required_kernel_call_storage_bytes(ir_lower_1_ops, config, seq_len)[0]


def _required_kernel_call_arena_bytes(
    ir_lower_1_ops: List[Dict[str, Any]],
    config: Dict[str, Any],
    seq_len: int,
) -> int:
    """Return the arena needed for live mlp_scratch ports and call workspace."""
    return _required_kernel_call_storage_bytes(ir_lower_1_ops, config, seq_len)[1]


def _resolve_branch_collect_contract(
    branch_def: Dict[str, Any],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    collect = branch_def.get("collect") if isinstance(branch_def.get("collect"), dict) else {}
    layers = branch_def.get("layers") if isinstance(branch_def.get("layers"), list) else []
    default_rows = int(config.get("vision_merged_tokens", config.get("vision_num_patches", 0)) or 0)
    default_slice_dim = int(
        config.get("projector_out_dim", config.get("projection_dim", config.get("embed_dim", 0))) or 0
    )
    dtype = "fp32"
    return {
        "target": _template_str_param(
            collect,
            "target",
            config,
            f"branch.{str(branch_def.get('name', '') or 'collect').strip() or 'collect'}",
        ),
        "mode": _template_str_param(collect, "mode", config, "concat") or "concat",
        "axis": _template_str_param(collect, "axis", config, "feature") or "feature",
        "rows": _template_int_param(collect, "rows", config, default_rows),
        "slice_dim": _template_int_param(collect, "slice_dim", config, default_slice_dim),
        "num_slices": _template_int_param(collect, "num_slices", config, len(layers)),
        "dtype": dtype,
        "bytes_per_elem": _dtype_size_bytes(dtype),
    }


def _resolve_branch_weight_ref_alias(weight_key: str) -> str:
    return {
        "branch_norm_gamma": "gamma",
        "branch_norm_beta": "beta",
        "branch_fc1_w": "W",
        "branch_fc1_b": "bias",
        "branch_fc2_w": "W",
        "branch_fc2_b": "bias",
    }.get(str(weight_key or ""), str(weight_key or ""))


def _build_block_branch_plan(block_def: Dict[str, Any], config: Dict[str, Any]) -> List[Dict[str, Any]]:
    body_ids = _template_section_id_map(block_def.get("body", {}).get("ops", []))
    header_ids = _template_section_id_map(block_def.get("header", []))
    footer_ids = _template_section_id_map(block_def.get("footer", []))
    section_ids = {
        "header": header_ids,
        "body": body_ids,
        "footer": footer_ids,
    }
    footer_stitches: List[Dict[str, Any]] = []
    for item in _normalize_block_footer_items(block_def, config):
        op_name = str(item.get("op", "") or "").strip()
        inputs = item.get("inputs")
        has_branch_input = isinstance(inputs, list) and any(
            isinstance(value, str) and value.strip().startswith("branch.")
            for value in inputs
        )
        if op_name.startswith("branch_") or has_branch_input:
            footer_stitches.append(copy.deepcopy(item))

    plan: List[Dict[str, Any]] = []
    for branch in _normalize_block_branches(block_def, config):
        producer = branch.get("producer") if isinstance(branch.get("producer"), dict) else {}
        collect = branch.get("collect") if isinstance(branch.get("collect"), dict) else {}
        tap = copy.deepcopy(branch.get("tap", {})) if isinstance(branch.get("tap"), dict) else {}
        resolved_layers = _resolve_branch_layers(branch, config)
        tap_ref = _parse_template_value_ref(tap.get("from"))
        if tap_ref is not None:
            declared = section_ids.get(tap_ref["section"], {})
            if tap_ref["op_id"] not in declared:
                raise RuntimeError(
                    f"Branch '{branch.get('name', '')}' taps '{tap_ref['ref']}', "
                    f"but that op id is not declared in the template."
                )
        plan.append(
            {
                "name": str(branch.get("name", "") or ""),
                "kind": str(branch.get("kind", "fixed_branch") or "fixed_branch"),
                "status": str(branch.get("status", "active") or "active"),
                "tap": tap,
                "tap_ref": tap_ref,
                "layers": resolved_layers,
                "producer_ops": _extract_template_ops(
                    producer.get("ops", []),
                    include_inactive=True,
                ),
                "producer_items": _normalize_template_op_items(
                    producer.get("ops", []),
                    include_inactive=True,
                ),
                "collect": copy.deepcopy(collect),
                "collect_contract": _resolve_branch_collect_contract(
                    {
                        "name": branch.get("name"),
                        "collect": collect,
                        "layers": resolved_layers,
                    },
                    config,
                ),
                "stitches": copy.deepcopy(footer_stitches),
            }
        )
    return plan


def _collect_template_ops(template: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> List[str]:
    if not isinstance(template, dict):
        return []
    cfg = config if isinstance(config, dict) else {}
    block_types = template.get("block_types") if isinstance(template.get("block_types"), dict) else {}
    sequence = template.get("sequence") if isinstance(template.get("sequence"), list) else []
    collected: List[str] = []
    for block_name in sequence:
        block = block_types.get(block_name)
        if not isinstance(block, dict):
            continue
        collected.extend(_extract_template_ops(block.get("header", [])))
        collected.extend(_collect_body_ops_for_validation(block.get("body", {}), cfg))
        for branch in _build_block_branch_plan(block, cfg):
            collected.extend(branch.get("producer_ops", []))
        collected.extend(
            item["op"] for item in _normalize_block_footer_items(block, cfg)
        )
    return _dedupe_preserve_order(collected)


def _template_declares_logits(template: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> bool:
    return "logits" in _collect_template_ops(template, config)


def _template_uses_rope(template: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> bool:
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    attention_contract = contract.get("attention_contract") if isinstance(contract.get("attention_contract"), dict) else {}
    rope_layout = _normalize_rope_layout_value(attention_contract.get("rope_layout"))
    if rope_layout == "none":
        return False
    if rope_layout in {"split", "pairwise", "partial_pairwise_concat", "multi_section_1d", "multi_section_2d"}:
        return True
    flags = template.get("flags", {}) if isinstance(template.get("flags"), dict) else {}
    rope_flag = str(flags.get("rope", "") or "").strip().lower()
    if rope_flag in {"rope", "rope_qk", "partial_rope_concat", "partial_pairwise_concat"}:
        return True
    template_ops = _collect_template_ops(template, config)
    return bool({"rope_qk", "rope_q", "mrope_qk", "partial_rope_concat"} & set(template_ops))


def _template_uses_kv_cache(template: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> bool:
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    attention_contract = contract.get("attention_contract") if isinstance(contract.get("attention_contract"), dict) else {}
    kv_layout = str(attention_contract.get("kv_layout", "") or "").strip().lower()
    if kv_layout in {
        "none",
        "ephemeral_full_context",
        "ephemeral",
        "encoder_context",
        # RWKV-7 keeps a per-layer recurrent state, not a token-indexed K/V
        # cache. Allocating kv_cache for it wastes hundreds of MB at 1.5B.
        "recurrent_rwkv7_state",
    }:
        return False
    if kv_layout:
        return True
    template_ops = _collect_template_ops(template, config)
    return bool({"attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"} & set(template_ops))


def _resolve_decode_kv_cache_dtype(template: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> str:
    cfg = config if isinstance(config, dict) else {}
    selected = _resolve_kv_cache_dtype(cfg)
    if selected != "fp32":
        return selected
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    attention_contract = contract.get("attention_contract") if isinstance(contract.get("attention_contract"), dict) else {}
    declared = str(attention_contract.get("decode_kv_cache_dtype", "") or "").strip().lower()
    return _resolve_kv_cache_dtype({"decode_kv_cache_dtype": declared or selected})


def _template_uses_persistent_cross_kv_cache(template: Dict[str, Any]) -> bool:
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    attention = (
        contract.get("attention_contract")
        if isinstance(contract.get("attention_contract"), dict)
        else {}
    )
    cross_attention = (
        attention.get("cross_attention")
        if isinstance(attention.get("cross_attention"), dict)
        else {}
    )
    cache = (
        cross_attention.get("projection_cache")
        if isinstance(cross_attention.get("projection_cache"), dict)
        else None
    )
    if cache is None:
        return False
    expected = {
        "populate_phase": "prefill",
        "reuse_phase": "decode",
        "invalidation": "encoder_memory_update",
        "storage": "layer_major_head_major_fp32",
    }
    if cache != expected:
        raise RuntimeError(
            "HARD CROSS-ATTENTION CACHE FAULT: projection_cache must declare "
            f"the supported immutable encoder-context schedule; expected={expected} got={cache}."
        )
    return True


def _backfill_template_runtime_flags(manifest: Dict[str, Any]) -> None:
    config = manifest.get("config")
    if not isinstance(config, dict):
        config = {}
        manifest["config"] = config
    template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    config.setdefault("_template_has_logits", _template_declares_logits(template, config))
    config.setdefault("_template_uses_kv_cache", _template_uses_kv_cache(template, config))
    config.setdefault("_template_uses_rope", _template_uses_rope(template, config))
    config.setdefault(
        "_template_uses_persistent_cross_kv_cache",
        _template_uses_persistent_cross_kv_cache(template),
    )
    config.setdefault("decode_kv_cache_dtype", _resolve_decode_kv_cache_dtype(template, config))


def _apply_prefill_policy_override(manifest: Dict[str, Any], requested: str) -> None:
    """Apply an explicit runtime policy override and retain its provenance."""
    policy = str(requested or "auto").strip().lower()
    if policy == "auto":
        return
    if policy not in {"batched", "sequential_decode"}:
        raise RuntimeError(f"unsupported prefill policy override: {requested}")

    config = manifest.get("config")
    if not isinstance(config, dict):
        config = {}
        manifest["config"] = config
    declared = str(config.get("prefill_policy") or "").strip().lower()
    config["prefill_policy_declared"] = declared or "unspecified"
    config["prefill_policy"] = policy
    config["prefill_policy_source"] = "cli_override"


def _backfill_vision_contract_config(manifest: Dict[str, Any]) -> None:
    config = manifest.get("config")
    if not isinstance(config, dict):
        config = {}
        manifest["config"] = config
    template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    vision_contract = contract.get("vision_contract") if isinstance(contract.get("vision_contract"), dict) else {}
    vision_position_contract = contract.get("vision_position_contract") if isinstance(contract.get("vision_position_contract"), dict) else {}
    attention_contract = contract.get("attention_contract") if isinstance(contract.get("attention_contract"), dict) else {}

    image_size = int(vision_contract.get("image_size", 0) or 0)
    patch_size = int(vision_contract.get("patch_size", 0) or 0)
    vision_channels = int(vision_contract.get("channels", 3) or 3)
    rope_layout = (
        attention_contract.get("rope_layout")
        if attention_contract.get("rope_layout") is not None
        else vision_position_contract.get("rope_layout")
    )
    rope_mode = attention_contract.get("rope_mode")
    rope_param_mode = attention_contract.get("rope_param_mode")
    position_rank = vision_position_contract.get("position_rank")

    if image_size > 0:
        config.setdefault("image_size", image_size)
    if patch_size > 0:
        config.setdefault("patch_size", patch_size)
    config.setdefault("vision_channels", vision_channels)
    if rope_layout is not None and str(rope_layout).strip():
        config.setdefault("rope_layout", str(rope_layout))
    if rope_mode is not None and str(rope_mode).strip():
        config.setdefault("rope_mode", str(rope_mode))
    if rope_param_mode is not None and str(rope_param_mode).strip():
        config.setdefault("rope_param_mode", str(rope_param_mode))
    if position_rank is not None:
        config.setdefault("position_rank", int(position_rank))

    if image_size > 0 and patch_size > 0:
        patches_h = image_size // patch_size
        patches_w = image_size // patch_size
        config.setdefault("vision_num_patches", patches_h * patches_w)
        config.setdefault("patch_dim", vision_channels * patch_size * patch_size)


def _resolve_template_quant_aliases(
    body_def: Any,
    config: Dict[str, Any],
    layer_idx: int,
) -> Dict[str, str]:
    if not isinstance(body_def, dict):
        return {}

    aliases: Dict[str, str] = {}
    common = body_def.get("quant_aliases_common")
    if isinstance(common, dict):
        for dst, src in common.items():
            dst_key = str(dst or "").strip()
            src_key = str(src or "").strip()
            if dst_key and src_key:
                aliases[dst_key] = src_key

    by_kind = body_def.get("quant_aliases_by_kind")
    if not isinstance(by_kind, dict):
        return aliases

    layer_kind = _resolve_config_layer_kind(
        config,
        layer_idx,
        kind_key=str(body_def.get("kind_config_key", "layer_kinds") or "layer_kinds"),
        interval_key=str(body_def.get("interval_config_key", "full_attention_interval") or "full_attention_interval"),
        periodic_kind=str(body_def.get("periodic_kind", "full_attention") or "full_attention"),
        default_kind=str(body_def.get("default_kind", "recurrent") or "recurrent"),
    )
    scoped = by_kind.get(layer_kind)
    if isinstance(scoped, dict):
        for dst, src in scoped.items():
            dst_key = str(dst or "").strip()
            src_key = str(src or "").strip()
            if dst_key and src_key:
                aliases[dst_key] = src_key
    return aliases


def _apply_layer_quant_aliases(
    layer_quant: Dict[str, Any],
    body_def: Any,
    config: Dict[str, Any],
    layer_idx: int,
) -> Dict[str, Any]:
    effective = dict(layer_quant or {})
    aliases = _resolve_template_quant_aliases(body_def, config, layer_idx)
    for dst, src in aliases.items():
        if dst not in effective and src in effective:
            effective[dst] = effective[src]

    # Canonical IR weight slots are intentionally older/stable names (w1/w2/w3),
    # while newer safetensors converters often emit semantic names
    # (mlp_gate/mlp_down/mlp_up). Keep this fallback in the lowerer so templates
    # do not need brittle per-source alias variants just to preserve dtype
    # propagation.
    canonical_aliases = {
        "wq": ("attn_q", "mla_q_proj"),
        "w1": ("ffn_gate", "mlp_gate"),
        "w2": ("ffn_down", "mlp_down"),
        "w3": ("ffn_up", "mlp_up"),
        "wo": ("attn_o", "out_proj", "mla_out_proj"),
        "mla_kv_a_proj": ("kv_a_proj",),
        "mla_kv_a_norm": ("kv_a_norm",),
        "mla_kv_b_proj": ("kv_b_proj",),
        "moe_expert_gate": ("expert_gate",),
        "moe_expert_up": ("expert_up",),
        "moe_expert_down": ("expert_down",),
        "moe_shared_gate": ("shared_gate",),
        "moe_shared_up": ("shared_up",),
        "moe_shared_down": ("shared_down",),
    }
    for dst, candidates in canonical_aliases.items():
        if dst in effective:
            continue
        for src in candidates:
            if src in effective:
                effective[dst] = effective[src]
                break

    return effective


def _apply_layer_quant_entry_fallback(
    layer_quant: Dict[str, Any],
    entry_dtype: Dict[str, str],
    layer_idx: int,
) -> Dict[str, Any]:
    """Resolve canonical layer weight-slot dtypes from the manifest entries.

    Manifests whose per-layer tensors are not named ``layer.{L}.*`` (RWKV-7
    keeps ``rwkv7.blocks.{L}.*``) carry no ``layer.{L}`` quant summary. Without
    this fallback provider selection defaults every slot to fp32 while the
    binder still maps the real entry, so selection and stored dtype disagree.
    Reuse the binder's ``WEIGHT_PATTERNS`` so both always resolve the same
    tensor.
    """
    effective = dict(layer_quant or {})
    # Existing summaries own provider selection (including architecture aliases).
    # Only synthesize a summary when the manifest supplies none for this layer.
    if effective:
        return effective
    token = str(layer_idx)
    for canonical, candidates in WEIGHT_PATTERNS.items():
        if canonical in effective:
            continue
        for candidate in candidates:
            if "{L}" not in candidate:
                continue
            dtype = entry_dtype.get(candidate.replace("{L}", token))
            if dtype:
                effective[canonical] = str(dtype).lower()
                break
    return effective


def _apply_header_quant_aliases(
    header_quant: Dict[str, Any],
    entry_dtype: Dict[str, str],
) -> Dict[str, Any]:
    """Resolve canonical non-layer weight slots from shared weight patterns."""
    effective = dict(header_quant or {})
    for canonical, candidates in WEIGHT_PATTERNS.items():
        if canonical in effective:
            continue
        for candidate in candidates:
            if "{L}" in candidate:
                continue
            dtype = effective.get(candidate) or entry_dtype.get(candidate)
            if dtype:
                effective[canonical] = str(dtype).lower()
                break
    return effective

def compute_matmul_dims(op_name: str, config: Dict) -> Tuple[Optional[int], Optional[int]]:
    """Compute output/input dims for matmul-like ops (gemv/gemm) and quantize ops."""
    embed = config.get("embed_dim", 896)
    heads = config.get("num_heads", 14)
    kv_heads = config.get("num_kv_heads", 2)
    head_dim = config.get("head_dim", 64)
    inter = config.get("intermediate_size", config.get("intermediate_dim", 4864))
    vocab = config.get("vocab_size", 0)
    patch_dim = int(config.get("patch_dim", 0) or 0)
    projector_in = int(config.get("projector_in_dim", embed * int(config.get("spatial_merge_factor", 1) or 1)) or 0)
    projector_hidden = int(config.get("projector_hidden_dim", projector_in) or 0)
    projector_out = int(config.get("projector_out_dim", config.get("projection_dim", embed)) or 0)

    q_gate_proj = int(config.get("q_gate_proj_dim", config.get("attn_q_gate_proj_dim", 0)) or 0)
    attn_gate_dim = int(config.get("attn_gate_dim", 0) or 0)
    if op_name in ("q_proj", "cross_q_proj"):
        return heads * head_dim, embed
    if op_name in ("assistant_pre_projection",):
        return embed, int(config.get("backbone_hidden_size", embed) or embed)
    if op_name in ("assistant_post_projection",):
        return int(config.get("backbone_hidden_size", embed) or embed), embed
    if op_name in ("qkv_packed_proj",):
        return (heads * head_dim) + 2 * (kv_heads * head_dim), embed
    if op_name in ("q_gate_proj",):
        if q_gate_proj <= 0:
            q_gate_proj = 2 * (heads * head_dim)
        return q_gate_proj, embed
    if op_name == "qsa_index_proj":
        return int(config.get("qsa_index_proj_dim", 0) or 0) or None, embed
    if op_name == "ple_key_proj":
        return int(config.get("hc_count", 1) or 1) * embed, int(config.get("ple_embed_dim", embed) or embed)
    if op_name == "ple_value_proj":
        return embed, int(config.get("ple_embed_dim", embed) or embed)
    if op_name == "attention_gate_projection":
        # Separate learned gate for gated attention (unlike q_gate_proj, which
        # denotes a packed Q+gate tensor).  Its width follows the attention
        # value/output width and remains a reusable projection semantic.
        gate_width = int(config.get("attn_gate_dim", 0) or 0)
        if gate_width <= 0:
            gate_width = heads * int(config.get("v_head_dim", head_dim) or head_dim)
        return gate_width, embed
    if op_name in ("k_proj", "v_proj", "cross_k_proj", "cross_v_proj"):
        return kv_heads * head_dim, embed
    recurrent_q = int(config.get("q_dim", 0) or 0)
    recurrent_k = int(config.get("k_dim", 0) or 0)
    recurrent_v = int(config.get("v_dim", 0) or 0)
    recurrent_gate = int(config.get("gate_dim", 0) or 0)
    recurrent_inner = int(config.get("ssm_inner_size", 0) or 0)
    if op_name in ("recurrent_qkv_proj",):
        packed = recurrent_q + recurrent_k + recurrent_v
        return (packed or None), embed
    if op_name in ("recurrent_gate_proj",):
        return (recurrent_inner or None), embed
    if op_name in ("recurrent_alpha_proj", "recurrent_beta_proj"):
        return (recurrent_gate or None), embed
    attn_out = config.get("attn_out_dim", heads * head_dim)
    if int(config.get("kv_lora_rank", 0) or 0) > 0 and int(config.get("v_head_dim", 0) or 0) > 0:
        attn_out = heads * int(config.get("v_head_dim", 0) or 0)
    if op_name in ("out_proj", "attn_proj", "cross_out_proj"):
        return embed, attn_out
    if op_name in ("recurrent_out_proj",):
        return embed, int(config.get("ssm_inner_size", attn_out))
    if op_name in (
        "rwkv7_r_proj",
        "rwkv7_k_proj",
        "rwkv7_v_proj",
        "rwkv7_out_proj",
    ):
        return embed, embed
    if op_name in ("mamba_in_proj",):
        return int(config.get("mamba_projection_size", 0) or 0) or None, embed
    if op_name in ("mamba_out_proj",):
        return embed, int(config.get("ssm_inner_size", config.get("mamba_intermediate_size", attn_out)) or attn_out)
    if op_name in ("moe_router",):
        return int(config.get("n_routed_experts", config.get("num_experts", 0)) or 0) or None, embed
    if op_name in ("kv_a_proj",):
        return int(config.get("kv_lora_rank", 0) or 0) + int(config.get("qk_rope_head_dim", 0) or 0), embed
    if op_name in ("moe_relu2_expert_mlp", "moe_swiglu_expert_mlp", "moe_swiglu_packed_expert_mlp"):
        return int(config.get("moe_intermediate_size", inter) or inter), embed
    if op_name in (
        "shared_relu2_expert_mlp",
        "shared_swiglu_expert_mlp",
        "gated_shared_swiglu_expert_mlp",
    ):
        return int(config.get("moe_shared_expert_intermediate_size", config.get("moe_intermediate_size", inter)) or inter), embed
    if op_name in ("mlp_gate_up",):
        return inter * 2, embed
    if op_name in ("mlp_up",):
        return inter, embed
    if op_name in ("mlp_gate",):
        return inter, embed
    if op_name in ("mlp_down",):
        return embed, inter
    if op_name in ("logits",):
        return vocab, embed
    if op_name in ("patch_proj", "patch_proj_aux"):
        return embed, patch_dim
    if op_name in ("projector_fc1",):
        return projector_hidden, projector_in
    if op_name in ("projector_fc2",):
        return projector_out, projector_hidden
    if op_name in ("branch_fc1",):
        return projector_hidden, projector_in
    if op_name in ("branch_fc2",):
        return projector_out, projector_hidden
    # Quantize ops: _input_dim is the size to quantize
    # quantize_input_0/1/2: quantize embed_dim (rmsnorm output before projections)
    # quantize_out_proj_input: quantize embed_dim (attention output)
    # quantize_mlp_down_input: quantize intermediate_size (swiglu output)
    # quantize_final_output: quantize embed_dim (footer rmsnorm output before logits)
    if op_name in ("quantize_input_0", "quantize_input_1", "quantize_input_2"):
        return embed, embed  # output_dim not used, but _input_dim = embed
    if op_name == "quantize_final_output":
        projector_in_dim = int(config.get("projector_in_dim", 0) or 0)
        if projector_in_dim > 0:
            return projector_in_dim, projector_in_dim
        return embed, embed  # output_dim not used, but _input_dim = embed
    if op_name in ("quantize_out_proj_input",):
        return attn_out, attn_out  # output_dim not used, but _input_dim = attn_out_dim
    if op_name in ("split_q_gate",):
        return attn_out, (attn_gate_dim or attn_out)
    if op_name in ("quantize_recurrent_out_proj_input",):
        recurrent_inner = int(config.get("ssm_inner_size", attn_out))
        return recurrent_inner, recurrent_inner
    if op_name in ("quantize_mamba_out_proj_input",):
        mamba_inner = int(config.get("mamba_intermediate_size", config.get("ssm_inner_size", attn_out)))
        return mamba_inner, mamba_inner
    if op_name in ("quantize_mlp_down_input",):
        return inter, inter  # _input_dim = intermediate_size
    return None, None


def _config_layer_int(config: Dict, key: str, layer: int, default: int) -> int:
    vals = config.get(key)
    if vals is None:
        return int(default)
    if not isinstance(vals, list):
        raise ValueError(f"{key} must be a per-layer integer list, got {type(vals).__name__}")
    if not 0 <= layer < len(vals):
        raise ValueError(f"{key} has no value for layer {layer}; length={len(vals)}")
    try:
        return int(vals[layer])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key}[{layer}] must be an integer, got {vals[layer]!r}") from exc


def apply_layer_attention_dims(op_name: str, params: Dict, layer: int, config: Dict) -> None:
    """Apply manifest/circuit dimensions without inferring a model family."""
    if layer < 0:
        return
    embed_dim = int(config.get("embed_dim", 0) or 0)
    num_heads = _config_layer_int(
        config,
        "layer_num_heads",
        layer,
        int(config.get("num_heads", config.get("num_attention_heads", 1)) or 0),
    )
    default_kv_heads = int(config.get("num_kv_heads", config.get("num_key_value_heads", num_heads)) or 0)
    num_kv_heads = _config_layer_int(config, "layer_num_kv_heads", layer, default_kv_heads)
    has_declared_kv_source = isinstance(config.get("layer_kv_source"), list)
    kv_source_layer = _config_layer_int(config, "layer_kv_source", layer, layer)
    source_num_kv_heads = _config_layer_int(
        config,
        "layer_num_kv_heads",
        kv_source_layer,
        default_kv_heads,
    )
    q_head_dim = _config_layer_int(config, "layer_q_head_dim", layer, int(config.get("head_dim", 0) or 0))
    k_head_dim = _config_layer_int(config, "layer_k_head_dim", layer, q_head_dim)
    v_head_dim = _config_layer_int(
        config,
        "layer_v_head_dim",
        layer,
        int(config.get("v_head_dim", k_head_dim) or k_head_dim),
    )
    source_k_head_dim = _config_layer_int(
        config,
        "layer_k_head_dim",
        kv_source_layer,
        k_head_dim,
    )
    source_v_head_dim = _config_layer_int(
        config,
        "layer_v_head_dim",
        kv_source_layer,
        v_head_dim,
    )
    q_dim = _config_layer_int(
        config,
        "layer_q_dim",
        layer,
        num_heads * q_head_dim,
    )
    attention_output_dim = _config_layer_int(
        config,
        "layer_attention_output_dim",
        layer,
        int(config.get("attn_out_dim", num_heads * v_head_dim) or (num_heads * v_head_dim)),
    )
    attention_gate_dim = _config_layer_int(
        config,
        "layer_attention_gate_dim",
        layer,
        int(config.get("attn_gate_dim", attention_output_dim) or attention_output_dim),
    )
    k_dim = num_kv_heads * k_head_dim
    v_dim = num_kv_heads * v_head_dim
    rotary_default = int(config.get("mrope_n_dims", config.get("rotary_dim", q_head_dim)) or q_head_dim)
    rotary_dim = _config_layer_int(config, "layer_rotary_dim", layer, rotary_default)
    sliding_window = _config_layer_int(config, "layer_sliding_window", layer, int(config.get("sliding_window", 0) or 0))
    rope_kinds = config.get("layer_rope_kind")
    rope_kind = str(rope_kinds[layer]) if isinstance(rope_kinds, list) and 0 <= layer < len(rope_kinds) else ("swa" if sliding_window > 0 else "full")
    if rope_kind == "swa":
        rope_freq_base = float(config.get("rope_theta_swa", 10000.0) or 10000.0)
    else:
        rope_freq_base = float(config.get("rope_theta", 1000000.0) or 1000000.0)

    attention_dimension_ops = {
        "q_gate_proj",
        "attention_gate_projection",
        "q_proj",
        "k_proj",
        "v_proj",
        "qk_norm",
        "qk_norm_no_weight_scaled",
        "q_norm",
        "v_norm",
        "rope_qk",
        "rope_q",
        "kv_cache_store",
        "attn",
        "attn_sliding",
        "attn_shared_kv",
        "attn_sliding_shared_kv",
        "attn_gate_softplus_mul",
        "attn_gate_sigmoid_mul",
        "out_proj",
        "quantize_out_proj_input",
    }
    if op_name in attention_dimension_ops:
        params["num_heads"] = num_heads
        params["num_kv_heads"] = num_kv_heads

    if op_name == "qkv_packed_proj":
        params["_output_dim"] = q_dim + k_dim + v_dim
        params["_input_dim"] = embed_dim
        return

    if op_name == "q_gate_proj":
        params["_output_dim"] = int(
            config.get("q_gate_proj_dim", config.get("attn_q_gate_proj_dim", q_dim * 2))
            or (q_dim * 2)
        )
        params["_input_dim"] = embed_dim
    elif op_name == "attention_gate_projection":
        params["_output_dim"] = attention_gate_dim
        params["_input_dim"] = embed_dim
        params["output_dim"] = attention_gate_dim
    elif op_name == "attn_gate_softplus_mul":
        # This provider consumes one scalar gate per head and broadcasts it
        # across that head's value channels.
        params["head_dim"] = v_head_dim
        params["state_dim"] = v_head_dim
    elif op_name == "attn_gate_sigmoid_mul":
        # Packed-Q/gate paths produce one gate per value channel. Circuits with
        # a separate gate projection declare its independent width explicitly.
        has_explicit_gate_width = (
            "attn_gate_dim" in config or "layer_attention_gate_dim" in config
        )
        gate_state_dim = (
            attention_gate_dim // max(1, num_heads)
            if has_explicit_gate_width
            else v_head_dim
        )
        if has_explicit_gate_width and attention_gate_dim % max(1, num_heads) != 0:
            raise ValueError(
                "attention gate width must be divisible by num_heads: "
                f"gate_dim={attention_gate_dim} num_heads={num_heads}"
            )
        params["head_dim"] = gate_state_dim
        params["state_dim"] = gate_state_dim
    elif op_name == "q_proj":
        params["_output_dim"] = q_dim
        params["_input_dim"] = embed_dim
        params["output_dim"] = q_dim
    elif op_name == "k_proj":
        params["_output_dim"] = k_dim
        params["_input_dim"] = embed_dim
        params["output_dim"] = k_dim
    elif op_name == "v_proj":
        params["_output_dim"] = v_dim
        params["_input_dim"] = embed_dim
        params["output_dim"] = v_dim
    elif op_name == "out_proj":
        params["_output_dim"] = embed_dim
        params["_input_dim"] = attention_output_dim
        params["input_dim"] = attention_output_dim
    elif op_name == "quantize_out_proj_input":
        params["_output_dim"] = attention_output_dim
        params["_input_dim"] = attention_output_dim
        params["input_dim"] = attention_output_dim
    elif op_name in (
        "qk_norm",
        "qk_norm_no_weight_scaled",
        "q_norm",
        "rope_qk",
        "rope_q",
        "kv_cache_store",
        "attn",
        "attn_sliding",
        "attn_shared_kv",
        "attn_sliding_shared_kv",
    ):
        params["head_dim"] = q_head_dim
        params["q_head_dim"] = q_head_dim
        params["k_head_dim"] = k_head_dim
        params["v_head_dim"] = v_head_dim
        params["q_dim"] = q_dim
        if op_name in ("q_norm", "rope_q"):
            params["k_dim"] = q_dim
            params["v_dim"] = q_dim
        elif (
            op_name in ("attn_shared_kv", "attn_sliding_shared_kv")
            and has_declared_kv_source
        ):
            if source_k_head_dim != q_head_dim or source_v_head_dim != q_head_dim:
                raise ValueError(
                    "shared-KV attention requires source K/V head dimensions to match Q: "
                    f"layer={layer} source={kv_source_layer} q={q_head_dim} "
                    f"k={source_k_head_dim} v={source_v_head_dim}"
                )
            params["num_kv_heads"] = source_num_kv_heads
            params["k_dim"] = source_num_kv_heads * source_k_head_dim
            params["v_dim"] = source_num_kv_heads * source_v_head_dim
        elif op_name in ("attn_shared_kv", "attn_sliding_shared_kv"):
            params["num_kv_heads"] = num_heads
            params["k_dim"] = q_dim
            params["v_dim"] = q_dim
        else:
            params["k_dim"] = k_dim
            params["v_dim"] = v_dim
        if op_name == "kv_cache_store":
            params["head_dim"] = k_head_dim
        params["rotary_dim"] = rotary_dim
        params["n_dims"] = rotary_dim
        params["rope_freq_base"] = rope_freq_base
        use_freq_factors = int(config.get("use_rope_freq_factors", 0) or 0)
        if isinstance(rope_kinds, list):
            use_freq_factors = 1 if rope_kind == "full" else 0
        params["use_rope_freq_factors"] = use_freq_factors if op_name in ("rope_qk", "rope_q") else 0
        if op_name in (
            "attn",
            "attn_sliding",
            "attn_shared_kv",
            "attn_sliding_shared_kv",
        ):
            kv_heads = params["num_kv_heads"]
            if num_heads <= 0 or kv_heads <= 0 or num_heads % kv_heads:
                raise ValueError(
                    f"HARD ATTENTION GEOMETRY FAULT: layer={layer} op={op_name} "
                    f"query_heads={num_heads} must form equal groups over kv_heads={kv_heads}"
                )
            if q_dim != num_heads * q_head_dim:
                raise ValueError(
                    f"HARD ATTENTION GEOMETRY FAULT: layer={layer} op={op_name} "
                    f"query_width={q_dim} expected={num_heads} heads * {q_head_dim} channels"
                )
            # Always overwrite the model-wide default. A zero in the
            # per-layer schedule denotes global attention and must clear a
            # stale sliding-window value inherited from an earlier IR pass.
            params["sliding_window"] = sliding_window
    elif op_name == "v_norm":
        params["head_dim"] = v_head_dim
        params["v_head_dim"] = v_head_dim
        params["embed_dim"] = v_dim
        params["d_model"] = v_dim
        params["aligned_embed_dim"] = v_dim
        params["_input_dim"] = v_dim
        params["_output_dim"] = v_dim


def load_kernel_registry() -> Dict:
    """Load the v8-local kernel registry."""
    registry_path = V8_ROOT / "kernel_maps" / "KERNEL_REGISTRY.json"
    with open(registry_path, 'r') as f:
        registry = json.load(f)

    kernels = registry.get("kernels", [])
    if not isinstance(kernels, list):
        kernels = []
        registry["kernels"] = kernels

    overlay_dir = V8_ROOT / "kernel_maps"
    if not overlay_dir.exists():
        return registry

    by_id = {
        str(kernel.get("id", "") or ""): kernel
        for kernel in kernels
        if isinstance(kernel, dict) and str(kernel.get("id", "") or "").strip()
    }
    for overlay_path in sorted(overlay_dir.glob("*.json")):
        upper_name = overlay_path.name.upper()
        if upper_name.startswith("KERNEL_") or overlay_path.name in {"kernel_bindings.json", "kernel_bindings.overlay.json"}:
            continue
        try:
            with open(overlay_path, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        kernel_id = str(doc.get("id", "") or "").strip()
        kernel_op = str(doc.get("op", "") or "").strip()
        if not kernel_id or not kernel_op:
            continue
        doc = copy.deepcopy(doc)
        doc.setdefault("name", kernel_id)
        doc.setdefault("_source_file", overlay_path.name)
        by_id[kernel_id] = doc

    registry["kernels"] = [by_id[key] for key in sorted(by_id.keys())]
    return registry


def load_manifest(manifest_path: Path) -> Dict:
    """Load weights manifest with template and quant summary."""
    return load_unique_json(manifest_path)


def _merge_external_config(manifest: Dict, manifest_path: Path) -> None:
    """Merge optional config.json into manifest["config"] (fill missing keys only)."""
    config = manifest.get("config", {}) or {}
    cfg_path = Path(manifest_path).parent / "config.json"
    if not cfg_path.exists():
        manifest["config"] = config
        return
    try:
        with open(cfg_path, "r") as f:
            external = json.load(f)
    except Exception as e:
        print(f"Warning: Failed to load config.json ({cfg_path}): {e}")
        manifest["config"] = config
        return

    # Map HF-style config keys to internal names
    mapped = {
        "embed_dim": external.get("hidden_size"),
        "num_layers": external.get("num_hidden_layers"),
        "num_heads": external.get("num_attention_heads"),
        "num_kv_heads": external.get("num_key_value_heads"),
        "context_length": external.get("max_position_embeddings"),
        "max_seq_len": external.get("max_position_embeddings"),
        "rms_eps": external.get("rms_norm_eps"),
        "rope_theta": external.get("rope_theta"),
        "rotary_dim": external.get("rotary_dim"),
        "rope_scaling_type": external.get("rope_scaling_type"),
        "rope_scaling_factor": external.get("rope_scaling_factor"),
        "rope_layout": external.get("rope_layout"),
        "rope_original_context_length": external.get("rope_original_context_length"),
        "rope_beta_fast": external.get("rope_beta_fast"),
        "rope_beta_slow": external.get("rope_beta_slow"),
        "rope_attn_factor": external.get("rope_attn_factor"),
        "attn_out_dim": external.get("attn_out_dim"),
        "sliding_window": external.get("sliding_window"),
        "intermediate_size": external.get("intermediate_size"),
        "vocab_size": external.get("vocab_size"),
        "model": external.get("model_type"),
        "model_name": external.get("model_name"),
        "finetune": external.get("finetune"),
        "chat_template": external.get("chat_template"),
    }

    for k, v in mapped.items():
        if v is None:
            continue
        config.setdefault(k, v)

    manifest["config"] = config


def _normalize_manifest_config(config: Dict) -> Dict:
    """Normalize aliases and derive canonical dimensions for IR/codegen."""
    out = dict(config or {})

    def _pick(*keys, default=None):
        for key in keys:
            if key in out and out[key] is not None:
                return out[key]
        return default

    embed_dim = _pick("embed_dim", "hidden_size", "n_embd", "d_model")
    num_heads = _pick("num_heads", "num_attention_heads", "n_head")
    num_kv_heads = _pick("num_kv_heads", "num_key_value_heads", "n_kv_head", default=num_heads)
    head_dim = _pick("head_dim")
    context_length = _pick(
        "context_length",
        "context_len",
        "max_seq_len",
        "max_position_embeddings",
        "context_window",
    )

    if embed_dim is not None:
        embed_dim = int(embed_dim)
        out["embed_dim"] = embed_dim
    if num_heads is not None:
        num_heads = int(num_heads)
        out["num_heads"] = num_heads
    if num_kv_heads is not None:
        out["num_kv_heads"] = int(num_kv_heads)

    if head_dim is None and embed_dim is not None and num_heads:
        if embed_dim % int(num_heads) == 0:
            head_dim = embed_dim // int(num_heads)
    if head_dim is not None:
        out["head_dim"] = int(head_dim)

    if context_length is not None:
        out["context_length"] = int(context_length)
        out.setdefault("max_seq_len", int(context_length))

    image_size = _pick("image_size")
    image_height = _pick("image_height", "image_h", default=image_size)
    image_width = _pick("image_width", "image_w", default=image_size)
    if image_size is not None:
        out["image_size"] = int(image_size)
    if image_height is not None:
        out["image_height"] = int(image_height)
    if image_width is not None:
        out["image_width"] = int(image_width)

    # RoPE config (fallbacks remain model-agnostic and are overridden by converter when present)
    out["rope_theta"] = float(_pick("rope_theta", "rope_base", "theta", default=10000.0))
    out["rms_eps"] = float(_pick("rms_eps", "rms_norm_eps", default=1e-6))
    out["rotary_dim"] = int(_pick("rotary_dim", default=out.get("head_dim", 64)))
    rope_scaling = out.get("rope_scaling") if isinstance(out.get("rope_scaling"), dict) else {}
    out["rope_scaling_type"] = str(
        _pick("rope_scaling_type", default=rope_scaling.get("type", "none"))
    )
    out["rope_scaling_factor"] = float(
        _pick("rope_scaling_factor", default=rope_scaling.get("factor", 1.0))
    )
    rope_layout_value = _pick("rope_layout")
    if rope_layout_value is not None and str(rope_layout_value).strip():
        out["rope_layout"] = str(rope_layout_value)
    rope_param_mode_value = _pick("rope_param_mode")
    if rope_param_mode_value is not None and str(rope_param_mode_value).strip():
        out["rope_param_mode"] = str(rope_param_mode_value)
    out["rope_original_context_length"] = int(
        _pick(
            "rope_original_context_length",
            default=rope_scaling.get(
                "original_max_position_embeddings", out.get("context_length", 0)
            ),
        )
    )
    out["rope_beta_fast"] = float(
        _pick("rope_beta_fast", default=rope_scaling.get("beta_fast", 0.0))
    )
    out["rope_beta_slow"] = float(
        _pick("rope_beta_slow", default=rope_scaling.get("beta_slow", 0.0))
    )
    out["rope_attn_factor"] = float(_pick("rope_attn_factor", default=1.0))
    out["rope_mscale"] = float(
        _pick("rope_mscale", default=rope_scaling.get("mscale", 1.0))
    )
    out["rope_mscale_all_dim"] = float(
        _pick("rope_mscale_all_dim", default=rope_scaling.get("mscale_all_dim", 1.0))
    )

    # Clamp rotary_dim to head_dim for safety
    if out.get("head_dim") is not None:
        head_dim = int(out["head_dim"])
        if out.get("rotary_dim", head_dim) > head_dim:
            out["rotary_dim"] = head_dim
    q_gate_proj_dim = _pick("q_gate_proj_dim", "attn_q_gate_proj_dim")
    if q_gate_proj_dim is not None:
        out["q_gate_proj_dim"] = int(q_gate_proj_dim)
    ssm_state = _pick("ssm_state_size")
    ssm_groups = _pick("ssm_group_count", "n_groups")
    ssm_heads = _pick("ssm_time_step_rank", "mamba_num_heads")
    ssm_inner = _pick("ssm_inner_size")
    mamba_head_dim_value = _pick("mamba_head_dim")
    projection_layout = str(out.get("ssm_projection_layout", "qkv_gate") or "qkv_gate").strip().lower()
    if projection_layout not in {"qkv_gate", "mamba2_v_qk_dt"}:
        raise ValueError(f"unsupported ssm_projection_layout: {projection_layout!r}")
    if ssm_inner is None and projection_layout == "mamba2_v_qk_dt" and ssm_heads is not None and mamba_head_dim_value is not None:
        ssm_inner = int(ssm_heads) * int(mamba_head_dim_value)
    ssm_conv_kernel = _pick("ssm_conv_kernel", "conv_kernel")
    if ssm_state is not None:
        out["ssm_state_size"] = int(ssm_state)
    if ssm_groups is not None:
        out["ssm_group_count"] = int(ssm_groups)
    if ssm_heads is not None:
        out["ssm_time_step_rank"] = int(ssm_heads)
        if projection_layout == "mamba2_v_qk_dt":
            out["mamba_num_heads"] = int(ssm_heads)
    if mamba_head_dim_value is not None:
        out["mamba_head_dim"] = int(mamba_head_dim_value)
    if ssm_inner is not None:
        out["ssm_inner_size"] = int(ssm_inner)
    if ssm_conv_kernel is not None:
        out["ssm_conv_kernel"] = int(ssm_conv_kernel)
        history_mode = str(out.get("ssm_conv_history_mode", "kernel_width_minus_one") or "kernel_width_minus_one")
        if history_mode == "kernel_width":
            out["ssm_conv_history"] = max(int(ssm_conv_kernel), 0)
        elif history_mode == "kernel_width_minus_one":
            out["ssm_conv_history"] = max(int(ssm_conv_kernel) - 1, 0)
        else:
            raise ValueError(f"unsupported ssm_conv_history_mode: {history_mode!r}")
    if None not in (ssm_state, ssm_groups, ssm_heads, ssm_inner):
        if projection_layout == "mamba2_v_qk_dt":
            # Runtime dt clamp follows time_step_limit. time_step_min/max are
            # initialization ranges and must not clamp forward activations.
            # Use (0, 0) to disable the CK clamp for PyTorch's default (0, inf).
            limit = out.get("time_step_limit")
            if isinstance(limit, (list, tuple)) and len(limit) >= 2:
                dt_lo = float(limit[0] or 0.0)
                try:
                    dt_hi = float(limit[1])
                except Exception:
                    dt_hi = float("inf")
                if dt_hi == float("inf"):
                    dt_lo, dt_hi = 0.0, 0.0
            else:
                dt_lo, dt_hi = 0.0, 0.0
            out["mamba_dt_min"] = dt_lo
            out["mamba_dt_max"] = dt_hi
            if int(ssm_groups) > 0:
                out["mamba_norm_group_size"] = int(ssm_inner) // int(ssm_groups)
            v_dim = int(ssm_inner)
            q_dim = int(ssm_state) * int(ssm_groups)
            conv_dim = v_dim + q_dim + q_dim
            out["q_dim"] = q_dim
            out["k_dim"] = q_dim
            out["v_dim"] = v_dim
            out["gate_dim"] = v_dim
            out["mamba_intermediate_size"] = v_dim
            out["mamba_conv_dim"] = conv_dim
            out["mamba_projection_size"] = v_dim + conv_dim + int(ssm_heads)
            out["ssm_conv_channels"] = conv_dim
            out.setdefault("ssm_conv_history", max(int(out.get("ssm_conv_kernel", 0) or 0), 0))
            out.setdefault("rope_freq_base", float(out.get("rope_theta", 10000.0) or 10000.0))
            out.setdefault("use_rope_freq_factors", 0)
        else:
            q_dim = int(ssm_state) * int(ssm_groups)
            v_dim = int(ssm_inner)
            out["q_dim"] = q_dim
            out["k_dim"] = q_dim
            out["v_dim"] = v_dim
            out["gate_dim"] = int(ssm_heads)
            out["ssm_conv_channels"] = q_dim + q_dim + v_dim
        out["recurrent_num_heads"] = int(ssm_heads)
        out["recurrent_head_dim"] = int(v_dim // int(ssm_heads)) if int(ssm_heads) else int(ssm_state)
        state_layout = str(out.get("recurrent_state_layout", "grouped_state") or "grouped_state")
        if state_layout == "heads_head_dim_state":
            out["recurrent_state_heads"] = int(ssm_heads)
            out["recurrent_state_rows"] = int(out["recurrent_head_dim"])
            out["recurrent_state_cols"] = int(ssm_state)
        elif state_layout != "grouped_state":
            raise ValueError(f"unsupported recurrent_state_layout: {state_layout!r}")
    attn_value_head_dim = int(out.get("v_head_dim", out.get("head_dim", 0)) or 0)
    attn_out = _pick(
        "attn_out_dim",
        default=(int(out.get("num_heads", 0) or 0) * attn_value_head_dim),
    )
    if attn_out is not None:
        out["attn_out_dim"] = int(attn_out)
    if out.get("q_gate_proj_dim") is None and out.get("attn_out_dim") is not None:
        out["q_gate_proj_dim"] = int(out["attn_out_dim"]) * 2
    if out.get("attn_gate_dim") is None and out.get("q_gate_proj_dim") is not None and out.get("attn_out_dim") is not None:
        out["attn_gate_dim"] = max(int(out["q_gate_proj_dim"]) - int(out["attn_out_dim"]), 0)
    if not out.get("attn_gate_dim") and out.get("attn_out_dim") is not None:
        out["attn_gate_dim"] = int(out["attn_out_dim"])
    out.setdefault("num_seqs", 1)
    return out


def _resolve_declared_context(manifest: Dict[str, Any]) -> int:
    """Return the model's declared context capacity, failing closed if absent.

    The manifest is the single source of truth. Config aliases must agree with
    each other and with any top-level declaration; a disagreement means the
    artifact was hand-edited or written by two different converters.
    """
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    fields = {f"config.{key}": config.get(key) for key in ("context_length", "max_seq_len")}
    fields["context_length"] = manifest.get("context_length")
    declared = {}
    for field, value in fields.items():
        if value is None:
            continue
        if type(value) is not int or value <= 0:
            raise BuildDiagnosticError(
                f"{field} must be a positive integer",
                code="CKE-V8-CONTEXT-UNDECLARED", stage="input_validation",
                category="user_configuration", summary="invalid declared context length",
                remediation="Regenerate the manifest with an integer capacity.",
                observed={"field": field, "value": value},
            )
        declared[field] = value

    if not declared:
        raise BuildDiagnosticError(
            "manifest declares no context capacity",
            code="CKE-V8-CONTEXT-UNDECLARED",
            stage="input_validation",
            category="user_configuration",
            summary="the manifest does not declare config.context_length or max_seq_len",
            remediation=(
                "Regenerate the manifest with the converter so that "
                "context_length is written from release metadata, or add an "
                "explicit config.context_length."
            ),
            observed={"config_keys": sorted(str(k) for k in config.keys())},
        )

    distinct = sorted({value for value in declared.values()})
    if len(distinct) != 1:
        raise BuildDiagnosticError(
            f"manifest declares conflicting context capacities: {declared}",
            code="CKE-V8-CONTEXT-CONFLICT",
            stage="input_validation",
            category="user_configuration",
            summary="manifest context length declarations disagree",
            remediation=(
                "Regenerate the manifest with the converter; config.context_length, "
                "config.max_seq_len, and top-level context_length must match."
            ),
            observed={"declared": declared},
        )
    return distinct[0]


def _resolve_context_capacity(
    manifest: Dict[str, Any], requested: Optional[int]
) -> Dict[str, Any]:
    """Validate the requested context against the manifest and canonicalize it.

    The manifest's declared capacity is the default and the only source of
    truth. Circuits may opt into a wider runtime window via
    ``context_capacity_policy='recurrent_runtime_window'`` plus an explicit
    ``hard_context_limit`` ceiling.
    """
    config = manifest.get("config")
    if not isinstance(config, dict):
        config = {}
        manifest["config"] = config
    declared_context = _resolve_declared_context(manifest)
    defaults = manifest.get("template", {}).get("contract", {}).get("runtime_defaults", {})
    for field, default in (("context_capacity_policy", "declared"), ("hard_context_limit", None)):
        if field in config and config[field] != defaults.get(field, default):
            raise RuntimeError(f"context policy mismatch: config.{field} disagrees with circuit")

    context_policy = str(
        config.get("context_capacity_policy") or "declared"
    ).strip().lower()
    if context_policy not in {"declared", "recurrent_runtime_window"}:
        raise RuntimeError(
            "HARD CONTEXT POLICY FAULT: unsupported context_capacity_policy "
            f"{context_policy!r}; expected 'declared' or 'recurrent_runtime_window'"
        )
    hard_context_limit = config.get("hard_context_limit")
    if hard_context_limit is not None:
        try:
            hard_context_limit = int(hard_context_limit)
        except (TypeError, ValueError):
            raise RuntimeError(
                "HARD CONTEXT POLICY FAULT: hard_context_limit must be an integer, "
                f"got {config.get('hard_context_limit')!r}"
            ) from None
        if hard_context_limit <= 0:
            raise RuntimeError(
                "HARD CONTEXT POLICY FAULT: hard_context_limit must be positive"
            )
    if context_policy == "recurrent_runtime_window" and hard_context_limit is None:
        raise RuntimeError(
            "HARD CONTEXT POLICY FAULT: context_capacity_policy="
            "'recurrent_runtime_window' requires contract.runtime_defaults."
            "hard_context_limit"
        )
    if hard_context_limit is not None and declared_context > hard_context_limit:
        raise BuildDiagnosticError(
            "manifest declares a context capacity above the hard runtime limit",
            code="CKE-V8-CONTEXT-CAPACITY",
            stage="input_validation",
            category="user_configuration",
            summary="declared context length exceeds the declared hard context limit",
            remediation=(
                "Regenerate the manifest with a context length no greater than "
                "the circuit's hard_context_limit, or raise that limit deliberately."
            ),
            observed={
                "declared_context_length": declared_context,
                "hard_context_limit": hard_context_limit,
                "context_capacity_policy": context_policy,
            },
        )

    requested_context = int(requested) if requested is not None else None
    if requested_context is None:
        effective_context = declared_context
        context_source = "manifest"
    elif requested_context <= 0:
        observed = {
            "requested_context_len": requested_context,
            "declared_context_length": declared_context,
        }
        if hard_context_limit is not None:
            observed["hard_context_limit"] = hard_context_limit
        raise BuildDiagnosticError(
            "requested context length is outside the declared model capacity",
            code="CKE-V8-CONTEXT-CAPACITY",
            stage="input_validation",
            category="user_configuration",
            summary="requested context length must be positive",
            remediation=(
                "Choose a positive --context-len, or omit the flag to use the "
                "manifest's declared context_length."
            ),
            observed=observed,
        )
    else:
        context_source = "cli_override"
        if context_policy == "recurrent_runtime_window":
            if requested_context > int(hard_context_limit):
                raise BuildDiagnosticError(
                    "requested context length exceeds the hard runtime limit",
                    code="CKE-V8-CONTEXT-CAPACITY",
                    stage="input_validation",
                    category="user_configuration",
                    summary="requested context length cannot be represented by the runtime",
                    remediation=(
                        "Choose --context-len no greater than the circuit's "
                        f"hard_context_limit ({hard_context_limit}), or omit the flag "
                        f"to use the manifest's trained capacity ({declared_context})."
                    ),
                    observed={
                        "requested_context_len": requested_context,
                        "declared_context_length": declared_context,
                        "hard_context_limit": int(hard_context_limit),
                        "context_capacity_policy": context_policy,
                    },
                )
            if requested_context > declared_context:
                print(
                    f"Warning: --context-len {requested_context} exceeds the trained "
                    f"context capacity {declared_context}; "
                    f"the hard runtime limit is {hard_context_limit}."
                )
        elif requested_context > declared_context:
            raise BuildDiagnosticError(
                "requested context length is outside the declared model capacity",
                code="CKE-V8-CONTEXT-CAPACITY",
                stage="input_validation",
                category="user_configuration",
                summary="requested context length cannot be represented by the model manifest",
                remediation=(
                    "Choose a positive --context-len no greater than the manifest's "
                    "context_length, or regenerate the manifest for the intended capacity."
                ),
                observed={
                    "requested_context_len": requested_context,
                    "declared_context_length": declared_context,
                },
            )
        effective_context = requested_context

    config["declared_context_length"] = declared_context
    config["context_length"] = effective_context
    config["context_len"] = effective_context
    config["max_seq_len"] = effective_context
    config["context_capacity_source"] = context_source
    config["context_capacity_policy"] = context_policy
    if hard_context_limit is not None:
        config["hard_context_limit"] = hard_context_limit
    return {
        "effective": effective_context,
        "declared": declared_context,
        "policy": context_policy,
        "hard_limit": hard_context_limit,
        "source": context_source,
    }


def _single_block_template(template: Dict[str, Any], block_name: str) -> Dict[str, Any]:
    block_def = copy.deepcopy(_template_block_def(template, block_name))
    if not block_def:
        raise RuntimeError(f"Template block '{block_name}' is missing from block_types")

    out = copy.deepcopy(template)
    out["sequence"] = [block_name]
    out["block_types"] = {block_name: block_def}
    return out


def _block_config_overrides(template: Dict[str, Any], block_name: str) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}

    template_block_configs = template.get("block_configs", {})
    if isinstance(template_block_configs, dict):
        cfg = template_block_configs.get(block_name)
        if isinstance(cfg, dict):
            overrides.update(copy.deepcopy(cfg))

    block_def = _template_block_def(template, block_name)
    block_cfg = block_def.get("config")
    if isinstance(block_cfg, dict):
        overrides.update(copy.deepcopy(block_cfg))

    return overrides


def _component_template_for_block(template: Dict[str, Any], block_name: str) -> Optional[Dict[str, Any]]:
    components = template.get("resolved_components")
    if not isinstance(components, dict):
        return None
    ref = components.get(block_name)
    if not isinstance(ref, dict):
        raise RuntimeError(
            f"HARD CIRCUIT COMPONENT FAULT: sequence block {block_name!r} has no resolved component"
        )
    circuit_name = str(ref.get("circuit", "") or "").strip().lower()
    source_block = str(ref.get("block", "") or "").strip()
    component = _load_builtin_template_doc(circuit_name)
    if component is None or not _template_block_def(component, source_block):
        raise RuntimeError(
            f"HARD CIRCUIT COMPONENT FAULT: resolved component {block_name!r} is unavailable: "
            f"{circuit_name}.{source_block}"
        )
    return _single_block_template(component, source_block)


def _component_config_for_block(
    template: Dict[str, Any], config: Dict[str, Any], block_name: str
) -> Dict[str, Any]:
    components = template.get("resolved_components")
    ref = components.get(block_name) if isinstance(components, dict) else None
    if not isinstance(ref, dict):
        return _normalize_manifest_config(config)
    path = str(ref.get("config_path", "") or "").strip()
    selected: Any = config
    if path:
        for part in path.split("."):
            if not isinstance(selected, dict) or part not in selected:
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: component {block_name!r} references missing "
                    f"config_path {path!r}"
                )
            selected = selected[part]
        if not isinstance(selected, dict):
            raise RuntimeError(
                f"HARD CIRCUIT COMPONENT FAULT: component {block_name!r} config_path {path!r} "
                "must resolve to an object"
            )
    merged = _normalize_manifest_config(selected)
    requirements = ref.get("config_requires")
    if requirements is not None:
        if not isinstance(requirements, dict):
            raise RuntimeError(
                f"HARD CIRCUIT COMPONENT FAULT: component {block_name!r} config_requires must be an object"
            )
        for key, expected in requirements.items():
            actual = merged.get(str(key))
            if actual != expected:
                raise RuntimeError(
                    f"HARD CIRCUIT COMPONENT FAULT: component {block_name!r} requires config "
                    f"{key}={expected!r}, got {actual!r}"
                )
    return merged


def build_block_manifest(manifest: Dict[str, Any], block_name: str) -> Dict[str, Any]:
    manifest = _hydrate_manifest_template(copy.deepcopy(manifest))
    template = manifest.get("template", {})
    if not isinstance(template, dict):
        raise RuntimeError("Manifest template is missing or invalid")

    block_manifest = copy.deepcopy(manifest)
    component_template = _component_template_for_block(template, block_name)
    block_manifest["template"] = component_template or _single_block_template(template, block_name)

    merged_config = _component_config_for_block(
        template,
        block_manifest.get("config", {}),
        block_name,
    )
    merged_config.update(_block_config_overrides(template, block_name))
    normalized_config = _normalize_manifest_config(merged_config)
    block_manifest["config"] = _apply_circuit_runtime_defaults(
        normalized_config,
        block_manifest["template"],
        source=f"component:{block_name}",
    )
    block_manifest["block_name"] = block_name

    return block_manifest


def build_block_manifests(manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    manifest = _hydrate_manifest_template(copy.deepcopy(manifest))
    template = manifest.get("template", {})
    if not isinstance(template, dict):
        return []

    blocks: List[Dict[str, Any]] = []
    for index, block_name in enumerate(_template_sequence(template)):
        block_manifest = build_block_manifest(manifest, block_name)
        block_manifest["block_index"] = index
        blocks.append(block_manifest)
    return blocks


def resolve_stitch_contract_providers(contract: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve circuit-declared stitch providers without model-family logic."""
    resolved = copy.deepcopy(contract)
    providers = resolved.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise RuntimeError("HARD CIRCUIT STITCH FAULT: stitch contract requires providers")
    registry = load_kernel_registry()
    kernels = {
        str(kernel.get("id")): kernel
        for kernel in registry.get("kernels", [])
        if isinstance(kernel, dict) and str(kernel.get("id", "") or "").strip()
    }
    for provider_name, reference in providers.items():
        if not isinstance(reference, dict):
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} must be an object"
            )
        kernel_id = str(reference.get("kernel_id", "") or "").strip()
        operation = str(reference.get("op", "") or "").strip()
        interface = str(reference.get("operation_interface", "") or "").strip()
        if not kernel_id or not operation or not interface:
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} must declare "
                "kernel_id, op, and operation_interface"
            )
        kernel = kernels.get(kernel_id)
        if not isinstance(kernel, dict):
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} references "
                f"missing kernel {kernel_id!r}"
            )
        if str(kernel.get("op", "") or "") != operation:
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} operation mismatch: "
                f"circuit={operation!r} map={kernel.get('op')!r}"
            )
        if str(kernel.get("operation_interface", "") or "") != interface:
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} interface mismatch: "
                f"circuit={interface!r} map={kernel.get('operation_interface')!r}"
            )
        implementation = kernel.get("impl") if isinstance(kernel.get("impl"), dict) else {}
        function = str(implementation.get("function", "") or "").strip()
        declaration = str(implementation.get("c_declaration", "") or "").strip()
        if not function or not declaration:
            raise RuntimeError(
                f"HARD CIRCUIT STITCH FAULT: provider {provider_name!r} has no callable implementation"
            )
        reference["resolved_function"] = function
        reference["resolved_declaration"] = declaration
        reference["resolved_sources"] = list(implementation.get("sources") or [])
    return resolved


def build_stitch_plan(manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest = _hydrate_manifest_template(copy.deepcopy(manifest))
    template = manifest.get("template", {})
    if not isinstance(template, dict):
        raise RuntimeError("Manifest template is missing or invalid")

    sequence = _template_sequence(template)
    template_stitch = template.get("stitch", [])
    edges: List[Dict[str, Any]] = []

    if isinstance(template_stitch, list) and template_stitch:
        for edge in template_stitch:
            if isinstance(edge, dict):
                resolved_edge = copy.deepcopy(edge)
                contract = resolved_edge.get("required_contract")
                if isinstance(contract, dict) and contract.get("providers") is not None:
                    resolved_edge["required_contract"] = resolve_stitch_contract_providers(contract)
                edges.append(resolved_edge)
    else:
        if isinstance(template.get("resolved_components"), dict) and len(sequence) > 1:
            raise RuntimeError(
                "HARD CIRCUIT STITCH FAULT: composed circuits require explicit stitch edges; "
                "implicit sequential stitching is forbidden"
            )
        for src, dst in zip(sequence, sequence[1:]):
            edges.append(
                {
                    "from": src,
                    "to": dst,
                    "kind": "sequential",
                    "from_output": "output",
                    "to_input": "input",
                }
            )

    blocks: List[Dict[str, Any]] = []
    for block_manifest in build_block_manifests(manifest):
        blocks.append(
            {
                "name": block_manifest.get("block_name"),
                "index": block_manifest.get("block_index"),
                "config": copy.deepcopy(block_manifest.get("config", {})),
            }
        )

    return {
        "format": "v8-stitch-plan",
        "version": 1,
        "template_name": str(template.get("name", "") or ""),
        "sequence": sequence,
        "components": copy.deepcopy(template.get("resolved_components", {})),
        "blocks": blocks,
        "edges": edges,
    }


def build_template_branch_plan(manifest: Dict[str, Any]) -> Dict[str, Any]:
    manifest = _hydrate_manifest_template(copy.deepcopy(manifest))
    template = manifest.get("template", {})
    if not isinstance(template, dict):
        raise RuntimeError("Manifest template is missing or invalid")

    config = manifest.get("config", {}) if isinstance(manifest.get("config"), dict) else {}
    blocks: List[Dict[str, Any]] = []
    for index, block_name in enumerate(_template_sequence(template)):
        block_def = _template_block_def(template, block_name)
        block_cfg = copy.deepcopy(config)
        block_cfg.update(_block_config_overrides(template, block_name))
        blocks.append(
            {
                "name": block_name,
                "index": index,
                "branches": _build_block_branch_plan(block_def, block_cfg),
            }
        )

    return {
        "format": "v8-template-branch-plan",
        "version": 1,
        "template_name": str(template.get("name", "") or ""),
        "sequence": _template_sequence(template),
        "blocks": blocks,
    }


def _block_artifact_dirname(block_index: int, block_name: str) -> str:
    safe_name = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in block_name)
    return f"{block_index + 1:02d}_{safe_name}"


def write_block_manifests(manifest: Dict[str, Any], output_dir: Path) -> List[Dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    written: List[Dict[str, Any]] = []
    for block_manifest in build_block_manifests(manifest):
        block_name = str(block_manifest.get("block_name", "") or "")
        block_index = int(block_manifest.get("block_index", 0) or 0)
        block_dir = output_dir / _block_artifact_dirname(block_index, block_name)
        block_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = block_dir / "weights_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(block_manifest, f, indent=2)
        written.append(
            {
                "block_name": block_name,
                "block_index": block_index,
                "artifact_dir": str(block_dir),
                "manifest_path": str(manifest_path),
            }
        )

    return written


def _normalize_rope_layout_value(value: Any) -> str:
    rope_layout = str(value or "").strip().lower()
    aliases = {
        "standard": "split",
        "cos_sin_split": "split",
        "split_half": "split",
        "half": "split",
        "pairwise": "pairwise",
        "interleaved": "pairwise",
        "even_odd": "pairwise",
        "mrope": "multi_section_1d",
        "multi_section": "multi_section_1d",
        "multi_section_text": "multi_section_1d",
    }
    return aliases.get(rope_layout, rope_layout)


def _resolve_rope_qk_kernel(
    config: Dict,
    template_kernels: Dict[str, Any],
    mode: str = "",
) -> str:
    rope_layout = _normalize_rope_layout_value(config.get("rope_layout"))
    rope_param_mode = str(config.get("rope_param_mode", "") or "").strip().lower()
    phase_key = f"rope_qk_{mode}" if mode else ""
    override = str(
        (template_kernels.get(phase_key) if phase_key else None)
        or template_kernels.get("rope_qk")
        or ""
    ).strip()

    if not override:
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: rope_qk requires an exact circuit kernel mapping "
            f"for phase={mode!r}, rope_layout={rope_layout!r}, "
            f"rope_param_mode={rope_param_mode!r}."
        )
    if rope_layout == "pairwise" and "pairwise" not in override.lower():
        raise RuntimeError(
            f"HARD KERNEL RESOLUTION FAULT: pairwise RoPE cannot use {override!r}."
        )
    return override


def _resolve_position_embeddings_kernel(config: Dict, template_kernels: Dict[str, Any]) -> str:
    kernel_spec = template_kernels.get("position_embeddings")
    if isinstance(kernel_spec, dict):
        policy = str(config.get("position_interpolation_policy", "default") or "default").strip().lower()
        selected = kernel_spec.get(policy)
        if not selected:
            raise RuntimeError(
                "HARD KERNEL RESOLUTION FAULT: position_embeddings has no exact circuit "
                f"kernel mapping for interpolation policy {policy!r}."
            )
        return str(selected)
    if not kernel_spec:
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: position_embeddings requires an exact circuit kernel mapping."
        )
    return str(kernel_spec)


def _resolve_patchify_kernel(
    config: Dict, template_kernels: Dict[str, Any], header_quant: Dict[str, str]
) -> str:
    kernel_spec = template_kernels.get("patchify")
    if not isinstance(kernel_spec, dict):
        return str(kernel_spec or "im2patch")
    storage = str(config.get("vision_patch_operand_storage", "fp32") or "").strip().lower()
    selected = kernel_spec.get(storage)
    if not selected:
        raise RuntimeError(
            f"HARD KERNEL RESOLUTION FAULT: patchify has no circuit provider "
            f"for operand storage {storage!r}."
        )
    if storage == "fp16":
        for key in ("patch_emb", "patch_emb_aux"):
            dtype = str(header_quant.get(key, "") or "").strip().lower()
            if dtype not in ("fp32", "f32"):
                raise RuntimeError(
                    f"HARD KERNEL RESOLUTION FAULT: {storage} patch operand storage "
                    f"requires {key} FP32 weights, got {dtype!r}."
                )
    return str(selected)


def _require_phase_kernel_mapping(
    template_kernels: Dict[str, Any], operation: str, phase: str
) -> str:
    """Return an exact circuit-owned phase provider or fail closed."""
    kernel_id = str(
        template_kernels.get(f"{operation}_{phase}", "") or ""
    ).strip()
    if not kernel_id:
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: "
            f"{operation}.{phase} requires an exact circuit kernel mapping."
        )
    return kernel_id
