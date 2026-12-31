"""Construct execution and initialization Call IR."""

import copy
import json
import math
from typing import List, Dict, Any, Optional, Tuple

from .configuration import (
    _contract_selector_matches,
    _dtype_size_bytes,
)
from .kernel_maps import WEIGHT_TO_KERNEL_INPUT
from .circuits import (
    _normalize_manifest_config,
    _validate_planned_call_constant_spans,
    _validated_call_constants,
    _validated_runtime_scalar_bindings,
    load_kernel_registry,
)
from .ir_lower_2 import (
    load_kernel_bindings,
    load_kernel_call_abis,
    load_kernel_weight_preparations,
)


def _c_scalar_expr(value: Any) -> str:
    """Render a lowered scalar value as a valid C expression."""
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def _is_bias_call_weight(key: str, weight_info: Dict) -> bool:
    if WEIGHT_TO_KERNEL_INPUT.get(key) == "bias":
        return True
    key_lc = str(key or "").lower()
    explicit_bias_aliases = {
        "bq", "bk", "bv", "bo", "b1", "b2", "bqkv",
        "final_ln_bias", "patch_bias",
    }
    if key_lc in explicit_bias_aliases or key_lc.endswith("_b") or "bias" in key_lc:
        return True
    weight_name = str((weight_info or {}).get("name", "")).lower()
    return ".bias" in weight_name or weight_name.endswith("bias")


def _select_first_non_bias_call_weight(weights: Dict) -> Optional[Tuple[str, Dict]]:
    for key, value in weights.items():
        if not _is_bias_call_weight(key, value):
            return key, value
    return None


def generate_ir_lower_3(lowered_ir: Dict, mode: str) -> Dict:
    """
    IR Lower 3: Emit call-ready ops with ordered args (function + expr list).
    This removes all semantic ambiguity for codegen.
    """
    legacy_bindings = load_kernel_bindings()
    kernel_call_abis = load_kernel_call_abis(legacy_bindings=legacy_bindings)
    kernel_weight_preparations = load_kernel_weight_preparations()
    physical_maps = {
        str(kernel.get("id", "")): kernel
        for kernel in load_kernel_registry().get("kernels", [])
        if isinstance(kernel, dict) and kernel.get("id")
    }
    ops = lowered_ir.get("operations", lowered_ir.get("ops", []))
    config = lowered_ir.get("config", {})
    dtype_map = {
        "fp32": "0",
        "bf16": "1",
        "fp16": "2",
        "int8": "3",
        "int4": "4",
        "q4_0": "5",
        "q4_1": "6",
        "q4_k": "7",
        "q6_k": "8",
        "q8_0": "9",
        "q8_k": "10",
        "q5_0": "11",
        "q5_1": "12",
    }

    def ptr_expr(base: str, offset: object, cast: Optional[str]) -> str:
        off = str(offset)
        expr = f"{base} + {off}"
        return f"({cast})({expr})" if cast else expr

    def parse_int_literal(expr: object) -> Optional[int]:
        raw = str(expr or "").strip()
        if not raw:
            return None
        # Accept C integer suffixes (e.g. 123u, 456UL).
        while raw and raw[-1] in ("u", "U", "l", "L"):
            raw = raw[:-1]
        try:
            return int(raw, 0)
        except Exception:
            return None

    def arg_by_source(args_list: List[Dict[str, str]], source_key: str) -> Optional[Dict[str, str]]:
        for item in args_list:
            if str(item.get("source", "")) == source_key:
                return item
        return None

    def select_from_dict(name: str, dct: Dict, aliases: Dict[str, List[str]]) -> Optional[Dict]:
        if name in dct:
            return dct[name]
        for alt in aliases.get(name, []):
            if alt in dct:
                return dct[alt]
        if len(dct) == 1:
            return next(iter(dct.values()))
        return None

    def is_bias_weight_binding(key: str, winfo: Dict) -> bool:
        return _is_bias_call_weight(key, winfo)

    def select_weight(name: str, weights: Dict, alt: Optional[List[str]] = None) -> Optional[Tuple[str, Dict]]:
        if name in weights:
            return name, weights[name]
        if alt:
            for a in alt:
                if a in weights:
                    return a, weights[a]
        if name == "_first_weight":
            return _select_first_non_bias_call_weight(weights)
        if name == "_bias":
            for k, v in weights.items():
                if is_bias_weight_binding(k, v):
                    return k, v
        # Try reverse map: kernel input name -> IR weight key
        for k, v in weights.items():
            mapped = WEIGHT_TO_KERNEL_INPUT.get(k)
            if mapped == name or (name == "_bias" and mapped == "bias"):
                return k, v
        return None

    call_ops = []
    all_errors = []

    memory = lowered_ir.get("memory", {})
    arena = memory.get("arena", {})
    weights_base = int(arena.get("weights_base", 0))
    activations_base = int(arena.get("activations_base", 0))
    layout_mode = arena.get("mode", "region")
    weight_define = {e.get("name"): e.get("define") for e in memory.get("weights", {}).get("entries", [])}
    act_buffers = memory.get("activations", {}).get("buffers", [])
    act_define = {b.get("name"): b.get("define") for b in act_buffers}
    act_offset = {b.get("name"): int(b.get("offset", 0)) for b in act_buffers}
    use_bump_base = bool(arena) or any(weight_define.values()) or any(act_define.values())

    def activation_off_expr(buf_name: str, offset: object) -> str:
        """
        Preserve sub-buffer addressing when a logical activation binding points
        at a scoped slice inside a larger physical buffer.

        The template/lowered graph owns the stitch contract. If a binding
        carries an activation_offset beyond the logical buffer's base offset
        (for example a per-layer recurrent state slice), do not collapse it
        back to the bare buffer macro here.
        """
        offset_i = int(offset)
        macro = act_define.get(buf_name)
        if not macro:
            return str(activations_base + offset_i)
        base_off = act_offset.get(buf_name)
        if base_off is None:
            return macro
        delta = offset_i - int(base_off)
        if delta == 0:
            return macro
        sign = "+" if delta > 0 else "-"
        return f"({macro} {sign} {abs(delta)})"

    for op in ops:
        func = op.get("function", op.get("kernel", "unknown"))
        kernel_id = str(op.get("kernel", "") or "").strip()
        call_abi_entry = kernel_call_abis.get(kernel_id)
        op_name = op.get("op", "")
        layout_bridge = op_name in (
            "transpose_qkv_to_head_major",
            "transpose_kv_to_head_major",
            "transpose_attn_out_to_token_major",
            "transpose_cross_q_to_head_major",
            "transpose_cross_kv_to_head_major",
            "transpose_cross_attn_out_to_token_major",
        )
        if layout_bridge and call_abi_entry is not None:
            # Lower 1 marks an in-place buffer move. The selected converter
            # owns its out-of-place C function and physical direction.
            conversion = physical_maps.get(kernel_id, {}).get("layout_conversion", {})
            expected = ("token_major_contiguous", "head_major_contiguous")
            if op_name.endswith("_to_token_major"):
                expected = expected[::-1]
            if (conversion.get("from_layout"), conversion.get("to_layout")) != expected:
                raise RuntimeError(f"HARD CALL ABI FAULT: {kernel_id!r} cannot implement {op_name!r}")
            if func == "transpose_inplace":
                func = call_abi_entry["function"]
        governed = "resolved_contract" in op or "resolved_execution" in op
        binding_owner = "kernel_map" if call_abi_entry is not None else "legacy_compatibility"
        if call_abi_entry is not None:
            if call_abi_entry["function"] != func:
                raise RuntimeError(
                    f"HARD CALL ABI FAULT: kernel map {kernel_id!r} resolves function "
                    f"{call_abi_entry['function']!r}, but LoweredIR carries {func!r}."
                )
            binding = call_abi_entry["call_abi"]
        elif governed:
            binding = None
        else:
            binding = legacy_bindings.get(func)
        op_errors = []
        op_warnings = []

        # Keep explicit transpose placeholder ops in lowered_call.
        # Prefill codegen materializes the data movement based on op type.
        # If we drop these ops here, generated prefill C skips all required
        # token-major <-> head-major transposes and attention consumes wrong layouts.
        if layout_bridge:
            transpose_op = {
                "idx": op.get("idx", -1),
                "kernel": kernel_id,
                "function": func,
                "op": op_name,
                "layer": op.get("layer", -1),
                "section": op.get("section", ""),
                "args": [],
                "errors": [],
                "warnings": [],
                "resolved_physical_execution": {
                    "provider_id": kernel_id,
                    "layout_conversion": copy.deepcopy(
                        physical_maps.get(kernel_id, {}).get("layout_conversion", {})
                    ),
                },
            }
            if op_name == "transpose_kv_to_head_major":
                params = op.get("params") or {}
                tokens = int(params.get("_m", params.get("seq_len", 0)) or 0)
                heads = int(params.get("num_kv_heads", 0) or 0)
                head_dim = int(params.get("head_dim", 0) or 0)
                if tokens <= 0 or heads <= 0 or head_dim <= 0:
                    raise RuntimeError(
                        f"layer {op.get('layer')}: K/V layout bridge requires resolved "
                        "positive token, KV-head, and head-width geometry"
                    )
                transpose_op["layout_bridge"] = {
                    "num_tokens": tokens,
                    "num_kv_heads": heads,
                    "head_dim": head_dim,
                }
            if "_cross_kv_kind" in op:
                transpose_op["_cross_kv_kind"] = op["_cross_kv_kind"]
            if "_cross_encoder_tokens_runtime" in op:
                transpose_op["_cross_encoder_tokens_runtime"] = bool(
                    op["_cross_encoder_tokens_runtime"]
                )
            for cross_dim in (
                "_cross_num_heads",
                "_cross_encoder_tokens",
                "_cross_head_dim",
            ):
                if cross_dim in op:
                    transpose_op[cross_dim] = int(op[cross_dim])
            call_ops.append(transpose_op)
            continue

        if not binding:
            if governed:
                op_errors.append(
                    f"Resolved kernel '{kernel_id}' is missing map-owned call_abi; "
                    "fix the kernel map rather than adding a compiler fallback"
                )
            else:
                op_errors.append(f"Missing legacy binding for function '{func}'")
            call_ops.append({
                "idx": op.get("idx", -1),
                "function": func,
                "op": op.get("op", ""),
                "layer": op.get("layer", -1),
                "section": op.get("section", ""),
                "args": [],
                "errors": op_errors,
                "warnings": op_warnings,
            })
            all_errors.append({"idx": op.get("idx", -1), "function": func, "error": op_errors[0]})
            continue

        activations = op.get("activations", {})
        outputs = op.get("outputs", {})
        null_outputs = {str(name) for name in (op.get("null_outputs") or [])}
        weights = op.get("weights", {})
        scratch_list = op.get("scratch", [])
        scratch = {s.get("name"): s for s in scratch_list if s.get("name")}
        params = op.get("params", {})
        call_constants = _validated_call_constants(op, physical_maps[kernel_id])

        # Aliases for activation/output key lookups (handles case differences between bindings and IR)
        act_aliases = {
            "tokens": ["token_ids", "tokens"],
            "input": ["input", "a", "A", "x", "X"],
            "a": ["A", "a", "input"],  # GEMM uses "A" in IR, "a" in binding
            "x": ["x", "X", "input"],  # GEMV uses "x"
            "src": ["src", "input", "a", "A"],  # memcpy source
        }
        out_aliases = {
            "out": ["output", "out", "out_token", "C", "c"],
            "c": ["C", "c", "output"],  # GEMM uses "C" in IR, "c" in binding
            "y": ["y", "Y", "output"],  # GEMV output
            "dst": ["dst", "output"],  # memcpy destination
        }

        args = []
        for param in binding.get("params", []):
            src = param.get("source", "")
            name = param.get("name", "")
            cast = param.get("cast")
            resolved_weight_ref = None

            if src.startswith("activation:"):
                key = src.split(":", 1)[1]
                info = select_from_dict(key, activations, act_aliases)
                if not info:
                    op_errors.append(f"{func}.{name}: missing activation '{key}'")
                    expr = "NULL"
                else:
                    offset = info.get("activation_offset", 0)
                    buf_name = info.get("buffer", key)
                    if use_bump_base:
                        off_expr = activation_off_expr(buf_name, offset)
                        expr = ptr_expr("model->bump", off_expr, cast or "const float*")
                    else:
                        expr = ptr_expr("ACT", offset, cast or "const float*")

            elif src.startswith("output:"):
                key = src.split(":", 1)[1]
                runtime_result_names = [
                    length_name
                    for length_name, result_name in
                    op.get("produces_runtime_lengths", {}).items()
                    if result_name == key
                ]
                info = select_from_dict(key, outputs, out_aliases)
                if len(runtime_result_names) > 1:
                    op_errors.append(f"{func}.{name}: ambiguous runtime length output '{key}'")
                    expr = "NULL"
                elif len(runtime_result_names) == 1:
                    if not info:
                        op_errors.append(f"{func}.{name}: missing declared output '{key}'")
                    expr = f"&runtime_extents.{runtime_result_names[0]}"
                elif not info:
                    if key in null_outputs:
                        expr = "NULL"
                    else:
                        op_errors.append(f"{func}.{name}: missing output '{key}'")
                        expr = "NULL"
                else:
                    offset = info.get("activation_offset", 0)
                    buf_name = info.get("buffer", key)
                    if use_bump_base:
                        off_expr = activation_off_expr(buf_name, offset)
                        expr = ptr_expr("model->bump", off_expr, cast or "float*")
                    else:
                        expr = ptr_expr("ACT", offset, cast or "float*")

            elif src.startswith("scratch:"):
                key = src.split(":", 1)[1]
                info = scratch.get(key)
                if not info and len(scratch) == 1:
                    info = next(iter(scratch.values()))
                if not info:
                    op_errors.append(f"{func}.{name}: missing scratch '{key}'")
                    expr = "NULL"
                else:
                    offset = info.get("scratch_offset", 0)
                    buf_name = info.get("buffer") or info.get("name", key)
                    if use_bump_base:
                        if info.get("runtime_expr"):
                            expr = f"({cast or 'float*'}){info['runtime_expr']}"
                        else:
                            off_expr = activation_off_expr(buf_name, offset)
                            expr = ptr_expr("model->bump", off_expr, cast or "float*")
                    else:
                        expr = ptr_expr("ACT", offset, cast or "float*")

            elif src.startswith("scratch_size:"):
                key = src.split(":", 1)[1]
                info = scratch.get(key)
                if not info and len(scratch) == 1:
                    info = next(iter(scratch.values()))
                if not info:
                    op_errors.append(f"{func}.{name}: missing scratch size '{key}'")
                    expr = "0"
                else:
                    expr = str(int(info.get("size", 0) or 0))

            elif src.startswith("scratch_elements:"):
                key = src.split(":", 1)[1]
                info = scratch.get(key)
                if not info:
                    op_errors.append(f"{func}.{name}: missing scratch elements '{key}'")
                    expr = "0"
                else:
                    size = int(info.get("size", 0) or 0)
                    dtype = str(info.get("dtype", ""))
                    if dtype not in {"fp32", "bf16", "fp16", "i32", "int32"}:
                        op_errors.append(f"{func}.{name}: unsupported scratch element dtype '{dtype}'")
                        expr = "0"
                    else:
                        item_size = _dtype_size_bytes(dtype)
                        if size <= 0 or size % item_size:
                            op_errors.append(f"{func}.{name}: invalid scratch byte extent '{key}'")
                            expr = "0"
                        else:
                            expr = str(size // item_size)

            elif src.startswith("weight_f:"):
                key = src.split(":", 1)[1]
                alt = param.get("alt", None)
                sel = select_weight(key, weights, alt)
                if not sel:
                    op_warnings.append(f"{func}.{name}: missing weight_f '{key}', using NULL")
                    expr = "NULL"
                else:
                    _, winfo = sel
                    offset = winfo.get("bump_offset", 0)
                    wname = winfo.get("name")
                    resolved_weight_ref = wname or resolved_weight_ref
                    macro = weight_define.get(wname)
                    if use_bump_base:
                        off_expr = macro if macro else str(weights_base + int(offset))
                        expr = ptr_expr("model->bump", off_expr, cast or "float*")
                    else:
                        expr = ptr_expr("model->bump_weights", offset, cast or "float*")

            elif src.startswith("weight:"):
                key = src.split(":", 1)[1]
                sel = select_weight(key, weights, param.get("alt", None))
                if not sel:
                    op_errors.append(f"{func}.{name}: missing weight '{key}'")
                    expr = "NULL"
                else:
                    _, winfo = sel
                    offset = winfo.get("bump_offset", 0)
                    wname = winfo.get("name")
                    resolved_weight_ref = wname or resolved_weight_ref
                    macro = weight_define.get(wname)
                    if use_bump_base:
                        off_expr = macro if macro else str(weights_base + int(offset))
                        expr = ptr_expr("model->bump", off_expr, cast or "const void*")
                    else:
                        expr = ptr_expr("model->bump_weights", offset, cast or "const void*")

            elif src.startswith("dim:"):
                key = src.split(":", 1)[1]
                if key in params:
                    expr = _c_scalar_expr(params[key])
                elif key == "max_seq_len":
                    # Prefer context_length override when present (e.g., --context-len)
                    if "context_length" in config:
                        expr = str(config["context_length"])
                    elif "context_len" in config:
                        expr = str(config["context_len"])
                    elif key in config:
                        expr = str(config[key])
                    else:
                        op_errors.append(f"{func}.{name}: missing dim '{key}'")
                        expr = "0"
                elif key == "kv_lora_input_dim":
                    expr = str(int(config.get("kv_lora_rank", 0) or 0) + int(config.get("qk_rope_head_dim", 0) or 0))
                elif key == "kv_cache_head_dim":
                    k_head = int(config.get("mla_k_head_dim", config.get("max_k_head_dim", config.get("head_dim", 1))) or config.get("head_dim", 1) or 1)
                    v_head = int(config.get("mla_v_head_dim", config.get("max_v_head_dim", config.get("v_head_dim", config.get("head_dim", 1)))) or config.get("v_head_dim", config.get("head_dim", 1)) or 1)
                    base = int(config.get("head_dim", 1) or 1)
                    expr = str(max(k_head, v_head, base))
                elif key == "moe_shared_expert_intermediate_size":
                    if op.get("op") == "farskip_routed_shared_combine":
                        shared_width = params.get("I")
                        if not isinstance(shared_width, int) or shared_width <= 0:
                            op_errors.append(f"{func}.{name}: missing bound shared expert width")
                            expr = "0"
                        else:
                            expr = str(shared_width)
                    elif key in config:
                        expr = str(config[key])
                    else:
                        expr = str(int(config.get("moe_intermediate_size", 0) or 0) * max(1, int(config.get("n_shared_experts", 1) or 1)))
                elif key in config:
                    expr = _c_scalar_expr(config[key])
                elif key == "intermediate_size" and "intermediate_dim" in config:
                    expr = str(config["intermediate_dim"])
                else:
                    op_errors.append(f"{func}.{name}: missing dim '{key}'")
                    expr = "0"

            elif src.startswith("param:"):
                key = src.split(":", 1)[1]
                if key in params:
                    expr = _c_scalar_expr(params[key])
                else:
                    op_errors.append(f"{func}.{name}: missing param '{key}'")
                    expr = "0"

            elif src.startswith("config:"):
                key = src.split(":", 1)[1]
                if key in config:
                    val = config[key]
                    if isinstance(val, str):
                        expr = f'"{val}"'
                    elif isinstance(val, bool):
                        expr = "1" if val else "0"
                    else:
                        expr = str(val)
                else:
                    op_errors.append(f"{func}.{name}: missing config '{key}'")
                    expr = "0"

            elif src.startswith("runtime:"):
                key = src.split(":", 1)[1]
                layer = op.get("layer", 0)
                kv_layer = int(op.get("_kv_cache_read_layer", layer))
                try:
                    kv_cache_head_dim = int(config.get("kv_cache_head_dim", config.get("head_dim", 1)) or config.get("head_dim", 1) or 1)
                except Exception:
                    kv_cache_head_dim = int(config.get("head_dim", 1) or 1)
                if kv_cache_head_dim <= 0:
                    kv_cache_head_dim = 1
                layer_k_offsets = config.get("layer_k_cache_offset") if isinstance(config.get("layer_k_cache_offset"), list) else []
                layer_v_offsets = config.get("layer_v_cache_offset") if isinstance(config.get("layer_v_cache_offset"), list) else []
                compact_kv_layout = bool(layer_k_offsets or layer_v_offsets)
                valid_compact_kv_layer = (
                    0 <= kv_layer < len(layer_k_offsets)
                    and 0 <= kv_layer < len(layer_v_offsets)
                    and int(layer_k_offsets[kv_layer]) >= 0
                    and int(layer_v_offsets[kv_layer]) >= 0
                )
                if (
                    compact_kv_layout
                    and valid_compact_kv_layer
                ):
                    k_expr = f"(model->kv_cache + {int(layer_k_offsets[kv_layer])}ULL*MAX_SEQ_LEN)"
                    v_expr = f"(model->kv_cache + {int(layer_v_offsets[kv_layer])}ULL*MAX_SEQ_LEN)"
                    k_expr_f16 = f"(model->kv_cache_f16 + {int(layer_k_offsets[kv_layer])}ULL*MAX_SEQ_LEN)"
                    v_expr_f16 = f"(model->kv_cache_f16 + {int(layer_v_offsets[kv_layer])}ULL*MAX_SEQ_LEN)"
                elif not compact_kv_layout:
                    k_expr = f"(model->kv_cache + ((size_t){kv_layer}*2)*NUM_KV_HEADS*MAX_SEQ_LEN*{kv_cache_head_dim})"
                    v_expr = f"(model->kv_cache + ((size_t){kv_layer}*2+1)*NUM_KV_HEADS*MAX_SEQ_LEN*{kv_cache_head_dim})"
                    k_expr_f16 = f"(model->kv_cache_f16 + ((size_t){kv_layer}*2)*NUM_KV_HEADS*MAX_SEQ_LEN*{kv_cache_head_dim})"
                    v_expr_f16 = f"(model->kv_cache_f16 + ((size_t){kv_layer}*2+1)*NUM_KV_HEADS*MAX_SEQ_LEN*{kv_cache_head_dim})"
                else:
                    k_expr = v_expr = k_expr_f16 = v_expr_f16 = "0"
                audio_runtime_exprs = {
                    "audio_wav_bytes": "audio_wav_bytes",
                    "audio_wav_byte_count": "audio_wav_byte_count",
                    "audio_window_start_frame": "audio_window_start_frame",
                    "audio_mono": "audio_mono",
                    "audio_mono_capacity": "audio_mono_capacity",
                    "audio_wav_info": "audio_wav_info",
                    "audio_source_frames": "audio_source_frames",
                    "audio_source_rate": "audio_source_rate",
                    "audio_resampled": "audio_resampled",
                    "audio_resampled_frames": "audio_resampled_frames",
                    "audio_subsampling_output_frames": "audio_subsampling_output_frames",
                    "hidden_state": "audio_tdt_hidden_state",
                    "cell_state": "audio_tdt_cell_state",
                }
                extent_contract = op.get("runtime_extent_contract", {})
                declared_lengths = extent_contract.get("runtime_lengths", {}) if isinstance(extent_contract, dict) else {}
                declared_constants = extent_contract.get("runtime_constants", {}) if isinstance(extent_contract, dict) else {}
                scalar_bindings = _validated_runtime_scalar_bindings(
                    op, physical_maps[kernel_id])
                if key in scalar_bindings:
                    expr = f"runtime_extents.{scalar_bindings[key]}"
                elif key in declared_lengths:
                    expr = f"runtime_extents.{key}"
                elif key in call_constants:
                    expr = str(call_constants[key])
                elif key in declared_constants:
                    expr = str(declared_constants[key])
                elif key in audio_runtime_exprs:
                    expr = audio_runtime_exprs[key]
                elif key in ("kv_cache_k_layer", "kv_k"):
                    if compact_kv_layout and not valid_compact_kv_layer:
                        op_errors.append(
                            f"{func}.{name}: layer {kv_layer} does not own compact KV storage"
                        )
                    expr = k_expr
                elif key in ("kv_cache_v_layer", "kv_v"):
                    if compact_kv_layout and not valid_compact_kv_layer:
                        op_errors.append(
                            f"{func}.{name}: layer {kv_layer} does not own compact KV storage"
                        )
                    expr = v_expr
                elif key == "kv_cache_k_layer_f16":
                    expr = k_expr_f16
                elif key == "kv_cache_v_layer_f16":
                    expr = v_expr_f16
                elif key == "kv_cache_k_layer_u16":
                    expr = k_expr_f16
                elif key == "kv_cache_v_layer_u16":
                    expr = v_expr_f16
                elif key == "rope_cos":
                    expr = "model->rope_cos"
                elif key == "rope_sin":
                    expr = "model->rope_sin"
                elif key == "rope_cos_mla_positioned":
                    rope_half = max(1, int(config.get("qk_rope_head_dim", config.get("head_dim", 2)) or 2) // 2)
                    if mode == "decode":
                        expr = f"(model->rope_cos + (size_t)model->pos * (size_t){rope_half})"
                    else:
                        expr = "model->rope_cos"
                elif key == "rope_sin_mla_positioned":
                    rope_half = max(1, int(config.get("qk_rope_head_dim", config.get("head_dim", 2)) or 2) // 2)
                    if mode == "decode":
                        expr = f"(model->rope_sin + (size_t)model->pos * (size_t){rope_half})"
                    else:
                        expr = "model->rope_sin"
                elif key == "pos":
                    expr = "model->rope_pos" if name == "pos_offset" else "model->pos"
                elif key == "seq_len":
                    expr = str(params.get("seq_len", 1))
                elif key in ("kv_tokens", "cache_len"):
                    if mode == "decode":
                        expr = "model->pos + 1"
                    else:
                        expr = str(params.get("seq_len", 1))
                elif key == "prefill_start_pos":
                    if mode != "prefill":
                        op_errors.append(f"{func}.{name}: prefill_start_pos is invalid in {mode} mode")
                        expr = "0"
                    else:
                        # Call IR names persistent runtime state, not a local
                        # variable owned by one generated prefill function.
                        expr = "model->pos"
                elif key == "layer":
                    expr = str(layer)
                elif key == "multimodal_segment_lengths":
                    expr = "NULL"
                elif key in ("multimodal_num_segments", "multimodal_singleton_tail"):
                    expr = "0"

                else:
                    op_errors.append(f"{func}.{name}: unknown runtime '{key}'")
                    expr = "0"
                if cast:
                    expr = f"({cast})({expr})"

            elif src.startswith("entry:"):
                from native_entry_binding_v8 import resolve_entry_argument
                try:
                    expr = resolve_entry_argument(
                        config.get("native_entry"), physical_maps[kernel_id],
                        next(p for p in physical_maps[kernel_id]["call_abi"]["params"]
                             if p["name"] == name))
                except ValueError as error:
                    op_errors.append(f"{func}.{name}: {error}")
                    expr = "0"

            elif src.startswith("const:"):
                expr = src.split(":", 1)[1]

            elif src == "resolved:kernel_selector":
                resolved = op.get("resolved_contract")
                selector = resolved.get("selector") if isinstance(resolved, dict) else None
                if not isinstance(selector, str) or not selector.strip():
                    op_errors.append(
                        f"{func}.{name}: resolved contract has no explicit kernel selector"
                    )
                    expr = "0"
                else:
                    expr = selector.strip()

            elif src == "null":
                expr = "NULL"

            elif src.startswith("dtype_weight:"):
                key = src.split(":", 1)[1]
                sel = select_weight(key, weights)
                if not sel:
                    op_errors.append(f"{func}.{name}: missing dtype weight '{key}'")
                    expr = "0"
                else:
                    _, winfo = sel
                    dtype_str = str(winfo.get("dtype", "")).lower()
                    resolved_weight_ref = str(winfo.get("name") or resolved_weight_ref or "")
                    if dtype_str in dtype_map:
                        expr = dtype_map[dtype_str]
                    else:
                        op_errors.append(f"{func}.{name}: unknown weight dtype '{dtype_str}'")
                        expr = "0"

            elif src.startswith("dtype:"):
                key = src.split(":", 1)[1]
                if key in dtype_map:
                    expr = dtype_map[key]
                else:
                    op_errors.append(f"{func}.{name}: unknown dtype '{key}'")
                    expr = "0"

            else:
                op_errors.append(f"{func}.{name}: unknown source '{src}'")
                expr = "0"

            arg_doc = {
                "name": name,
                "source": src,
                "expr": expr,
            }
            # Record cross-attention extents semantically after resolving the
            # map-owned ABI source. Prefill codegen uses these call-IR labels to
            # distinguish active decoder rows from immutable encoder rows.
            if (
                op_name in ("cross_k_proj", "cross_v_proj")
                and str(name).lower() == "m"
                and src in {"dim:_m", "runtime:seq_len"}
            ):
                arg_doc["source"] = "dim:encoder_memory_length"
                if bool(config.get("dynamic_encoder_memory_length", False)):
                    arg_doc["source"] = "runtime:encoder_memory_tokens"
                    arg_doc["expr"] = "model->encoder_memory_tokens"
            elif (
                op_name == "cross_attn"
                and str(name).lower() == "query_tokens"
                and src == "dim:query_tokens"
            ):
                arg_doc["source"] = "runtime:query_tokens"
            elif (
                op_name == "cross_attn"
                and str(name).lower() == "key_tokens"
                and bool(config.get("dynamic_encoder_memory_length", False))
            ):
                arg_doc["source"] = "runtime:encoder_memory_tokens"
                arg_doc["expr"] = "model->encoder_memory_tokens"
            if src.startswith(("activation:", "output:", "scratch:")):
                info = None
                if src.startswith("activation:"):
                    info = select_from_dict(src.split(":", 1)[1], activations, act_aliases)
                elif src.startswith("output:"):
                    output_key = src.split(":", 1)[1]
                    if output_key not in op.get("produces_runtime_lengths", {}).values():
                        info = select_from_dict(output_key, outputs, out_aliases)
                elif src.startswith("scratch:"):
                    info = scratch.get(src.split(":", 1)[1]) or (next(iter(scratch.values())) if len(scratch) == 1 else None)
                if isinstance(info, dict):
                    resolved_buffer_ref = str(info.get("buffer") or info.get("name") or "").strip()
                    if resolved_buffer_ref:
                        arg_doc["buffer_ref"] = resolved_buffer_ref
            if resolved_weight_ref:
                arg_doc["weight_ref"] = resolved_weight_ref
            args.append(arg_doc)

        if call_constants and not op_errors:
            _validate_planned_call_constant_spans(
                call_constants, physical_maps[kernel_id], args,
                lowered_ir.get("memory", {}),
            )
        if op_errors:
            all_errors.append({
                "idx": op.get("idx", -1),
                "function": func,
                "errors": op_errors,
            })

        resolved_contract = copy.deepcopy(op.get("resolved_contract")) if op.get("resolved_contract") else None
        if resolved_contract is not None and resolved_contract.get("function") != func:
            raise RuntimeError(
                f"HARD CONTRACT FAULT: call-ready IR function {func!r} differs from resolved "
                f"function {resolved_contract.get('function')!r} for {resolved_contract.get('operation')}. "
                "Code generation must emit the resolved decision without reselection."
            )
        call_op = {
            "idx": op.get("idx", -1),
            "function": func,
            "op": op.get("op", ""),
            "layer": op.get("layer", -1),
            "section": op.get("section", ""),
            "args": args,
            "errors": op_errors,
            "warnings": op_warnings,
            "call_abi": {
                "version": int(binding.get("version", 0) or 0),
                "owner": binding_owner,
                "kernel_id": kernel_id,
                "source_file": call_abi_entry["source_file"] if call_abi_entry else "kernel_bindings*.json",
                **(
                    {"last_token_dispatch": binding["last_token_dispatch"]}
                    if binding and binding.get("last_token_dispatch")
                    else {}
                ),
            },
        }
        if call_abi_entry and call_abi_entry.get("prefill_history_scope"):
            call_op["prefill_history_scope"] = call_abi_entry["prefill_history_scope"]
        if call_abi_entry and call_abi_entry.get("prefill_continuation"):
            call_op["prefill_continuation"] = copy.deepcopy(
                call_abi_entry["prefill_continuation"])
        if call_abi_entry and call_abi_entry.get("prefill_row_reduction"):
            call_op["prefill_row_reduction"] = (
                call_abi_entry["prefill_row_reduction"])
        if call_abi_entry and call_abi_entry.get("prefill_row_group"):
            call_op["prefill_row_group"] = (
                call_abi_entry["prefill_row_group"])
        if call_abi_entry and call_abi_entry.get("prefill_append_min_prefix"):
            call_op["prefill_append_min_prefix"] = (
                call_abi_entry["prefill_append_min_prefix"])
        if call_abi_entry and call_abi_entry.get("prefill_append_alignment"):
            call_op["prefill_append_alignment"] = (
                call_abi_entry["prefill_append_alignment"])
        if call_abi_entry and call_abi_entry.get("prefill_resident_alignment"):
            call_op["prefill_resident_alignment"] = (
                call_abi_entry["prefill_resident_alignment"])
        if call_abi_entry and call_abi_entry.get("numerical_reduction_order"):
            call_op["numerical_reduction_order"] = (
                call_abi_entry["numerical_reduction_order"])
        if op.get("template_op_id") is not None:
            call_op["template_op_id"] = str(op["template_op_id"])
        for key in ("runtime_extent_contract", "produces_runtime_lengths",
                    "consumes_runtime_lengths", "runtime_scalar_bindings",
                    "returns_status"):
            if key in op:
                call_op[key] = copy.deepcopy(op[key])
        if op.get("instance") is not None:
            call_op["instance"] = int(op["instance"])
        weight_preparation = kernel_weight_preparations.get(kernel_id)
        if weight_preparation is not None:
            call_op["call_abi"]["weight_preparation"] = weight_preparation
        if op.get("required_contract") is not None:
            call_op["required_contract"] = copy.deepcopy(op["required_contract"])
        if resolved_contract is not None:
            call_op["resolved_contract"] = resolved_contract
        resolved_execution = copy.deepcopy(op.get("resolved_execution")) if op.get("resolved_execution") else None
        if resolved_execution is not None:
            if resolved_execution.get("kernel_id") != op.get("kernel"):
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: call-ready IR kernel {op.get('kernel')!r} differs from "
                    f"execution metadata {resolved_execution.get('kernel_id')!r}."
                )
            call_op["resolved_execution"] = resolved_execution
        physical_execution = copy.deepcopy(op.get("_resolved_physical_execution"))
        if physical_execution is not None:
            if physical_execution.get("numerical_kernel_id") != op.get("kernel"):
                raise RuntimeError(
                    f"HARD PHYSICAL CONTRACT FAULT: call-ready IR kernel {op.get('kernel')!r} "
                    f"differs from physical provider numerical owner "
                    f"{physical_execution.get('numerical_kernel_id')!r}."
                )
            call_op["resolved_physical_execution"] = physical_execution
        if mode == "prefill":
            requested = config.get("prefill_reductions", {}).get(kernel_id)
            if requested is not None:
                plan = requested
                requested = plan["schedule"]
                impl = (resolved_execution or {}).get("implementation", {})
                choice = impl.get("prefill_reductions", {}).get(requested)
                if not choice or not choice.get("function"):
                    raise RuntimeError(
                        f"HARD REDUCTION FAULT: {kernel_id} cannot provide {requested!r}"
                    )
                physical = call_op.setdefault("resolved_physical_execution", {
                    "provider_id": kernel_id, "numerical_kernel_id": kernel_id,
                })
                if physical.get("function", func) != func:
                    raise RuntimeError(f"HARD REDUCTION FAULT: conflicting layout for {kernel_id}")
                # A last-row readout has a singleton reference projection.
                # Keep all generated rows available for tracing and use the
                # native leaf order for that projection only.
                terminal = (op_name in plan.get("native_final_layer_ops", [])
                            and op.get("layer", -1) >= 0
                            and op["layer"] + 1 == config["num_layers"])
                physical.update(function=func if terminal else choice["function"],
                                reduction="native" if terminal else requested)
        resolved_codegen = copy.deepcopy(op.get("resolved_codegen_capability")) if op.get("resolved_codegen_capability") else None
        if resolved_codegen is not None:
            if resolved_codegen.get("kernel_id") != op.get("kernel"):
                raise RuntimeError(
                    f"HARD CODEGEN CAPABILITY FAULT: call-ready IR kernel {op.get('kernel')!r} "
                    f"differs from codegen metadata {resolved_codegen.get('kernel_id')!r}."
                )
            if resolved_codegen.get("function") != func:
                raise RuntimeError(
                    f"HARD CODEGEN CAPABILITY FAULT: call-ready IR function {func!r} differs "
                    f"from codegen metadata {resolved_codegen.get('function')!r}."
                )
            call_op["resolved_codegen_capability"] = resolved_codegen
        if op.get("semantic_checkpoints") is not None:
            call_op["semantic_checkpoints"] = copy.deepcopy(op["semantic_checkpoints"])
        if op.get("bias_for") is not None:
            call_op["bias_for"] = str(op["bias_for"])
        call_ops.append(call_op)

    lowered_call = {
        "format": "lowered-ir-v3",
        "version": 3,
        "mode": mode,
        "config": lowered_ir.get("config", {}),
        "memory": lowered_ir.get("memory", {}),
        "operations": call_ops,
        "errors": all_errors,
    }
    if config.get("runtime_extent_contract"):
        native_entry = config.get("native_entry")
        if native_entry is not None:
            lowered_call["entry"] = copy.deepcopy(native_entry)
        lowered_call["runtime_extent_contract"] = copy.deepcopy(
            config["runtime_extent_contract"]
        )

    from plan_terminal_rows_v8 import plan_terminal_prefill_rows
    plan_terminal_prefill_rows(lowered_call, _contract_selector_matches)
    if mode == "prefill" and config.get("decision_readout"):
        from plan_decision_readout_v8 import plan_decision_readout
        plan_decision_readout(lowered_call, physical_maps)
    if mode == "prefill" and "positioned_feature_prefill" in config:
        from positioned_feature_prefill_v8 import bind_positioned_rotary
        bind_positioned_rotary(
            lowered_call, config["positioned_feature_prefill"], load_kernel_registry()
        )
    return lowered_call


def generate_init_ir_lower_3(init_ir: Dict, layout: Dict) -> Dict:
    """
    IR Lower 3 for init ops: Emit call-ready ops with ordered args.

    Init ops are simpler than inference ops - they typically just have:
    - Output buffers (rope_cos, rope_sin)
    - Dimension params (max_seq_len, head_dim)
    - Config params (rope_theta)

    Codegen just reads this and emits the function calls sequentially.
    """
    if not init_ir:
        return {"format": "lowered-init-v3", "version": 1, "operations": [], "errors": []}

    ops = init_ir.get("ops", [])
    config = _normalize_manifest_config(init_ir.get("config", {}))
    memory = layout.get("memory", {}) if layout else {}
    act_buffers = {b.get("name"): b for b in memory.get("activations", {}).get("buffers", [])}

    call_ops = []
    all_errors = []
    kernel_call_abis = load_kernel_call_abis(legacy_bindings={})

    for op in ops:
        func = op.get("kernel", "unknown")
        op_type = op.get("op", "")
        params = op.get("params", {})
        op_config = op.get("config", {})
        op_errors = []
        call_abi_entry = kernel_call_abis.get(func)
        if call_abi_entry:
            func = str(call_abi_entry.get("function") or func)

        args = []

        # Standard RoPE cache providers share one map-owned ABI. The circuit
        # selects the provider; lowering only binds its declared semantic
        # sources to the model's init buffers and constants.
        standard_rope_sources = [
            "output:cos_cache",
            "output:sin_cache",
            "dim:max_seq_len",
            "dim:head_dim",
            "config:rope_theta",
            "dim:rotary_dim",
            "config:rope_scaling_type",
            "config:rope_scaling_factor",
        ]
        call_abi_sources = [
            param.get("source")
            for param in ((call_abi_entry or {}).get("call_abi", {}).get("params", []))
        ]
        factored = call_abi_sources == standard_rope_sources + ["config:rope_freq_factors"]
        if op_type == "rope_init" and (call_abi_sources == standard_rope_sources or factored):
            # rope_precompute_cache(float *cos_cache, float *sin_cache, int max_seq_len,
            #                      int head_dim, float base, int rotary_dim,
            #                      const char *scaling_type, float scaling_factor)

            # cos_cache output buffer
            rope_cache_buf = act_buffers.get("rope_cache", act_buffers.get("rope_cos_cache", {}))
            rope_cache_define = rope_cache_buf.get("define", "A_ROPE_CACHE")
            args.append({
                "name": "cos_cache",
                "source": "output:rope_cos",
                "expr": f"(float*)(g_model->bump + {rope_cache_define})",
            })

            # sin_cache output buffer (offset by rotary_half)
            # Note: uses ROTARY_DIM for cache sizing, not HEAD_DIM
            args.append({
                "name": "sin_cache",
                "source": "output:rope_sin",
                "expr": f"(float*)(g_model->bump + {rope_cache_define}) + MAX_SEQ_LEN * ROTARY_DIM / 2",
            })

            # max_seq_len from params or config
            max_seq = params.get("max_seq_len", {}).get("value", config["context_length"])
            args.append({
                "name": "max_seq_len",
                "source": "dim:max_seq_len",
                "expr": "MAX_SEQ_LEN",  # Use the #define for consistency
            })

            # head_dim from params or config
            head_dim = params.get("head_dim", {}).get("value", config["head_dim"])
            args.append({
                "name": "head_dim",
                "source": "dim:head_dim",
                "expr": "HEAD_DIM",  # Use the #define for consistency
            })

            # base (rope_theta) from params or config - THIS IS THE KEY VALUE
            rope_theta = params.get("base", {}).get("value", op_config.get("rope_theta", config["rope_theta"]))
            args.append({
                "name": "base",
                "source": "config:rope_theta",
                "expr": f"{rope_theta}f",  # Emit as float literal
            })

            # rotary_dim from params or config
            rotary_dim = params.get("rotary_dim", {}).get("value", op_config.get("rotary_dim", config["rotary_dim"]))
            args.append({
                "name": "rotary_dim",
                "source": "dim:rotary_dim",
                "expr": "ROTARY_DIM",  # Use the #define for consistency
            })

            # scaling_type from params or config
            scaling_type = params.get("scaling_type", {}).get("value", op_config.get("rope_scaling_type", config["rope_scaling_type"]))
            args.append({
                "name": "scaling_type",
                "source": "config:rope_scaling_type",
                "expr": f'"{scaling_type}"',  # Emit as string literal
            })

            # scaling_factor from params or config
            scaling_factor = params.get("scaling_factor", {}).get("value", op_config.get("rope_scaling_factor", config["rope_scaling_factor"]))
            args.append({
                "name": "scaling_factor",
                "source": "config:rope_scaling_factor",
                "expr": f"{scaling_factor}f",  # Emit as float literal
            })

            if factored:
                factors = params["freq_factors"]["value"]
                if (not isinstance(factors, list) or len(factors) != int(rotary_dim) // 2
                        or not all(isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in factors)):
                    raise ValueError("invalid RoPE frequency divisors")
                literals = ", ".join(float(x).hex() + "f" for x in factors)
                args.append({"name": "freq_factors", "source": "config:rope_freq_factors",
                             "expr": "(const float[]){" + literals + "}"})

        elif op_type == "rope_init" and func == "rope_precompute_cache_split":
            # rope_precompute_cache_split(float *cos_cache, float *sin_cache,
            #                             int max_seq_len, int head_dim, float base)

            # cos_cache output buffer
            rope_cache_buf = act_buffers.get("rope_cache", act_buffers.get("rope_cos_cache", {}))
            rope_cache_define = rope_cache_buf.get("define", "A_ROPE_CACHE")
            args.append({
                "name": "cos_cache",
                "source": "output:rope_cos",
                "expr": f"(float*)(g_model->bump + {rope_cache_define})",
            })

            head_dim = int(params.get("head_dim", {}).get("value", op_config.get("head_dim", config["head_dim"])))

            # sin_cache output buffer (offset by the init cache row width)
            args.append({
                "name": "sin_cache",
                "source": "output:rope_sin",
                "expr": f"(float*)(g_model->bump + {rope_cache_define}) + MAX_SEQ_LEN * {head_dim} / 2",
            })

            # max_seq_len
            args.append({
                "name": "max_seq_len",
                "source": "dim:max_seq_len",
                "expr": "MAX_SEQ_LEN",
            })

            # head_dim
            args.append({
                "name": "head_dim",
                "source": "dim:head_dim",
                "expr": str(head_dim),
            })

            # base (rope_theta)
            rope_theta = params.get("base", {}).get("value", op_config.get("rope_theta", config["rope_theta"]))
            args.append({
                "name": "base",
                "source": "config:rope_theta",
                "expr": f"{rope_theta}f",
            })

        elif call_abi_entry:
            # Generic map-owned init ABI lowering. Init providers may bind only
            # declared output buffers, dimensions, parameters, configuration,
            # constants, and null values; runtime/model inference is forbidden.
            rope_cache_buf = act_buffers.get(
                "rope_cache", act_buffers.get("rope_cos_cache", {})
            )
            rope_cache_define = rope_cache_buf.get("define", "A_ROPE_CACHE")

            def init_literal(value: Any) -> str:
                if isinstance(value, bool):
                    return "1" if value else "0"
                if isinstance(value, float):
                    return f"{repr(value)}f"
                if isinstance(value, str):
                    return json.dumps(value)
                return str(value)

            for abi_param in call_abi_entry.get("call_abi", {}).get("params", []):
                name = str(abi_param.get("name", "") or "")
                source = str(abi_param.get("source", "") or "")
                cast = str(abi_param.get("cast", "") or "")
                expr = "0"

                if source in {"output:cos_cache", "output:sin_cache"}:
                    pointer_cast = cast or "float*"
                    expr = f"({pointer_cast})(g_model->bump + {rope_cache_define})"
                    if source == "output:sin_cache":
                        expr += " + MAX_SEQ_LEN * ROTARY_DIM / 2"
                elif source.startswith("dim:"):
                    key = source.split(":", 1)[1]
                    dim_exprs = {
                        "T": "MAX_SEQ_LEN",
                        "max_seq_len": "MAX_SEQ_LEN",
                        "Dr": "ROTARY_DIM",
                        "rotary_dim": "ROTARY_DIM",
                        "head_dim": "HEAD_DIM",
                    }
                    if key not in dim_exprs:
                        op_errors.append(f"{func}.{name}: unsupported init dim '{key}'")
                    else:
                        expr = dim_exprs[key]
                elif source.startswith("param:"):
                    key = source.split(":", 1)[1]
                    value = params.get(key)
                    if isinstance(value, dict):
                        value = value.get("value")
                    if value is None:
                        op_errors.append(f"{func}.{name}: missing init param '{key}'")
                    else:
                        expr = init_literal(value)
                elif source.startswith("config:"):
                    key = source.split(":", 1)[1]
                    value = op_config.get(key, config.get(key))
                    if value is None:
                        op_errors.append(f"{func}.{name}: missing init config '{key}'")
                    else:
                        expr = init_literal(value)
                elif source.startswith("const:"):
                    expr = source.split(":", 1)[1]
                elif source == "null":
                    expr = "NULL"
                else:
                    op_errors.append(
                        f"{func}.{name}: unsupported init source '{source}'"
                    )

                args.append({"name": name, "source": source, "expr": expr})

        elif op_type == "tokenizer_init":
            # Tokenizer init has explicit c_code - pass it through directly
            # Codegen will emit the c_code["init"] and c_code["free"] directly
            pass  # No args needed - c_code contains everything

        else:
            # Generic handling for future init ops
            op_errors.append(f"Unknown init op type: {op_type}")

        if op_errors:
            all_errors.append({
                "idx": op.get("op_id", -1),
                "function": func,
                "errors": op_errors,
            })

        call_op = {
            "idx": op.get("op_id", -1),
            "function": func,
            "op": op_type,
            "section": "init",
            "layer": -1,
            "args": args,
            "errors": op_errors,
            "notes": op.get("notes", ""),
        }
        # Pass through c_code for ops that have explicit C code (tokenizer_init, etc.)
        if "c_code" in op:
            call_op["c_code"] = op["c_code"]
        call_ops.append(call_op)

    # Pass through special_tokens from init_ir for code generation
    special_tokens = init_ir.get("special_tokens")

    return {
        "format": "lowered-init-v3",
        "version": 1,
        "config": config,
        # Special tokens (EOS, BOS, etc.) from GGUF - codegen generates stop token API
        "special_tokens": special_tokens,
        "operations": call_ops,
        "errors": all_errors,
        "stats": {
            "total_ops": len(call_ops),
            "errors": len(all_errors),
        }
    }
