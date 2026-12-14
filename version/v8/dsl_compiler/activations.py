"""Dataflow tracking and activation buffer specifications."""

import copy
from typing import List, Dict, Any, Optional, Tuple

from .configuration import (
    BuildDiagnosticError,
    _dtype_size_bytes,
    _recurrent_state_shape,
    _resolve_kv_cache_dtype,
)
from .dataflow import OP_DATAFLOW


class DataflowTracker:
    """
    Tracks dataflow during IR1 generation.

    Maintains a mapping of slot_name -> (op_id, output_name, dtype) for each logical slot.
    When an op is added, records its inputs (from current slot state) and outputs (updates slot state).
    """

    def __init__(self, external_slots: Optional[set[str]] = None):
        # Map slot name -> {op_id, output_name, dtype}
        self.slots: Dict[str, Dict[str, Any]] = {}
        self.external_slots = set(external_slots or ())
        # For residual_save tracking within a layer
        self.layer_residual_sources: Dict[int, Dict[str, Any]] = {}  # layer -> slot info

    def reset_for_layer(self, layer: int):
        """Reset per-layer state (but keep residual from previous residual_save)."""
        # Clear main stream slots but keep residual
        pass  # Slots persist, residual_save will update the residual slot

    def record_op(self, op_id: int, op_type: str, layer: int, instance: int,
                  input_slot_override: Optional[Dict[str, str]] = None,
                  output_slot_override: Optional[Dict[str, str]] = None,
                  interface_validation: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Record an op's dataflow and return the dataflow info to embed in IR1.

        Returns:
            {
                "inputs": {input_name: {"from_op": X, "from_output": "Y", "dtype": "Z", "slot": "..." }},
                "outputs": {output_name: {"dtype": "Z", "slot": "..."}}
            }
        """
        dataflow_def = copy.deepcopy(OP_DATAFLOW.get(op_type, {}))
        input_dtypes: Dict[str, str] = {}
        output_dtypes: Dict[str, str] = {}
        if (
            isinstance(interface_validation, dict)
            and interface_validation.get("status") == "validated"
        ):
            port_dtypes = interface_validation.get("port_dtypes", {})
            input_dtypes = (
                port_dtypes.get("inputs", {})
                if isinstance(port_dtypes.get("inputs"), dict)
                else {}
            )
            output_dtypes = (
                port_dtypes.get("outputs", {})
                if isinstance(port_dtypes.get("outputs"), dict)
                else {}
            )
            canonical_inputs = dataflow_def.setdefault("inputs", {})
            for name, slot in interface_validation.get("inputs", {}).items():
                canonical_inputs.setdefault(name, slot)
            canonical_outputs = dataflow_def.setdefault("outputs", {})
            for name, slot in interface_validation.get("outputs", {}).items():
                canonical_outputs.setdefault(
                    name,
                    {"slot": slot, "dtype": output_dtypes.get(name, "unknown")},
                )

        # ═══════════════════════════════════════════════════════════
        # NOTE: Residual saving is now handled by explicit residual_save ops
        # inserted before rmsnorm in IR1 generation. The residual_save op
        # updates the "residual" slot, and residual_add reads from it.
        # ═══════════════════════════════════════════════════════════

        # Build inputs from current slot state
        inputs = {}
        for input_name, slot_name in dataflow_def.get("inputs", {}).items():
            if input_slot_override and input_name in input_slot_override:
                slot_name = input_slot_override[input_name]
            if slot_name.startswith("external:") or slot_name in self.external_slots:
                # External input (token_ids, etc.)
                external_name = (
                    slot_name if slot_name.startswith("external:")
                    else f"external:{slot_name}"
                )
                inputs[input_name] = {
                    "from": external_name,
                    "dtype": input_dtypes.get(
                        input_name,
                        "i32" if "token" in external_name else "fp32",
                    ),
                    "slot": slot_name,
                }
            elif slot_name in self.slots:
                # Get from slot
                slot_info = self.slots[slot_name]
                inputs[input_name] = {
                    "from_op": slot_info["op_id"],
                    "from_output": slot_info["output_name"],
                    "dtype": slot_info["dtype"],
                    "slot": slot_name,
                }
            else:
                # Slot not yet written - this is a bug or first use
                inputs[input_name] = {
                    "from": f"uninitialized:{slot_name}",
                    "dtype": input_dtypes.get(input_name, "unknown"),
                    "slot": slot_name,
                }

        # Build outputs and update slot state
        outputs = {}
        for output_name, output_info in dataflow_def.get("outputs", {}).items():
            if isinstance(output_info, dict):
                slot_name = output_info["slot"]
                dtype = output_info["dtype"]
            else:
                # Legacy format - just slot name
                slot_name = output_info
                dtype = "fp32"
            if output_slot_override and output_name in output_slot_override:
                slot_name = output_slot_override[output_name]

            outputs[output_name] = {"dtype": dtype, "slot": slot_name}

            # Update slot state
            self.slots[slot_name] = {
                "op_id": op_id,
                "output_name": output_name,
                "dtype": dtype,
            }

            # Special handling for residual_save - track per layer
            if op_type == "residual_save":
                self.layer_residual_sources[layer] = self.slots[slot_name].copy()

        return {
            "inputs": inputs,
            "outputs": outputs,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return statistics about tracked dataflow."""
        return {
            "slots_active": list(self.slots.keys()),
            "layers_with_residual": list(self.layer_residual_sources.keys()),
        }


def _sanitize_macro(name: str) -> str:
    """Return an ASCII-safe macro suffix for a name."""
    out = []
    prev_us = False
    for ch in name:
        if ch.isalnum():
            out.append(ch.upper())
            prev_us = False
        else:
            if not prev_us:
                out.append("_")
                prev_us = True
    s = "".join(out).strip("_")
    if not s:
        s = "UNNAMED"
    if s[0].isdigit():
        s = f"N_{s}"
    return s


def _align_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def _resolve_logits_layout(config: Dict[str, Any], mode: str) -> str:
    """Resolve logits layout policy for this mode: 'last' or 'full'.

    auto resolves to last-position logits for both prefill and decode: the
    runtime only consumes the last row (chat, serving, and the parity probes
    all read position 0), and planning full-sequence logits reserves
    context_len x vocab x fp32 of arena (e.g. 35 GiB for a 262144-vocab
    model at 32k context), which breaks small-memory targets. Full-sequence
    logits remain available to callers that need them (training) via an
    explicit --logits-layout full.
    """
    layout = str(config.get("logits_layout", "auto")).lower()
    if layout not in {"auto", "last", "full"}:
        layout = "auto"
    if layout == "auto":
        return "last"
    return layout


def _logits_seq_for_layout(layout: str, mode: str, seq_len: int, context_len: int, config: Dict[str, Any]) -> int:
    """Return logits token count for the requested layout."""
    if layout == "full":
        if mode == "decode":
            return int(context_len or config.get("context_length", config.get("context_len", seq_len)))
        return int(seq_len)
    return 1


def _audio_activation_specs(
    config: Dict[str, Any],
    seq_len: int,
    embed_dim: int,
) -> List[Tuple[str, int, str]]:
    if str(config.get("audio_activation_profile", "") or "") == "circuit_declared":
        return []
    feature_frames = int(config.get("audio_feature_frames", 0) or 0)
    feature_channels = int(config.get("audio_feature_channels", 0) or 0)
    if feature_frames <= 0 or feature_channels <= 0:
        return []
    sample_extent = int(config.get("audio_sample_extent", 0) or 0)
    max_source_frames = int(config.get("audio_max_source_frames", sample_extent) or 0)
    n_fft = int(config.get("audio_n_fft", 400) or 400)
    power_bins = int(config.get("audio_power_bins", n_fft // 2 + 1) or 0)
    if sample_extent <= 0 or max_source_frames <= 0 or power_bins != n_fft // 2 + 1:
        raise ValueError("audio frontend configuration has invalid sample/FFT extents")
    conv1_channels = int(config.get("audio_conv1_output_channels", embed_dim) or embed_dim)
    conv2_channels = int(config.get("audio_conv2_output_channels", embed_dim) or embed_dim)
    conv1_kernel = int(config.get("audio_conv1_kernel_size", 1) or 1)
    conv1_stride = int(config.get("audio_conv1_stride", 1) or 1)
    conv1_padding = int(config.get("audio_conv1_padding", 0) or 0)
    conv2_kernel = int(config.get("audio_conv2_kernel_size", 1) or 1)
    conv2_stride = int(config.get("audio_conv2_stride", 1) or 1)
    conv2_padding = int(config.get("audio_conv2_padding", 0) or 0)
    conv1_frames = (feature_frames + 2 * conv1_padding - conv1_kernel) // conv1_stride + 1
    conv2_frames = (conv1_frames + 2 * conv2_padding - conv2_kernel) // conv2_stride + 1
    if conv1_frames <= 0 or conv2_frames <= 0:
        raise ValueError("audio Conv1D configuration produces a non-positive frame extent")
    if conv2_frames != seq_len:
        raise ValueError(
            "audio encoder context length must equal the post-Conv1D token extent: "
            f"context={seq_len}, conv2_frames={conv2_frames}"
        )
    if conv2_channels != embed_dim:
        raise ValueError(
            "audio Conv1D output channels must equal encoder embed_dim before token-major layout: "
            f"channels={conv2_channels}, embed_dim={embed_dim}"
        )
    declared_conv1_frames = int(config.get("audio_conv1_output_frames", conv1_frames) or 0)
    declared_conv2_frames = int(config.get("audio_conv2_output_frames", conv2_frames) or 0)
    if declared_conv1_frames != conv1_frames or declared_conv2_frames != conv2_frames:
        raise ValueError(
            "declared audio Conv1D output extents do not match kernel geometry: "
            f"conv1={declared_conv1_frames}/{conv1_frames}, "
            f"conv2={declared_conv2_frames}/{conv2_frames}"
        )
    return [
        ("audio_samples", max_source_frames * 4, f"[{max_source_frames}]"),
        ("audio_resampled", max_source_frames * 4, f"[{max_source_frames}]"),
        ("audio_normalized", sample_extent * 4, f"[{sample_extent}]"),
        ("audio_window", n_fft * 4, f"[{n_fft}]"),
        ("audio_cos_table", power_bins * n_fft * 4, f"[{power_bins}, {n_fft}]"),
        ("audio_sin_table", power_bins * n_fft * 4, f"[{power_bins}, {n_fft}]"),
        ("audio_power", feature_frames * power_bins * 4, f"[{feature_frames}, {power_bins}]"),
        ("audio_mel_filters", feature_channels * power_bins * 4, f"[{feature_channels}, {power_bins}]"),
        ("audio_fft_scratch", n_fft * 2 * 4, f"[{n_fft * 2}]"),
        ("audio_features", feature_channels * feature_frames * 4, f"[{feature_channels}, {feature_frames}]"),
        ("audio_conv_1", conv1_channels * conv1_frames * 4, f"[{conv1_channels}, {conv1_frames}]"),
        ("audio_conv_2", conv2_channels * conv2_frames * 4, f"[{conv2_channels}, {conv2_frames}]"),
    ]


def _encoder_decoder_activation_specs(
    config: Dict[str, Any],
    seq_len: int,
    embed_dim: int,
    num_heads: int,
    head_dim: int,
    num_layers: int,
) -> List[Tuple[str, int, str]]:
    encoder_tokens = int(config.get("encoder_memory_length", 0) or 0)
    if not bool(config.get("uses_cross_attention", False)):
        return []
    if encoder_tokens <= 0:
        raise ValueError(
            "encoder-decoder artifacts require a positive encoder_memory_length"
        )
    if num_heads <= 0 or head_dim <= 0 or num_heads * head_dim != embed_dim:
        raise ValueError(
            "encoder-decoder attention geometry must satisfy "
            "num_heads * head_dim == embed_dim"
        )
    return [
        (
            "encoder_memory",
            encoder_tokens * embed_dim * 4,
            f"[{encoder_tokens}, {embed_dim}]",
        ),
        (
            "cross_q_scratch",
            num_heads * seq_len * head_dim * 4,
            f"[{num_heads}, {seq_len}, {head_dim}]",
        ),
        (
            "cross_k_cache",
            num_layers * num_heads * encoder_tokens * head_dim * 4,
            f"[{num_layers}, {num_heads}, {encoder_tokens}, {head_dim}]",
        ),
        (
            "cross_v_cache",
            num_layers * num_heads * encoder_tokens * head_dim * 4,
            f"[{num_layers}, {num_heads}, {encoder_tokens}, {head_dim}]",
        ),
        (
            "cross_attn_scratch",
            num_heads * seq_len * head_dim * 4,
            f"[{num_heads}, {seq_len}, {head_dim}]",
        ),
        (
            "cross_layout_scratch",
            encoder_tokens * embed_dim * 4,
            f"[{encoder_tokens}, {embed_dim}]",
        ),
    ]


def _resolve_activation_extent(
    expr: Any,
    config: Dict[str, Any],
    path: str,
    *,
    allow_zero: bool = False,
) -> int:
    """Resolve a circuit-owned activation dimension without model semantics."""
    if isinstance(expr, bool):
        raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: {path} must be an integer expression")
    if isinstance(expr, int):
        value = expr
    elif isinstance(expr, dict) and set(expr) == {"config"}:
        key = str(expr.get("config", "") or "").strip()
        if not key or key not in config:
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: {path} references missing config key {key!r}"
            )
        value = int(config[key])
    elif isinstance(expr, dict) and set(expr) == {"mul"}:
        factors = expr.get("mul")
        if not isinstance(factors, list) or not factors:
            raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: {path}.mul must be a non-empty list")
        value = 1
        for index, factor in enumerate(factors):
            value *= _resolve_activation_extent(
                factor, config, f"{path}.mul[{index}]", allow_zero=True
            )
    elif isinstance(expr, dict) and set(expr) == {"max"}:
        terms = expr.get("max")
        if not isinstance(terms, list) or not terms:
            raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: {path}.max must be a non-empty list")
        value = max(
            _resolve_activation_extent(
                term, config, f"{path}.max[{index}]", allow_zero=True
            )
            for index, term in enumerate(terms)
        )
    else:
        raise RuntimeError(
            f"HARD CIRCUIT BUFFER FAULT: {path} must be an integer, config reference, or mul expression"
        )
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "negative" if value < 0 else "non-positive"
        raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: {path} resolved to {qualifier} extent {value}")
    return value


def _template_activation_buffer_specs(
    template: Dict[str, Any], config: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Materialize circuit-declared activation regions as ordinary layout specs."""
    raw = template.get("activation_buffers") if isinstance(template, dict) else None
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise RuntimeError("HARD CIRCUIT BUFFER FAULT: activation_buffers must be an object")
    result: Dict[str, Dict[str, Any]] = {}
    for raw_name, declaration in raw.items():
        name = str(raw_name or "").strip()
        if not name or not isinstance(declaration, dict):
            raise RuntimeError(
                "HARD CIRCUIT BUFFER FAULT: activation buffer names must be non-empty and declarations must be objects"
            )
        shape_expr = declaration.get("shape")
        if not isinstance(shape_expr, list) or not shape_expr:
            raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: activation_buffers.{name}.shape must be non-empty")
        shape = [
            _resolve_activation_extent(expr, config, f"activation_buffers.{name}.shape[{index}]")
            for index, expr in enumerate(shape_expr)
        ]
        dtype_overrides = config.get("activation_buffer_dtypes", {})
        if not isinstance(dtype_overrides, dict):
            raise RuntimeError("HARD CIRCUIT BUFFER FAULT: activation_buffer_dtypes must be an object")
        dtype = str(dtype_overrides.get(name, declaration.get("dtype", "fp32")) or "fp32").strip().lower()
        supported_dtypes = {"fp64", "fp32", "f32", "bf16", "fp16", "f16", "i32", "int32", "u8", "q8_0", "q8_k"}
        if dtype not in supported_dtypes:
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: activation_buffers.{name}.dtype "
                f"uses unsupported storage type {dtype!r}"
            )
        lifetime = declaration.get("lifetime", "call")
        mutable = declaration.get("mutable", True)
        if (not isinstance(lifetime, str)
                or lifetime not in {"call", "sequence", "model"}
                or not isinstance(mutable, bool)):
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: activation_buffers.{name} "
                "requires a call, sequence or model lifetime and boolean mutable"
            )
        elem_bytes = _dtype_size_bytes(dtype)
        size = elem_bytes
        for extent in shape:
            size *= extent
        scope = declaration.get("scope", "shared")
        if scope not in {"shared", "layer"}:
            raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: invalid scope for {name}")
        if scope == "layer" and (
            len(shape) < 2 or shape[0] != int(config.get("num_layers", 0))
        ):
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: layer-scoped {name} requires leading num_layers extent"
            )
        result[name] = {
            "name": name,
            "size": size,
            "shape": f"[{', '.join(str(extent) for extent in shape)}]",
            "dtype": dtype,
            "lifetime": lifetime,
            "mutable": mutable,
            "layer_stride_bytes": size // shape[0] if scope == "layer" else 0,
        }
    return result


def _resolve_prefill_extent(config: Dict[str, Any], context_capacity: int) -> int:
    """Return the maximum number of token rows resident for one prefill call."""
    raw = config.get("prefill_chunk_length", context_capacity)
    try:
        extent = int(raw or context_capacity)
    except (TypeError, ValueError):
        raise RuntimeError(
            f"HARD MEMORY PLAN FAULT: prefill_chunk_length must be an integer, got {raw!r}"
        )
    if extent <= 0:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: prefill_chunk_length must be positive"
        )
    return min(extent, int(context_capacity))


def _materialize_compact_kv_layout(config: Dict[str, Any]) -> None:
    """Derive per-layer KV offsets from the circuit-owned cache policy.

    Offsets are measured in elements per token. Layers with ``none`` policy own
    no cache, while ``reuse`` aliases the explicitly declared source layer.
    Existing explicit layouts are retained after validation.
    """
    policies = config.get("layer_kv_policy")
    if not isinstance(policies, list) or not policies:
        return

    normalized_policies = {
        str(policy or "none").strip().lower() for policy in policies
    }
    if normalized_policies == {"compressed_mla_kv"}:
        # MLA owns a distinct compressed-cache plan and ABI; it must not be
        # expanded into the standard per-head K/V layout handled here.
        return

    num_layers = int(config.get("num_layers", len(policies)) or len(policies))
    if len(policies) != num_layers:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: layer_kv_policy length does not match num_layers "
            f"({len(policies)} != {num_layers})"
        )
    num_kv_heads = int(config.get("num_kv_heads", 0) or 0)
    default_dim = int(config.get("kv_cache_head_dim", config.get("head_dim", 0)) or 0)
    if num_kv_heads <= 0 or default_dim <= 0:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: compact KV planning requires positive "
            "num_kv_heads and kv_cache_head_dim/head_dim"
        )

    layer_k_dims = config.get("layer_k_head_dim")
    layer_v_dims = config.get("layer_v_head_dim")
    if layer_k_dims is None and "layer_k_head_dim" not in config:
        layer_k_dims = [default_dim] * num_layers
    if layer_v_dims is None and "layer_v_head_dim" not in config:
        layer_v_dims = [default_dim] * num_layers
    if not isinstance(layer_k_dims, list) or not isinstance(layer_v_dims, list):
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: per-layer KV dimensions must be lists"
        )
    if len(layer_k_dims) != num_layers or len(layer_v_dims) != num_layers:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: per-layer KV dimensions must match num_layers"
        )
    layer_kv_heads = config.get("layer_num_kv_heads", [num_kv_heads] * num_layers)
    if (not isinstance(layer_kv_heads, list) or len(layer_kv_heads) != num_layers
            or any(type(heads) is not int or heads <= 0 for heads in layer_kv_heads)):
        raise RuntimeError("HARD MEMORY PLAN FAULT: per-layer KV head counts must be positive integers")
    config["layer_k_head_dim"] = layer_k_dims[:]
    config["layer_v_head_dim"] = layer_v_dims[:]

    sources = config.get("layer_kv_source")
    if not isinstance(sources, list):
        sources = list(range(num_layers))
    if len(sources) != num_layers:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: layer_kv_source length does not match num_layers"
        )

    producing = {
        "produce",
        "attention_kv_cache",
        "kv_cache",
        "q_equals_k_equals_v",
    }
    explicit_k = config.get("layer_k_cache_offset")
    explicit_v = config.get("layer_v_cache_offset")
    explicit_stride = int(config.get("kv_cache_token_stride_total", 0) or 0)
    if isinstance(explicit_k, list) or isinstance(explicit_v, list) or explicit_stride:
        if (
            not isinstance(explicit_k, list)
            or not isinstance(explicit_v, list)
            or len(explicit_k) != num_layers
            or len(explicit_v) != num_layers
            or explicit_stride <= 0
        ):
            raise RuntimeError(
                "HARD MEMORY PLAN FAULT: explicit compact KV layout requires complete "
                "per-layer K/V offsets and a positive token stride"
            )
        intervals = []
        for layer, (raw_k, raw_v) in enumerate(zip(explicit_k, explicit_v)):
            k_offset = int(raw_k)
            v_offset = int(raw_v)
            if (k_offset < 0) != (v_offset < 0):
                raise RuntimeError(
                    "HARD MEMORY PLAN FAULT: K/V cache ownership must be paired; "
                    f"layer={layer} k_offset={k_offset} v_offset={v_offset}"
                )
            policy = str(policies[layer] or "none").strip().lower()
            if policy in {"none", "disabled"} and k_offset < 0:
                continue
            if policy not in producing | {"reuse"} or k_offset < 0:
                raise RuntimeError(
                    f"HARD MEMORY PLAN FAULT: layer={layer} policy={policy} "
                    f"is incompatible with K/V offsets {k_offset}/{v_offset}"
                )
            if policy == "reuse":
                source = int(sources[layer])
                if not 0 <= source < layer or explicit_k[source] < 0:
                    raise RuntimeError(f"HARD MEMORY PLAN FAULT: invalid KV source={source} at layer={layer}")
                # Older manifests reserve a separate region even for a reader.
                # Only the exact declared source pair can share physical storage.
                if (k_offset, v_offset) == (explicit_k[source], explicit_v[source]):
                    continue
            k_dim = int(layer_k_dims[layer] or default_dim)
            v_dim = int(layer_v_dims[layer] or default_dim)
            if (
                k_offset + layer_kv_heads[layer] * k_dim > explicit_stride
                or v_offset + layer_kv_heads[layer] * v_dim > explicit_stride
            ):
                raise RuntimeError(
                    "HARD MEMORY PLAN FAULT: compact KV interval exceeds token stride; "
                    f"layer={layer} stride={explicit_stride}"
                )
            for kind, offset, width in (("K", k_offset, k_dim), ("V", v_offset, v_dim)):
                if width <= 0:
                    raise RuntimeError(f"HARD MEMORY PLAN FAULT: layer={layer} invalid {kind} width={width}")
                intervals.append((offset, offset + layer_kv_heads[layer] * width, layer, kind))
        intervals.sort()
        for left, right in zip(intervals, intervals[1:]):
            if right[0] < left[1]:
                raise BuildDiagnosticError(
                    f"HARD MEMORY PLAN FAULT: compact KV overlap: layer={left[2]} {left[3]} "
                    f"[{left[0]}, {left[1]}) and layer={right[2]} {right[3]} [{right[0]}, {right[1]})",
                    code="CKE-V8-KV-OVERLAP", stage="memory_planning",
                    summary="Independent KV storage intervals overlap",
                    location={"layer": right[2], "stream": right[3]},
                    expected={"disjoint_from": list(left)}, observed={"interval": list(right)},
                    remediation="Correct the producer offsets or declare the source layer for cache reuse.",
                )
        return

    k_offsets = [-1] * num_layers
    v_offsets = [-1] * num_layers
    stride = 0
    for layer, raw_policy in enumerate(policies):
        policy = str(raw_policy or "none").strip().lower()
        if policy in {"none", "disabled"}:
            continue
        if policy == "reuse":
            source = int(sources[layer])
            if source < 0 or source >= layer or k_offsets[source] < 0 or v_offsets[source] < 0:
                raise RuntimeError(
                    "HARD MEMORY PLAN FAULT: KV reuse must reference an earlier "
                    f"cache-producing layer; layer={layer} source={source}"
                )
            k_offsets[layer] = k_offsets[source]
            v_offsets[layer] = v_offsets[source]
            continue
        if policy not in producing:
            raise RuntimeError(
                f"HARD MEMORY PLAN FAULT: unsupported layer_kv_policy {policy!r} at layer {layer}"
            )
        k_dim = int(layer_k_dims[layer] or default_dim)
        v_dim = int(layer_v_dims[layer] or default_dim)
        if k_dim <= 0 or v_dim <= 0:
            raise RuntimeError(
                f"HARD MEMORY PLAN FAULT: invalid KV dimensions at layer {layer}"
            )
        k_offsets[layer] = stride
        stride += layer_kv_heads[layer] * k_dim
        v_offsets[layer] = stride
        stride += layer_kv_heads[layer] * v_dim

    if stride <= 0:
        raise RuntimeError(
            "HARD MEMORY PLAN FAULT: circuit declares KV-cache use but no layer owns storage"
        )
    config["layer_k_cache_offset"] = k_offsets
    config["layer_v_cache_offset"] = v_offsets
    config["kv_cache_token_stride_total"] = stride
    config["kv_cache_layer_stride_variable"] = True


def _layer_output_width_for_transpose(
    embed_dim: int, num_heads: int, num_kv_heads: int,
    max_q_head_dim: int, max_k_head_dim: int, max_v_head_dim: int,
) -> int:
    """Size the shared transpose temporary for every Q/K/V/attention layout.

    Generated prefill layout bridges use A_LAYER_OUTPUT as an out-of-place
    destination before copying back to the respective scratch buffer. Its
    extent must cover the widest physical head-major view, which can exceed
    the model's hidden width (for example Qwen3's 2048-wide Q versus 1024
    hidden). This is an allocation contract, not a change to model arithmetic.
    """
    return max(
        embed_dim,
        num_heads * max_q_head_dim,
        num_kv_heads * max_k_head_dim,
        num_kv_heads * max_v_head_dim,
    )


def _attention_scratch_limits(config: Dict, heads: int, kv_heads: int, head_dim: int):
    """Both layout modes must cover every layer, even without summary maxima."""
    def maximum(key: str, default: int) -> int:
        return max([default, *(int(n or 0) for n in (config.get(key) or []))])

    def width(axis: str) -> int:
        key = f"{axis}_head_dim"
        return maximum(f"layer_{key}", max(head_dim, int(config.get(f"max_{key}") or 0)))

    return (
        maximum("layer_num_heads", heads),
        maximum("layer_num_kv_heads", kv_heads),
        width("q"), width("k"), width("v"),
    )


def build_activation_specs(
    config: Dict[str, Any],
    mode: str,
    context_len: int,
    num_layers_override: Optional[int] = None,
    template: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return activation buffer specs keyed by name."""
    embed_dim = int(config.get("embed_dim", 896))
    num_heads = int(config.get("num_heads", 14))
    num_kv_heads = int(config.get("num_kv_heads", 2))
    head_dim = int(config.get("head_dim", 64))
    intermediate_size = int(config.get("intermediate_size", config.get("intermediate_dim", 4864)))
    vocab_size = int(config.get("vocab_size", 151936))
    num_layers = int(num_layers_override or config.get("num_layers", 24))
    recurrent_q = int(config.get("q_dim", 0) or 0)
    recurrent_k = int(config.get("k_dim", 0) or 0)
    recurrent_v = int(config.get("v_dim", 0) or 0)
    recurrent_inner = int(config.get("ssm_inner_size", 0) or 0)
    recurrent_gate = int(config.get("gate_dim", 0) or 0)
    recurrent_conv_history = int(config.get("ssm_conv_history", 0) or 0)
    recurrent_conv_channels = int(config.get("ssm_conv_channels", 0) or 0)
    recurrent_state_size = int(config.get("ssm_state_size", 0) or 0)
    recurrent_state_heads, recurrent_state_rows, recurrent_state_cols = _recurrent_state_shape(config)
    uses_kv_cache = bool(config.get("_template_uses_kv_cache", True))
    uses_rope = bool(config.get("_template_uses_rope", True))
    has_logits = bool(config.get("_template_has_logits", True))
    uses_kv_cache = bool(config.get("_template_uses_kv_cache", True))
    uses_rope = bool(config.get("_template_uses_rope", True))
    has_logits = bool(config.get("_template_has_logits", True))
    _materialize_compact_kv_layout(config)
    kv_cache_dtype = _resolve_kv_cache_dtype(config)
    kv_elem_bytes = _dtype_size_bytes(kv_cache_dtype)

    max_heads, max_kv_heads, max_q_head_dim, max_k_head_dim, max_v_head_dim = (
        _attention_scratch_limits(config, num_heads, num_kv_heads, head_dim)
    )
    kv_cache_head_dim = max(
        max_k_head_dim, max_v_head_dim, int(config.get("kv_cache_head_dim") or head_dim)
    )
    max_attn_head_dim = max(max_q_head_dim, max_k_head_dim, max_v_head_dim, kv_cache_head_dim)
    kv_cache_token_stride_total = int(config.get("kv_cache_token_stride_total", 0) or 0)

    max_context = int(config.get("context_length", 32768))
    if context_len is None:
        context_len = max_context
    else:
        context_len = min(context_len, max_context)

    seq_len = 1 if mode == "decode" else _resolve_prefill_extent(config, context_len)
    image_height = int(config.get("image_height", config.get("image_size", 0)) or 0)
    image_width = int(config.get("image_width", config.get("image_size", 0)) or 0)
    patch_size = int(config.get("patch_size", 0) or 0)
    vision_channels = int(config.get("vision_channels", 3) or 3)
    patch_dim = int(config.get("patch_dim", vision_channels * patch_size * patch_size) or 0)
    vision_grid_h = int(config.get("vision_grid_h", (image_height // patch_size) if image_height and patch_size else 0) or 0)
    vision_grid_w = int(config.get("vision_grid_w", (image_width // patch_size) if image_width and patch_size else 0) or 0)
    vision_num_patches = int(
        config.get(
            "vision_num_patches",
            (vision_grid_h * vision_grid_w) if vision_grid_h and vision_grid_w else 0,
        ) or 0
    )

    specs = {}

    def add(name: str, size: int, shape: str, dtype: str = "fp32", lifetime: str = "call", mutable: bool = True) -> None:
        specs[name] = {
            "name": name,
            "size": int(size),
            "shape": shape,
            "dtype": dtype,
            "lifetime": lifetime,
            "mutable": mutable,
        }

    # Text input (optional)
    max_input_bytes = seq_len * 16
    add("text_input", max_input_bytes, f"[{max_input_bytes}]", "u8")

    # Token IDs
    token_ids_size = seq_len * 4
    add("token_ids", token_ids_size, f"[{seq_len}]", "i32")

    if image_height > 0 and image_width > 0:
        image_input_size = vision_channels * image_height * image_width * 4
        add("image_input", image_input_size, f"[{vision_channels}, {image_height}, {image_width}]")
    if vision_num_patches > 0 and patch_dim > 0:
        patch_scratch_size = vision_num_patches * patch_dim * 4
        add("patch_scratch", patch_scratch_size, f"[{vision_num_patches}, {patch_dim}]")
    if vision_num_patches > 0:
        add("vision_positions", vision_num_patches * 4 * 4, f"[4, {vision_num_patches}]", "i32")

    for name, size, shape in _audio_activation_specs(config, seq_len, embed_dim):
        add(name, size, shape)
    for name, size, shape in _encoder_decoder_activation_specs(
        config, seq_len, embed_dim, num_heads, head_dim, num_layers
    ):
        add(name, size, shape)

    # Embedding + layer buffers
    embedded_size = seq_len * embed_dim * 4
    backbone_hidden_size = int(config.get("backbone_hidden_size", 0) or 0)
    if backbone_hidden_size > 0:
        add("backbone_stream", seq_len * backbone_hidden_size * 4, f"[{seq_len}, {backbone_hidden_size}]")
    add("embedded_input", embedded_size, f"[{seq_len}, {embed_dim}]")
    quantized_stream_width = max(
        int(embed_dim),
        int(intermediate_size),
        int(config.get("q_dim", 0) or 0),
        int(config.get("k_dim", 0) or 0),
        int(config.get("v_dim", 0) or 0),
        int(config.get("ssm_inner_size", 0) or 0),
        int(config.get("gate_dim", 0) or 0),
        int(config.get("attn_out_dim", 0) or 0),
    )
    q8k_blocks = (quantized_stream_width + 255) // 256
    q8k_size = q8k_blocks * _dtype_size_bytes("q8_k_block") * seq_len
    add("layer_input", embedded_size, f"[{seq_len}, {embed_dim}]")
    add(
        "main_stream_q8",
        q8k_size,
        f"[{seq_len}, Q8_K({quantized_stream_width})]",
        "q8_k",
    )
    add("residual", embedded_size, f"[{seq_len}, {embed_dim}]")

    # KV cache + RoPE
    if uses_kv_cache:
        if kv_cache_token_stride_total > 0:
            total_kv_size = context_len * kv_cache_token_stride_total * kv_elem_bytes
            add("kv_cache", total_kv_size, f"[variable_kv, {context_len}, mixed_head_dim]", kv_cache_dtype, "sequence")
        else:
            kv_per_layer = num_kv_heads * context_len * kv_cache_head_dim * kv_elem_bytes
            total_kv_size = num_layers * 2 * kv_per_layer
            add("kv_cache", total_kv_size, f"[{num_layers}, 2, {num_kv_heads}, {context_len}, {kv_cache_head_dim}]", kv_cache_dtype, "sequence")

    rotary_dim = int(config.get("rotary_dim", head_dim) or head_dim)
    layer_rotary = config.get("layer_rotary_dim")
    if isinstance(layer_rotary, list) and layer_rotary:
        rotary_dim = max(rotary_dim, max(int(v or 0) for v in layer_rotary))
    rope_half = int(rotary_dim) // 2
    if uses_rope:
        rope_size = context_len * rope_half * 4 * 2
        add("rope_cache", rope_size, f"[2, {context_len}, {rope_half}]", lifetime="model", mutable=False)

    # Scratch buffers
    q_size = max_heads * seq_len * max_q_head_dim * 4
    k_size = max_kv_heads * seq_len * max_k_head_dim * 4
    v_size = max_kv_heads * seq_len * max_v_head_dim * 4
    output_head_dim = max(max_q_head_dim, max_v_head_dim)
    attn_out_size = max_heads * seq_len * output_head_dim * 4
    q_gate_proj_dim = int(config.get("q_gate_proj_dim", config.get("attn_q_gate_proj_dim", 0)) or 0)
    if q_gate_proj_dim <= 0:
        q_gate_proj_dim = 2 * max_heads * max_q_head_dim
    attn_gate_dim = int(config.get("attn_gate_dim", max(q_gate_proj_dim - (max_heads * max_q_head_dim), 0)) or 0)
    if attn_gate_dim <= 0:
        attn_gate_dim = max_heads * max_q_head_dim
    attn_q_gate_packed_size = seq_len * q_gate_proj_dim * 4
    attn_gate_size = seq_len * attn_gate_dim * 4
    add("q_scratch", q_size, f"[{max_heads}, {seq_len}, {max_q_head_dim}]")
    add("k_scratch", k_size, f"[{max_kv_heads}, {seq_len}, {max_k_head_dim}]")
    add("v_scratch", v_size, f"[{max_kv_heads}, {seq_len}, {max_v_head_dim}]")
    add("attn_q_gate_packed", attn_q_gate_packed_size, f"[{seq_len}, {q_gate_proj_dim}]")
    add("attn_gate", attn_gate_size, f"[{seq_len}, {attn_gate_dim}]")
    add("attn_scratch", attn_out_size, f"[{max_heads}, {seq_len}, {output_head_dim}]")

    kv_lora_rank = int(config.get("kv_lora_rank", 0) or 0)
    qk_nope_dim = int(config.get("qk_nope_head_dim", 0) or 0)
    qk_rope_dim = int(config.get("qk_rope_head_dim", 0) or 0)
    if kv_lora_rank > 0 and qk_rope_dim > 0:
        add("compressed_kv", seq_len * (kv_lora_rank + qk_rope_dim) * 4, f"[{seq_len}, {kv_lora_rank + qk_rope_dim}]")
        add("compressed_kv_normed", seq_len * kv_lora_rank * 4, f"[{seq_len}, {kv_lora_rank}]")
        if qk_nope_dim > 0:
            add("k_nope", num_heads * seq_len * qk_nope_dim * 4, f"[{num_heads}, {seq_len}, {qk_nope_dim}]")

    if bool(config.get("gemma4_per_layer_embedding", False)):
        per_layer_dim = int(config.get("per_layer_dim", 0) or 0)
        if per_layer_dim > 0 and num_layers > 0:
            per_layer_size = seq_len * num_layers * per_layer_dim * 4
            add("gemma4_per_layer_stream", per_layer_size, f"[{seq_len}, {num_layers}, {per_layer_dim}]")

    mlp_size = seq_len * intermediate_size * 2 * 4
    fused_attn_scratch = max(350 * 1024, 3 * max_heads * seq_len * max_attn_head_dim * 4 + embed_dim * 4 * seq_len * 4)
    # BF16 GeGLU needs 3 * seq_len * dim * 4 (input [a,b] + output)
    geglu_bf16_scratch = seq_len * intermediate_size * 3 * 4
    scratch_size = max(mlp_size, fused_attn_scratch, geglu_bf16_scratch)
    add("mlp_scratch", scratch_size, f"[max({seq_len}*{intermediate_size*2}, fused_attn, geglu_bf16)]")

    # Generated prefill transposes reuse this allocation as their destination.
    layer_out_width = _layer_output_width_for_transpose(
        embed_dim, max_heads, max_kv_heads,
        max_q_head_dim, max_k_head_dim, max_v_head_dim,
    )
    layer_out_size = seq_len * layer_out_width * 4
    add("layer_output", layer_out_size, f"[{seq_len}, {layer_out_width}]")

    projector_out_dim = int(config.get("projector_out_dim", 0) or 0)
    projector_total_out_dim = int(config.get("projector_total_out_dim", projector_out_dim) or 0)
    merged_tokens = int(config.get("vision_merged_tokens", 0) or 0)
    if projector_total_out_dim > 0 and merged_tokens > 0:
        add("vision_output", merged_tokens * projector_total_out_dim * 4, f"[{merged_tokens}, {projector_total_out_dim}]")

    if any(v > 0 for v in (
        recurrent_q, recurrent_k, recurrent_v, recurrent_inner,
        recurrent_gate, recurrent_conv_channels, recurrent_state_size,
    )):
        packed_dim = max(recurrent_q + recurrent_k + recurrent_v, recurrent_inner, int(config.get("mamba_projection_size", 0) or 0))
        packed_size = seq_len * packed_dim * 4
        recurrent_inner_size = seq_len * recurrent_inner * 4
        gate_size = seq_len * recurrent_gate * 4
        beta_size = seq_len * recurrent_gate * 4
        q_size = seq_len * recurrent_q * 4
        k_size = seq_len * recurrent_k * 4
        v_size = seq_len * recurrent_v * 4
        conv_input_width = max(1, recurrent_conv_history + seq_len)
        conv_input_size = max(1, recurrent_conv_channels) * conv_input_width * 4
        conv_qkv_size = seq_len * max(1, recurrent_conv_channels) * 4
        conv_state_stride = max(1, recurrent_conv_history) * max(1, recurrent_conv_channels) * 4
        ssm_state_stride = max(1, recurrent_state_heads) * max(1, recurrent_state_rows) * max(1, recurrent_state_cols) * 4
        conv_state_size = num_layers * conv_state_stride
        ssm_state_size = num_layers * ssm_state_stride
        add("recurrent_packed", packed_size, f"[{seq_len}, {packed_dim}]")
        add("recurrent_z", recurrent_inner_size, f"[{seq_len}, {recurrent_inner}]")
        add("recurrent_normed", recurrent_inner_size, f"[{seq_len}, {recurrent_inner}]")
        add("recurrent_g", gate_size, f"[{seq_len}, {recurrent_gate}]")
        add("recurrent_beta", beta_size, f"[{seq_len}, {recurrent_gate}]")
        add("recurrent_q", q_size, f"[{seq_len}, {recurrent_q}]")
        add("recurrent_k", k_size, f"[{seq_len}, {recurrent_k}]")
        add("recurrent_v", v_size, f"[{seq_len}, {recurrent_v}]")
        add("recurrent_conv_input", conv_input_size, f"[{recurrent_conv_channels}, {recurrent_conv_history + seq_len}]")
        add("recurrent_conv_qkv_raw", conv_qkv_size, f"[{seq_len}, {recurrent_conv_channels}]")
        add("recurrent_conv_qkv", conv_qkv_size, f"[{seq_len}, {recurrent_conv_channels}]")
        add("recurrent_conv_state", conv_state_size, f"[{num_layers}, {recurrent_conv_history}, {recurrent_conv_channels}]", lifetime="sequence")
        add("recurrent_ssm_state", ssm_state_size, f"[{num_layers}, {recurrent_state_heads}, {recurrent_state_rows}, {recurrent_state_cols}]", lifetime="sequence")

    # Logits
    if has_logits:
        logits_layout = _resolve_logits_layout(config, mode)
        logits_seq = _logits_seq_for_layout(logits_layout, mode, seq_len, context_len, config)
        logits_size = logits_seq * vocab_size * 4
        add("logits", logits_size, f"[{logits_seq}, {vocab_size}]")

    activation_config = dict(config)
    activation_config["execution_extent"] = seq_len
    for spec in _template_activation_buffer_specs(
        template or {}, activation_config
    ).values():
        if spec["name"] in specs:
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: activation buffer {spec['name']!r} duplicates a built-in region"
            )
        add(spec["name"], spec["size"], spec["shape"], spec["dtype"],
            spec["lifetime"], spec["mutable"])
        if spec["layer_stride_bytes"]:
            specs[spec["name"]]["layer_stride_bytes"] = spec["layer_stride_bytes"]

    return specs

def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment
