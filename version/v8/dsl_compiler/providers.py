"""Provider selection and quantization safety."""

from typing import List, Dict, Any, Optional, Tuple

from .configuration import (
    BuildDiagnosticError,
    RED,
    RESET,
    YELLOW,
    _coerce_bool,
    _recurrent_state_shape,
)
from .kernel_maps import TEMPLATE_TO_KERNEL_OP, provider_operations
from .circuits import _normalize_rope_layout_value


# Ops whose provider must be declared by the circuit's kernel bindings.
# The compiler keeps no default provider for these; resolution fails closed
# when the binding is absent.
EXACT_TEMPLATE_PROVIDER_OPS = (
    "rope_q",
    "mrope_qk",
    "kv_cache_store_shared_q",
    "assistant_layer_scale",
)

CIRCUIT_BOUND_PROVIDER_OPS = (
    "partial_rope_concat",
    "mla_kv_cache_store",
    "mla_kv_cache_batch_store",
    "kv_a_layernorm",
    "kv_lora_decompress",
)


def _require_circuit_kernel_mapping(
    template_kernels: Dict[str, Any],
    operation: str,
    *,
    circuit_name: str = "",
) -> str:
    """Return an exact circuit-owned provider binding or fail closed."""
    binding = template_kernels.get(operation)
    kernel_id = binding.strip() if isinstance(binding, str) else ""
    if not kernel_id:
        circuit = str(circuit_name or "").strip() or "<unnamed>"
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: "
            f"{operation} requires an exact circuit kernel mapping; "
            f"circuit {circuit!r} must declare \"{operation}\" in its "
            "\"kernels\" bindings."
        )
    return kernel_id


def _validate_circuit_bound_provider(
    provider: Optional[Dict[str, Any]],
    *,
    op: str,
    provider_id: str,
    circuit_name: str = "",
    phase: str = "",
    fault: str = "HARD KERNEL RESOLUTION FAULT",
) -> Dict[str, Any]:
    """Fail closed unless a circuit-bound provider matches its operation class.

    Shared by the template provider-override path and the circuit-bound MLA
    provider path: the binding must name a registered provider that implements
    the operation class the template op maps to, and when the provider
    declares phase metadata it must support the active phase.
    """
    circuit = str(circuit_name or "").strip() or "<unnamed>"
    if provider is None:
        raise RuntimeError(
            f"{fault}: "
            f"circuit kernel mapping for {op} names an unknown provider {provider_id!r}."
        )
    expected_op = TEMPLATE_TO_KERNEL_OP.get(op)
    provider_op = str(provider.get("op", "") or "").strip()
    if expected_op is None or provider_op != expected_op:
        raise RuntimeError(
            f"{fault}: circuit {circuit!r} binds op {op!r} to provider "
            f"{provider_id!r}, which implements the wrong operation class: "
            f"expected={expected_op!r}, actual={provider_op!r}."
        )
    selection = provider.get("selection")
    phases = selection.get("phases") if isinstance(selection, dict) else None
    if phase and isinstance(phases, list) and phase not in phases:
        raise RuntimeError(
            f"{fault}: circuit {circuit!r} binds op {op!r} to provider "
            f"{provider_id!r}, which does not support the active phase: "
            f"phase={phase!r}, supported={phases!r}."
        )
    return provider


def _attention_contract_is_causal(template: Dict[str, Any], config: Dict[str, Any]) -> bool:
    contract = template.get("contract", {}) if isinstance(template.get("contract"), dict) else {}
    attention_contract = contract.get("attention_contract", {}) if isinstance(contract.get("attention_contract"), dict) else {}

    causal = _coerce_bool(attention_contract.get("causal"))
    if causal is not None:
        return causal

    variant = str(attention_contract.get("attn_variant", "") or "").strip().lower()
    if variant in {"dense_bidirectional", "bidirectional", "full", "full_attention"}:
        return False

    return True


def _resolve_rope_backward_qk_kernel(config: Dict, default_kernel: str = "rope_backward_qk_f32") -> str:
    rope_layout = _normalize_rope_layout_value(config.get("rope_layout"))

    if rope_layout == "pairwise":
        return "rope_backward_qk_pairwise_f32"

    if rope_layout == "split":
        return "rope_backward_qk_f32"

    fallback = str(default_kernel or "").strip()
    if fallback:
        return fallback
    return "rope_backward_qk_f32"


def _resolve_logical_buffer_name(
    planner_buffer: str,
    slot: Any,
    activation_buffers: Dict[str, Dict[str, Any]],
    buffer_name_map: Dict[str, str],
    explicit_bindings: Optional[Dict[str, str]] = None,
) -> str:
    """
    Preserve template-declared logical slots when they map to concrete lowered
    activation buffers.

    The memory planner tracks physical reuse (for example multiple logical
    scratch slots may alias one physical attention scratch region), but IR/codegen
    still need the logical slot identity declared by the template so graph
    stitching stays template-driven instead of being flattened by Python-side
    alias names.
    """
    if isinstance(slot, str) and slot:
        if explicit_bindings:
            bound = explicit_bindings.get(slot, explicit_bindings.get(slot.removeprefix("external:")))
            if bound is not None:
                return bound
        if slot == "kv_cache":
            return "kv_cache"
        if slot.startswith("external:"):
            external_buffer = slot.split(":", 1)[1]
            if external_buffer in activation_buffers:
                return external_buffer
        if slot in activation_buffers:
            return slot
    return buffer_name_map.get(planner_buffer, planner_buffer)


def _resolve_planner_io_name(
    io_name: str,
    using_dataflow_io: bool,
    ir_op: Dict[str, Any],
    io_kind: str,
    legacy_name_map: Dict[str, str],
) -> str:
    """
    Resolve the planner lookup name for an op input/output.

    If the IR already exposes canonical dataflow names, preserve them exactly.
    Legacy alias remaps are only for ops that still surface kernel-param names
    directly in IR1.
    """
    if using_dataflow_io:
        return io_name
    declared_slot = _get_declared_dataflow_slot(ir_op, io_kind, io_name, io_name)
    if declared_slot:
        return io_name
    dataflow = ir_op.get("dataflow", {}) if isinstance(ir_op.get("dataflow"), dict) else {}
    declared_ios = dataflow.get(io_kind, {}) if isinstance(dataflow.get(io_kind), dict) else {}
    if len(declared_ios) == 1:
        return next(iter(declared_ios.keys()))
    return legacy_name_map.get(io_name, io_name)


def _get_declared_dataflow_slot(ir_op: Dict, io_kind: str, preferred_name: str, fallback_name: str) -> Optional[str]:
    dataflow = ir_op.get("dataflow", {}) if isinstance(ir_op.get("dataflow"), dict) else {}
    ios = dataflow.get(io_kind, {}) if isinstance(dataflow.get(io_kind), dict) else {}
    for name in (preferred_name, fallback_name):
        entry = ios.get(name)
        if isinstance(entry, dict):
            slot = entry.get("slot")
            if isinstance(slot, str) and slot:
                return slot
    return None


def _bind_recurrent_norm_gate_io(
    lowered_op: Dict[str, Any],
    ir_op: Dict[str, Any],
    activation_buffers: Dict[str, Dict[str, Any]],
) -> None:
    """
    Bind recurrent gated-norm to its declared graph slots.

    This op is a stitch unit, not a model-family special case:
      x    -> recurrent_attn_out -> recurrent_packed
      gate -> recurrent_z
      out  -> recurrent_normed
    """
    input_buf_by_name = {
        "x": "recurrent_packed",
        "gate": "recurrent_z",
    }
    for input_name, input_info in ir_op.get("inputs", {}).items():
        if input_name in ir_op.get("weights", {}):
            continue
        buf_name = input_buf_by_name.get(input_name)
        buf = activation_buffers.get(buf_name) if buf_name else None
        if buf:
            lowered_op["activations"][input_name] = {
                "buffer": buf_name,
                "activation_offset": buf["offset"],
                "dtype": input_info.get("dtype", "fp32"),
                "ptr_expr": f"activations + {buf['offset']}",
            }

    out_buf = activation_buffers.get("recurrent_normed")
    for output_name, output_info in ir_op.get("outputs", {}).items():
        if out_buf:
            lowered_op["outputs"][output_name] = {
                "buffer": "recurrent_normed",
                "activation_offset": out_buf["offset"],
                "dtype": output_info.get("dtype", "fp32"),
                "ptr_expr": f"activations + {out_buf['offset']}",
            }


def _recurrent_state_stride_bytes(config: Dict[str, Any], state_kind: str) -> int:
    if state_kind == "conv":
        history = int(config.get("ssm_conv_history", 0) or 0)
        channels = int(config.get("ssm_conv_channels", 0) or 0)
        return max(1, history) * max(1, channels) * 4
    if state_kind == "ssm":
        heads, rows, cols = _recurrent_state_shape(config)
        return max(1, heads) * max(1, rows) * max(1, cols) * 4
    raise ValueError(f"unknown recurrent state kind: {state_kind}")


def _apply_layer_scoped_recurrent_state_offsets(
    lowered_op: Dict[str, Any],
    config: Dict[str, Any],
) -> None:
    """
    External recurrent-state slots are layer-local caches.

    Keep the stitch contract generic by deriving per-layer state slices from the
    declared buffer names instead of model-family branches. Any template that
    uses `external:recurrent_conv_state` / `external:recurrent_ssm_state` gets
    stable layer-scoped bindings.
    """
    layer_idx = int(lowered_op.get("layer", -1))
    if layer_idx < 0:
        return

    stride_by_buffer = {
        "recurrent_conv_state": _recurrent_state_stride_bytes(config, "conv"),
        "recurrent_ssm_state": _recurrent_state_stride_bytes(config, "ssm"),
        "ple_token_state": max(1, int(config.get("ple_token_history", 0) or 0)) * 4,
        "ple_conv_state": (
            max(1, int(config.get("ple_conv_history", 0) or 0))
            * max(1, int(config.get("hc_count", 0) or 0))
            * max(1, int(config.get("embed_dim", config.get("hidden_size", 0)) or 0))
            * 4
        ),
        "qsa_index_key_cache": (
            max(1, int(config.get("context_length", config.get("max_seq_len", 0)) or 0))
            * max(1, int(config.get("indexer_head_dim", 0) or 0))
            * 4
        ),
    }

    for section_name in ("activations", "outputs"):
        section = lowered_op.get(section_name, {})
        if not isinstance(section, dict):
            continue
        for binding in section.values():
            if not isinstance(binding, dict):
                continue
            buf_name = str(binding.get("buffer", ""))
            stride = stride_by_buffer.get(buf_name, 0)
            if stride <= 0:
                continue
            scoped_off = int(binding.get("activation_offset", 0)) + layer_idx * stride
            binding["activation_offset"] = scoped_off
            binding["ptr_expr"] = f"activations + {scoped_off}"


def validate_template_ops(template_ops: List[str]) -> List[str]:
    """
    Validate that all template ops have kernel mappings.
    Returns list of unmapped ops (empty if all valid).
    """
    unmapped = []
    for op in template_ops:
        if op not in TEMPLATE_TO_KERNEL_OP:
            unmapped.append(op)
    return unmapped


def unsupported_template_lowering_reason(manifest: Dict[str, Any]) -> Optional[str]:
    """Return a human-readable reason when a template is known but not lowerable yet."""
    template = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    template_name = str(template.get("name", "") or "").strip().lower()
    model_name = str(config.get("model", "") or config.get("model_type", "") or "").strip().lower()
    arch_name = str(config.get("arch", "") or "").strip().lower()

    seq = template.get("sequence") if isinstance(template.get("sequence"), list) else []
    if not seq:
        return None

    block_name = str(seq[0] or "")
    block_types = template.get("block_types") if isinstance(template.get("block_types"), dict) else {}
    block = block_types.get(block_name) if isinstance(block_types.get(block_name), dict) else {}
    body = block.get("body")
    body_type = str(body.get("type", "")).strip().lower() if isinstance(body, dict) else ""

    if body_type in {"", "dense"}:
        return None

    if isinstance(body, dict) and isinstance(body.get("ops_by_kind"), dict):
        return None

    return (
        f"Template body.type='{body_type}' is not implemented in build_ir_v8 yet. "
        "Only the active flat body graph is lowerable today; non-dense body kernels "
        "and explicit branch/routing execution still need lowering support."
    )


def validate_kernel_availability(registry: Dict, kernel_ops: List[str]) -> Dict[str, bool]:
    """
    Check which kernel ops are available in the registry.
    Returns dict: {kernel_op: is_available}

    Operation families are exact compiler inputs. A missing sliding, quantized, or
    otherwise specialized family must not be accepted because a broader family is
    present; the circuit or kernel registry must provide the required operation.
    """
    available_ops = set()
    for kernel in registry["kernels"]:
        available_ops.add(kernel["op"])

    availability = {}
    for op in kernel_ops:
        availability[op] = op in available_ops

    return availability


_PROVIDER_LIFECYCLE_RANK = {
    "production": 0,
    "legacy": 1,
    "candidate": 2,
    "diagnostic": 3,
    "deprecated": 4,
}


def _provider_selection_metadata(kernel: Dict) -> Dict[str, Any]:
    selection = kernel.get("selection")
    if selection is None:
        return {
            "status": "legacy",
            "priority": 0,
            "equivalence_group": "",
            "explicit": False,
        }
    if not isinstance(selection, dict):
        raise RuntimeError(
            f"HARD KERNEL SELECTION FAULT: {kernel.get('id')} selection must be an object."
        )
    status = str(selection.get("status", "") or "").strip().lower()
    if status not in _PROVIDER_LIFECYCLE_RANK or status == "legacy":
        raise RuntimeError(
            f"HARD KERNEL SELECTION FAULT: {kernel.get('id')} has invalid explicit status {status!r}."
        )
    priority = selection.get("priority")
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise RuntimeError(
            f"HARD KERNEL SELECTION FAULT: {kernel.get('id')} priority must be an integer."
        )
    equivalence_group = str(selection.get("equivalence_group", "") or "").strip()
    if not equivalence_group:
        raise RuntimeError(
            f"HARD KERNEL SELECTION FAULT: {kernel.get('id')} requires an equivalence_group."
        )
    return {
        "status": status,
        "priority": priority,
        "equivalence_group": equivalence_group,
        "phases": list(selection.get("phases", [])),
        "explicit": True,
    }


def _rank_provider_matches(
    matches: List[Dict],
    *,
    inference_mode: bool,
    prefer_q8_activation: bool,
    prefer_parallel: bool = False,
) -> List[Dict]:
    def direction_priority(kernel: Dict) -> int:
        variant = str(kernel.get("variant", "") or "").lower()
        kernel_id = str(kernel.get("id", "") or "").lower()
        modes = kernel.get("modes", {})
        if inference_mode:
            if isinstance(modes, dict) and modes:
                if modes.get("inference") is True and modes.get("backward") is False:
                    return 0
                if modes.get("backward") is True or modes.get("inference") is False:
                    return 2
            if "backward" in variant or "backward" in kernel_id:
                return 2
        return 0

    def activation_priority(kernel: Dict) -> int:
        activation = kernel.get("quant", {}).get("activation", "fp32")
        if prefer_q8_activation:
            return {"q8_0": 0, "q8_k": 1, "fp32": 2, "bf16": 3}.get(activation, 4)
        return {"fp32": 0, "bf16": 1}.get(activation, 2)

    def parallel_priority(kernel: Dict) -> int:
        if not prefer_parallel:
            return 0
        return 0 if kernel.get("parallel", False) else 1

    ranked = []
    for kernel in matches:
        selection = _provider_selection_metadata(kernel)
        ranked.append(
            (
                direction_priority(kernel),
                activation_priority(kernel),
                parallel_priority(kernel),
                _PROVIDER_LIFECYCLE_RANK[selection["status"]],
                -selection["priority"],
                kernel,
                selection,
            )
        )
    ranked.sort(key=lambda item: item[:5])
    if not ranked:
        return []

    best = ranked[0]
    tied = [item for item in ranked if item[:5] == best[:5]]
    explicit_tied = [item for item in tied if item[6]["explicit"]]
    groups = {item[6]["equivalence_group"] for item in explicit_tied}
    if len(explicit_tied) > 1:
        detail = (
            "equal-priority production providers are ambiguous"
            if len(groups) == 1
            else "priority cannot choose between different equivalence groups"
        )
        raise RuntimeError(
            f"HARD KERNEL SELECTION FAULT: {detail}: "
            + ", ".join(str(item[5].get("id")) for item in explicit_tied)
        )
    return [item[5] for item in ranked]


def find_kernel(
    registry: Dict,
    op: str,
    quant: Dict[str, str],
    mode: str = "decode",
    prefer_q8_activation: bool = True,  # v7 baseline parity: use Q8_0 activation kernels
    prefer_parallel: bool = False,  # Use OpenMP-parallel kernels for decode throughput
    selection_trace: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """
    Find kernel ID from registry.

    Args:
        registry: Kernel registry
        op: Operation type (e.g., "qkv_projection", "matmul", "attention")
        quant: Quantization dict (e.g., {"weight": "q5_0"})
        mode: Execution mode ("decode" or "prefill")
        prefer_q8_activation: If True, prefer Q8_0 activation kernels (v7 baseline parity).
                              If False, prefer FP32 activation kernels.
        prefer_parallel: If True, prefer _parallel_omp kernel variants for decode mode.
                         These have the same signature as serial kernels but use OpenMP
                         internally — no wrapper code or IR changes needed.
        selection_trace: Optional observability sink. When a list is passed, one dict
                         per resolver decision (rejected/ranked/selected) is appended.
                         When None (default), resolution behavior is unchanged.

    Returns:
        Kernel ID (C function name) or None if not found

    Note:
        "matmul" is a logical op that maps to:
        - gemv (matrix-vector) for decode mode (single token)
        - gemm (matrix-matrix) for prefill mode (multiple tokens)
    """
    # Map logical "matmul" to concrete gemv/gemm based on mode
    (actual_op,) = provider_operations(op, mode)

    candidates = [k for k in registry["kernels"] if k["op"] == actual_op]

    # Filter and collect all matching candidates
    matches = []

    # Treat decode/prefill as inference-mode lookups. Training/backward-only
    # kernels must not be selected in these paths.
    inference_mode = mode in ("decode", "prefill", "inference")

    def trace_rejected(candidate: Dict, selection: Dict[str, Any], stage: str, reason: str) -> None:
        if selection_trace is not None:
            selection_trace.append(
                {
                    "provider": str(candidate.get("id", "")),
                    "decision": "rejected",
                    "stage": stage,
                    "reason": reason,
                    "status": selection["status"],
                    "priority": selection["priority"],
                    "equivalence_group": selection["equivalence_group"],
                }
            )

    for candidate in candidates:
        k_quant = candidate.get("quant", {})
        modes = candidate.get("modes", {})
        selection = _provider_selection_metadata(candidate)

        if selection["explicit"]:
            if mode not in selection["phases"]:
                trace_rejected(candidate, selection, "provider_selection", "phase_mismatch")
                continue
            if selection["status"] != "production":
                trace_rejected(
                    candidate,
                    selection,
                    "provider_selection",
                    f"status_not_production:{selection['status']}",
                )
                continue

        # Match every requested storage role. Composite providers may carry
        # different formats for gate/up/down weights, so collapsing them into a
        # single generic weight dtype can select an ABI that misreads packed data.
        quant_mismatch = False
        for quant_role, requested_dtype in quant.items():
            provider_dtype = str(k_quant.get(quant_role, "none"))
            allowed_dtypes = provider_dtype.split("|")
            if str(requested_dtype) not in allowed_dtypes:
                trace_rejected(
                    candidate,
                    selection,
                    "dtype_compatibility",
                    f"{quant_role}_dtype_mismatch",
                )
                quant_mismatch = True
                break
        if quant_mismatch:
            continue

        # Match explicit inference/training/backward mode contract.
        # If modes is absent, treat kernel as inference-eligible.
        if isinstance(modes, dict) and modes:
            if inference_mode and modes.get("inference") is False:
                trace_rejected(candidate, selection, "mode_compatibility", "inference_disabled")
                continue
            if (not inference_mode) and mode == "backward" and modes.get("backward") is False:
                trace_rejected(candidate, selection, "mode_compatibility", "backward_disabled")
                continue
            if (not inference_mode) and mode == "training" and modes.get("training") is False:
                trace_rejected(candidate, selection, "mode_compatibility", "training_disabled")
                continue

        # Match legacy single "mode" field (if kernel specifies it)
        kernel_mode = candidate.get("mode", "")
        variant = candidate.get("variant", "")

        # If kernel specifies a mode, it must match
        if kernel_mode and kernel_mode != mode:
            trace_rejected(candidate, selection, "legacy_mode_hint", "mode_field_mismatch")
            continue

        # Also check variant name for mode hints
        if mode == "decode" and "prefill" in variant:
            trace_rejected(candidate, selection, "legacy_mode_hint", "variant_prefill_in_decode")
            continue
        if mode == "prefill" and "decode" in variant:
            trace_rejected(candidate, selection, "legacy_mode_hint", "variant_decode_in_prefill")
            continue

        # Collect match
        matches.append(candidate)

    if not matches:
        # Fallback: decode with dense fp32/bf16/fp16 weights has no native gemv
        # path in the registry yet. Use GEMM with M=1 for correctness.
        # Use gemm with M=1 for decode correctness.
        if op == "matmul" and mode == "decode" and quant.get("weight") in ("fp32", "bf16", "fp16", "f16"):
            return find_kernel(
                registry,
                op="gemm",
                quant=quant,
                mode=mode,
                prefer_q8_activation=prefer_q8_activation,
                prefer_parallel=prefer_parallel,
                selection_trace=selection_trace,
            )

        # Fallback: Q4_0 → Q4_K (similar K-quant format)
        # Q4_0 GEMV kernels don't exist in the library, but Q4_K does
        if "weight" in quant and quant["weight"] == "q4_0":
            return find_kernel(registry, op=op, quant={**quant, "weight": "q4_k"}, mode=mode,
                             prefer_q8_activation=prefer_q8_activation, prefer_parallel=prefer_parallel,
                             selection_trace=selection_trace)

        # Fallback: sliding attention → regular attention (if sliding kernel not available)
        if op == "attention_sliding":
            return find_kernel(registry, op="attention", quant=quant, mode=mode,
                             prefer_q8_activation=prefer_q8_activation, prefer_parallel=prefer_parallel,
                             selection_trace=selection_trace)

        return None

    # Sort by forward/backward direction and activation semantics before the
    # explicit provider lifecycle/priority. Priority can choose only among
    # otherwise compatible implementations; it cannot override dtype policy.
    matches = _rank_provider_matches(
        matches,
        inference_mode=inference_mode,
        prefer_q8_activation=prefer_q8_activation,
        prefer_parallel=prefer_parallel and mode == "decode",
    )

    if selection_trace is not None:
        for rank, kernel in enumerate(matches):
            selection = _provider_selection_metadata(kernel)
            selection_trace.append(
                {
                    "provider": str(kernel.get("id", "")),
                    "decision": "selected" if rank == 0 else "ranked",
                    "rank": rank,
                    "stage": "priority_ranking",
                    "status": selection["status"],
                    "priority": selection["priority"],
                    "equivalence_group": selection["equivalence_group"],
                }
            )

    return matches[0]["id"]


def resolve_swiglu_moe_provider(
    registry: Dict,
    *,
    kernel_op: str,
    layer_quant: Dict[str, Any],
    weight_prefix: str,
    mode: str,
    prefer_q8_activation: bool,
) -> str:
    """Resolve one composite SwiGLU provider from all three weight formats."""
    gate_dtype = str(layer_quant.get(f"{weight_prefix}_gate", "")).lower()
    up_dtype = str(layer_quant.get(f"{weight_prefix}_up", "")).lower()
    down_dtype = str(layer_quant.get(f"{weight_prefix}_down", "")).lower()
    if gate_dtype == up_dtype == down_dtype and gate_dtype in {"fp32", "bf16"}:
        quant = {"weight": gate_dtype}
    else:
        quant = {
            "gate_weight": gate_dtype,
            "up_weight": up_dtype,
            "down_weight": down_dtype,
        }
    selection_trace: List[Dict[str, Any]] = []
    kernel_id = find_kernel(
        registry,
        op=kernel_op,
        quant=quant,
        mode=mode,
        prefer_q8_activation=prefer_q8_activation,
        selection_trace=selection_trace,
    )
    if kernel_id:
        return kernel_id
    message = (
        "HARD KERNEL RESOLUTION FAULT: no composite SwiGLU provider "
        f"for gate={gate_dtype}, up={up_dtype}, down={down_dtype}."
    )
    raise BuildDiagnosticError(
        message,
        code="CKE-V8-COMPOSITE-PROVIDER-NOT-FOUND",
        stage="provider_resolution",
        summary="No production composite SwiGLU provider matches the artifact storage tuple",
        expected={
            "operation": kernel_op,
            "gate_weight": gate_dtype,
            "up_weight": up_dtype,
            "down_weight": down_dtype,
            "phase": mode,
        },
        candidates=selection_trace,
        remediation=(
            "Validate or add a provider for this exact storage tuple; do not promote "
            "a candidate without numerical evidence."
        ),
    )


_HYPER_CONNECTION_WEIGHT_ROLES = {
    "hyper_mix_attn": {
        "mix_down_weight": "attn_hyper_mix_down",
        "mix_up_weight": "attn_hyper_mix_up",
        "inject_weight": "attn_hyper_inject",
    },
    "hyper_mix_mlp": {
        "mix_down_weight": "mlp_hyper_mix_down",
        "mix_up_weight": "mlp_hyper_mix_up",
        "inject_weight": "mlp_hyper_inject",
    },
    "hyper_mix_final": {
        "mix_down_weight": "final_hyper_mix_down",
        "mix_up_weight": "final_hyper_mix_up",
    },
}


def resolve_hyper_connection_provider(
    registry: Dict,
    *,
    template_op: str,
    layer_quant: Dict[str, Any],
    header_quant: Dict[str, Any],
    mode: str,
) -> str:
    """Resolve a hyper-connection provider from every matrix storage role."""
    role_keys = _HYPER_CONNECTION_WEIGHT_ROLES.get(template_op)
    if role_keys is None:
        raise RuntimeError(
            f"HARD KERNEL RESOLUTION FAULT: {template_op!r} is not a "
            "declared hyper-connection operation."
        )

    quant: Dict[str, str] = {}
    for role, weight_key in role_keys.items():
        dtype = layer_quant.get(weight_key)
        if dtype in (None, "", "fp32"):
            dtype = header_quant.get(weight_key, dtype)
        normalized = str(dtype or "").strip().lower()
        if not normalized:
            raise RuntimeError(
                "HARD KERNEL RESOLUTION FAULT: missing storage dtype for "
                f"{template_op}.{weight_key}."
            )
        quant[role] = normalized

    kernel_op = TEMPLATE_TO_KERNEL_OP[template_op]
    kernel_id = find_kernel(
        registry,
        op=kernel_op,
        quant=quant,
        mode=mode,
        prefer_q8_activation=False,
    )
    if kernel_id:
        return kernel_id
    role_summary = ", ".join(f"{role}={dtype}" for role, dtype in quant.items())
    raise RuntimeError(
        "HARD KERNEL RESOLUTION FAULT: no hyper-connection provider for "
        f"{template_op} ({role_summary})."
    )


def resolve_weighted_composite_provider(
    registry: Dict,
    *,
    template_op: str,
    kernel_op: str,
    layer_quant: Dict[str, Any],
    header_quant: Dict[str, Any],
    mode: str,
    prefer_q8_activation: bool,
) -> Optional[str]:
    """Resolve composite providers whose storage contract spans several weights."""
    if template_op in _HYPER_CONNECTION_WEIGHT_ROLES:
        return resolve_hyper_connection_provider(
            registry,
            template_op=template_op,
            layer_quant=layer_quant,
            header_quant=header_quant,
            mode=mode,
        )
    if template_op == "moe_swiglu_expert_mlp":
        return resolve_swiglu_moe_provider(
            registry,
            kernel_op=kernel_op,
            layer_quant=layer_quant,
            weight_prefix="moe_expert",
            mode=mode,
            prefer_q8_activation=prefer_q8_activation,
        )
    if template_op == "moe_swiglu_packed_expert_mlp":
        packed_dtype = str(layer_quant.get("moe_expert_gate_up", "")).lower()
        down_dtype = str(layer_quant.get("moe_expert_down", "")).lower()
        quant = (
            {"weight": packed_dtype}
            if packed_dtype == down_dtype and packed_dtype in {"fp32", "bf16"}
            else {"gate_up_weight": packed_dtype, "down_weight": down_dtype}
        )
        kernel_id = find_kernel(
            registry,
            op=kernel_op,
            quant=quant,
            mode=mode,
            prefer_q8_activation=prefer_q8_activation,
        )
        if kernel_id:
            return kernel_id
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: no packed composite SwiGLU "
            f"provider for gate_up={packed_dtype}, down={down_dtype}."
        )
    if template_op == "ple_gate_conv_inject":
        conv_dtype = str(layer_quant.get("ple_conv", "")).strip().lower()
        if not conv_dtype:
            raise RuntimeError(
                "HARD KERNEL RESOLUTION FAULT: missing storage dtype for "
                "ple_gate_conv_inject.ple_conv."
            )
        kernel_id = find_kernel(
            registry,
            op=kernel_op,
            quant={"conv_weight": conv_dtype},
            mode=mode,
            prefer_q8_activation=False,
        )
        if kernel_id:
            return kernel_id
        raise RuntimeError(
            "HARD KERNEL RESOLUTION FAULT: no PLE gate/conv provider "
            f"for conv_weight={conv_dtype}."
        )
    return None


def resolve_explicit_kernel_override(
    *,
    explicit_kernel: str,
    weight_keys: Any,
    layer_quant: Dict[str, Any],
    header_quant: Dict[str, Any],
    mode: str,
    bf16_dense_matmul: bool,
) -> Optional[str]:
    """Apply storage-aware normalization to a circuit-selected provider."""
    if not explicit_kernel:
        return None
    if bf16_dense_matmul and isinstance(weight_keys, list) and weight_keys:
        weight_dtype = str(layer_quant.get(weight_keys[0], "fp32") or "fp32").lower()
        if weight_dtype == "fp32":
            weight_dtype = str(
                header_quant.get(weight_keys[0], weight_dtype) or weight_dtype
            ).lower()
        if weight_dtype == "bf16":
            return "gemm_nt_bf16" if mode == "prefill" else "gemv_bf16"
    return explicit_kernel


SWIGLU_WEIGHT_PREFIXES = {
    "moe_swiglu_expert_mlp": "moe_expert",
    "shared_swiglu_expert_mlp": "moe_shared",
    "gated_shared_swiglu_expert_mlp": "moe_shared",
}


def _swiglu_storage_matches(provider: Dict, prefix: str, layer_quant: Dict) -> bool:
    quant = provider.get("quant", {})
    weights = {
        role: str(layer_quant.get(f"{prefix}_{role}", "")).strip().lower()
        for role in ("gate", "up", "down")
    }
    if any(dtype in {"", "none"} for dtype in weights.values()):
        return False
    if any(f"{role}_weight" in quant for role in weights):
        return all(dtype in str(quant.get(f"{role}_weight", "")).split("|")
                   for role, dtype in weights.items())
    return (len(set(weights.values())) == 1
            and weights["gate"] in str(quant.get("weight", "")).split("|"))


def validate_resolved_expert_storage(op: str, provider: Dict, layer_quant: Dict) -> None:
    """A resolved arithmetic plan must still accept the current layer's weights."""
    prefix = ("moe_shared" if op == "farskip_routed_shared_combine"
              else SWIGLU_WEIGHT_PREFIXES.get(op))
    if prefix and not _swiglu_storage_matches(provider, prefix, layer_quant):
        storage = {role: layer_quant.get(f"{prefix}_{role}") for role in ("gate", "up", "down")}
        raise RuntimeError(
            f"HARD PROVIDER STORAGE FAULT: {op} selected {provider.get('id')} "
            f"with incompatible expert weights {storage}"
        )


def resolve_storage_aware_circuit_provider(
    registry: Dict,
    *,
    template_op: str,
    kernel_op: Optional[str],
    explicit_kernel: str,
    weight_keys: Any,
    layer_quant: Dict[str, Any],
    header_quant: Dict[str, Any],
    mode: str,
    prefer_q8_activation: bool,
    bf16_dense_matmul: bool,
) -> Optional[str]:
    """Resolve storage-sensitive composites before circuit provider defaults."""
    weight_prefix = SWIGLU_WEIGHT_PREFIXES.get(template_op)
    if weight_prefix and kernel_op and isinstance(weight_keys, list) and weight_keys:
        if explicit_kernel:
            provider = next(
                (
                    item
                    for item in registry.get("kernels", [])
                    if item.get("id") == explicit_kernel
                ),
                None,
            )
            _validate_circuit_bound_provider(
                provider,
                op=template_op,
                provider_id=explicit_kernel,
                phase=mode,
                fault="HARD CIRCUIT KERNEL FAULT",
            )
            if _swiglu_storage_matches(provider, weight_prefix, layer_quant):
                return explicit_kernel

        return resolve_swiglu_moe_provider(
            registry,
            kernel_op=kernel_op,
            layer_quant=layer_quant,
            weight_prefix=weight_prefix,
            mode=mode,
            prefer_q8_activation=prefer_q8_activation,
        )
    return resolve_explicit_kernel_override(
        explicit_kernel=explicit_kernel,
        weight_keys=weight_keys,
        layer_quant=layer_quant,
        header_quant=header_quant,
        mode=mode,
        bf16_dense_matmul=bf16_dense_matmul,
    )


def kernel_needs_q8_activation(registry: Dict, kernel_id: str) -> bool:
    """
    Check if a kernel requires Q8_0 quantized activation input.

    Args:
        registry: Kernel registry
        kernel_id: Kernel ID to check

    Returns:
        True if kernel expects Q8_0 activation input, False otherwise
    """
    for k in registry.get("kernels", []):
        if k.get("id") == kernel_id:
            act = k.get("quant", {}).get("activation", "fp32")
            return act in ("q8_0", "q8_k")
    return False


def get_kernel_activation_quantization_contract(
    registry: Dict,
    kernel_id: str,
    mode: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the Q8 storage and arithmetic contract required by a consumer."""
    for kernel in registry.get("kernels", []):
        if not isinstance(kernel, dict) or kernel.get("id") != kernel_id:
            continue
        quant = kernel.get("quant") if isinstance(kernel.get("quant"), dict) else {}
        activation_dtype = str(quant.get("activation", "fp32") or "fp32")
        if activation_dtype not in {"q8_0", "q8_k"}:
            return None, None
        contract_spec = quant.get("activation_quantization_contract")
        if contract_spec is None:
            if activation_dtype == "q8_k":
                raise RuntimeError(
                    f"HARD NUMERICAL CONTRACT FAULT: Q8_K consumer {kernel_id!r} "
                    "does not declare activation_quantization_contract."
                )
            return activation_dtype, None
        if isinstance(contract_spec, str):
            contract = contract_spec.strip()
        elif isinstance(contract_spec, dict):
            contract = str(contract_spec.get(mode, "") or "").strip()
        else:
            contract = ""
        if not contract:
            raise RuntimeError(
                f"HARD NUMERICAL CONTRACT FAULT: consumer {kernel_id!r} has no "
                f"activation quantization contract for phase {mode!r}."
            )
        return activation_dtype, contract
    raise RuntimeError(f"HARD KERNEL RESOLUTION FAULT: unknown kernel {kernel_id!r}.")


def get_quantize_kernel_for_activation(
    registry: Dict,
    activation_dtype: str,
    rounding_contract: Optional[str] = None,
) -> Optional[str]:
    """
    Get the appropriate quantize kernel for the target activation dtype.

    Args:
        activation_dtype: Target activation dtype (e.g., "q8_0", "q8_k")
        rounding_contract: Required arithmetic/rounding contract, when declared

    Returns:
        Quantize kernel ID or None if no quantization needed
    """
    if activation_dtype not in {"q8_0", "q8_k"}:
        return None
    matches = []
    for kernel in registry.get("kernels", []):
        if (
            not isinstance(kernel, dict)
            or kernel.get("op") != "quantize"
            or (kernel.get("quant") or {}).get("output") != activation_dtype
        ):
            continue
        capability = (
            kernel.get("codegen_capability")
            if isinstance(kernel.get("codegen_capability"), dict)
            else {}
        )
        provider_contract = capability.get("rounding_contract")
        if rounding_contract is not None and provider_contract != rounding_contract:
            continue
        if rounding_contract is None and provider_contract is not None:
            continue
        matches.append(str(kernel.get("id", "")))
    if len(matches) != 1:
        raise RuntimeError(
            f"HARD CODEGEN CAPABILITY FAULT: activation storage {activation_dtype!r} "
            f"with rounding contract {rounding_contract!r} "
            f"resolved {len(matches)} quantization providers: {matches}. "
            "Kernel maps must provide exactly one quantize operator for the requested "
            "storage and arithmetic contract."
        )
    return matches[0]


# Quantization formats that require native kernels (no safe fallback)
# These formats have incompatible memory layouts that cannot be safely fed to other kernels
UNSAFE_QUANT_FALLBACKS = {
    "q4_k",  # Super-block format (8 values per block) - now has native gemm_nt_q4_k, gemv_q4_k
    "q5_k",  # Super-block format; incompatible with Q5_0 simple-block kernels
    "q6_k",  # Super-block format (16 values per block) - now has native gemm_nt_q6_k, gemv_q6_k
}

# Quantization formats that have safe fallbacks (same block structure)
SAFE_QUANT_FALLBACKS = {
    "q5_1": "q5_0",  # Both use 32-value blocks, Q5_1 has min value
    "q4_1": "q4_0",  # Both use 32-value blocks, Q4_1 has min value
}


def validate_quant_safety(manifest: Dict, registry: Dict, allow_fallback: bool = False) -> None:
    """
    Validate that all quantization formats in the model have native kernel support.

    Args:
        manifest: Weights manifest with quant_summary
        registry: Kernel registry
        allow_fallback: If True, allow unsafe fallbacks with warnings

    Raises:
        RuntimeError: If model uses unsupported quant formats without fallback
    """
    quant_summary = manifest.get("quant_summary", {})
    if not isinstance(quant_summary, dict):
        return

    # Collect all quant types used
    used_quants = set()
    for key, value in quant_summary.items():
        if isinstance(value, dict):
            # Layer dict with individual weight dtypes
            for dtype in value.values():
                if isinstance(dtype, str):
                    used_quants.add(dtype.lower())
        elif isinstance(value, str):
            used_quants.add(value.lower())

    # Check for native kernel support
    missing_kernels = []
    for qtype in used_quants:
        if qtype in UNSAFE_QUANT_FALLBACKS:
            # Check if any kernel supports this quant
            has_native = False
            for k in registry.get("kernels", []):
                kq = k.get("quant", {}).get("weight")
                if not kq:
                    continue
                if qtype in str(kq).split("|"):
                    has_native = True
                    break

            if not has_native:
                if allow_fallback:
                    # Check if safe fallback exists
                    fallback = SAFE_QUANT_FALLBACKS.get(qtype)
                    if fallback:
                        print(f"  {YELLOW}WARNING: {qtype.upper()} weights detected but no native kernel.{RESET}")
                        print(f"  {YELLOW}  Falling back to {fallback.upper()} - this may cause accuracy issues.{RESET}")
                        print(f"  {YELLOW}  Use --allow-quant-fallback with caution.{RESET}")
                    else:
                        print(f"  {YELLOW}WARNING: {qtype.upper()} weights detected but no native kernel.{RESET}")
                        print(f"  {YELLOW}  No safe fallback available - this may cause segfaults!{RESET}")
                else:
                    missing_kernels.append(qtype)

    if missing_kernels:
        print(f"\n{RED}ERROR: Model uses quantization formats without native kernel support:{RESET}")
        for qtype in sorted(missing_kernels):
            print(f"  {RED}  - {qtype.upper()}: No kernel map exists for this format{RESET}")
        print()
        print(f"  {YELLOW}Options:{RESET}")
        print(f"    1. Add kernel maps for {', '.join(sorted(missing_kernels))}")
        print(f"    2. Convert weights to a supported format (q5_0, q8_0, fp32)")
        print(f"    3. Use --allow-quant-fallback to attempt unsafe fallback (not recommended)")
        raise RuntimeError(
            f"Unsupported quantization formats: {', '.join(sorted(missing_kernels))}. "
            "Add native kernels or convert weights."
        )
