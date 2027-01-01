"""Bind physical buffers and validate kernel call ABIs."""

import copy
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from memory_planner_v8 import plan_memory

from .configuration import (
    V8_ROOT,
    _dtype_size_bytes,
    _graph_ir_contract_metadata,
    _is_text_mrope_operation,
    _is_vision_mrope_operation,
    _load_execution_contract_resolver,
    _resolve_kv_cache_dtype,
    _template_activation_bindings,
)
from .activations import _resolve_prefill_extent
from .kernel_maps import (
    WEIGHT_TO_KERNEL_INPUT,
    _canonical_graph_slot_overrides,
)
from .circuits import (
    _bind_farskip_shared_width,
    _kernel_port_size_bytes,
    _kernel_scratch_size_bytes,
    _required_template_int_param,
    _template_int_param,
    apply_layer_attention_dims,
    compute_matmul_dims,
    load_kernel_registry,
)
from .providers import (
    _apply_layer_scoped_recurrent_state_offsets,
    _bind_recurrent_norm_gate_io,
    _get_declared_dataflow_slot,
    _resolve_logical_buffer_name,
    _resolve_planner_io_name,
    kernel_needs_q8_activation,
)


def generate_ir_lower_2(
    ir_lower_1_ops: List[Dict],
    layout: Dict,
    manifest: Dict,
    registry: Dict,
    mode: str
) -> Dict:
    """
    IR Lower 2: Add concrete memory offsets to IR Lower 1 ops.

    IR Lower 1 already has:
    - inputs: {type='weight', name, offset, size} or {type='activation', source}
    - outputs: {buffer, dtype, shape}
    - scratch: [{name, size, dtype}]

    This function adds:
    - Concrete bump_offset for each weight input
    - Concrete activation_offset for each activation input/output
    - Pointer expressions for codegen

    Args:
        ir_lower_1_ops: IR Lower 1 ops with inputs/outputs/scratch
        layout: Memory layout with weight offsets and activation buffers
        manifest: Model manifest
        registry: Kernel registry
        mode: Execution mode

    Returns:
        Final lowered IR with explicit pointer expressions
    """
    print(f"\n{'='*60}")
    print("IR LOWER 2 (Add memory offsets)")
    print(f"{'='*60}")

    config = manifest.get("config", {})
    template_doc = manifest.get("template", {}) if isinstance(manifest.get("template"), dict) else {}
    contract_doc = template_doc.get("contract") if isinstance(template_doc.get("contract"), dict) else None
    if not contract_doc:
        raise RuntimeError(
            "HARD CIRCUIT CONTRACT FAULT: IR Lower 2 requires the hydrated circuit contract. "
            "Fix circuit hydration; do not infer a circuit from the model family during lowering."
        )
    # Carry semantic contract forward so IR Lower 3/codegen can fail-fast on missing semantics.
    if contract_doc:
        config = dict(config)
        config["contract"] = contract_doc
    if mode == "prefill" and config.get("decision_readout"):
        declaration = template_doc.get("decision_readouts", {}).get(config["decision_readout"])
        if not declaration:
            raise RuntimeError("decision readout is missing its circuit declaration")
        resolver = _load_execution_contract_resolver()
        contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
        plan = resolver.resolve_contract(
            declaration, contracts, resolver.load_kernel_capabilities(contracts=contracts),
            operation=declaration["numerical_operation"], phase=mode,
            mode=config.get("numerical_contract_mode", "bringup"),
        )
        config["decision_entry_contract"] = _graph_ir_contract_metadata(plan)

    # Build weight offset lookup from layout
    weight_offsets = {}
    memory = layout.get("memory", {})
    # Physical parameter names and circuit-edge names can differ. The map
    # explicitly owns this relationship for both reads and writes.
    circuit_ports = {
        (row["id"], field, port["name"]): port["circuit_port"]
        for row in registry.get("kernels", [])
        for field in ("inputs", "outputs")
        for port in row.get(field, [])
        if isinstance(port, dict) and "circuit_port" in port
    }
    weight_entries = memory.get("weights", {}).get("entries", [])
    for entry in weight_entries:
        weight_offsets[entry["name"]] = {
            "bump_offset": entry["offset"],
            "dtype": entry["dtype"],
            "size": entry["size"],
        }

    # Activation buffer lookup
    activation_buffers = {}
    for buf in memory.get("activations", {}).get("buffers", []):
        activation_buffers[buf["name"]] = buf

    runtime_extent_contract = config.get("runtime_extent_contract", {})
    if runtime_extent_contract:
        for view_name, view in runtime_extent_contract.get("runtime_views", {}).items():
            buffer = activation_buffers.get(view["buffer"])
            if buffer is None or int(buffer.get("size", 0) or 0) < int(view["required_bytes"]):
                raise RuntimeError(
                    f"HARD RUNTIME EXTENT FAULT: view {view_name!r} requires "
                    f"{view['required_bytes']} bytes in planner buffer {view['buffer']!r}"
                )

    activation_bindings = _template_activation_bindings(template_doc)
    missing_binding_targets = sorted(
        {target for target in activation_bindings.values() if target not in activation_buffers}
    )
    if missing_binding_targets:
        raise RuntimeError(
            "HARD CIRCUIT BINDING FAULT: activation_bindings reference layout buffers "
            f"that were not allocated: {missing_binding_targets}"
        )

    # KV cache slice helper (prefill path may write directly into KV cache)
    layout_config = layout.get("config", {}) if isinstance(layout, dict) else {}
    if layout_config:
        # A saved layout owns physical arena parameters, not execution semantics.
        # In particular, --layout-input may point at an artifact generated before
        # the active circuit acquired a stricter numerical contract.  Letting the
        # stale layout config replace the hydrated manifest config silently routes
        # codegen through an obsolete provider.
        merged = dict(layout_config)
        merged.update(config)
        for physical_key in ("context_length", "context_len", "logits_layout"):
            if physical_key in layout_config:
                merged[physical_key] = layout_config[physical_key]
        config = merged
    context_len = config.get("context_length", config.get("max_seq_len", config.get("context_len", 0)))
    num_kv_heads = config.get("num_kv_heads", 0)
    head_dim = config.get("head_dim", 0)
    kv_elem_bytes = _dtype_size_bytes(_resolve_kv_cache_dtype(config))

    layer_k_cache_offset = config.get("layer_k_cache_offset") if isinstance(config.get("layer_k_cache_offset"), list) else []
    layer_v_cache_offset = config.get("layer_v_cache_offset") if isinstance(config.get("layer_v_cache_offset"), list) else []

    def kv_layer_offsets(layer: int) -> Optional[Tuple[int, int]]:
        kv_buf = activation_buffers.get("kv_cache")
        if not kv_buf or not context_len or not num_kv_heads or not head_dim:
            return None
        if layer_k_cache_offset or layer_v_cache_offset:
            if (
                0 <= int(layer) < len(layer_k_cache_offset)
                and 0 <= int(layer) < len(layer_v_cache_offset)
                and int(layer_k_cache_offset[int(layer)]) >= 0
                and int(layer_v_cache_offset[int(layer)]) >= 0
            ):
                k_base = kv_buf["offset"] + int(layer_k_cache_offset[int(layer)]) * int(context_len) * kv_elem_bytes
                v_base = kv_buf["offset"] + int(layer_v_cache_offset[int(layer)]) * int(context_len) * kv_elem_bytes
                return k_base, v_base
            return None
        kv_per_layer = num_kv_heads * context_len * head_dim * kv_elem_bytes
        base = kv_buf["offset"] + layer * 2 * kv_per_layer
        return base, base + kv_per_layer

    lowered_ops = []

    # ═══════════════════════════════════════════════════════════════════════════════
    # MEMORY PLANNER: Pre-compute buffer assignments based on dataflow
    # This replaces the old ping-pong logic with explicit dataflow-based assignment
    # ═══════════════════════════════════════════════════════════════════════════════
    print("  Running memory planner...")
    # Circuit-declared activation regions are authoritative.  Without this,
    # the planner answers unknown semantic slots with the legacy A_LAYER_INPUT
    # fallback and every intermediate edge aliases the layer input.
    slot_bindings = dict(activation_bindings)
    checked_bindings = activation_bindings if template_doc.get("checked_native_entry") else {}
    for declared_name in activation_buffers:
        if declared_name not in checked_bindings:
            slot_bindings[declared_name] = declared_name
    for slot, target in checked_bindings.items():
        logical = activation_buffers.get(slot.removeprefix("external:"))
        storage = activation_buffers[target]
        if logical and (logical["dtype"] != storage["dtype"] or logical["size"] > storage["size"]):
            raise RuntimeError(f"HARD CIRCUIT BINDING FAULT: {slot!r} requires "
                               f"{logical['size']} bytes of {logical['dtype']}; target {target!r} "
                               f"has {storage['size']} bytes of {storage['dtype']}")
        if not slot.startswith("external:"):
            slot_bindings.setdefault("external:" + slot, target)
    buffer_assignments = plan_memory(ir_lower_1_ops, slot_bindings=slot_bindings)
    print(f"  ✓ Memory planner assigned buffers for {len(buffer_assignments)} ops")

    # Helper to get buffer info from memory planner
    def get_planned_buffer(op_id: int, io_type: str, name: str) -> Optional[Dict]:
        """Get buffer assignment from memory planner.

        Args:
            op_id: Operation ID
            io_type: 'inputs' or 'outputs'
            name: Input/output name (e.g., 'x', 'y', 'input', 'output')

        Returns:
            Buffer info dict with 'buffer' and 'dtype' keys, or None
        """
        assignment = buffer_assignments.get(op_id, {})
        io_assignments = assignment.get(io_type, {})
        return io_assignments.get(name)

    # Map buffer names to activation buffer names
    # Memory planner uses A_EMBEDDED_INPUT, A_LAYER_INPUT, etc.
    # Layout uses embedded_input, layer_input, etc.
    buffer_name_map = {
        "A_EMBEDDED_INPUT": "embedded_input",
        "A_LAYER_INPUT": "layer_input",
        "A_MAIN_STREAM_Q8": "main_stream_q8",
        "A_RESIDUAL": "residual",
        "A_ATTN_SCRATCH": "attn_scratch",
        "A_ATTN_Q_GATE_PACKED": "attn_q_gate_packed",
        "A_ATTN_GATE": "attn_gate",
        "A_COMPRESSED_KV": "compressed_kv",
        "A_COMPRESSED_KV_NORMED": "compressed_kv_normed",
        "A_K_NOPE": "k_nope",
        "A_MLP_SCRATCH": "mlp_scratch",
        "A_LAYER_OUTPUT": "layer_output",
        "A_BRANCH_STREAM": "branch_stream",
        "A_BRANCH_NORMED": "branch_normed",
        "A_BRANCH_MLP": "branch_mlp",
        "A_BRANCH_COLLECT": "branch_collect",
        "A_VISION_OUTPUT": "vision_output",
        "A_BACKBONE_STREAM": "backbone_stream",
        "backbone_stream": "backbone_stream",
        "A_LOGITS": "logits",
        "A_RECURRENT_PACKED": "recurrent_packed",
        "A_RECURRENT_Z": "recurrent_z",
        "A_RECURRENT_G": "recurrent_g",
        "A_RECURRENT_NORMED": "recurrent_normed",
        "A_RECURRENT_BETA": "recurrent_beta",
        "A_RECURRENT_Q": "recurrent_q",
        "A_RECURRENT_K": "recurrent_k",
        "A_RECURRENT_V": "recurrent_v",
        "A_RECURRENT_CONV_STATE": "recurrent_conv_state",
        "A_RECURRENT_SSM_STATE": "recurrent_ssm_state",
        "kv_cache": "kv_cache",
    }

    def scoped_activation_offset(buf_name: str, base_offset: int, op: Dict[str, Any]) -> int:
        stride = int(activation_buffers.get(buf_name, {}).get("layer_stride_bytes", 0))
        if stride:
            layer = int(op.get("layer", -1))
            if not 0 <= layer < int(config.get("num_layers", 0)):
                raise RuntimeError(f"HARD CIRCUIT BUFFER FAULT: invalid layer {layer} for {buf_name}")
            return int(base_offset) + layer * stride
        if buf_name not in {"cross_k_cache", "cross_v_cache"}:
            return int(base_offset)
        layer = int(op.get("layer", -1))
        encoder_tokens = int(config.get("encoder_memory_length", 0) or 0)
        embed = int(config.get("embed_dim", 0) or 0)
        num_layers = int(config.get("num_layers", 0) or 0)
        if layer < 0 or layer >= num_layers or encoder_tokens <= 0 or embed <= 0:
            raise RuntimeError(
                "HARD CROSS-ATTENTION CACHE FAULT: invalid layer-scoped cache geometry "
                f"buffer={buf_name} layer={layer} layers={num_layers} "
                f"encoder_tokens={encoder_tokens} embed_dim={embed}."
            )
        return int(base_offset) + layer * encoder_tokens * embed * 4

    # Legacy ping-pong tracking (kept for fallback, but should not be needed)
    current_input_buffer = "token_ids"
    current_output_buffer = "embedded_input"
    qkv_input_buffer = "token_ids"
    last_output_buffer: Optional[str] = None

    for ir_op in ir_lower_1_ops:
        lowered_op = {
            "idx": ir_op["idx"],
            "kernel": ir_op["kernel"],
            "op": ir_op["op"],
            "layer": ir_op["layer"],
            "section": ir_op["section"],
            "function": ir_op.get("function", ir_op["kernel"]),
            "weights": {},
            "activations": {},
            "outputs": {},
            "params": {},
        }
        if ir_op.get("template_op_id") is not None:
            lowered_op["template_op_id"] = str(ir_op["template_op_id"])
        if ir_op.get("instance") is not None:
            lowered_op["instance"] = int(ir_op["instance"])
        if ir_op.get("required_contract") is not None:
            lowered_op["required_contract"] = copy.deepcopy(ir_op["required_contract"])
        if ir_op.get("interface_validation") is not None:
            lowered_op["interface_validation"] = copy.deepcopy(
                ir_op["interface_validation"]
            )
        if isinstance(ir_op.get("graph_slots"), dict):
            lowered_op["graph_slots"] = copy.deepcopy(ir_op["graph_slots"])
        if ir_op.get("null_outputs"):
            lowered_op["null_outputs"] = [str(name) for name in ir_op["null_outputs"]]
        for key in ("runtime_extent_contract", "produces_runtime_lengths",
                    "consumes_runtime_lengths", "runtime_scalar_bindings",
                    "returns_status"):
            if key in ir_op:
                lowered_op[key] = copy.deepcopy(ir_op[key])
        if ir_op.get("resolved_contract") is not None:
            lowered_op["resolved_contract"] = copy.deepcopy(ir_op["resolved_contract"])
            if lowered_op["resolved_contract"].get("kernel_id") != ir_op["kernel"]:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: memory lowering received kernel {ir_op['kernel']!r}, "
                    f"but GraphIR resolved {lowered_op['resolved_contract'].get('kernel_id')!r}."
                )
        if ir_op.get("resolved_execution") is not None:
            lowered_op["resolved_execution"] = copy.deepcopy(ir_op["resolved_execution"])
            if lowered_op["resolved_execution"].get("kernel_id") != ir_op["kernel"]:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: memory lowering received kernel {ir_op['kernel']!r}, "
                    f"but execution metadata names {lowered_op['resolved_execution'].get('kernel_id')!r}."
                )
        if ir_op.get("_resolved_physical_execution") is not None:
            lowered_op["_resolved_physical_execution"] = copy.deepcopy(
                ir_op["_resolved_physical_execution"]
            )
            if lowered_op["_resolved_physical_execution"].get("numerical_kernel_id") != ir_op["kernel"]:
                raise RuntimeError(
                    f"HARD PHYSICAL CONTRACT FAULT: memory lowering received numerical kernel "
                    f"{ir_op['kernel']!r}, but physical execution metadata names "
                    f"{lowered_op['_resolved_physical_execution'].get('numerical_kernel_id')!r}."
                )
        if ir_op.get("resolved_codegen_capability") is not None:
            lowered_op["resolved_codegen_capability"] = copy.deepcopy(
                ir_op["resolved_codegen_capability"]
            )
            if lowered_op["resolved_codegen_capability"].get("kernel_id") != ir_op["kernel"]:
                raise RuntimeError(
                    f"HARD CODEGEN CAPABILITY FAULT: memory lowering received kernel "
                    f"{ir_op['kernel']!r}, but codegen metadata names "
                    f"{lowered_op['resolved_codegen_capability'].get('kernel_id')!r}."
                )
        if ir_op.get("semantic_checkpoints") is not None:
            lowered_op["semantic_checkpoints"] = copy.deepcopy(ir_op["semantic_checkpoints"])
        if "_kv_cache_read_layer" in ir_op:
            lowered_op["_kv_cache_read_layer"] = int(ir_op["_kv_cache_read_layer"])
        if "_cross_kv_kind" in ir_op:
            lowered_op["_cross_kv_kind"] = str(ir_op["_cross_kv_kind"])
        if "_cross_encoder_tokens_runtime" in ir_op:
            lowered_op["_cross_encoder_tokens_runtime"] = bool(
                ir_op["_cross_encoder_tokens_runtime"]
            )
        if "bias_for" in ir_op:
            lowered_op["bias_for"] = str(ir_op["bias_for"])
        for cross_dim in (
            "_cross_num_heads",
            "_cross_encoder_tokens",
            "_cross_head_dim",
        ):
            if cross_dim in ir_op:
                lowered_op[cross_dim] = int(ir_op[cross_dim])

        # Process weights - add concrete bump offsets
        for wkey, winfo in ir_op.get("weights", {}).items():
            weight_name = winfo.get("name", "")
            weight_entry = weight_offsets.get(weight_name)

            if weight_entry:
                lowered_op["weights"][wkey] = {
                    "name": weight_name,
                    "bump_offset": weight_entry["bump_offset"],
                    "size": weight_entry["size"],
                    "dtype": weight_entry["dtype"],
                    "ptr_expr": f"bump_weights + {weight_entry['bump_offset']}",
                }
            else:
                # Weight not in layout - use file offset from IR1
                lowered_op["weights"][wkey] = {
                    "name": weight_name,
                    "bump_offset": winfo.get("offset", 0),
                    "size": winfo.get("size", 0),
                    "dtype": winfo.get("dtype", "unknown"),
                    "ptr_expr": f"bump_weights + {winfo.get('offset', 0)}",
                }

        # Special handling for Q/K/V projections: all read from same input, write to different outputs
        op_type = ir_op.get("op", "")
        if op_type == "bias_add":
            bias_for = ir_op.get("bias_for")
            target_buf = None
            if bias_for in (
                "q_proj",
                "q_gate_proj",
                "k_proj",
                "v_proj",
                "cross_q_proj",
                "cross_k_proj",
                "cross_v_proj",
            ):
                target_buf = {
                    "q_proj": "q_scratch",
                    "q_gate_proj": "attn_q_gate_packed",
                    "k_proj": "k_scratch",
                    "v_proj": "v_scratch",
                    "cross_q_proj": "cross_q_scratch",
                    "cross_k_proj": "cross_k_cache",
                    "cross_v_proj": "cross_v_cache",
                }.get(bias_for)
            elif bias_for == "qkv_packed_proj":
                target_buf = "mlp_scratch"
            elif bias_for == "projector_fc1":
                target_buf = "mlp_scratch"
            elif bias_for == "projector_fc2":
                target_buf = "embedded_input"
            else:
                target_buf = last_output_buffer or current_output_buffer
            buf = activation_buffers.get(target_buf) if target_buf else None
            if buf:
                activation_offset = scoped_activation_offset(
                    target_buf, buf["offset"], ir_op
                )
                lowered_op["activations"]["y"] = {
                    "buffer": target_buf,
                    "activation_offset": activation_offset,
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {activation_offset}",
                }
                lowered_op["outputs"]["y"] = {
                    "buffer": target_buf,
                    "activation_offset": activation_offset,
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {activation_offset}",
                }
            if target_buf:
                last_output_buffer = target_buf
        elif op_type == "qkv_proj":
            # QKV fused projection (prefill uses head-major outputs)
            buf = activation_buffers.get(current_input_buffer)
            if buf:
                for input_name, input_info in ir_op.get("inputs", {}).items():
                    lowered_op["activations"][input_name] = {
                        "buffer": current_input_buffer,
                        "activation_offset": buf["offset"],
                        "dtype": input_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset']}",
                    }

            layer_idx = int(ir_op.get("layer", 0))
            kv_offs = kv_layer_offsets(layer_idx) if mode == "prefill" else None
            k_off = kv_offs[0] if kv_offs else None
            v_off = kv_offs[1] if kv_offs else None

            for output_name, output_info in ir_op.get("outputs", {}).items():
                if output_name.startswith("q"):
                    q_buf = activation_buffers.get("q_scratch")
                    lowered_op["outputs"][output_name] = {
                        "buffer": "q_scratch",
                        "activation_offset": q_buf["offset"] if q_buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {q_buf['offset'] if q_buf else 0}",
                    }
                    last_output_buffer = "q_scratch"
                elif output_name.startswith("k"):
                    if k_off is not None:
                        lowered_op["outputs"][output_name] = {
                            "buffer": f"kv_cache_k_L{layer_idx}",
                            "activation_offset": k_off,
                            "dtype": output_info.get("dtype", "fp32"),
                            "ptr_expr": f"activations + {k_off}",
                        }
                    else:
                        k_buf = activation_buffers.get("k_scratch")
                        lowered_op["outputs"][output_name] = {
                            "buffer": "k_scratch",
                            "activation_offset": k_buf["offset"] if k_buf else 0,
                            "dtype": output_info.get("dtype", "fp32"),
                            "ptr_expr": f"activations + {k_buf['offset'] if k_buf else 0}",
                        }
                        last_output_buffer = "k_scratch"
                elif output_name.startswith("v"):
                    if v_off is not None:
                        lowered_op["outputs"][output_name] = {
                            "buffer": f"kv_cache_v_L{layer_idx}",
                            "activation_offset": v_off,
                            "dtype": output_info.get("dtype", "fp32"),
                            "ptr_expr": f"activations + {v_off}",
                        }
                    else:
                        v_buf = activation_buffers.get("v_scratch")
                        lowered_op["outputs"][output_name] = {
                            "buffer": "v_scratch",
                            "activation_offset": v_buf["offset"] if v_buf else 0,
                            "dtype": output_info.get("dtype", "fp32"),
                            "ptr_expr": f"activations + {v_buf['offset'] if v_buf else 0}",
                        }
                        last_output_buffer = "v_scratch"
        elif op_type in ("q_proj", "q_gate_proj", "attention_gate_projection", "k_proj", "v_proj", "recurrent_qkv_proj", "recurrent_gate_proj", "recurrent_alpha_proj", "recurrent_beta_proj", "mamba_in_proj"):
            # ═══════════════════════════════════════════════════════════════
            # USE MEMORY PLANNER for QKV input buffer assignment
            # The memory planner knows the correct buffer (main_stream_q8)
            #
            # CRITICAL: Buffer selection depends on kernel's activation dtype:
            # - Kernels with fp32 activation (e.g., gemm_nt_q5_1) need FP32 input
            #   → use embedded_input (FP32 buffer)
            # - Kernels with q8_0 activation (e.g., gemm_nt_q8_0_q8_0) need Q8 input
            #   → use the dedicated main_stream_q8 buffer
            # ═══════════════════════════════════════════════════════════════
            op_id = ir_op.get("idx", ir_op.get("op_id", -1))
            kernel_id = ir_op.get("kernel", "")

            # Determine the correct input buffer based on kernel's activation dtype.
            # Body projections consume the pre-norm stream. Quantized kernels read
            # the Q8 view planned for that stream; FP32/BF16 kernels must read the
            # physical FP32 stream. This matters whenever another semantic stream
            # remains live across an inserted quantization operation.
            needs_q8_input = kernel_needs_q8_activation(registry, kernel_id)

            # Projection activation ports are circuit ABI, not aliases to infer.
            # A provider-bound instance can declare A while a provider-independent
            # circuit declares semantic x. Lowering consumes that exact declaration;
            # ports such as B remain governed by the weight-binding contract.
            graph_slots = ir_op.get("graph_slots", {})
            graph_inputs = (
                graph_slots.get("inputs", {})
                if isinstance(graph_slots, dict)
                else {}
            )
            projection_inputs = template_doc.get("projection_inputs", {})
            if not isinstance(projection_inputs, dict):
                projection_inputs = {}
            circuit_projection_inputs = projection_inputs.get(op_type, {})
            if not isinstance(circuit_projection_inputs, dict):
                circuit_projection_inputs = {}
            declared_inputs = graph_inputs or circuit_projection_inputs
            # Graph construction canonicalizes provider A/C ports to operation
            # x/y ports. Consume that same mapping without changing slot ownership.
            interface_validation = ir_op.get("interface_validation")
            if isinstance(interface_validation, dict) and interface_validation.get("status") == "validated":
                declared_inputs = dict(interface_validation.get("inputs", {}))
            else:
                declared_inputs = _canonical_graph_slot_overrides(
                    op_type, "inputs", declared_inputs
                )
            if not declared_inputs:
                raise RuntimeError(
                    "HARD CIRCUIT DATAFLOW FAULT: "
                    f"circuit={template_doc.get('name', '<embedded>')} "
                    f"op={op_type} layer={ir_op.get('layer', '<none>')} "
                    "must declare an exact projection input"
                )
            for input_name, exact_slot in declared_inputs.items():
                input_info = ir_op.get("inputs", {}).get(input_name, {})

                # Projection ports are circuit ABI, not aliases to infer. In
                # September 2026, mapping Whisper's declared A port through the
                # legacy x alias selected an uninitialized main_stream_q8 buffer
                # and reduced a real transcript to "The". Missing declarations
                # now fail here so DSL cleanup cannot silently rewire a model.
                planned = get_planned_buffer(op_id, "inputs", input_name)
                if not planned:
                    raise RuntimeError(
                        "HARD CIRCUIT DATAFLOW FAULT: "
                        f"circuit={template_doc.get('name', '<embedded>')} "
                        f"op={op_type} layer={ir_op.get('layer', '<none>')} "
                        f"planner did not bind exact input port {input_name!r} "
                        f"to declared slot {exact_slot!r}"
                    )
                planner_buf = planned.get("buffer")
                if not planner_buf:
                    raise RuntimeError(
                        "HARD CIRCUIT DATAFLOW FAULT: "
                        f"circuit={template_doc.get('name', '<embedded>')} "
                        f"op={op_type} layer={ir_op.get('layer', '<none>')} "
                        f"planner returned no buffer for exact input port {input_name!r}"
                    )
                # GraphIR inserts a quantizer between the semantic source
                # and a Q8 provider. Preserve that port's physical view.
                if needs_q8_input:
                    exact_slot = _get_declared_dataflow_slot(
                        ir_op, "inputs", input_name, input_name
                    ) or exact_slot
                buf_name = _resolve_logical_buffer_name(
                    planner_buf,
                    exact_slot,
                    activation_buffers,
                    buffer_name_map,
                    checked_bindings,
                )
                if not needs_q8_input and buf_name == "main_stream_q8":
                    buf_name = "embedded_input"
                buf = activation_buffers.get(buf_name)
                if not buf:
                    raise RuntimeError(
                        "HARD CIRCUIT DATAFLOW FAULT: "
                        f"circuit={template_doc.get('name', '<embedded>')} "
                        f"op={op_type} layer={ir_op.get('layer', '<none>')} "
                        f"declared input port {input_name!r} resolved to unallocated "
                        f"buffer {buf_name!r}"
                    )

                # Set dtype based on kernel's activation requirement (q8_0 for Q8 kernels, fp32 for FP32 kernels)
                act_dtype = "q8_0" if needs_q8_input else "fp32"
                lowered_op["activations"][input_name] = {
                    "buffer": buf_name,
                    "activation_offset": buf["offset"],
                    "dtype": input_info.get("dtype", act_dtype),
                    "ptr_expr": f"activations + {buf['offset']}",
                }
            # Q writes to the template-declared output slot. Standard attention
            # uses q_scratch; Kimi/DeepSeek MLA keeps packed [q_nope|q_pe]
            # in q_scratch for the packed partial-RoPE helper.
            if op_type == "q_proj":
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    planned = get_planned_buffer(op_id, "outputs", output_name) or get_planned_buffer(op_id, "outputs", "y")
                    declared_slot = _get_declared_dataflow_slot(ir_op, "outputs", output_name, "y")
                    buf_name = _resolve_logical_buffer_name(
                        planned.get("buffer", "q_scratch") if planned else "q_scratch",
                        declared_slot or output_info.get("slot"),
                        activation_buffers,
                        buffer_name_map,
                        checked_bindings,
                    )
                    q_buf = activation_buffers.get(buf_name)
                    lowered_op["outputs"][output_name] = {
                        "buffer": buf_name,
                        "activation_offset": q_buf["offset"] if q_buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {q_buf['offset'] if q_buf else 0}",
                    }
            elif op_type == "q_gate_proj":
                buf = activation_buffers.get("attn_q_gate_packed")
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    lowered_op["outputs"][output_name] = {
                        "buffer": "attn_q_gate_packed",
                        "activation_offset": buf["offset"] if buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset'] if buf else 0}",
                    }
            elif op_type == "attention_gate_projection":
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    planned = (
                        get_planned_buffer(op_id, "outputs", output_name)
                        or get_planned_buffer(op_id, "outputs", "y")
                    )
                    declared_slot = _get_declared_dataflow_slot(
                        ir_op, "outputs", output_name, "y"
                    )
                    buf_name = _resolve_logical_buffer_name(
                        planned.get("buffer", "attn_gate") if planned else "attn_gate",
                        declared_slot or output_info.get("slot"),
                        activation_buffers,
                        buffer_name_map,
                        checked_bindings,
                    )
                    buf = activation_buffers.get(buf_name)
                    lowered_op["outputs"][output_name] = {
                        "buffer": buf_name,
                        "activation_offset": buf["offset"] if buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset'] if buf else 0}",
                    }
            # K/V write to their respective scratch buffers
            elif op_type == "k_proj":
                buf = activation_buffers.get("k_scratch")
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    lowered_op["outputs"][output_name] = {
                        "buffer": "k_scratch",
                        "activation_offset": buf["offset"] if buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset'] if buf else 0}",
                    }
            elif op_type == "v_proj":
                buf = activation_buffers.get("v_scratch")
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    lowered_op["outputs"][output_name] = {
                        "buffer": "v_scratch",
                        "activation_offset": buf["offset"] if buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset'] if buf else 0}",
                    }
            else:
                # Recurrent projection ops have semantic destinations that must
                # stay stable regardless of family name. Do not infer these via
                # model-specific Python branches; keep the stitch contract tied
                # to the declared op type so any template reusing these ops
                # lowers the same way.
                output_buf_by_op = {
                    "recurrent_qkv_proj": "recurrent_packed",
                    "recurrent_gate_proj": "recurrent_z",
                    "recurrent_alpha_proj": "recurrent_g",
                    "recurrent_beta_proj": "recurrent_beta",
                    "mamba_in_proj": "recurrent_packed",
                }
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    dataflow_slot = str(output_info.get("slot", ""))
                    slot_to_buf = {
                        "recurrent_qkv_packed": "recurrent_packed",
                        "recurrent_z": "recurrent_z",
                        "recurrent_alpha": "recurrent_g",
                        "recurrent_beta": "recurrent_beta",
                    }
                    buf_name = output_buf_by_op.get(op_type, slot_to_buf.get(dataflow_slot, "recurrent_packed"))
                    buf = activation_buffers.get(buf_name)
                    lowered_op["outputs"][output_name] = {
                        "buffer": buf_name,
                        "activation_offset": buf["offset"] if buf else 0,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {buf['offset'] if buf else 0}",
                    }
            if op_type == "q_proj":
                last_output_buffer = "q_scratch"
            elif op_type == "q_gate_proj":
                last_output_buffer = "attn_q_gate_packed"
            elif op_type == "attention_gate_projection":
                last_output_buffer = "attn_gate"
            elif op_type == "k_proj":
                last_output_buffer = "k_scratch"
            elif op_type == "v_proj":
                last_output_buffer = "v_scratch"
            elif lowered_op["outputs"]:
                last_output_buffer = next(iter(lowered_op["outputs"].values())).get("buffer", last_output_buffer)
        elif op_type == "recurrent_norm_gate":
            _bind_recurrent_norm_gate_io(lowered_op, ir_op, activation_buffers)
            if lowered_op["outputs"]:
                last_output_buffer = "recurrent_normed"
        elif op_type == "patch_projection_image":
            image_buf = activation_buffers.get("image_input")
            embed_buf = activation_buffers.get("embedded_input")
            if image_buf:
                lowered_op["activations"]["image"] = {
                    "buffer": "image_input",
                    "activation_offset": image_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {image_buf['offset']}",
                }
            if embed_buf:
                lowered_op["outputs"]["y"] = {
                    "buffer": "embedded_input",
                    "activation_offset": embed_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {embed_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
        elif op_type == "patchify":
            image_buf = activation_buffers.get("image_input")
            patch_buf = activation_buffers.get("patch_scratch")
            if image_buf:
                lowered_op["activations"]["image"] = {
                    "buffer": "image_input",
                    "activation_offset": image_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {image_buf['offset']}",
                }
            if patch_buf:
                lowered_op["outputs"]["patches"] = {
                    "buffer": "patch_scratch",
                    "activation_offset": patch_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {patch_buf['offset']}",
                }
                last_output_buffer = "patch_scratch"
        elif op_type == "patch_proj":
            patch_buf = activation_buffers.get("patch_scratch")
            embed_buf = activation_buffers.get("embedded_input")
            if patch_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": "patch_scratch",
                    "activation_offset": patch_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {patch_buf['offset']}",
                }
            if embed_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": "embedded_input",
                    "activation_offset": embed_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {embed_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
        elif op_type == "patch_proj_aux":
            patch_buf = activation_buffers.get("patch_scratch")
            aux_buf = activation_buffers.get("mlp_scratch")
            if patch_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": "patch_scratch",
                    "activation_offset": patch_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {patch_buf['offset']}",
                }
            if aux_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": "mlp_scratch",
                    "activation_offset": aux_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {aux_buf['offset']}",
                }
                last_output_buffer = "mlp_scratch"
        elif op_type == "add_stream":
            main_buf = activation_buffers.get("embedded_input")
            aux_buf = activation_buffers.get("mlp_scratch")
            if aux_buf:
                lowered_op["activations"]["b"] = {
                    "buffer": "mlp_scratch",
                    "activation_offset": aux_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {aux_buf['offset']}",
                }
            if main_buf:
                lowered_op["outputs"]["out"] = {
                    "buffer": "embedded_input",
                    "activation_offset": main_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {main_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
        elif op_type in ("vision_position_ids", "position_ids_2d"):
            pos_buf = activation_buffers.get("vision_positions")
            if pos_buf:
                lowered_op["outputs"]["positions"] = {
                    "buffer": "vision_positions",
                    "activation_offset": pos_buf["offset"],
                    "dtype": "i32",
                    "ptr_expr": f"activations + {pos_buf['offset']}",
                }
        elif _is_vision_mrope_operation(ir_op):
            q_buf = activation_buffers.get("q_scratch")
            k_buf = activation_buffers.get("k_scratch")
            pos_buf = activation_buffers.get("vision_positions")
            if q_buf:
                lowered_op["activations"]["q"] = {
                    "buffer": "q_scratch",
                    "activation_offset": q_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {q_buf['offset']}",
                }
                lowered_op["outputs"]["q"] = {
                    "buffer": "q_scratch",
                    "activation_offset": q_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {q_buf['offset']}",
                }
            if k_buf:
                lowered_op["activations"]["k"] = {
                    "buffer": "k_scratch",
                    "activation_offset": k_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {k_buf['offset']}",
                }
                lowered_op["outputs"]["k"] = {
                    "buffer": "k_scratch",
                    "activation_offset": k_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {k_buf['offset']}",
                }
            if pos_buf:
                lowered_op["activations"]["positions"] = {
                    "buffer": "vision_positions",
                    "activation_offset": pos_buf["offset"],
                    "dtype": "i32",
                    "ptr_expr": f"activations + {pos_buf['offset']}",
                }
            last_output_buffer = "q_scratch"
        elif op_type == "spatial_merge":
            input_buf_name = last_output_buffer or current_input_buffer
            declared_output = str((ir_op.get("params") or {}).get("output_buffer", "") or "").strip()
            output_buf_name = declared_output or (
                "layer_input" if input_buf_name == "embedded_input" else "embedded_input"
            )
            src_buf = activation_buffers.get(input_buf_name)
            dst_buf = activation_buffers.get(output_buf_name)
            if src_buf:
                lowered_op["activations"]["input"] = {
                    "buffer": input_buf_name,
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["output"] = {
                    "buffer": output_buf_name,
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = output_buf_name
                current_input_buffer = output_buf_name
                current_output_buffer = "embedded_input" if output_buf_name == "layer_input" else "layer_input"
        elif op_type == "projector_prep":
            input_buf_name = last_output_buffer or current_input_buffer
            output_buf_name = "layer_input" if input_buf_name == "embedded_input" else "embedded_input"
            src_buf = activation_buffers.get(input_buf_name)
            dst_buf = activation_buffers.get(output_buf_name)
            if src_buf:
                lowered_op["activations"]["input"] = {
                    "buffer": input_buf_name,
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["output"] = {
                    "buffer": output_buf_name,
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = output_buf_name
                current_input_buffer = output_buf_name
                current_output_buffer = "embedded_input" if output_buf_name == "layer_input" else "layer_input"
        elif op_type == "projector_fc1":
            input_buf_name = last_output_buffer or "embedded_input"
            src_buf = activation_buffers.get(input_buf_name)
            dst_buf = activation_buffers.get("mlp_scratch")
            if src_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": input_buf_name,
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": "mlp_scratch",
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = "mlp_scratch"
        elif op_type == "projector_gelu":
            mlp_buf = activation_buffers.get("mlp_scratch")
            if mlp_buf:
                lowered_op["activations"]["x"] = {
                    "buffer": "mlp_scratch",
                    "activation_offset": mlp_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {mlp_buf['offset']}",
                }
                lowered_op["outputs"]["out"] = {
                    "buffer": "mlp_scratch",
                    "activation_offset": mlp_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {mlp_buf['offset']}",
                }
                last_output_buffer = "mlp_scratch"
        elif op_type == "projector_fc2":
            kernel_id = str(ir_op.get("kernel", "") or "")
            if kernel_needs_q8_activation(registry, kernel_id):
                raise RuntimeError(
                    "projector_fc2 selected a q8-activation kernel without an explicit quantize stage"
                )
            single_linear_projector = bool(config.get("single_linear_projector") or ir_op.get("params", {}).get("single_linear_projector"))
            src_buf_name = (last_output_buffer or "embedded_input") if single_linear_projector else "mlp_scratch"
            src_buf = activation_buffers.get(src_buf_name)
            dst_buf_name = "vision_output" if "vision_output" in activation_buffers else "embedded_input"
            dst_buf = activation_buffers.get(dst_buf_name)
            if src_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": src_buf_name,
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": dst_buf_name,
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = dst_buf_name
        elif op_type == "assistant_pre_projection":
            src_buf = activation_buffers.get("backbone_stream")
            dst_buf = activation_buffers.get("embedded_input")
            if src_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": "backbone_stream",
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": "embedded_input",
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
                current_input_buffer = "embedded_input"
                current_output_buffer = "layer_input"
        elif op_type == "assistant_post_projection":
            src_buf = activation_buffers.get("embedded_input")
            dst_buf = activation_buffers.get("backbone_stream")
            if src_buf:
                lowered_op["activations"]["A"] = {
                    "buffer": "embedded_input",
                    "activation_offset": src_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {src_buf['offset']}",
                }
            if dst_buf:
                lowered_op["outputs"]["C"] = {
                    "buffer": "backbone_stream",
                    "activation_offset": dst_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {dst_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
        elif op_type == "assistant_layer_scale":
            stream_buf = activation_buffers.get("embedded_input")
            if stream_buf:
                lowered_op["activations"]["hidden"] = {
                    "buffer": "embedded_input",
                    "activation_offset": stream_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {stream_buf['offset']}",
                }
                lowered_op["outputs"]["hidden"] = {
                    "buffer": "embedded_input",
                    "activation_offset": stream_buf["offset"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {stream_buf['offset']}",
                }
                last_output_buffer = "embedded_input"
        elif op_type == "logits":
            # Footer logits projection: input buffer must match kernel activation dtype.
            # - fp32 activation kernels (gemv_q8_0 / gemm_nt_q8_0) read embedded_input
            # - q8 activation kernels (gemv_q8_0_q8_0 / gemm_nt_q8_0_q8_0) read layer_input
            op_id = ir_op.get("idx", ir_op.get("op_id", -1))
            kernel_id = ir_op.get("kernel", "")
            needs_q8_input = kernel_needs_q8_activation(registry, kernel_id)
            default_buf_name = "layer_input" if needs_q8_input else "embedded_input"
            default_buf = activation_buffers.get(default_buf_name)

            for input_name, input_info in ir_op.get("inputs", {}).items():
                # Skip weight-style kernel params (B, bias, etc.)
                is_weight_input = input_name in ir_op.get("weights", {})
                if not is_weight_input:
                    for wkey in ir_op.get("weights", {}).keys():
                        if WEIGHT_TO_KERNEL_INPUT.get(wkey) == input_name:
                            is_weight_input = True
                            break
                if is_weight_input:
                    continue

                if not needs_q8_input:
                    # FP32 kernel: force FP32 stream to avoid stale Q8 buffer.
                    buf_name = default_buf_name
                    buf = default_buf
                else:
                    # Q8 kernel: planner assignment is valid.
                    dataflow_name = {"A": "x", "x_q8": "x", "x": "x", "input": "x"}.get(input_name, input_name)
                    planned = get_planned_buffer(op_id, "inputs", dataflow_name)
                    if not planned:
                        planned = get_planned_buffer(op_id, "inputs", input_name)
                    if planned:
                        planner_buf = planned.get("buffer", default_buf_name)
                        declared_slot = _get_declared_dataflow_slot(ir_op, "inputs", dataflow_name, input_name)
                        buf_name = _resolve_logical_buffer_name(
                            planner_buf,
                            declared_slot or input_info.get("slot"),
                            activation_buffers,
                            buffer_name_map,
                            checked_bindings,
                        )
                        buf = activation_buffers.get(buf_name)
                    else:
                        buf_name = default_buf_name
                        buf = default_buf

                if buf:
                    act_dtype = "q8_0" if needs_q8_input else "fp32"
                    lowered_op["activations"][input_name] = {
                        "buffer": buf_name,
                        "activation_offset": buf["offset"],
                        "dtype": input_info.get("dtype", act_dtype),
                        "ptr_expr": f"activations + {buf['offset']}",
                    }

            logits_buf = activation_buffers.get("logits")
            if logits_buf:
                for output_name, output_info in ir_op.get("outputs", {}).items():
                    lowered_op["outputs"][output_name] = {
                        "buffer": "logits",
                        "activation_offset": logits_buf["offset"],
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {logits_buf['offset']}",
                    }
                last_output_buffer = "logits"
        else:
            # Process activation inputs - add concrete buffer offsets
            # For header ops (layer=-1), inputs may be in dataflow instead of top-level
            op_inputs = ir_op.get("inputs", {})
            using_dataflow_inputs = False
            if not op_inputs:
                # Fallback to dataflow inputs for header ops
                dataflow = ir_op.get("dataflow", {})
                op_inputs = dataflow.get("inputs", {})
                using_dataflow_inputs = True
            for input_name, input_info in op_inputs.items():
                input_type = str(input_info.get("type", ""))

                # Type-directed fast path: when IR already specifies scratch/KV-cache
                # buffers, preserve that exact contract instead of planner fallback.
                if input_type in ("scratch", "kv_cache"):
                    src_name = input_info.get("source") or input_info.get("buffer")
                    if isinstance(src_name, str) and src_name:
                        buf_name = buffer_name_map.get(src_name, src_name)
                        buf = activation_buffers.get(buf_name)
                        if buf:
                            activation_offset = scoped_activation_offset(
                                buf_name, buf["offset"], ir_op
                            )
                            lowered_op["activations"][input_name] = {
                                "buffer": buf_name,
                                "activation_offset": activation_offset,
                                "dtype": input_info.get("dtype", "fp32"),
                                "ptr_expr": f"activations + {activation_offset}",
                            }
                            continue

                declared_slot = input_info.get("slot")
                declared_from = input_info.get("from")
                if declared_slot == "external:token_ids" or declared_from == "external:token_ids":
                    buf = activation_buffers.get("token_ids")
                    if buf:
                        lowered_op["activations"][input_name] = {
                            "buffer": "token_ids",
                            "activation_offset": buf["offset"],
                            "dtype": "i32",
                            "ptr_expr": f"activations + {buf['offset']}",
                        }
                        continue

                # Legacy embeddings default to token_ids. Respect explicit graph wiring.
                graph_input = (ir_op.get("graph_slots") or {}).get("inputs", {}).get(input_name)
                if (graph_input in (None, "external:token_ids")
                        and "embedding" in ir_op.get("kernel", "").lower() and "token" in input_name.lower()):
                    buf = activation_buffers.get("token_ids")
                    if buf:
                        lowered_op["activations"][input_name] = {
                            "buffer": "token_ids",
                            "activation_offset": buf["offset"],
                            "dtype": "i32",
                            "ptr_expr": f"activations + {buf['offset']}",
                        }
                        continue

                # Skip inputs that are actually weight parameters
                # Check both direct match and mapped match via WEIGHT_TO_KERNEL_INPUT
                # e.g., gamma maps to ln1_gamma/ln2_gamma, W maps to wq/wk/wv
                is_weight_input = input_name in ir_op.get("weights", {})
                if not is_weight_input:
                    # Check if any weight key maps to this input name
                    for wkey in ir_op.get("weights", {}).keys():
                        if WEIGHT_TO_KERNEL_INPUT.get(wkey) == input_name:
                            is_weight_input = True
                            break
                if is_weight_input:
                    continue  # Weight is handled via weights dict

                # ═══════════════════════════════════════════════════════════════
                # USE MEMORY PLANNER for buffer assignment
                # ═══════════════════════════════════════════════════════════════
                op_id = ir_op.get("idx", ir_op.get("op_id", -1))

                # Map from kernel input names to dataflow names
                # Kernel maps use: A (input), B (weight), C (output)
                # Dataflow uses: x (input), y (output)
                #
                # IMPORTANT: kernel I/O names MUST map to dataflow names.
                # If a kernel adds new names (e.g., out_token, k_cache, v_cache),
                # update this map or memory planner will silently fall back
                # to main stream buffers (embedded_input/layer_input).
                # This caused a silent correctness bug where attention decode
                # outputs were written to embedded_input instead of attn_scratch.
                kernel_to_dataflow_input = {
                    "A": "x",      # Matrix input for gemm/gemv
                    "x": "x",      # Direct match
                    "input": "x",  # Alternative name
                    "a": "a",      # residual_add input a
                    "b": "b",      # residual_add input b
                    "src": "src",  # memcpy source
                    "gate": "x",   # swiglu gate input -> reads from mlp_scratch
                    "up": "x",     # swiglu up input -> reads from mlp_scratch
                    # Attention decode/prefill kernel names -> dataflow names
                    "query": "q",
                    "key": "k",
                    "value": "v",
                    "q_token": "q",
                    "k_cache": "k",
                    "v_cache": "v",
                }
                circuit_name = circuit_ports.get((ir_op.get("kernel"), "inputs", input_name))
                # A validated provider port owns its edge. Its circuit spelling
                # can also be a legacy default bound to unrelated storage.
                join = ir_op.get("interface_validation") or {}
                if join.get("status") == "validated" and input_name in join.get("inputs", {}):
                    circuit_name = input_name
                dataflow_name = _resolve_planner_io_name(
                    circuit_name or input_name,
                    using_dataflow_inputs,
                    ir_op,
                    "inputs",
                    kernel_to_dataflow_input,
                )
                planned = get_planned_buffer(op_id, "inputs", dataflow_name)
                # Also try the original name if mapping didn't find it
                if not planned:
                    planned = get_planned_buffer(op_id, "inputs", input_name)
                if kernel_needs_q8_activation(registry, str(ir_op.get("kernel", ""))):
                    canonical_name = kernel_to_dataflow_input.get(input_name, input_name)
                    physical = get_planned_buffer(op_id, "inputs", canonical_name)
                    if physical and str(physical.get("dtype", "")).lower() in {"q8_0", "q8_k"}:
                        planned = physical

                if op_type == "branch_concat" and input_name == "main_input" and last_output_buffer in activation_buffers:
                    # branch_concat's main side is an explicit producer edge
                    # (usually projector_fc2.out).  The logical slot is still
                    # main_stream, but resolving that slot would incorrectly
                    # reopen the pre-projector embedded_input buffer.
                    buf_name = last_output_buffer
                    buf = activation_buffers.get(buf_name)
                elif planned:
                    # Use memory planner's assignment
                    planner_buf = planned.get("buffer", "embedded_input")
                    declared_slot = _get_declared_dataflow_slot(ir_op, "inputs", dataflow_name, input_name)
                    planned_dtype = str(planned.get("dtype", "") or "").lower()
                    # A quantizer materializes a physical view of the declared
                    # semantic edge. The consumer must read that planned Q8
                    # view, not reopen the pre-quantized semantic source.
                    logical_slot = None if planned_dtype in {"q8_0", "q8_k"} else (
                        declared_slot or input_info.get("slot")
                    )
                    buf_name = _resolve_logical_buffer_name(
                        planner_buf,
                        logical_slot,
                        activation_buffers,
                        buffer_name_map,
                        checked_bindings,
                    )
                    buf = activation_buffers.get(buf_name)
                else:
                    # Fallback to legacy logic for unplanned ops
                    if input_name == "attn_out":
                        buf = activation_buffers.get("attn_scratch")
                        buf_name = "attn_scratch"
                    elif input_name == "scratch":
                        buf = activation_buffers.get("mlp_scratch")
                        buf_name = "mlp_scratch"
                    else:
                        buf = activation_buffers.get(current_input_buffer)
                        buf_name = current_input_buffer

                if buf:
                    activation_offset = scoped_activation_offset(
                        buf_name, buf["offset"], ir_op
                    )
                    lowered_op["activations"][input_name] = {
                        "buffer": buf_name,
                        "activation_offset": activation_offset,
                        "dtype": buf["dtype"] if buf_name == "kv_cache" else input_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {activation_offset}",
                    }

            # Process outputs - add concrete offsets (for non-QKV ops)
            # For header ops (layer=-1), outputs may be in dataflow instead of top-level
            op_outputs = ir_op.get("outputs", {})
            using_dataflow_outputs = False
            if not op_outputs:
                # Fallback to dataflow outputs for header ops
                dataflow = ir_op.get("dataflow", {})
                op_outputs = dataflow.get("outputs", {})
                using_dataflow_outputs = True
            output_view = ir_op.get("output_view")
            view_output_name: Optional[str] = None
            view_applied = False
            if output_view is not None:
                if not isinstance(output_view, dict) or output_view.get("kind") != "collect_slice":
                    raise RuntimeError(
                        f"HARD CIRCUIT VIEW FAULT: op {ir_op.get('op_id')} has an invalid output_view"
                    )
                view_output_name = str(output_view.get("output", "") or "").strip()
                if not view_output_name:
                    raise RuntimeError(
                        f"HARD CIRCUIT VIEW FAULT: op {ir_op.get('op_id')} output_view must name an output"
                    )
            for output_name, output_info in op_outputs.items():
                output_type = str(output_info.get("type", ""))

                # Type-directed fast path: preserve explicit scratch/KV-cache targets.
                if output_type in ("scratch", "kv_cache"):
                    dst_name = output_info.get("buffer") or output_info.get("source")
                    if isinstance(dst_name, str) and dst_name:
                        output_buf_name = buffer_name_map.get(dst_name, dst_name)
                        buf = activation_buffers.get(output_buf_name)
                        if buf:
                            activation_offset = scoped_activation_offset(
                                output_buf_name, buf["offset"], ir_op
                            )
                            lowered_op["outputs"][output_name] = {
                                "buffer": output_buf_name,
                                "activation_offset": activation_offset,
                                "dtype": output_info.get("dtype", "fp32"),
                                "ptr_expr": f"activations + {activation_offset}",
                            }
                            if not last_output_buffer:
                                last_output_buffer = output_buf_name
                            continue

                # ═══════════════════════════════════════════════════════════════
                # USE MEMORY PLANNER for output buffer assignment
                # ═══════════════════════════════════════════════════════════════
                op_id = ir_op.get("idx", ir_op.get("op_id", -1))

                # Map from kernel output names to dataflow names
                # IMPORTANT: Same rules as input mapping - all kernel output names
                # must be mapped here or fall back to wrong buffer.
                kernel_to_dataflow_output = {
                    "C": "y",       # Matrix output for gemm/gemv
                    "y": "y",       # Direct match
                    "x": "x",       # In-place stream updates (bias/pos add, etc.)
                    "output": "output",  # Quantize output
                    "dst": "dst",   # memcpy destination
                    # Attention decode output name -> dataflow output
                    "out_token": "out",
                    "out": "out",
                }
                circuit_name = circuit_ports.get((ir_op.get("kernel"), "outputs", output_name))
                dataflow_name = _resolve_planner_io_name(
                    circuit_name or output_name,
                    using_dataflow_outputs,
                    ir_op,
                    "outputs",
                    kernel_to_dataflow_output,
                )
                planned = get_planned_buffer(op_id, "outputs", dataflow_name)
                # Also try the original name if mapping didn't find it
                if not planned:
                    planned = get_planned_buffer(op_id, "outputs", output_name)

                if planned:
                    # Use memory planner's assignment
                    planner_buf = planned.get("buffer", "embedded_input")
                    declared_slot = _get_declared_dataflow_slot(ir_op, "outputs", dataflow_name, output_name)
                    output_buf_name = _resolve_logical_buffer_name(
                        planner_buf,
                        declared_slot or output_info.get("slot"),
                        activation_buffers,
                        buffer_name_map,
                        checked_bindings,
                    )
                else:
                    # Fallback to legacy logic for unplanned ops
                    if "embedding" in ir_op.get("kernel", "").lower():
                        output_buf_name = "embedded_input"
                    elif ir_op.get("op") in ("attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"):
                        output_buf_name = "attn_scratch"
                    elif ir_op.get("op") == "logits":
                        output_buf_name = "logits"
                    elif ir_op.get("op") in ("mlp_gate_up", "silu_mul"):
                        output_buf_name = "mlp_scratch"
                    else:
                        output_buf_name = current_output_buffer

                buf = activation_buffers.get(output_buf_name)
                if buf:
                    activation_offset = scoped_activation_offset(
                        output_buf_name, buf["offset"], ir_op
                    )
                    if output_view is not None and view_output_name in (dataflow_name, circuit_name):
                        view_offset = int(output_view.get("offset_bytes", -1))
                        view_size = int(output_view.get("size_bytes", -1))
                        if view_offset < 0 or view_size <= 0 or view_offset + view_size > int(buf["size"]):
                            raise RuntimeError(
                                f"HARD CIRCUIT VIEW FAULT: op {ir_op.get('op_id')} output view exceeds buffer {output_buf_name!r}"
                            )
                        activation_offset += view_offset
                        view_applied = True
                    lowered_op["outputs"][output_name] = {
                        "buffer": output_buf_name,
                        "activation_offset": activation_offset,
                        "dtype": output_info.get("dtype", "fp32"),
                        "ptr_expr": f"activations + {activation_offset}",
                    }
                    if not last_output_buffer:
                        last_output_buffer = output_buf_name
            if output_view is not None and not view_applied:
                raise RuntimeError(
                    f"HARD CIRCUIT VIEW FAULT: op {ir_op.get('op_id')} view output "
                    f"{view_output_name!r} did not resolve to a physical output for {ir_op.get('kernel')}"
                )
            if lowered_op["outputs"]:
                last_output_buffer = next(iter(lowered_op["outputs"].values())).get("buffer", last_output_buffer)

        # Process scratch buffers
        lowered_op["scratch"] = []
        kernel_scratch_list = ir_op.get("scratch", [])

        # Kernel-map scratch is allocated after concrete operation dimensions
        # are inferred below. Operation-specific scratch bindings can still be
        # appended here because their offsets come from named circuit buffers.

        # Special handling for QK/Q-only norm: operate in-place on scratch buffers
        # between projection and RoPE.
        if ir_op.get("op", "") in ("qk_norm", "qk_norm_no_weight_scaled", "q_norm"):
            scratch_names = (
                ["q_scratch", "k_scratch"]
                if ir_op.get("op", "") in ("qk_norm", "qk_norm_no_weight_scaled")
                else ["q_scratch"]
            )
            for scratch_name in scratch_names:
                buf = activation_buffers.get(scratch_name)
                if buf:
                    lowered_op["scratch"].append({
                        "name": scratch_name,
                        "buffer": scratch_name,
                        "scratch_offset": buf["offset"],
                        "size": buf["size"],
                        "dtype": "fp32",
                        "ptr_expr": f"activations + {buf['offset']}",
                    })

        # Special handling for RoPE: add q_scratch and k_scratch buffers
        # RoPE always uses the scratch buffers (where k_proj/v_proj just wrote)
        # in both decode and prefill modes
        if ir_op.get("op", "") in ("rope_qk", "rope_q"):
            q_buf = activation_buffers.get("q_scratch")
            if q_buf:
                lowered_op["scratch"].append({
                    "name": "q_scratch",
                    "buffer": "q_scratch",
                    "scratch_offset": q_buf["offset"],
                    "size": q_buf["size"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {q_buf['offset']}",
                })

            if ir_op.get("op", "") == "rope_qk":
                k_buf = activation_buffers.get("k_scratch")
                if k_buf:
                    lowered_op["scratch"].append({
                        "name": "k_scratch",
                        "buffer": "k_scratch",
                        "scratch_offset": k_buf["offset"],
                        "size": k_buf["size"],
                        "dtype": "fp32",
                        "ptr_expr": f"activations + {k_buf['offset']}",
                    })
        if _is_vision_mrope_operation(ir_op):
            for scratch_name in ["q_scratch", "k_scratch"]:
                buf = activation_buffers.get(scratch_name)
                if buf:
                    lowered_op["scratch"].append({
                        "name": scratch_name,
                        "buffer": scratch_name,
                        "scratch_offset": buf["offset"],
                        "size": buf["size"],
                        "dtype": "fp32",
                        "ptr_expr": f"activations + {buf['offset']}",
                    })

        # Special handling for kv_cache_store: add k_scratch and v_scratch buffers
        if ir_op.get("op", "") in ("kv_cache_store", "mla_kv_cache_store", "mla_kv_cache_batch_store"):
            for scratch_name in ["k_scratch", "v_scratch"]:
                buf = activation_buffers.get(scratch_name)
                if buf:
                    lowered_op["scratch"].append({
                        "name": scratch_name,
                        "buffer": scratch_name,
                        "scratch_offset": buf["offset"],
                        "size": buf["size"],
                        "dtype": "fp32",
                        "ptr_expr": f"activations + {buf['offset']}",
                    })

        if ir_op.get("op", "") == "kv_cache_store_shared_q":
            q_buf = activation_buffers.get("q_scratch")
            if q_buf:
                lowered_op["scratch"].append({
                    "name": "q_scratch",
                    "buffer": "q_scratch",
                    "scratch_offset": q_buf["offset"],
                    "size": q_buf["size"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {q_buf['offset']}",
                })

        # Special handling for attention: add q_scratch, k_scratch, v_scratch buffers
        # Note: op type is "attn" but kernel contains "attention"
        if ir_op.get("op", "") == "attn" or "attention" in ir_op.get("kernel", ""):
            for scratch_name in ["q_scratch", "k_scratch", "v_scratch"]:
                # For DECODE mode, use KV cache offsets for K and V (they're read from cache)
                # For PREFILL mode, use scratch buffers (K/V are computed fresh each time)
                if mode == "decode" and scratch_name in ("k_scratch", "v_scratch"):
                    layer_idx = int(ir_op.get("_kv_cache_read_layer", ir_op.get("layer", 0)))
                    kv_offs = kv_layer_offsets(layer_idx)
                    if kv_offs:
                        cache_kind = "k" if scratch_name == "k_scratch" else "v"
                        layer_offsets = (
                            layer_k_cache_offset
                            if cache_kind == "k"
                            else layer_v_cache_offset
                        )
                        if 0 <= layer_idx < len(layer_offsets):
                            cache_expr = (
                                f"(model->kv_cache + "
                                f"{int(layer_offsets[layer_idx])}ULL*MAX_SEQ_LEN)"
                            )
                        else:
                            kv_slot = layer_idx * 2 + (1 if cache_kind == "v" else 0)
                            cache_expr = (
                                f"(model->kv_cache + (size_t)({kv_slot})"
                                f"*NUM_KV_HEADS*MAX_SEQ_LEN*{int(head_dim)})"
                            )
                        lowered_op["scratch"].append({
                            "name": scratch_name,
                            "scratch_offset": 0,
                            "size": activation_buffers.get(scratch_name, {}).get("size", 0),
                            "dtype": "fp32",
                            "ptr_expr": cache_expr,
                            "runtime_expr": cache_expr,
                        })
                        continue
                buf = activation_buffers.get(scratch_name)
                if buf:
                    lowered_op["scratch"].append({
                        "name": scratch_name,
                        "buffer": scratch_name,
                        "scratch_offset": buf["offset"],
                        "size": buf["size"],
                        "dtype": "fp32",
                        "ptr_expr": f"activations + {buf['offset']}",
                    })

        # Special handling for residual_add: add residual buffer for the saved input
        if ir_op.get("op", "") == "residual_add":
            buf = activation_buffers.get("residual")
            if buf:
                lowered_op["scratch"].append({
                    "name": "residual",
                    "buffer": "residual",
                    "scratch_offset": buf["offset"],
                    "size": buf["size"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {buf['offset']}",
                })

        # Special handling for GeGLU: ensure scratch buffer is allocated
        # GeGLU BF16 variant requires 3 * tokens * dim scratch for input + output
        if ir_op.get("op", "") == "geglu":
            # Use mlp_scratch which is already allocated for MLP operations
            mlp_buf = activation_buffers.get("mlp_scratch")
            if mlp_buf:
                lowered_op["scratch"].append({
                    "name": "geglu_scratch",
                    "buffer": "mlp_scratch",
                    "scratch_offset": mlp_buf["offset"],
                    "size": mlp_buf["size"],
                    "dtype": "fp32",
                    "ptr_expr": f"activations + {mlp_buf['offset']}",
                })

        _apply_layer_scoped_recurrent_state_offsets(lowered_op, config)

        # Add model config parameters (merge with any op-specific params)
        params = dict(ir_op.get("params", {}) or {})
        params.setdefault("embed_dim", config.get("embed_dim", 896))
        params.setdefault("num_heads", config.get("num_heads", 14))
        params.setdefault("num_kv_heads", config.get("num_kv_heads", 2))
        params.setdefault("head_dim", config.get("head_dim", 64))
        params.setdefault("rotary_dim", config.get("rotary_dim", params.get("head_dim", 64)))
        params.setdefault("intermediate_size", config.get("intermediate_size", config.get("intermediate_dim", 4864)))
        params.setdefault("num_layers", config.get("num_layers", 24))
        params.setdefault("mode", mode)

        # Add sliding_window for attention_sliding operations
        if op_type == "attn_sliding":
            sliding_window = config.get("sliding_window", 0)
            params.setdefault("sliding_window", sliding_window)
        if op_type in ("patch_projection_image", "patchify", "patch_proj"):
            params.setdefault("image_size", config.get("image_size", 0))
            params.setdefault("image_height", config.get("image_height", config.get("image_size", 0)))
            params.setdefault("image_width", config.get("image_width", config.get("image_size", 0)))
            params.setdefault("patch_size", config.get("patch_size", 0))
            params.setdefault("vision_channels", config.get("vision_channels", 3))
            params.setdefault("vision_num_patches", config.get("vision_num_patches", 0))
            params.setdefault("patch_dim", config.get("patch_dim", 0))
        if op_type in (
            "vision_position_ids",
            "position_ids_2d",
            "add_stream",
            "patch_proj_aux",
            "position_embeddings",
            "patch_bias_add",
            "spatial_merge",
            "projector_prep",
            "branch_spatial_merge",
            "branch_layernorm",
            "mrope_qk",
            "projector_fc1",
            "projector_gelu",
            "projector_prep",
            "projector_fc2",
            "branch_fc1",
            "branch_gelu",
            "branch_fc2",
            "branch_concat",
            "gelu",
        ):
            params.setdefault("vision_num_patches", config.get("vision_num_patches", 0))
            params.setdefault("vision_grid_h", config.get("vision_grid_h", 0))
            params.setdefault("vision_grid_w", config.get("vision_grid_w", 0))
            spatial_merge_factor = config.get("spatial_merge_factor")
            if spatial_merge_factor is not None:
                params.setdefault("spatial_merge_factor", spatial_merge_factor)
            params.setdefault("vision_merged_tokens", config.get("vision_merged_tokens", config.get("vision_num_patches", 0)))
            params.setdefault("projector_in_dim", config.get("projector_in_dim", 0))
            params.setdefault("projector_hidden_dim", config.get("projector_hidden_dim", 0))
            params.setdefault("projector_out_dim", config.get("projector_out_dim", 0))
            params.setdefault("projector_total_out_dim", config.get("projector_total_out_dim", config.get("projector_out_dim", 0)))
            params.setdefault("num_deepstack_layers", config.get("num_deepstack_layers", 0))
        if op_type == "branch_layernorm":
            params.setdefault("vision_merged_tokens", config.get("vision_merged_tokens", config.get("vision_num_patches", 0)))
            params.setdefault("projector_in_dim", config.get("projector_in_dim", 0))
        if op_type == "add_stream":
            stream_rows = int(config.get("vision_num_patches", params.get("seq_len", 0)) or 0)
            stream_dim = int(config.get("embed_dim", 0) or 0)
            params.setdefault("stream_elems", stream_rows * stream_dim)
            params["merge_size"] = _required_template_int_param(params, "merge_size", config, op_type)
        if op_type == "patch_bias_add":
            params.setdefault("rows", int(config.get("vision_num_patches", params.get("seq_len", 0)) or 0))
            params.setdefault("dim", int(config.get("embed_dim", 0) or 0))
        if op_type in ("vision_position_ids", "position_ids_2d"):
            params.setdefault("rows", int(config.get("vision_num_patches", 0) or 0))
            params["merge_size"] = _required_template_int_param(params, "merge_size", config, op_type)
        if op_type == "position_embeddings":
            source_grid_size = int(config.get("position_grid_size", 0) or 0)
            if source_grid_size <= 0:
                source_image_size = int(config.get("image_size", 0) or 0)
                patch_size = int(config.get("patch_size", 0) or 0)
                if source_image_size > 0 and patch_size > 0:
                    source_grid_size = source_image_size // patch_size
            if source_grid_size > 0:
                params.setdefault("source_grid_size", source_grid_size)
        if op_type in ("spatial_merge", "branch_spatial_merge"):
            params["merge_size"] = _required_template_int_param(params, "merge_size", config, op_type)
        if op_type == "projector_prep":
            params.setdefault("rows", int(config.get("vision_merged_tokens", params.get("seq_len", 0)) or 0))
            params.setdefault("dim", int(config.get("projector_in_dim", config.get("embed_dim", 0)) or 0))
            params.setdefault("scale", float(config.get("gemma4_vision_pool_scale", 1.0) or 1.0))
            params.setdefault("eps", float(config.get("gemma4_vision_projector_eps", config.get("rms_eps", 1.0e-6)) or 1.0e-6))
        if op_type in ("projector_gelu", "branch_gelu"):
            merged_tokens = int(params.get("vision_merged_tokens", 0) or 0)
            hidden_dim = int(params.get("projector_hidden_dim", 0) or 0)
            params.setdefault("gelu_elems", merged_tokens * hidden_dim)
        if op_type in ("activation_quantize", "quantize_input_0", "quantize_input_1", "quantize_input_2", "quantize_out_proj_input", "quantize_mlp_down_input", "quantize_recurrent_out_proj_input", "quantize_mamba_out_proj_input", "quantize_final_output"):
            default_quant_rows = int(params.get("_m", params.get("seq_len", 1)) or 1)
            params.setdefault("rows", default_quant_rows)
        if op_type == "quantize_final_output":
            if int(config.get("projector_in_dim", 0) or 0) > 0:
                params["rows"] = int(params.get("vision_merged_tokens", config.get("vision_merged_tokens", params.get("rows", 1))) or 1)
        if op_type == "branch_concat":
            params.setdefault(
                "rows",
                _template_int_param(params, "rows", config, int(params.get("vision_merged_tokens", 0) or 0)),
            )
            params.setdefault(
                "main_dim",
                _template_int_param(params, "main_dim", config, int(params.get("projector_out_dim", 0) or 0)),
            )
            params.setdefault(
                "branch_slice_dim",
                _template_int_param(params, "branch_slice_dim", config, int(params.get("projector_out_dim", 0) or 0)),
            )
            params.setdefault(
                "num_branch_slices",
                _template_int_param(params, "num_branch_slices", config, int(params.get("num_deepstack_layers", 0) or 0)),
            )
        if _is_vision_mrope_operation(ir_op):
            sections = config.get("vision_mrope_sections")
            if not isinstance(sections, list) or len(sections) != 4:
                default_section = max(1, int(params.get("head_dim", 0) or 0) // 4)
                sections = [default_section, default_section, 0, 0]
            params.setdefault(
                "n_dims",
                int(config.get("vision_mrope_n_dims", max(1, int(params.get("head_dim", 0) or 0)))),
            )
            rotary_width = int(params["n_dims"])
            head_dim = int(params.get("head_dim", 0) or 0)
            if rotary_width <= 0 or (rotary_width & 1) != 0 or rotary_width > head_dim:
                raise ValueError(
                    "vision M-RoPE rotary width must be positive, even, and no larger than head_dim: "
                    f"n_dims={rotary_width} head_dim={head_dim}"
                )
            rope_pairs = rotary_width // 2
            if int(sections[0]) + int(sections[1]) > rope_pairs:
                raise ValueError(
                    "vision M-RoPE sections exceed available frequency pairs: "
                    f"sections={sections} n_dims={params['n_dims']} head_dim={params.get('head_dim')}"
                )
            params.setdefault("section_0", int(sections[0]))
            params.setdefault("section_1", int(sections[1]))
            params.setdefault("section_2", int(sections[2]))
            params.setdefault("section_3", int(sections[3]))
            params.setdefault("freq_base", float(config.get("vision_mrope_freq_base", 10000.0)))
            params.setdefault("freq_scale", float(config.get("vision_mrope_freq_scale", 1.0)))
            params.setdefault("ext_factor", float(config.get("vision_mrope_ext_factor", 0.0)))
            params.setdefault("attn_factor", float(config.get("vision_mrope_attn_factor", 1.0)))
            params.setdefault("beta_fast", float(config.get("vision_mrope_beta_fast", 32.0)))
            params.setdefault("beta_slow", float(config.get("vision_mrope_beta_slow", 1.0)))
            params.setdefault("n_ctx_orig", int(config.get("vision_mrope_original_context_length", 32768)))
        if op_type == "rope_qk" and _is_text_mrope_operation(ir_op):
            sections = config.get("mrope_sections")
            if not isinstance(sections, list) or len(sections) != 4:
                default_section = max(1, int(params.get("head_dim", 0) or 0) // 4)
                sections = [default_section, default_section, default_section, default_section]
            # M-RoPE sections choose the axis pattern; they are not the rotary
            # width. For Qwen3-VL/Qwen3.5, llama.cpp passes n_rot as the full
            # head width. Use the op/config head dim as the fallback so stale
            # configs cannot silently rotate only sum(sections) dimensions.
            default_n_dims = max(1, int(params.get("head_dim", config.get("head_dim", 0)) or 0))
            params.setdefault("n_dims", int(config.get("mrope_n_dims", default_n_dims)))
            params.setdefault("section_0", int(sections[0]))
            params.setdefault("section_1", int(sections[1]))
            params.setdefault("section_2", int(sections[2]))
            params.setdefault("section_3", int(sections[3]))
            params.setdefault("freq_base", float(config.get("rope_theta", 10000.0)))
            params.setdefault(
                "freq_scale",
                float(config.get("rope_scaling_factor", 1.0)) if str(config.get("rope_scaling_type", "none")).strip().lower() != "none" else 1.0,
            )
            params.setdefault("ext_factor", float(config.get("rope_ext_factor", 0.0)))
            params.setdefault("attn_factor", float(config.get("rope_attn_factor", 1.0)))
            params.setdefault("beta_fast", float(config.get("rope_beta_fast", 32.0)))
            params.setdefault("beta_slow", float(config.get("rope_beta_slow", 1.0)))
            params.setdefault("n_ctx_orig", int(config.get("rope_original_context_length", config.get("context_length", 32768))))

        if mode == "decode":
            effective_seq_len = 1
        else:
            # Capacity controls persistent state bounds. Kernel row counts must use
            # the transient execution extent selected by the prefill chunk policy.
            effective_seq_len = _resolve_prefill_extent(
                config,
                int(config.get("context_length", config.get("max_seq_len", 2048))),
            )
        # Override stale seq_len injected earlier in the pipeline (IR1 may still carry
        # model max_seq_len). Lowered IR must always reflect runtime-effective length.
        params["seq_len"] = effective_seq_len
        if op_type == "branch_layernorm":
            params["seq_len"] = int(params.get("vision_merged_tokens", params["seq_len"]) or params["seq_len"])
            params["embed_dim"] = int(params.get("projector_in_dim", params.get("embed_dim", 0)) or params.get("embed_dim", 0))

        # Add matmul dims for IR Lower 3 bindings (_input_dim/_output_dim/_m)
        out_dim, in_dim = compute_matmul_dims(op_type, config)
        if out_dim is not None and "_output_dim" not in params:
            params["_output_dim"] = out_dim
        if in_dim is not None and "_input_dim" not in params:
            params["_input_dim"] = in_dim
        apply_layer_attention_dims(op_type, params, int(lowered_op.get("layer", -1)), config)

        if op_type == "bias_add" and "_output_dim" not in params:
            for w in lowered_op.get("weights", {}).values():
                size = int(w.get("size", 0))
                if size > 0 and size % 4 == 0:
                    params["_output_dim"] = size // 4
                    break

        # Keep _m aligned with effective seq_len for token-major kernels.
        params["_m"] = params.get("seq_len", 1)
        if op_type == "residual_save":
            embed_dim = int(
                params.get("embed_dim", config.get("embed_dim", config.get("hidden_size", 0)))
                or 0
            )
            if embed_dim <= 0:
                raise RuntimeError(
                    "HARD MEMORY PLAN FAULT: residual_save requires a positive embed_dim"
                )
            params["_memcpy_bytes"] = int(params["seq_len"]) * embed_dim * 4
        if op_type in {
            "full_softmax_topk_router",
            "moe_swiglu_expert_mlp",
            "moe_swiglu_packed_expert_mlp",
            "shared_swiglu_expert_mlp",
            "gated_shared_swiglu_expert_mlp",
        }:
            params.update({
                "R": int(params["_m"]),
                "H": int(config.get("embed_dim", config.get("hidden_size", 0)) or 0),
                "I": int(config.get("moe_intermediate_size", config.get("intermediate_size", 0)) or 0),
                "E": int(config.get("n_routed_experts", config.get("num_experts", 0)) or 0),
                "K": int(config.get("experts_per_tok", config.get("num_experts_per_tok", 0)) or 0),
            })
            if op_type in {
                "shared_swiglu_expert_mlp",
                "gated_shared_swiglu_expert_mlp",
            }:
                params["I"] = int(
                    config.get("moe_shared_expert_intermediate_size", params["I"])
                    or params["I"]
                )
        if op_type == "farskip_routed_shared_combine":
            _bind_farskip_shared_width(params, config)
        if op_type == "full_softmax_topk_router":
            params["routed_scaling_factor"] = float(
                config.get("routed_scaling_factor", 1.0) or 1.0
            )
        if op_type in ("cross_k_proj", "cross_v_proj"):
            cross_rows = int(config.get("encoder_memory_length", 0) or 0)
            params["_m"] = cross_rows
            params["seq_len"] = cross_rows
        if op_type == "cross_attn":
            params["query_tokens"] = int(params.get("seq_len", 1) or 1)
            params["key_tokens"] = int(config.get("encoder_memory_length", 0) or 0)
        if op_type in ("patch_projection_image", "patch_proj", "patch_proj_aux"):
            params["_m"] = int(params.get("vision_num_patches", params.get("_m", 1)) or 1)
        if op_type in (
            "spatial_merge",
            "branch_spatial_merge",
            "projector_fc1",
            "projector_gelu",
            "projector_fc2",
            "branch_fc1",
            "branch_gelu",
            "branch_fc2",
            "branch_concat",
            "quantize_final_output",
        ) or op_type == "branch_layernorm":
            params["_m"] = int(params.get("vision_merged_tokens", params.get("_m", 1)) or 1)
        if op_type in ("vision_position_ids", "position_ids_2d") or _is_vision_mrope_operation(ir_op):
            params["_m"] = int(params.get("vision_num_patches", params.get("_m", 1)) or 1)
        if op_type in ("activation_quantize", "quantize_input_0", "quantize_input_1", "quantize_input_2", "quantize_out_proj_input", "quantize_mlp_down_input", "quantize_recurrent_out_proj_input", "quantize_mamba_out_proj_input", "quantize_final_output"):
            inferred_quant_rows = int(params.get("_m", params.get("seq_len", params.get("rows", 1))) or 1)
            if int(params.get("rows", 0) or 0) <= 1 and inferred_quant_rows > 1:
                params["rows"] = inferred_quant_rows
        if op_type in ("projector_gelu", "branch_gelu"):
            params["gelu_elems"] = (
                int(params.get("_m", 0) or 0)
                * int(params.get("projector_hidden_dim", 0) or 0)
            )
        if op_type == "gelu":
            explicit_elements = int(params.get("elements", 0) or 0)
            params["gelu_elems"] = explicit_elements or (
                int(params.get("_m", params.get("seq_len", 0)) or 0)
                * int(params.get("intermediate_size", 0) or 0)
            )
        if op_type in {"audio_tdt_relu", "audio_relu"}:
            params["elements"] = int(params.get("elements", 0) or 0) or (
                int(params.get("_m", params.get("seq_len", 0)) or 0)
                * int(params.get("intermediate_size", 0) or 0)
            )
        if op_type == "relu2":
            params["relu2_elems"] = (
                int(params.get("_m", params.get("seq_len", 0)) or 0)
                * int(params.get("intermediate_size", 0) or 0)
            )
        lowered_op["params"] = params

        if kernel_scratch_list:
            mlp_buf = activation_buffers.get("mlp_scratch")
            scratch_cursor = int(mlp_buf["offset"]) if mlp_buf else 0
            scratch_limit = scratch_cursor + int(mlp_buf.get("size", 0)) if mlp_buf else 0
            required_scratch_contract = any(
                scratch.get("size_resolution") == "required"
                for scratch in kernel_scratch_list
                if isinstance(scratch, dict)
            )
            live_port_ranges: List[Dict[str, Any]] = []
            for port_kind, logical_ports, physical_ports in (
                ("input", ir_op.get("inputs", {}), lowered_op.get("activations", {})),
                ("output", ir_op.get("outputs", {}), lowered_op.get("outputs", {})),
            ):
                if not isinstance(logical_ports, dict) or not isinstance(physical_ports, dict):
                    continue
                for port_name, physical in physical_ports.items():
                    if not isinstance(physical, dict) or physical.get("buffer") != "mlp_scratch":
                        continue
                    logical = logical_ports.get(port_name)
                    if not isinstance(logical, dict):
                        if required_scratch_contract:
                            raise RuntimeError(
                                "HARD SCRATCH CONTRACT FAULT: cannot resolve live port metadata "
                                f"for {ir_op.get('kernel')}:{port_kind}:{port_name}"
                            )
                        continue
                    required_bytes = _kernel_port_size_bytes(logical, params, config)
                    if required_bytes is None:
                        if required_scratch_contract:
                            raise RuntimeError(
                                "HARD SCRATCH CONTRACT FAULT: cannot resolve live port extent "
                                f"for {ir_op.get('kernel')}:{port_kind}:{port_name}"
                            )
                        continue
                    port_offset = int(physical.get("activation_offset", mlp_buf["offset"]))
                    port_end = port_offset + int(required_bytes)
                    if not mlp_buf or port_offset < int(mlp_buf["offset"]) or port_end > scratch_limit:
                        raise RuntimeError(
                            "HARD MEMORY PLAN FAULT: live kernel port exceeds mlp_scratch arena: "
                            f"provider={ir_op.get('kernel')} port={port_kind}:{port_name} "
                            f"interval=[{port_offset}, {port_end}) arena="
                            f"[{int(mlp_buf['offset']) if mlp_buf else 0}, {scratch_limit})"
                        )
                    live_port_ranges.append({
                        "kind": port_kind,
                        "name": port_name,
                        "offset": port_offset,
                        "size": int(required_bytes),
                    })
                    scratch_cursor = max(scratch_cursor, port_end)
            planned_scratch = []
            for i, scratch in enumerate(kernel_scratch_list):
                scratch_size = _kernel_scratch_size_bytes(scratch, params, config)
                if scratch_size is None:
                    if scratch.get("size_resolution") == "required":
                        raise RuntimeError(
                            "HARD SCRATCH CONTRACT FAULT: kernel scratch size did not resolve "
                            f"for {ir_op.get('kernel')}:{scratch.get('name', i)}"
                        )
                    scratch_size = int(mlp_buf.get("size", 0)) if mlp_buf else 0
                    scratch_offset = int(mlp_buf["offset"]) if mlp_buf else 0
                else:
                    scratch_offset = (scratch_cursor + 63) & ~63
                    scratch_cursor = scratch_offset + int(scratch_size)
                    if not mlp_buf or scratch_cursor > scratch_limit:
                        raise RuntimeError(
                            "HARD MEMORY PLAN FAULT: kernel scratch exceeds mlp_scratch arena: "
                            f"provider={ir_op.get('kernel')} "
                            f"scratch={scratch.get('name', i)} "
                            f"scratch_bytes={int(scratch_size)} "
                            f"live_bytes={scratch_offset - (int(mlp_buf['offset']) if mlp_buf else 0)} "
                            f"required={scratch_cursor - (int(mlp_buf['offset']) if mlp_buf else 0)} "
                            f"available={int(mlp_buf.get('size', 0)) if mlp_buf else 0}"
                        )
                planned_scratch.append({
                    "name": scratch.get("name", f"scratch_{i}"),
                    "buffer": "mlp_scratch",
                    "scratch_offset": scratch_offset,
                    "size": scratch_size,
                    "dtype": scratch.get("dtype", "fp32"),
                    "shape": copy.deepcopy(scratch.get("shape", [])),
                    "ptr_expr": f"activations + {scratch_offset}",
                    "disjoint_from": (
                        copy.deepcopy(live_port_ranges) if required_scratch_contract else []
                    ),
                })
            lowered_op["scratch"] = planned_scratch + lowered_op["scratch"]

        lowered_ops.append(lowered_op)

        # NOTE: residual_save ops are now explicitly in IR1 (inserted before rmsnorm)
        # The memory planner assigns buffers based on dataflow. No need to auto-insert here.

        # Ping-pong buffers for next op, UNLESS this is a Q/K/V projection
        # Q/K/V all read from the same input (RMSNorm output), so skip ping-pong for K/V
        op_type = ir_op.get("op", "")
        kernel_type = ir_op.get("kernel", "")

        if "embedding" in kernel_type.lower():
            # Embedding: reads from token_ids, outputs to embedded_input
            # Next op (RMSNorm/attention) reads from embedded_input, outputs to layer_input
            current_input_buffer = "embedded_input"
            current_output_buffer = "layer_input"
        elif op_type == "patchify":
            pass
        elif op_type in ("patch_projection_image", "patch_proj", "patch_proj_aux", "position_embeddings", "patch_bias_add", "vision_position_ids", "position_ids_2d", "add_stream"):
            current_input_buffer = "embedded_input"
            current_output_buffer = "layer_input"
        elif op_type in ("q_proj", "cross_q_proj", "cross_k_proj", "cross_v_proj", "cross_attn",
                         "transpose_cross_q_to_head_major", "transpose_cross_kv_to_head_major",
                         "transpose_cross_attn_out_to_token_major",
                         "q_gate_proj", "split_q_gate", "split_qkv_packed", "attn_gate_sigmoid_mul", "attn_gate_softplus_mul", "k_proj", "v_proj", "qkv_proj", "qkv_packed_proj", "q_norm", "rope_qk", "rope_q", "mrope_qk",
                         "qsa_index_proj", "qsa_index_select",
                         "recurrent_qk_l2_norm",
                         "mlp_gate_up", "mlp_up", "silu_mul", "geglu", "gelu", "mlp_down", "projector_fc1", "projector_gelu", "projector_prep", "projector_fc2", "branch_fc1", "branch_gelu", "branch_fc2", "branch_concat", "spatial_merge", "bias_add") or \
                (ir_op.get("section", "") == "branch" and op_type == "layernorm") or \
                (mode == "prefill" and op_type in ("attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention")):
            # Ops that don't advance the token-major stream, don't ping-pong
            pass
        else:
            current_input_buffer, current_output_buffer = current_output_buffer, current_input_buffer

    print(f"\n✓ IR Lower 2 complete:")
    print(f"  Lowered ops: {len(lowered_ops)}")
    print(f"  Weight entries resolved: {len(weight_offsets)}")

    lowered_ir = {
        "format": "lowered-ir-v2",
        "version": 2,
        "mode": mode,
        "config": config,
        "memory": memory,
        "operations": lowered_ops,
    }

    # ==========================================================================
    # HARD VALIDATION: Check buffer assignments for decode mode
    # This catches silent mis-routing bugs where kernel I/O names aren't mapped
    # to dataflow names, causing operations to read/write wrong buffers.
    # ==========================================================================
    validate_fp32_activation_storage(lowered_ir)
    validate_weight_kernel_dtypes(lowered_ir)
    validate_sparse_attention_cache_dtypes(lowered_ir, registry)
    if mode == "decode":
        validate_buffer_assignments(lowered_ir)

    return lowered_ir


def validate_fp32_activation_storage(lowered_ir: Dict) -> None:
    """Check the physical arena independently of the logical activation dtype."""
    buffers = lowered_ir["memory"]["activations"]["buffers"]
    storage = {buf["name"]: buf.get("dtype") for buf in buffers}
    for op in lowered_ir["operations"]:
        join = op.get("interface_validation") or {}
        if join.get("status") != "validated":
            continue
        for name, dtype in join.get("port_dtypes", {}).get("inputs", {}).items():
            if dtype != "fp32":
                continue
            binding = op.get("activations", {}).get(name, {})
            buffer = binding.get("buffer")
            if storage.get(buffer) in {"q8_0", "q8_k"}:
                raise RuntimeError(
                    "HARD ACTIVATION STORAGE FAULT: "
                    f"mode={lowered_ir['mode']} layer={op.get('layer')} op={op['op']} "
                    f"kernel={op['kernel']} port={name} expected=fp32 "
                    f"buffer={buffer} physical={storage[buffer]}"
                )


def validate_sparse_attention_cache_dtypes(lowered_ir: Dict, registry: Dict) -> None:
    kernels = {entry["id"]: entry for entry in registry.get("kernels", [])}
    for op in lowered_ir.get("operations", []):
        if op.get("op") != "qsa_attention":
            continue
        kernel = kernels[op["kernel"]]
        input_ports = {port["name"]: port["dtype"] for port in kernel.get("inputs", [])}
        for port in ("key_cache", "value_cache"):
            declared = input_ports.get(port)
            info = op.get("activations", {}).get(port, {})
            actual = info.get("dtype")
            if info.get("buffer") != "kv_cache" or not declared or actual != declared:
                raise RuntimeError(
                    f"HARD KV STORAGE FAULT: layer {op.get('layer')} {kernel['id']} "
                    f"{port} requires {declared} kv_cache, got {actual} {info.get('buffer')}"
                )


def validate_weight_kernel_dtypes(lowered_ir: Dict) -> None:
    registry = load_kernel_registry()
    kernel_quant = {
        k.get("id"): k.get("quant", {})
        for k in registry.get("kernels", []) if k.get("id")
    }
    kernel_weight_contract = {
        k.get("id"): {
            str(w.get("name", "")): str(w.get("dtype", "")).lower()
            for w in k.get("weights", []) if isinstance(w, dict) and w.get("name")
        }
        for k in registry.get("kernels", []) if k.get("id") and isinstance(k.get("weights", []), list)
    }
    for op in lowered_ir.get("operations", []):
        kernel_id = op.get("kernel", "")
        if not kernel_id:
            continue
        kernel_weight_dtype = str(kernel_quant.get(kernel_id, {}).get("weight", "")).lower()
        per_weight_contract = kernel_weight_contract.get(kernel_id, {})
        for weight_name, weight_info in op.get("weights", {}).items():
            weight_dtype = str(weight_info.get("dtype", "")).lower()
            provider_port = WEIGHT_TO_KERNEL_INPUT.get(weight_name, weight_name)
            expected_weight_dtype = per_weight_contract.get(
                weight_name, per_weight_contract.get(provider_port, kernel_weight_dtype)
            )
            if weight_dtype.startswith(("q", "iq", "nvfp", "mxfp")) and expected_weight_dtype in {"fp32", "f32", "fp16", "f16", "bf16"}:
                raise RuntimeError(
                    "HARD FAULT: Weight/kernel dtype mismatch: "
                    f"op={op.get('op')} layer={op.get('layer')} kernel={kernel_id} "
                    f"weight={weight_name} dtype={weight_dtype} "
                    f"provider expects {expected_weight_dtype}; packed weights cannot be read as floats"
                )
            if weight_dtype == "bf16" and expected_weight_dtype != "bf16":
                raise RuntimeError(
                    "HARD FAULT: Weight/kernel dtype mismatch: "
                    f"op={op.get('op')} layer={op.get('layer')} kernel={kernel_id} "
                    f"weight={weight_name} dtype=bf16 provider expects {expected_weight_dtype or '<missing>'}"
                )


def validate_buffer_assignments(lowered_ir: Dict) -> None:
    """
    Validate that critical operations use the correct buffers in decode mode.

    This prevents a class of silent correctness bugs where kernel I/O names
    aren't mapped to dataflow names, causing operations to read/write wrong
    buffers (e.g., attention output written to embedded_input instead of
    attn_scratch).

    Raises:
        RuntimeError: If a critical mismatch is detected.
    """
    ops = lowered_ir.get("operations", [])
    registry = load_kernel_registry()
    kernel_quant = {
        k.get("id"): k.get("quant", {})
        for k in registry.get("kernels", [])
        if k.get("id")
    }
    kernel_operation = {
        k.get("id"): str(k.get("op", "") or "")
        for k in registry.get("kernels", [])
        if k.get("id")
    }
    activation_layout = (
        lowered_ir.get("memory", {}).get("activations", {}).get("buffers", [])
    )
    physical_activation_dtype = {
        str(buf.get("name", "")): str(buf.get("dtype", "") or "").lower()
        for buf in activation_layout
        if isinstance(buf, dict) and buf.get("name")
    }
    body_projection_ops = {
        "q_proj",
        "q_gate_proj",
        "k_proj",
        "v_proj",
        "qkv_packed_proj",
        "mlp_gate_up",
        "mlp_up",
        "mamba_in_proj",
        "recurrent_gate_proj",
    }

    for op in ops:
        op_name = op.get("op", op.get("kernel", "unknown"))
        layer = op.get("layer", -1)
        kernel_id = op.get("kernel", "")

        # A provider's activation storage is a physical ABI, not a semantic
        # hint. Without this gate, generated C can interpret FP32 bytes as
        # packed quantization blocks and still produce finite-looking output.
        expected_activation_dtype = str(
            kernel_quant.get(kernel_id, {}).get("activation", "")
        ).lower()
        if (
            expected_activation_dtype in {"q8_0", "q8_k"}
            and kernel_operation.get(kernel_id) != "quantize"
        ):
            activations = op.get("activations", {})
            activation_input = (
                activations.get("x_q8")
                or activations.get("x")
                or activations.get("A")
                or activations.get("input")
            )
            if not isinstance(activation_input, dict):
                raise RuntimeError(
                    "HARD ACTIVATION STORAGE FAULT: quantized provider has no "
                    f"resolved activation input: op={op_name!r}, layer={layer}, "
                    f"kernel={kernel_id!r}, expected={expected_activation_dtype!r}."
                )
            actual_activation_dtype = str(
                activation_input.get("dtype", "") or ""
            ).lower()
            buffer_name = str(activation_input.get("buffer", "") or "")
            physical_dtype = physical_activation_dtype.get(buffer_name, "")
            logical_mismatch = actual_activation_dtype != expected_activation_dtype
            physical_mismatch = bool(physical_dtype) and physical_dtype not in {
                "q8_0",
                "q8_k",
            }
            if logical_mismatch or physical_mismatch:
                raise RuntimeError(
                    "HARD ACTIVATION STORAGE FAULT: quantized provider input "
                    "does not match its physical ABI: "
                    f"op={op_name!r}, layer={layer}, kernel={kernel_id!r}, "
                    f"expected={expected_activation_dtype!r}, "
                    f"actual={actual_activation_dtype or '<missing>'!r}, "
                    f"buffer={buffer_name or '<missing>'!r}, "
                    f"physical={physical_dtype or '<unavailable>'!r}."
                )

        # ===== BODY PROJECTION INPUT STREAM =====
        # Projections inside a transformer/recurrent block consume the normalized
        # layer stream. They must not read the raw token embedding stream.
        if op_name in body_projection_ops and str(op.get("expects_layer_input", "")).lower() in ("1", "true", "yes"):
            activations = op.get("activations", {})
            x_in = (
                activations.get("x")
                or activations.get("A")
                or activations.get("x_q8")
                or activations.get("input")
            )
            if x_in:
                x_buf = x_in.get("buffer", "")
                if x_buf != "layer_input":
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid body projection input\n"
                        f"   op={op_name} layer={layer} kernel={kernel_id}\n"
                        f"   expected input: layer_input (post-norm stream)\n"
                        f"   got: {x_buf}\n"
                        f"   Fix: projection dataflow/lowering must preserve block norm output\n"
                    )

        # ===== MLP ACTIVATION SCRATCH CONTRACT =====
        if op_name in ("relu2", "silu_mul", "geglu", "gelu"):
            activations = op.get("activations", {})
            outputs = op.get("outputs", {})
            x_in = activations.get("x") or activations.get("input") or activations.get("a")
            out = outputs.get("out") or outputs.get("y")
            graph_slots = op.get("graph_slots", {}) if isinstance(op.get("graph_slots"), dict) else {}
            graph_inputs = graph_slots.get("inputs", {}) if isinstance(graph_slots.get("inputs"), dict) else {}
            graph_outputs = graph_slots.get("outputs", {}) if isinstance(graph_slots.get("outputs"), dict) else {}
            expected_input = str(
                graph_inputs.get("x")
                or graph_inputs.get("input")
                or graph_inputs.get("a")
                or "mlp_scratch"
            )
            expected_output = str(
                graph_outputs.get("out")
                or graph_outputs.get("y")
                or "mlp_scratch"
            )
            if x_in and x_in.get("buffer", "") != expected_input:
                raise RuntimeError(
                    f"\n❌ HARD FAULT: Invalid activation input\n"
                    f"   op={op_name} layer={layer}\n"
                    f"   expected input: {expected_input}\n"
                    f"   got: {x_in.get('buffer', '')}\n"
                )
            if out and out.get("buffer", "") != expected_output:
                raise RuntimeError(
                    f"\n❌ HARD FAULT: Invalid activation output\n"
                    f"   op={op_name} layer={layer}\n"
                    f"   expected output: {expected_output}\n"
                    f"   got: {out.get('buffer', '')}\n"
                )

        # Only enforce the scratch contract on lowered MLP-down kernels that
        # are explicitly part of the activation/MoE scratch path. Existing
        # transformer decode families can lower quantized mlp_down directly
        # from the layer stream, and the v8 family regression suite relies on
        # that contract for Qwen/Gemma/Nanbeige.
        if op_name == "mlp_down" and (
            "relu2" in str(kernel_id).lower()
            or "moe" in str(kernel_id).lower()
            or str(op.get("expects_mlp_scratch", "")).lower() in ("1", "true", "yes")
        ):
            activations = op.get("activations", {})
            x_in = activations.get("x") or activations.get("A") or activations.get("x_q8")
            if x_in and x_in.get("buffer", "") != "mlp_scratch":
                raise RuntimeError(
                    f"\n❌ HARD FAULT: Invalid MLP down input\n"
                    f"   op={op_name} layer={layer} kernel={kernel_id}\n"
                    f"   expected input: mlp_scratch\n"
                    f"   got: {x_in.get('buffer', '')}\n"
                )

        # ===== ATTENTION OPERATIONS =====
        if op_name in ("attn", "attention", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"):
            outputs = op.get("outputs", {})
            activations = op.get("activations", {})

            # Check output buffer: must be attn_scratch
            out_token = outputs.get("out_token") or outputs.get("out")
            if out_token:
                out_buf = out_token.get("buffer", "")
                if out_buf not in ("attn_scratch",):
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected output buffer: attn_scratch\n"
                        f"   got: {out_buf}\n"
                        f"   Fix: Add kernel I/O -> dataflow name mapping in generate_ir_lower_2()\n"
                    )

            # Check KV cache inputs: must come from kv_cache
            k_cache = (
                activations.get("key_cache")
                or activations.get("k_cache")
                or activations.get("k")
            )
            if k_cache:
                k_buf = k_cache.get("buffer", "")
                allowed_k = ("q_scratch", "kv_cache") if op_name in ("attn_shared_kv", "attn_sliding_shared_kv") else ("kv_cache",)
                if k_buf not in allowed_k:
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected k_cache input: {'/'.join(allowed_k)}\n"
                        f"   got: {k_buf}\n"
                        f"   Fix: Add kernel I/O -> dataflow name mapping in generate_ir_lower_2()\n"
                    )

            v_cache = (
                activations.get("value_cache")
                or activations.get("v_cache")
                or activations.get("v")
            )
            if v_cache:
                v_buf = v_cache.get("buffer", "")
                allowed_v = ("q_scratch", "kv_cache") if op_name in ("attn_shared_kv", "attn_sliding_shared_kv") else ("kv_cache",)
                if v_buf not in allowed_v:
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected v_cache input: {'/'.join(allowed_v)}\n"
                        f"   got: {v_buf}\n"
                        f"   Fix: Add kernel I/O -> dataflow name mapping in generate_ir_lower_2()\n"
                    )

        # ===== ROPE QK =====
        elif op_name in ("rope_qk", "rope_q", "rope", "mrope_qk"):
            outputs = op.get("outputs", {})
            activations = op.get("activations", {})

            # Q and K must use scratch buffers, not main stream
            q_out = outputs.get("q") or outputs.get("q_out")
            if q_out:
                q_buf = q_out.get("buffer", "")
                if q_buf in ("embedded_input", "layer_input"):
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected q output: q_scratch or attn_scratch\n"
                        f"   got: {q_buf}\n"
                        f"   Fix: Ensure q_proj/k_proj outputs are assigned scratch buffers\n"
                    )

        # ===== Q/K/V PROJECTIONS =====
        elif op_name in ("q_proj", "q_gate_proj", "k_proj", "v_proj", "qkv_proj", "split_q_gate", "attn_gate_sigmoid_mul", "attn_gate_softplus_mul"):
            outputs = op.get("outputs", {})
            outputs_to_check = {
                "q_proj": ["q", "q_out"],
                "q_gate_proj": ["y", "out", "C"],
                "k_proj": ["k", "k_out"],
                "v_proj": ["v", "v_out"],
                "split_q_gate": ["q", "gate"],
                "attn_gate_sigmoid_mul": ["out"],
                "attn_gate_softplus_mul": ["out"],
            }
            expected_buffers = {
                "q_proj": "q_scratch",
                "q_gate_proj": "attn_q_gate_packed",
                "k_proj": "k_scratch",
                "v_proj": "v_scratch",
            }
            expected_by_output = {
                "split_q_gate": {"q": "q_scratch", "gate": "attn_gate"},
                "attn_gate_sigmoid_mul": {"out": "attn_scratch"},
                "attn_gate_softplus_mul": {"out": "attn_scratch"},
            }
            expected = expected_buffers.get(op_name, "scratch")
            for out_name in outputs_to_check.get(op_name, []):
                if out_name in outputs:
                    buf = outputs[out_name].get("buffer", "")
                    expected_out = expected_by_output.get(op_name, {}).get(out_name, expected)
                    if buf not in (expected_out,):
                        raise RuntimeError(
                            f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                            f"   op={op_name} layer={layer}\n"
                            f"   expected output: {expected_out}\n"
                            f"   got: {buf}\n"
                            f"   Fix: Ensure projection outputs use correct scratch buffer\n"
                        )

        # ===== LOGITS =====
        elif op_name == "logits":
            activations = op.get("activations", {})
            outputs = op.get("outputs", {})

            # Input buffer must match logits kernel activation dtype:
            # - fp32 activation kernels read embedded_input (main_stream)
            # - q8 activation kernels read main_stream_q8
            kernel_id = op.get("kernel", "")
            needs_q8_input = kernel_needs_q8_activation(registry, kernel_id)
            expected_input_buf = "main_stream_q8" if needs_q8_input else "embedded_input"

            x_in = (
                activations.get("x")
                or activations.get("A")
                or activations.get("x_q8")
                or activations.get("input")
            )
            if x_in:
                x_buf = x_in.get("buffer", "")
                if x_buf != expected_input_buf:
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   kernel={kernel_id}\n"
                        f"   expected logits input: {expected_input_buf}\n"
                        f"   got: {x_buf}\n"
                    )

            # Output must be logits
            logits_out = outputs.get("logits") or outputs.get("out")
            if logits_out:
                out_buf = logits_out.get("buffer", "")
                if out_buf != "logits":
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected output: logits\n"
                        f"   got: {out_buf}\n"
                    )

        # ===== QUANTIZE FINAL OUTPUT =====
        elif op_name in ("activation_quantize", "quantize_final_output", "quantize"):
            outputs = op.get("outputs", {})
            out = outputs.get("output") or outputs.get("y")
            if out:
                buf = out.get("buffer", "")
                # Quantize output goes to the dedicated main stream Q8 buffer.
                if buf not in ("main_stream_q8",):
                    raise RuntimeError(
                        f"\n❌ HARD FAULT: Invalid buffer assignment\n"
                        f"   op={op_name} layer={layer}\n"
                        f"   expected output: main_stream_q8\n"
                        f"   got: {buf}\n"
                    )

    print(f"  ✓ Buffer validation passed for {len(ops)} ops")


def load_kernel_bindings() -> Dict[str, Dict]:
    """Load legacy function-keyed bindings for uncontracted compatibility paths."""
    bindings_path = V8_ROOT / "kernel_maps" / "kernel_bindings.json"
    with open(bindings_path, "r") as f:
        data = json.load(f)
    bindings = data.get("bindings", {})
    if not isinstance(bindings, dict):
        bindings = {}

    overlay_path = V8_ROOT / "kernel_maps" / "kernel_bindings.overlay.json"
    if overlay_path.exists():
        with open(overlay_path, "r", encoding="utf-8") as f:
            overlay_doc = json.load(f)
        overlay_bindings = overlay_doc.get("bindings", overlay_doc)
        if isinstance(overlay_bindings, dict):
            bindings.update(copy.deepcopy(overlay_bindings))
    return bindings


_CALL_ABI_SOURCE_KINDS = {
    "entry",
    "activation",
    "config",
    "const",
    "dim",
    "dtype",
    "dtype_weight",
    "null",
    "output",
    "param",
    "resolved",
    "runtime",
    "scratch",
    "scratch_size",
    "scratch_elements",
    "weight",
    "weight_f",
}


def _validate_kernel_call_abi(kernel_id: str, function: str, call_abi: Dict, source: Path) -> None:
    if set(call_abi) - {"version", "params", "last_token_dispatch", "scalar_result"}:
        unknown = sorted(set(call_abi) - {"version", "params", "last_token_dispatch", "scalar_result"})
        raise RuntimeError(
            f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {source.name} has unknown "
            f"call_abi fields {unknown}. Fix the kernel map; do not add compiler defaults."
        )
    if call_abi.get("version") != 1:
        raise RuntimeError(
            f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {source.name} must declare "
            "call_abi.version=1."
        )
    params = call_abi.get("params")
    if not isinstance(params, list):
        raise RuntimeError(
            f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {source.name} must declare "
            "an ordered call_abi.params array."
        )
    last_token_dispatch = call_abi.get("last_token_dispatch")
    if last_token_dispatch not in {None, "preserve_provider", "final_chunk_row_provider"}:
        raise RuntimeError(
            f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {source.name} declares "
            f"unsupported last_token_dispatch={last_token_dispatch!r}."
        )
    seen = set()
    for index, param in enumerate(params):
        if not isinstance(param, dict):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r} call_abi.params[{index}] is not an object."
            )
        unknown = sorted(set(param) - {"name", "source", "cast", "alt", "ports", "value_type"})
        if unknown:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r} call parameter {index} has unknown "
                f"fields {unknown}."
            )
        name = str(param.get("name", "") or "").strip()
        source_expr = str(param.get("source", "") or "").strip()
        if "value_type" in param and (
            param["value_type"] != "size_t" or not source_expr.startswith("runtime:")
            or "*" in str(param.get("cast", "")) or param.get("ports")
        ):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r}.{name} has invalid scalar value_type"
            )
        if not name or not source_expr:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r} call parameter {index} requires "
                "non-empty name and source."
            )
        if name in seen:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r} repeats call parameter {name!r}."
            )
        seen.add(name)
        source_kind = source_expr.split(":", 1)[0]
        if source_kind not in _CALL_ABI_SOURCE_KINDS:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r}.{name} uses unsupported source "
                f"{source_expr!r}."
            )
        if source_kind == "null" and source_expr != "null":
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r}.{name} null source must be exactly 'null'."
            )
        if source_kind != "null" and ":" not in source_expr:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r}.{name} source {source_expr!r} "
                "must include an explicit source namespace."
            )
        if "cast" in param and (not isinstance(param["cast"], str) or not param["cast"].strip()):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: {kernel_id!r}.{name} cast must be a non-empty string."
            )
        if "alt" in param:
            alt = param["alt"]
            if (
                not isinstance(alt, list)
                or not alt
                or any(not isinstance(value, str) or not value.strip() for value in alt)
                or len(set(alt)) != len(alt)
            ):
                raise RuntimeError(
                    f"HARD CALL ABI FAULT: {kernel_id!r}.{name} alt must contain unique, "
                    "non-empty source names."
                )
        if "ports" in param:
            ports = param["ports"]
            if (
                not isinstance(ports, list)
                or not ports
                or any(
                    not isinstance(port, str)
                    or port.count(":") != 1
                    or port.split(":", 1)[0] not in {"input", "weight", "output"}
                    or not port.split(":", 1)[1]
                    for port in ports
                )
                or len(set(ports)) != len(ports)
            ):
                raise RuntimeError(
                    f"HARD CALL ABI FAULT: {kernel_id!r}.{name} ports must contain unique "
                    "input:name, weight:name, or output:name identities."
                )
    if not function:
        raise RuntimeError(
            f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {source.name} has no impl.function."
        )


def load_kernel_call_abis(
    kernel_maps_dir: Optional[Path] = None,
    legacy_bindings: Optional[Dict[str, Dict]] = None,
) -> Dict[str, Dict]:
    """Load exact kernel-ID-owned call ABIs and reject split ownership."""
    maps_dir = kernel_maps_dir or (V8_ROOT / "kernel_maps")
    legacy = load_kernel_bindings() if legacy_bindings is None else legacy_bindings
    result: Dict[str, Dict] = {}
    excluded = {"KERNEL_REGISTRY.json", "KERNEL_SOURCES.json", "kernel_bindings.json", "kernel_bindings.overlay.json"}
    for path in sorted(maps_dir.glob("*.json")):
        if path.name in excluded:
            continue
        with path.open("r", encoding="utf-8") as handle:
            doc = json.load(handle)
        call_abi = doc.get("call_abi")
        if call_abi is None:
            raise ValueError(f"{path.name}: missing map-owned call_abi")
        kernel_id = str(doc.get("id", "") or "").strip()
        function = str((doc.get("impl") or {}).get("function", "") or "").strip()
        if not function and not doc.get("impl"):
            # A logical signature keeps dtype-specific training dispatch intact.
            function = str((doc.get("signature") or {}).get("function") or "").strip()
        if not kernel_id:
            raise RuntimeError(f"HARD CALL ABI FAULT: {path.name} declares call_abi without id.")
        if kernel_id in result:
            raise RuntimeError(f"HARD CALL ABI FAULT: duplicate call ABI owner for {kernel_id!r}.")
        _validate_kernel_call_abi(kernel_id, function, call_abi, path)
        if "scalar_result" in call_abi:
            from version.v8.scripts.scalar_result_v8 import valid_scalar_result
            if not valid_scalar_result(doc):
                raise RuntimeError(f"HARD CALL ABI FAULT: {kernel_id!r} has an invalid scalar result.")

        prefill_history_scope = doc.get("prefill_history_scope")
        if prefill_history_scope not in {None, "current_chunk", "prior_cache"}:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {path.name} declares "
                f"unsupported prefill_history_scope={prefill_history_scope!r}."
            )
        prefill_continuation = doc.get("prefill_continuation")
        prefill_row_reduction = doc.get("prefill_row_reduction")
        prefill_row_group = doc.get("prefill_row_group")
        prefill_append_min_prefix = doc.get("prefill_append_min_prefix")
        prefill_append_alignment = doc.get("prefill_append_alignment")
        if prefill_append_min_prefix is not None and (
                prefill_history_scope != "prior_cache" or
                type(prefill_append_min_prefix) is not int or
                prefill_append_min_prefix < 1):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} has an invalid "
                "prefill_append_min_prefix contract.")
        if prefill_append_alignment is not None and (
                prefill_history_scope != "prior_cache" or
                type(prefill_append_alignment) is not int or
                prefill_append_alignment < 1):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} has an invalid "
                "prefill_append_alignment contract.")
        resident = doc.get("prefill_resident_alignment")
        if resident is not None and (
                type(resident) is not int or resident < 1 or
                not prefill_append_min_prefix or not prefill_append_alignment or
                prefill_append_alignment % resident):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} has an invalid "
                "prefill_resident_alignment contract.")
        if prefill_row_reduction is not None and (
                doc.get("op") != "gemm" or
                not isinstance(prefill_row_reduction, str) or
                not prefill_row_reduction.strip()):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {path.name} "
                "has an invalid prefill_row_reduction contract."
            )
        if prefill_row_group is not None and (
                prefill_row_reduction is None or
                type(prefill_row_group) is not int or
                prefill_row_group < 1):
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {path.name} "
                "has an invalid prefill_row_group contract."
            )
        numerical_capabilities = doc.get("numerical_capabilities")
        numerical_reduction_order = (
            numerical_capabilities.get("reduction_order")
            if isinstance(numerical_capabilities, dict) else None
        )
        if prefill_continuation is not None:
            alternative = (
                prefill_continuation.get("function")
                if isinstance(prefill_continuation, dict) else None
            )
            reduction = (
                prefill_continuation.get("reduction_order")
                if isinstance(prefill_continuation, dict) else None
            )
            tail_alternative = (
                prefill_continuation.get("tail_function")
                if isinstance(prefill_continuation, dict) else None
            )
            attention_alternative = (
                doc.get("mode") == "decode" and
                str(doc.get("op", "")).startswith("attention")
            )
            projection_alternative = (
                doc.get("op") == "gemv" and
                isinstance(prefill_continuation, dict) and
                isinstance(prefill_continuation.get("prefill_kernel_id"), str) and
                re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*",
                             prefill_continuation["prefill_kernel_id"]) is not None
            )
            if (not (attention_alternative or projection_alternative) or
                    not isinstance(alternative, str) or
                    re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", alternative) is None or
                    alternative == function or
                    not isinstance(reduction, str) or not reduction.strip()):
                raise RuntimeError(
                    f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {path.name} "
                    "has an invalid prefill_continuation contract."
                )
            if tail_alternative is not None and (
                    not projection_alternative or
                    not isinstance(tail_alternative, str) or
                    re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", tail_alternative) is None or
                    tail_alternative == alternative):
                raise RuntimeError(
                    f"HARD CALL ABI FAULT: kernel {kernel_id!r} in {path.name} "
                    "has an invalid prefill tail contract."
                )
        legacy_keys = [key for key in {kernel_id, function} if key and key in legacy]
        if legacy_keys:
            raise RuntimeError(
                f"HARD CALL ABI FAULT: kernel map {path.name} owns {kernel_id!r}, but legacy "
                f"bindings still define {legacy_keys}. Remove the duplicate legacy entries."
            )
        result[kernel_id] = {
            "function": function,
            "op": str(doc.get("op", "") or ""),
            "call_abi": copy.deepcopy(call_abi),
            "source_file": path.name,
            **({"prefill_history_scope": prefill_history_scope} if prefill_history_scope else {}),
            **({"prefill_continuation": copy.deepcopy(prefill_continuation)}
               if prefill_continuation else {}),
            **({"prefill_row_reduction": prefill_row_reduction}
               if prefill_row_reduction else {}),
            **({"prefill_row_group": prefill_row_group}
               if prefill_row_group else {}),
            **({"prefill_append_min_prefix": prefill_append_min_prefix}
               if prefill_append_min_prefix else {}),
            **({"prefill_append_alignment": prefill_append_alignment}
               if prefill_append_alignment else {}),
            **({"prefill_resident_alignment": resident} if resident else {}),
            **({"numerical_reduction_order": numerical_reduction_order}
               if isinstance(numerical_reduction_order, str) and numerical_reduction_order else {}),
        }
    return result


def _validate_kernel_weight_preparation(kernel_id: str, preparation: Any) -> Dict:
    if not isinstance(preparation, dict):
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} metadata must be an object."
        )
    function = str(preparation.get("function", "") or "").strip()
    arguments = preparation.get("arguments")
    bytes_expr = str(preparation.get("prepared_bytes", "") or "").strip()
    max_bytes = preparation.get("max_total_bytes")
    min_remaining_bytes = preparation.get("min_remaining_memory_bytes", 0)
    status = str(preparation.get("status", "production") or "").strip()
    if status not in {"production", "candidate"}:
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid status {status!r}."
        )
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", function):
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid function {function!r}."
        )
    if not isinstance(arguments, dict) or not arguments:
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} requires named arguments."
        )
    symbols = set()
    for symbol, port in arguments.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(symbol)):
            raise RuntimeError(
                f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid symbol {symbol!r}."
            )
        if not isinstance(port, str) or not port.strip():
            raise RuntimeError(
                f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid argument port {port!r}."
            )
        symbols.add(str(symbol))
    if not bytes_expr or not re.fullmatch(r"[A-Za-z0-9_+*/() \t-]+", bytes_expr):
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has unsafe prepared_bytes expression."
        )
    expression_symbols = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", bytes_expr))
    if not expression_symbols.issubset(symbols):
        unknown = sorted(expression_symbols - symbols)
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} prepared_bytes uses unknown symbols {unknown}."
        )
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes < 0:
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid max_total_bytes."
        )
    if (
        not isinstance(min_remaining_bytes, int)
        or isinstance(min_remaining_bytes, bool)
        or min_remaining_bytes < 0
    ):
        raise RuntimeError(
            f"HARD WEIGHT PREPARATION FAULT: {kernel_id} has invalid "
            "min_remaining_memory_bytes."
        )
    return copy.deepcopy(preparation)


def load_kernel_weight_preparations(
    kernel_maps_dir: Optional[Path] = None,
) -> Dict[str, Dict]:
    """Load model-load weight preparation owned by kernel maps."""
    maps_dir = kernel_maps_dir or (V8_ROOT / "kernel_maps")
    result: Dict[str, Dict] = {}
    excluded = {"KERNEL_REGISTRY.json", "KERNEL_SOURCES.json", "kernel_bindings.json", "kernel_bindings.overlay.json"}
    for path in sorted(maps_dir.glob("*.json")):
        if path.name in excluded:
            continue
        with path.open("r", encoding="utf-8") as handle:
            doc = json.load(handle)
        preparation = doc.get("weight_preparation")
        if preparation is None:
            continue
        kernel_id = str(doc.get("id", "") or "").strip()
        if not kernel_id or kernel_id in result:
            raise RuntimeError(
                f"HARD WEIGHT PREPARATION FAULT: invalid or duplicate owner {kernel_id!r}."
            )
        validated = _validate_kernel_weight_preparation(kernel_id, preparation)
        if validated.get("status", "production") != "production":
            continue
        result[kernel_id] = validated
    return result
