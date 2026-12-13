"""Lower GraphIR through the resolved kernel maps."""

import copy
import json
import os
from typing import List, Dict, Any, Optional

from .configuration import (
    V8_ROOT,
    _attention_input_port_name,
    _kernel_map_by_id,
    _prefill_kv_owner_store_precedes_attention,
    _resolve_layout_edge,
    _single_kernel_port_name,
    _validated_kernel_codegen_capability,
)
from .activations import _resolve_logits_layout
from .kernel_maps import WEIGHT_TO_KERNEL_INPUT
from .circuits import (
    _template_declares_logits,
    _template_uses_kv_cache,
    _validated_call_constants,
    apply_layer_attention_dims,
)
from .providers import (
    _require_circuit_kernel_mapping,
    _validate_circuit_bound_provider,
)


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 3: IR LOWER 1 (Stitch kernel maps)
# ═══════════════════════════════════════════════════════════════════════════

_DECODE_ATTENTION_OPS = {
    "attn",
    "attn_sliding",
    "attn_shared_kv",
    "attn_sliding_shared_kv",
    "qsa_attention",
    "mla_attention",
}


def _require_resolved_decode_attention_kernel(op: Dict[str, Any]) -> str:
    """Validate the resolved decode provider without performing selection."""
    op_name = str(op.get("op", "") or "")
    if op_name not in _DECODE_ATTENTION_OPS:
        raise RuntimeError(
            f"HARD IR LOWERING FAULT: {op_name!r} is not a decode attention operation."
        )
    kernel_id = str(op.get("kernel", "") or "").strip()
    function = str(op.get("function", "") or "").strip()
    if not kernel_id or not function:
        raise RuntimeError(
            f"HARD IR LOWERING FAULT: {op_name} reached Lower 1 without an exact "
            "IR1 kernel and function. Resolve it from circuit requirements and kernel maps."
        )
    resolved = op.get("resolved_contract")
    if isinstance(resolved, dict):
        resolved_kernel = str(resolved.get("kernel_id", "") or "").strip()
        resolved_function = str(resolved.get("function", "") or "").strip()
        if not resolved_kernel or not resolved_function:
            raise RuntimeError(
                f"HARD IR LOWERING FAULT: {op_name} has an incomplete resolved contract."
            )
        if resolved_kernel != kernel_id:
            raise RuntimeError(
                f"HARD IR LOWERING FAULT: {op_name} IR1 kernel {kernel_id!r} "
                f"does not match resolved contract kernel {resolved_kernel!r}."
            )
        if resolved_function != function:
            raise RuntimeError(
                f"HARD IR LOWERING FAULT: {op_name} function {function!r} "
                f"does not match resolved contract function {resolved_function!r}."
            )
    return kernel_id

def _declared_provider_output_ports(
    ir_op: Dict[str, Any],
) -> Optional[set[str]]:
    """Return the circuit-declared provider output ports for one op.

    Validated interface joins are authoritative because they were resolved
    against the selected provider's canonical port table. Legacy circuits
    without a hardened interface fall back to explicit graph_slots. Returning
    None means the circuit never declared outputs, so the kernel map remains
    the only source of truth.
    """
    interface_validation = ir_op.get("interface_validation")
    if (
        isinstance(interface_validation, dict)
        and interface_validation.get("status") == "validated"
    ):
        return {str(name) for name in interface_validation.get("outputs", {})}
    graph_slots = ir_op.get("graph_slots")
    if isinstance(graph_slots, dict):
        graph_outputs = graph_slots.get("outputs")
        if isinstance(graph_outputs, dict) and graph_outputs:
            return {str(name) for name in graph_outputs}
    return None


def _kernel_output_is_null_bound(
    kernel_output: Dict[str, Any],
    declared_output_ports: Optional[set[str]],
) -> bool:
    """True when an optional provider output is intentionally left unbound."""
    if declared_output_ports is None:
        return False
    if str(kernel_output.get("consumption", "required") or "required") != "optional":
        return False
    output_name = kernel_output.get("name")
    return bool(output_name) and str(output_name) not in declared_output_ports


def generate_ir_lower_1(
    fused_ops: List[Dict],
    registry: Dict,
    manifest: Dict,
    mode: str
) -> List[Dict]:
    """
    IR Lower 1: Stitch kernel maps with IR1 ops.

    For each fused op:
      1. Load the kernel map (inputs, outputs, scratch)
      2. Map IR1 weights to kernel inputs
      3. Track activation flow between kernels

    This creates the buffer requirements that Memory Planner needs.

    Args:
        fused_ops: Fused IR1 ops from fusion pass
        registry: Kernel registry
        manifest: Model manifest
        mode: decode/prefill

    Returns:
        List of lowered ops with input/output/scratch specs
    """
    print(f"\n{'='*60}")
    print("IR LOWER 1 (Stitch kernel maps)")
    print(f"{'='*60}")

    config = manifest.get("config", {})
    logits_layout = _resolve_logits_layout(config, mode)
    template = manifest.get("template", {}) if isinstance(manifest.get("template"), dict) else {}
    template_kernels = template.get("kernels", {}) if isinstance(template.get("kernels"), dict) else {}
    template_contract = template.get("contract") if isinstance(template.get("contract"), dict) else {}
    attention_contract = template_contract.get("attention_contract") if isinstance(template_contract.get("attention_contract"), dict) else {}
    decode_cache_contract = attention_contract.get("decode_cache_contract") if isinstance(attention_contract.get("decode_cache_contract"), dict) else {}
    explicit_mla_decode_cache = str(decode_cache_contract.get("type", "") or "").strip().lower() == "mla"
    persistent_cross_kv_cache = bool(
        config.get("_template_uses_persistent_cross_kv_cache", False)
    )
    uses_kv_cache = bool(config.get("_template_uses_kv_cache", _template_uses_kv_cache(template, config)))
    has_logits = bool(config.get("_template_has_logits", _template_declares_logits(template, config)))

    # Build kernel map index by loading individual kernel map files
    # KERNEL_REGISTRY.json is only used for validation, not as source of truth
    kernel_maps_dir = V8_ROOT / "kernel_maps"
    registry_by_id = {
        str(kernel.get("id")): kernel
        for kernel in registry.get("kernels", [])
        if isinstance(kernel, dict) and kernel.get("id")
    }
    kernel_map_index = {}
    for kernel in registry.get("kernels", []):
        kernel_id = kernel["id"]
        # Try to load individual kernel map file first
        kernel_file = kernel_maps_dir / f"{kernel_id}.json"
        if kernel_file.exists():
            with open(kernel_file, 'r') as f:
                kernel_map_index[kernel_id] = json.load(f)
        else:
            # Fallback to registry entry if no individual file
            kernel_map_index[kernel_id] = kernel
    # Use module-level WEIGHT_TO_KERNEL_INPUT for name mapping

    lowered_ops = []

    # TODO(contract): Carry an explicit semantic model contract through lowering.
    # Current lower stages focus on op wiring + tensor binding. For robust new-model
    # bring-up (e.g. Nanbeige/Llama variants), propagate and validate:
    #   - tokenizer_contract (SP/BPE class, BOS/EOS policy, special IDs, stop IDs)
    #   - attention_contract (rope type/theta/scaling, qk_norm, kv layout policy)
    #   - block_contract (norm kind, residual order, MLP formula, activation, bias)
    #   - logits_contract (final norm/head semantics, clamp/scale policy)
    #   - quant_contract (per-op expected quant family and kernel class)
    # This is additive first, then promoted to strict/fail-fast once model gates stay green.

    # Track activation buffers for dataflow
    # The output of one kernel becomes the input of the next
    current_activation = "input_tokens"  # Start with input token IDs

    for idx, ir_op in enumerate(fused_ops):
        kernel_id = ir_op["kernel"]
        op_name = ir_op["op"]
        layer = ir_op["layer"]
        section = ir_op["section"]
        ir_weights = ir_op.get("weights", {})

        # Get kernel map
        kernel_map = kernel_map_index.get(kernel_id)
        if not kernel_map:
            kernel_file = kernel_maps_dir / f"{kernel_id}.json"
            if kernel_file.exists():
                with open(kernel_file, 'r') as f:
                    kernel_map = json.load(f)
                kernel_map_index[kernel_id] = kernel_map
        if not kernel_map:
            print(f"  Warning: Kernel '{kernel_id}' not in registry, skipping")
            continue
        _validated_call_constants(ir_op, kernel_map)

        # Build lowered op - preserve ALL weights from IR1
        # Also preserve op_id and dataflow for memory planner
        lowered_op = {
            "idx": idx,
            "op_id": ir_op.get("op_id", idx),  # Preserve original op_id for memory planner
            "kernel": kernel_id,
            "op": op_name,
            "layer": layer,
            "section": section,
            "function": kernel_map.get("impl", {}).get("function", kernel_id),
            "weights": ir_weights,  # Preserve all IR1 weights
            "inputs": {},  # Activation inputs only
            "outputs": {},
            "scratch": [],
            "params": ir_op.get("params", {}),
            "bias_for": ir_op.get("bias_for"),
            "dataflow": ir_op.get("dataflow", {}),  # Preserve dataflow for memory planner
        }
        if ir_op.get("template_op_id") is not None:
            lowered_op["template_op_id"] = str(ir_op["template_op_id"])
        if ir_op.get("instance") is not None:
            lowered_op["instance"] = int(ir_op["instance"])
        if ir_op.get("output_view") is not None:
            lowered_op["output_view"] = copy.deepcopy(ir_op["output_view"])
        codegen_capability = _validated_kernel_codegen_capability(kernel_id, kernel_map)
        if codegen_capability is not None:
            lowered_op["resolved_codegen_capability"] = codegen_capability
        if ir_op.get("required_contract") is not None:
            lowered_op["required_contract"] = copy.deepcopy(ir_op["required_contract"])
        if ir_op.get("interface_validation") is not None:
            lowered_op["interface_validation"] = copy.deepcopy(
                ir_op["interface_validation"]
            )
        if isinstance(ir_op.get("graph_slots"), dict):
            lowered_op["graph_slots"] = copy.deepcopy(ir_op["graph_slots"])
        for key in ("runtime_extent_contract", "produces_runtime_lengths",
                    "consumes_runtime_lengths", "runtime_scalar_bindings",
                    "returns_status"):
            if key in ir_op:
                lowered_op[key] = copy.deepcopy(ir_op[key])
        if ir_op.get("resolved_contract") is not None:
            lowered_op["resolved_contract"] = copy.deepcopy(ir_op["resolved_contract"])
            if lowered_op["resolved_contract"].get("kernel_id") != kernel_id:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: LoweredIR received kernel {kernel_id!r}, but GraphIR "
                    f"resolved {lowered_op['resolved_contract'].get('kernel_id')!r}. "
                    "Lowering must consume the resolved provider without reselection."
                )
        if ir_op.get("resolved_execution") is not None:
            lowered_op["resolved_execution"] = copy.deepcopy(ir_op["resolved_execution"])
            if lowered_op["resolved_execution"].get("kernel_id") != kernel_id:
                raise RuntimeError(
                    f"HARD CONTRACT FAULT: LoweredIR received kernel {kernel_id!r}, but GraphIR "
                    f"execution metadata names {lowered_op['resolved_execution'].get('kernel_id')!r}."
                )
        if ir_op.get("semantic_checkpoints") is not None:
            lowered_op["semantic_checkpoints"] = copy.deepcopy(ir_op["semantic_checkpoints"])
        if ir_op.get("_auto_inserted"):
            lowered_op["_auto_inserted"] = True

        # Special handling for residual_save/memcpy: compute _memcpy_bytes
        if op_name == "residual_save":
            embed_dim = manifest.get("config", {}).get("embed_dim", 896)
            seq_len = int(lowered_op["params"].get(
                "seq_len",
                1 if mode == "decode" else manifest.get("config", {}).get("context_length", 2048),
            ))
            lowered_op["params"]["_memcpy_bytes"] = embed_dim * seq_len * 4  # FP32 = 4 bytes
        # Map kernel input activations from kernel map
        # New format has 4 sections:
        #   - 'inputs': input activations from previous layer
        #   - 'weights': static model parameters (already handled above)
        #   - 'activations': intermediate scratch tensors
        #   - 'outputs': output activations to next layer
        kernel_inputs = kernel_map.get("inputs", [])

        # Build set of weight names from kernel map to filter out weight inputs
        # (handles legacy format where weights were mixed into 'inputs')
        kernel_weight_names = set()
        for kw in (kernel_map.get("weights") or []):
            if isinstance(kw, dict):
                kernel_weight_names.add(kw["name"])
        # Also check IR1 weights mapped to kernel input names
        for wkey in ir_weights.keys():
            kernel_weight_names.add(wkey)
            mapped_name = WEIGHT_TO_KERNEL_INPUT.get(wkey)
            if mapped_name:
                kernel_weight_names.add(mapped_name)

        for kernel_input in kernel_inputs:
            if not isinstance(kernel_input, dict):
                continue
            input_name = kernel_input.get("name")
            if not input_name:
                continue
            input_dtype = kernel_input.get("dtype", "fp32")
            input_shape = kernel_input.get("shape", [])

            # Skip if this is actually a weight parameter
            if input_name in kernel_weight_names:
                continue

            # Activation input (from previous kernel)
            lowered_op["inputs"][input_name] = {
                "type": "activation",
                "source": current_activation,
                "dtype": input_dtype,
                "shape": input_shape,
            }

        # Map kernel outputs. A provider may expose optional write ports that a
        # circuit intentionally leaves unbound (for example RWKV-7's v_gate or
        # RMSNorm's rstd). Those ports must stay NULL-bound instead of being
        # spliced onto an unrelated live activation buffer.
        declared_output_ports = _declared_provider_output_ports(ir_op)
        null_outputs: List[str] = []
        for kernel_output in (kernel_map.get("outputs") or []):
            if not isinstance(kernel_output, dict):
                continue
            output_name = kernel_output.get("name")
            if not output_name:
                continue
            if _kernel_output_is_null_bound(kernel_output, declared_output_ports):
                null_outputs.append(output_name)
                continue
            output_dtype = kernel_output.get("dtype", "fp32")
            output_shape = kernel_output.get("shape", [])

            # Create output buffer name
            output_buffer = f"buf_{idx}_{output_name}"

            lowered_op["outputs"][output_name] = {
                "type": "activation",
                "buffer": output_buffer,
                "dtype": output_dtype,
                "shape": output_shape,
            }

            # Update current activation for next kernel
            current_activation = output_buffer
        if null_outputs:
            lowered_op["null_outputs"] = null_outputs

        # Map only call-bound scratch buffers. Runtime-lifetime preparation
        # caches are owned by model initialization and must not be overlaid on
        # an operation's live activation/output arena.
        call_scratch_names = {
            str(param.get("source", "")).split(":", 1)[1]
            for param in (kernel_map.get("call_abi", {}).get("params", []) or [])
            if isinstance(param, dict)
            and str(param.get("source", "")).startswith(("scratch:", "scratch_size:", "scratch_elements:"))
        }
        for scratch in kernel_map.get("scratch", []):
            scratch_name = str(scratch.get("name", "") or "")
            if scratch.get("lifetime") == "model_runtime" and scratch_name not in call_scratch_names:
                continue
            lowered_scratch = copy.deepcopy(scratch)
            lowered_scratch.setdefault("name", f"scratch_{idx}")
            lowered_scratch.setdefault("size", "dynamic")
            lowered_scratch.setdefault("dtype", "fp32")
            lowered_scratch.setdefault("shape", [])
            lowered_op["scratch"].append(lowered_scratch)

        lowered_ops.append(lowered_op)

    # ═══════════════════════════════════════════════════════════════════════════
    # AUTOMATIC KV CACHE INSERTION (decode only)
    # ═══════════════════════════════════════════════════════════════════════════
    # Insert kv_cache_store ops after the last K/V-transforming op to store K,V
    # for subsequent decode. RoPE attention stores after rope_qk; no-RoPE
    # attention (for example Nemotron-H) stores after v_proj.
    # For decode, also update attention to use the decode kernel with KV cache.
    print(f"\n  [{mode.capitalize()} mode] Inserting KV cache operations...")
    final_ops = []
    kv_store_count = 0
    decode_attention_count = 0
    prefill_attention_kernel_by_layer = {
        int(candidate.get("layer", 0)): str(candidate.get("kernel", ""))
        for candidate in lowered_ops
        if candidate.get("op") in {"attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"}
    }
    prefill_out_kernel_by_layer = {
        int(candidate.get("layer", 0)): str(candidate.get("kernel", ""))
        for candidate in lowered_ops
        if candidate.get("op") in {"out_proj", "cross_out_proj"}
    }

    def _prefill_converter(
        producer: Dict[str, Any],
        *,
        producer_port: str,
        consumer_kernel: str,
        consumer_port: str,
        legacy_converter: str,
    ) -> Optional[str]:
        if not consumer_kernel:
            return legacy_converter
        producer_kernel = str(producer.get("kernel", ""))
        declared_producer_port = _single_kernel_port_name(
            registry, producer_kernel, "outputs"
        )
        managed, converter, physical_execution = _resolve_layout_edge(
            registry,
            producer_kernel=producer_kernel,
            producer_port=declared_producer_port or producer_port,
            consumer_kernel=consumer_kernel,
            consumer_port=consumer_port,
        )
        if managed and physical_execution is not None:
            producer["_resolved_physical_execution"] = physical_execution
        return converter if managed else legacy_converter

    def _prefill_attention_port(layer: int, semantic: str, fallback: str) -> str:
        consumer_kernel = prefill_attention_kernel_by_layer.get(int(layer), "")
        if not consumer_kernel:
            return fallback
        return _attention_input_port_name(registry, consumer_kernel, semantic)

    force_decode_attn_regular = str(os.environ.get("CK_V7_DECODE_ATTN_REGULAR", "")).strip().lower() in ("1", "true", "yes", "on")
    decode_kv_cache_dtype = str(config.get("decode_kv_cache_dtype", "fp32") or "fp32").strip().lower()
    decode_uses_fp16_kv = decode_kv_cache_dtype in {"fp16", "f16"}
    decode_uses_bf16_kv = decode_kv_cache_dtype in {"bf16", "bfloat16"}
    layer_kv_source_cfg = config.get("layer_kv_source") if isinstance(config.get("layer_kv_source"), list) else []
    decode_attention_layers = {
        int(op.get("layer", 0))
        for op in lowered_ops
        if str(op.get("op", "")) in {"attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"}
    }
    decode_rope_layers = {
        int(op.get("layer", 0))
        for op in lowered_ops
        if str(op.get("op", "")) in {"rope_qk", "rope_q", "mrope_qk"}
    }
    decode_qk_norm_layers = {
        int(op.get("layer", 0))
        for op in lowered_ops
        if str(op.get("op", "")) in {"qk_norm", "qk_norm_no_weight_scaled"}
    }
    decode_mla_layers = {
        int(op.get("layer", 0))
        for op in lowered_ops
        if str(op.get("op", "")) == "mla_attention"
    }
    decode_explicit_v_bias_layers = {
        int(op.get("layer", 0))
        for op in lowered_ops
        if str(op.get("op", "")) == "bias_add"
        and str(op.get("bias_for", "")) == "v_proj"
    }
    decode_v_projection_by_layer = {
        int(op.get("layer", 0)): op
        for op in lowered_ops
        if str(op.get("op", "")) == "v_proj"
    }

    def _kv_read_layer_for(layer: int) -> int:
        try:
            if 0 <= int(layer) < len(layer_kv_source_cfg):
                return int(layer_kv_source_cfg[int(layer)])
        except (TypeError, ValueError):
            pass
        return int(layer)

    def _layer_produces_kv(layer: int) -> bool:
        return _kv_read_layer_for(layer) == int(layer)

    def _bind_attention_cache_inputs(
        attention_op: Dict[str, Any],
        kv_read_layer: int,
    ) -> None:
        """Rebind the provider-declared K/V cache ports to their source layer.

        Most attention providers expose ``k_cache``/``v_cache`` while sparse
        attention providers may use the more explicit
        ``key_cache``/``value_cache`` names. Preserve whichever interface was
        stitched from the kernel map instead of appending legacy aliases that
        are absent from the provider call ABI.
        """
        inputs = attention_op.setdefault("inputs", {})
        key_port = "key_cache" if "key_cache" in inputs else "k_cache"
        value_port = "value_cache" if "value_cache" in inputs else "v_cache"
        inputs[key_port] = {
            "type": "kv_cache",
            "source": f"kv_cache_k_L{kv_read_layer}",
        }
        inputs[value_port] = {
            "type": "kv_cache",
            "source": f"kv_cache_v_L{kv_read_layer}",
        }
        for obsolete_port in ({"k", "k_cache", "key_cache"} - {key_port}):
            inputs.pop(obsolete_port, None)
        for obsolete_port in ({"v", "v_cache", "value_cache"} - {value_port}):
            inputs.pop(obsolete_port, None)

    def _make_decode_kv_store_op(anchor_op: Dict[str, Any]) -> Dict[str, Any]:
        layer = int(anchor_op["layer"])
        store_kernel = (
            "kv_cache_store_bf16" if decode_uses_bf16_kv
            else "kv_cache_store_f16" if decode_uses_fp16_kv
            else "kv_cache_store"
        )
        return {
            "idx": len(final_ops),  # Will be renumbered
            "kernel": store_kernel,
            "op": "kv_cache_store",
            "layer": layer,
            "section": anchor_op["section"],
            "function": store_kernel,
            "weights": {},
            "inputs": {
                "k": {"type": "scratch", "source": "k_scratch"},
                "v": {"type": "scratch", "source": "v_scratch"},
            },
            "outputs": {
                "kv_cache_k": {"type": "kv_cache", "buffer": f"kv_cache_k_L{layer}"},
                "kv_cache_v": {"type": "kv_cache", "buffer": f"kv_cache_v_L{layer}"},
            },
            "params": copy.deepcopy(anchor_op.get("params", {})),
            "scratch": [],
            "_auto_inserted": True,
        }

    def _make_decode_shared_q_kv_store_op(anchor_op: Dict[str, Any]) -> Dict[str, Any]:
        layer = int(anchor_op["layer"])
        return {
            "idx": len(final_ops),  # Will be renumbered
            "kernel": "kv_cache_store_shared_q",
            "op": "kv_cache_store_shared_q",
            "layer": layer,
            "section": anchor_op["section"],
            "function": "kv_cache_store_shared_q",
            "weights": {},
            "inputs": {
                "q": {"type": "scratch", "source": "q_scratch"},
            },
            "outputs": {
                "kv_cache_k": {"type": "kv_cache", "buffer": f"kv_cache_k_L{layer}"},
                "kv_cache_v": {"type": "kv_cache", "buffer": f"kv_cache_v_L{layer}"},
            },
            "params": copy.deepcopy(anchor_op.get("params", {})),
            "scratch": [],
            "_auto_inserted": True,
        }

    def _make_mla_kv_store_op(anchor_op: Dict[str, Any], *, batch: bool) -> Dict[str, Any]:
        layer = int(anchor_op["layer"])
        store_op = "mla_kv_cache_batch_store" if batch else "mla_kv_cache_store"
        provider_id = _require_circuit_kernel_mapping(
            template_kernels,
            store_op,
            circuit_name=str(template.get("name", "") or ""),
        )
        _validate_circuit_bound_provider(
            registry_by_id.get(provider_id),
            op=store_op,
            provider_id=provider_id,
            circuit_name=str(template.get("name", "") or ""),
            phase=mode,
        )
        kernel_map = kernel_map_index.get(provider_id)
        impl = kernel_map.get("impl") if isinstance(kernel_map.get("impl"), dict) else {}
        function = str(impl.get("function", "") or "").strip()
        if not function:
            raise RuntimeError(
                "HARD KERNEL RESOLUTION FAULT: "
                f"circuit-bound provider {provider_id!r} for {store_op} has no impl.function."
            )
        return {
            "idx": len(final_ops),  # Will be renumbered
            "kernel": provider_id,
            "op": store_op,
            "layer": layer,
            "section": anchor_op["section"],
            "function": function,
            "weights": {},
            "inputs": {
                "k": {"type": "scratch", "source": "k_scratch"},
                "v": {"type": "scratch", "source": "v_scratch"},
            },
            "outputs": {
                "kv_cache_k": {"type": "kv_cache", "buffer": f"kv_cache_k_L{layer}"},
                "kv_cache_v": {"type": "kv_cache", "buffer": f"kv_cache_v_L{layer}"},
            },
            "params": copy.deepcopy(anchor_op.get("params", {})),
            "scratch": [],
            "_auto_inserted": True,
        }

    mla_prefill_layers = {
        int(x.get("layer", 0))
        for x in lowered_ops
        if str(x.get("op", "")) in {"partial_rope_concat", "mla_attention", "kv_lora_decompress"}
    }

    for i, op in enumerate(lowered_ops):
        op_name = str(op.get("op", ""))
        if mode == "decode" and persistent_cross_kv_cache:
            if op_name in {"cross_k_proj", "cross_v_proj"}:
                continue
            if op_name == "bias_add" and str(op.get("bias_for", "")) in {
                "cross_k_proj",
                "cross_v_proj",
            }:
                continue
        final_ops.append(op)

        if mode == "decode" and uses_kv_cache:
            layer = int(op.get("layer", 0))
            should_store_after_rope = op_name in {"rope_qk", "mrope_qk"}
            should_store_after_q_rope = (
                op_name == "rope_q"
                and layer in decode_attention_layers
            )
            should_store_after_v = (
                op_name == "v_proj"
                and layer in decode_attention_layers
                and layer not in decode_rope_layers
                and layer not in decode_qk_norm_layers
                and layer not in decode_explicit_v_bias_layers
            )
            should_store_after_v_bias = (
                op_name == "bias_add"
                and str(op.get("bias_for", "")) == "v_proj"
                and layer in decode_attention_layers
                and layer not in decode_rope_layers
                and layer not in decode_qk_norm_layers
            )
            should_store_after_qk_norm = (
                op_name in {"qk_norm", "qk_norm_no_weight_scaled"}
                and layer in decode_attention_layers
                and layer not in decode_rope_layers
            )
            if should_store_after_rope or should_store_after_v or should_store_after_qk_norm:
                if _layer_produces_kv(layer):
                    final_ops.append(_make_decode_kv_store_op(op))
                    kv_store_count += 1
            elif should_store_after_v_bias:
                if _layer_produces_kv(layer):
                    final_ops.append(
                        _make_decode_kv_store_op(decode_v_projection_by_layer[layer])
                    )
                    kv_store_count += 1
            elif should_store_after_q_rope:
                if _layer_produces_kv(layer):
                    final_ops.append(_make_decode_shared_q_kv_store_op(op))
                    kv_store_count += 1
            elif explicit_mla_decode_cache and op_name == "partial_rope_concat" and layer in decode_mla_layers:
                final_ops.append(_make_mla_kv_store_op(op, batch=False))
                kv_store_count += 1

            # For decode mode, update attention ops to use decode kernel
            if explicit_mla_decode_cache and op["op"] == "mla_attention":
                _require_resolved_decode_attention_kernel(op)
                kv_read_layer = _kv_read_layer_for(int(op.get("layer", 0)))
                op["_kv_cache_read_layer"] = kv_read_layer
                _bind_attention_cache_inputs(op, kv_read_layer)
            elif op["op"] in _DECODE_ATTENTION_OPS:
                decode_kernel = _require_resolved_decode_attention_kernel(op)
                decode_attention_count += 1
                if force_decode_attn_regular:
                    raise RuntimeError(
                        "HARD CONTRACT FAULT: CK_V7_DECODE_ATTN_REGULAR cannot override "
                        f"authoritative IR1 kernel {decode_kernel!r}. Change the circuit or "
                        "kernel-map contract instead."
                    )
                kv_read_layer = _kv_read_layer_for(int(op.get("layer", 0)))
                op["_kv_cache_read_layer"] = kv_read_layer
                _bind_attention_cache_inputs(op, kv_read_layer)

            if op_name in ("cross_k_proj", "cross_v_proj"):
                is_key = op_name == "cross_k_proj"
                cross_buffer = "cross_k_cache" if is_key else "cross_v_cache"
                final_ops.append({
                    "idx": len(final_ops),
                    "kernel": "transpose_cross_kv_to_head_major",
                    "op": "transpose_cross_kv_to_head_major",
                    "layer": layer,
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": cross_buffer}},
                    "outputs": {"buf": {"type": "scratch", "buffer": cross_buffer}},
                    "scratch": [],
                    "_auto_inserted": True,
                    "_cross_kv_kind": "key" if is_key else "value",
                    "_cross_num_heads": int(config.get("num_heads", 0) or 0),
                    "_cross_encoder_tokens": int(config.get("encoder_memory_length", 0) or 0),
                    "_cross_encoder_tokens_runtime": bool(
                        config.get("dynamic_encoder_memory_length", False)
                    ),
                    "_cross_head_dim": int(config.get("head_dim", 0) or 0),
                })

        elif mode == "prefill":
            # Prefill layout bridges are a graph contract, not a decoder/KV-cache
            # special case. Keep the lowerer architecture-agnostic: if one op
            # emits token-major activations but the next declared kernel expects
            # head-major (or vice versa), insert an explicit bridge op here.
            #
            # Standard q/k/v GEMM projections write token-major [T, H*D] while
            # flash attention consumes head-major [H, T, D]. Packed split paths
            # that already emit head-major simply never trigger these bridges.
            if explicit_mla_decode_cache and op.get("op") == "partial_rope_concat" and int(op.get("layer", 0)) in mla_prefill_layers:
                final_ops.append(_make_mla_kv_store_op(op, batch=True))

            if op["op"] in ("q_proj", "split_q_gate"):
                layer = op["layer"]
                if int(layer) in mla_prefill_layers:
                    continue
                converter = _prefill_converter(
                    op,
                    producer_port="C",
                    consumer_kernel=prefill_attention_kernel_by_layer.get(int(layer), ""),
                    consumer_port=_prefill_attention_port(layer, "q", "q"),
                    legacy_converter="layout_convert_token_to_head_f32",
                )
                if converter is None:
                    continue
                transpose_q_op = {
                    "idx": len(final_ops),
                    "kernel": converter,
                    "op": "transpose_qkv_to_head_major",
                    "layer": layer,
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": "q_scratch"}},
                    "outputs": {"buf": {"type": "scratch", "buffer": "q_scratch"}},
                    "scratch": [],
                    "_auto_inserted": True,
                    "_qkv_type": "q",
                }
                final_ops.append(transpose_q_op)

            if op["op"] == "k_proj":
                layer = op["layer"]
                converter = _prefill_converter(
                    op,
                    producer_port="C",
                    consumer_kernel=prefill_attention_kernel_by_layer.get(int(layer), ""),
                    consumer_port=_prefill_attention_port(layer, "k", "k_cache"),
                    legacy_converter="layout_convert_token_to_head_f32",
                )
                if converter is None:
                    continue
                transpose_k_op = {
                    "idx": len(final_ops),
                    "kernel": converter,
                    "op": "transpose_kv_to_head_major",
                    "layer": layer,
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": "k_scratch"}},
                    "outputs": {"buf": {"type": "scratch", "buffer": "k_scratch"}},
                    "scratch": [],
                    "_auto_inserted": True,
                    "_is_k": True,
                }
                final_ops.append(transpose_k_op)

            if op["op"] == "v_proj":
                layer = op["layer"]
                converter = _prefill_converter(
                    op,
                    producer_port="C",
                    consumer_kernel=prefill_attention_kernel_by_layer.get(int(layer), ""),
                    consumer_port=_prefill_attention_port(layer, "v", "v_cache"),
                    legacy_converter="layout_convert_token_to_head_f32",
                )
                if converter is None:
                    continue
                transpose_v_op = {
                    "idx": len(final_ops),
                    "kernel": converter,
                    "op": "transpose_kv_to_head_major",
                    "layer": layer,
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": "v_scratch"}},
                    "outputs": {"buf": {"type": "scratch", "buffer": "v_scratch"}},
                    "scratch": [],
                    "_auto_inserted": True,
                    "_is_k": False,
                }
                final_ops.append(transpose_v_op)

            if op["op"] == "cross_q_proj":
                final_ops.append({
                    "idx": len(final_ops),
                    "kernel": "transpose_cross_q_to_head_major",
                    "op": "transpose_cross_q_to_head_major",
                    "layer": op["layer"],
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": "cross_q_scratch"}},
                    "outputs": {"buf": {"type": "scratch", "buffer": "cross_q_scratch"}},
                    "scratch": [],
                    "_auto_inserted": True,
                })

            if op["op"] in ("cross_k_proj", "cross_v_proj"):
                is_key = op["op"] == "cross_k_proj"
                cross_buffer = "cross_k_cache" if is_key else "cross_v_cache"
                final_ops.append({
                    "idx": len(final_ops),
                    "kernel": "transpose_cross_kv_to_head_major",
                    "op": "transpose_cross_kv_to_head_major",
                    "layer": op["layer"],
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": cross_buffer}},
                    "outputs": {"buf": {"type": "scratch", "buffer": cross_buffer}},
                    "scratch": [],
                    "_auto_inserted": True,
                    "_cross_kv_kind": "key" if is_key else "value",
                    "_cross_num_heads": int(config.get("num_heads", 0) or 0),
                    "_cross_encoder_tokens": int(config.get("encoder_memory_length", 0) or 0),
                    "_cross_head_dim": int(config.get("head_dim", 0) or 0),
                })

            if op["op"] == "cross_attn":
                final_ops.append({
                    "idx": len(final_ops),
                    "kernel": "transpose_cross_attn_out_to_token_major",
                    "op": "transpose_cross_attn_out_to_token_major",
                    "layer": op["layer"],
                    "section": op["section"],
                    "function": "transpose_inplace",
                    "weights": {},
                    "inputs": {"buf": {"type": "scratch", "source": "cross_attn_scratch"}},
                    "outputs": {"buf": {"type": "scratch", "buffer": "cross_attn_scratch"}},
                    "scratch": [],
                    "_auto_inserted": True,
                })

            # Flash attention writes head-major [H, T, D], but the unfused
            # projection/residual path consumes token-major [T, H*D]. Emit the
            # bridge for all prefill graphs, regardless of whether a KV cache
            # also exists.
            if op["op"] in ("attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention"):
                layer = op["layer"]
                output_converter = _prefill_converter(
                    op,
                    producer_port="out",
                    consumer_kernel=prefill_out_kernel_by_layer.get(int(layer), ""),
                    consumer_port="A",
                    legacy_converter="layout_convert_head_to_token_f32",
                )
                required_contract = op.get("required_contract") if isinstance(op.get("required_contract"), dict) else {}
                prefill_batching = str(required_contract.get("execution.prefill_batching", "") or "")
                append_before_attention = prefill_batching in {
                    "batch_append",
                    "segmented_append",
                    "unified_mixed",
                }
                if append_before_attention and not uses_kv_cache:
                    raise RuntimeError(
                        "HARD CONTRACT FAULT: append-style attention requires a persistent KV cache. "
                        "Fix the circuit cache contract; do not fall back to full-sequence prefill."
                    )
                kv_batch_copy_op = None
                layer_produces_kv = _layer_produces_kv(int(layer))
                if uses_kv_cache and layer_produces_kv:
                    shared_q_prefill = op["op"] in ("attn_shared_kv", "attn_sliding_shared_kv")
                    copy_src = "q_scratch" if shared_q_prefill else "k_scratch"
                    batch_store_kernel = (
                        "kv_cache_store_batch_bf16" if decode_uses_bf16_kv
                        else "kv_cache_store_batch_f16" if decode_uses_fp16_kv
                        else "kv_cache_store_batch_f32"
                    )
                    kv_batch_copy_op = {
                        "idx": len(final_ops),
                        "kernel": batch_store_kernel,
                        "op": batch_store_kernel,
                        "layer": layer,
                        "section": op["section"],
                        "function": batch_store_kernel,
                        "weights": {},
                        "inputs": {
                            "k_src": {"type": "scratch", "source": copy_src},
                            "v_src": {"type": "scratch", "source": "q_scratch" if shared_q_prefill else "v_scratch"},
                        },
                        "outputs": {
                            "k_dst": {"type": "kv_cache", "buffer": f"kv_cache_k_L{layer}"},
                            "v_dst": {"type": "kv_cache", "buffer": f"kv_cache_v_L{layer}"},
                        },
                        "scratch": [],
                        "params": {
                            "num_kv_heads": int(config.get("num_kv_heads", 1)),
                            "head_dim": int(config.get("head_dim", 1)),
                            "seq_len": int(config.get("context_length", config.get("context_len", 1))),
                        },
                        "_auto_inserted": True,
                        "_cache_append": append_before_attention,
                    }
                    apply_layer_attention_dims(
                        "kv_cache_store",
                        kv_batch_copy_op["params"],
                        int(layer),
                        config,
                    )
                if uses_kv_cache:
                    kv_read_layer = _kv_read_layer_for(int(layer))
                    op["_kv_cache_read_layer"] = kv_read_layer
                    _bind_attention_cache_inputs(op, kv_read_layer)
                selected_attention_id = prefill_attention_kernel_by_layer.get(int(layer))
                selected_attention = (
                    _kernel_map_by_id(registry, selected_attention_id)
                    if selected_attention_id else {}
                )
                in_place_history = selected_attention.get("prior_cache_binding")
                if in_place_history is not None and (
                    not append_before_attention or not uses_kv_cache
                    or not _prefill_kv_owner_store_precedes_attention(
                        int(layer), kv_read_layer, in_place_history.get("store_kernel"),
                        kv_batch_copy_op, final_ops[:-1],
                    )
                ):
                    raise RuntimeError(
                        "HARD PHYSICAL CONTRACT FAULT: in-place prior-cache attention "
                        "requires a current-token KV store from the owning layer before attention.")
                if append_before_attention:
                    # Append providers consume current K/V through the persistent
                    # cache. Commit the current token block before invoking them.
                    if kv_batch_copy_op is not None:
                        final_ops.insert(len(final_ops) - 1, kv_batch_copy_op)
                        kv_store_count += 1
                if output_converter is not None:
                    transpose_attn_out_op = {
                        "idx": len(final_ops),
                        "kernel": output_converter,
                        "op": "transpose_attn_out_to_token_major",
                        "layer": layer,
                        "section": op["section"],
                        "function": "transpose_inplace",
                        "weights": {},
                        "inputs": {"buf": {"type": "scratch", "source": "attn_scratch"}},
                        "outputs": {"buf": {"type": "scratch", "buffer": "attn_scratch"}},
                        "scratch": [],
                        "_auto_inserted": True,
                    }
                    final_ops.append(transpose_attn_out_op)
                if kv_batch_copy_op is not None and not append_before_attention:
                    final_ops.append(kv_batch_copy_op)
                    kv_store_count += 1

    # ═══════════════════════════════════════════════════════════════════════════
    # AUTOMATIC LOGITS COPY FOR PREFILL
    # ═══════════════════════════════════════════════════════════════════════════
    # In prefill mode, logits are computed for ALL tokens as [num_tokens, vocab_size].
    # But ck_model_forward() expects logits at position 0 (for the LAST token).
    # Insert a copy_last_logits op to copy logits[(n-1)*V : n*V] to logits[0:V].
    copy_last_logits_inserted = False
    if mode == "prefill" and has_logits and logits_layout != "last":
        # Insert copy_last_logits at the very end
        copy_last_logits_op = {
            "idx": len(final_ops),
            "kernel": "copy_last_logits",
            "op": "copy_last_logits",
            "layer": -1,
            "section": "footer",
            "function": "memmove",  # Use memmove for safety (overlapping memory)
            "weights": {},
            "inputs": {
                "src": {"type": "activation", "source": "logits", "offset": "(num_tokens - 1) * vocab_size"},
            },
            "outputs": {
                "dst": {"type": "activation", "buffer": "logits"},
            },
            "scratch": [],
            "_auto_inserted": True,
            "params": {
                "_copy_size": "vocab_size * sizeof(float)",
            },
        }
        final_ops.append(copy_last_logits_op)
        copy_last_logits_inserted = True
        print(f"  Inserted copy_last_logits op for prefill mode")

    # Renumber ops and normalize derived params for auto-inserted kernels.
    # TODO(contract): centralize required-arg derivation/validation for all ops
    # and fail in lower stage if any
    # required call arg is missing/invalid.
    for i, op in enumerate(final_ops):
        op["idx"] = i
    lowered_ops = final_ops
    print(f"  Inserted {kv_store_count} kv_cache_store operations")
    if not uses_kv_cache:
        print("  KV cache insertion skipped: template declares no persistent KV cache")
    if mode == "decode" and uses_kv_cache:
        print(
            f"  Validated {decode_attention_count} authoritative IR1 decode "
            "attention kernels and wired KV-cache inputs"
        )

    # Summary
    total_weight_refs = sum(len(op.get("weights", {})) for op in lowered_ops)
    total_activations = sum(len(op.get("inputs", {})) for op in lowered_ops)

    print(f"\n✓ IR Lower 1 complete:")
    print(f"  Lowered ops: {len(lowered_ops)}")
    print(f"  Weight references: {total_weight_refs}")
    print(f"  Activation inputs: {total_activations}")

    return lowered_ops
