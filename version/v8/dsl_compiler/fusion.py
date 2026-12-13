"""Kernel fusion and bias insertion."""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from .configuration import (
    BuildDiagnosticError,
    V8_ROOT,
    _entry_offset,
    _entry_size,
)
from .circuits import compute_matmul_dims
from .graph_ir import (
    _ATTENTION_PROJECTION_PORTS,
    _attention_projection_shape,
)


def apply_fusion_pass(ir1_ops: List[Dict], registry: Dict, mode: str, no_fusion: bool = False) -> tuple[List[Dict], Dict]:
    """
    Apply fusion pass to combine consecutive kernels where fused versions exist.

    Args:
        ir1_ops: List of IR1 ops (each is {kernel, op, section, layer, weights})
        registry: Kernel registry
        mode: Execution mode (decode/prefill)
        no_fusion: If True, skip fusion and return original ops

    Returns:
        (fused_ops, fusion_stats) - New op list after fusion and statistics

    Fusion strategy:
        1. Scan registry for kernels with "fuses" field
        2. Match consecutive kernel sequences
        3. Replace with fused kernel, merge weights
        4. Track fusion statistics
    """
    print(f"\n{'='*60}")
    print("FUSION PASS")
    print(f"{'='*60}")

    # Check for fusion disable flag (parameter only)
    if no_fusion:
        print("  ⚠️ Fusion DISABLED (--no-fusion)")
        return ir1_ops, {"total_fusions": 0, "kernels_removed": 0, "fusions_applied": [], "disabled": True}

    # Build fusion patterns from registry
    fusion_patterns = []
    for kernel in registry["kernels"]:
        if "fuses" not in kernel:
            continue

        # Check if this fused kernel matches the mode
        # NOTE: Allow prefill fused kernels in decode mode (v7 baseline parity)
        # The fused prefill kernels work for tokens=1 (decode) and are more accurate
        # because they handle quantization internally.
        variant = kernel.get("variant", "")
        # Don't skip prefill kernels in decode mode - they work with tokens=1
        # if mode == "decode" and "prefill" in variant and "decode" not in variant:
        #     continue
        if mode == "prefill" and "decode" in variant and "prefill" not in variant:
            continue

        pattern = {
            "fused_kernel": kernel["id"],
            "fused_op": kernel.get("op", ""),
            "sequence": kernel.get("fuses", []),
            "variant": variant,
        }
        fusion_patterns.append(pattern)

    print(f"\nFound {len(fusion_patterns)} fusion patterns in registry for {mode} mode")

    # Apply fusion patterns
    fused_ops = [op.copy() for op in ir1_ops]  # Deep copy to avoid mutation
    for op in fused_ops:
        op["weights"] = op.get("weights", {}).copy()

    fusion_stats = {
        "total_fusions": 0,
        "kernels_removed": 0,
        "fusions_applied": [],
    }

    # Sort patterns by sequence length (longest first) for greedy matching
    fusion_patterns.sort(key=lambda p: -len(p["sequence"]))

    changed = True
    while changed:
        changed = False
        for pattern in fusion_patterns:
            sequence = pattern["sequence"]
            seq_len = len(sequence)

            # Scan for matching sequences
            i = 0
            while i <= len(fused_ops) - seq_len:
                # Check if sequence matches (compare kernel/function IDs)
                match = True
                for j in range(seq_len):
                    # Use "function" field if "kernel" not present
                    op_kernel = fused_ops[i + j].get("kernel") or fused_ops[i + j].get("function", "")
                    if op_kernel != sequence[j]:
                        match = False
                        break

                if match:
                    # Safety: if the first op is a quantize op, check it has
                    # exactly 1 consumer. Shared quantize ops (e.g. quantize_input_0
                    # feeding q/k/v projections) must NOT be fused.
                    first_op = fused_ops[i]
                    first_kernel = first_op.get("kernel", "")
                    if first_kernel.startswith("quantize_row_"):
                        first_op_id = first_op.get("op_id")
                        if first_op_id is not None:
                            consumer_count = sum(
                                1 for op in fused_ops
                                if any(
                                    inp.get("from_op") == first_op_id
                                    for inp in op.get("dataflow", {}).get("inputs", {}).values()
                                )
                            )
                            if consumer_count > 1:
                                print(f"\n  Skipping fusion at position {i}: "
                                      f"{first_kernel} (op_id={first_op_id}) has "
                                      f"{consumer_count} consumers")
                                i += 1
                                continue

                    # Found a match - replace with fused kernel
                    fused_id = pattern["fused_kernel"]
                    removed_ops = fused_ops[i:i+seq_len]
                    removed_kernels = [op.get("kernel") or op.get("function", "?") for op in removed_ops]

                    governed = [op for op in removed_ops if op.get("resolved_contract")]
                    if governed:
                        governed_names = [op.get("op") for op in governed]
                        raise RuntimeError(
                            "HARD CONTRACT FAULT: fusion attempted to replace contract-bearing "
                            f"GraphIR operations {governed_names} with {fused_id!r}. "
                            "Declare and resolve a compatible fused-kernel contract before enabling "
                            "this fusion; do not silently discard the resolved provider."
                        )

                    print(f"\n  Fusion opportunity at position {i}:")
                    print(f"    Replacing: {' + '.join(removed_kernels)}")
                    print(f"    With:      {fused_id}")

                    # Merge weights from all fused ops
                    merged_weights = {}
                    for op in removed_ops:
                        merged_weights.update(op.get("weights", {}))

                    # Build correct dataflow for fused op:
                    # - Input: first op's input (FP32 from rmsnorm, renamed to "x")
                    # - Output: last op's output
                    first_dataflow = removed_ops[0].get("dataflow", {})
                    last_dataflow = removed_ops[-1].get("dataflow", {})
                    # Find the "primary" op (gemv) for op name and instance
                    middle_op = removed_ops[1] if seq_len >= 3 else removed_ops[0]

                    fused_dataflow = {}
                    if first_dataflow.get("inputs"):
                        # Rename first op's input key to "x" for fused kernel
                        first_inputs = first_dataflow["inputs"]
                        # Get the first (and typically only) input
                        first_input_key = next(iter(first_inputs))
                        first_input_val = first_inputs[first_input_key]
                        fused_dataflow["inputs"] = {
                            "x": {**first_input_val, "dtype": "fp32"}
                        }
                    if last_dataflow.get("outputs"):
                        fused_dataflow["outputs"] = last_dataflow["outputs"]

                    # Create fused op preserving the primary op's identity
                    fused_op = {
                        "kernel": fused_id,
                        "op": middle_op.get("op", "fused"),
                        "section": removed_ops[0]["section"],
                        "layer": removed_ops[0]["layer"],
                        "instance": middle_op.get("instance", 0),
                        "weights": merged_weights,
                        "fused_from": removed_kernels,
                    }
                    if fused_dataflow:
                        fused_op["dataflow"] = fused_dataflow

                    # Replace sequence with fused op
                    fused_ops[i:i+seq_len] = [fused_op]

                    # Record fusion
                    fusion_stats["fusions_applied"].append({
                        "position": i,
                        "pattern": pattern["fused_op"],
                        "fused_kernel": fused_id,
                        "replaced": removed_kernels,
                    })
                    fusion_stats["total_fusions"] += 1
                    fusion_stats["kernels_removed"] += seq_len - 1

                    changed = True
                    break  # Restart scan after modification

                i += 1

            if changed:
                break  # Restart with new fusion_patterns iteration

    print(f"\n✓ Fusion complete:")
    print(f"  Total fusions: {fusion_stats['total_fusions']}")
    print(f"  Kernels removed: {fusion_stats['kernels_removed']}")
    print(f"  Final kernel count: {len(fused_ops)} (was {len(ir1_ops)})")

    return fused_ops, fusion_stats


def insert_bias_add_ops(
    ir_ops: List[Dict],
    registry: Dict,
    manifest: Dict,
    mode: str,
    manifest_path: Optional[Path] = None,
) -> List[Dict]:
    """
    Insert explicit bias_add ops after projections when kernels do not apply bias.

    This keeps biases visible in the lowered IR and avoids hiding them in codegen.
    """
    has_bias_add = any(k.get("id") == "bias_add" for k in registry.get("kernels", []))
    kernel_maps_dir = V8_ROOT / "kernel_maps"
    kernel_map_cache: Dict[str, Dict] = {}
    entry_by_name: Dict[str, Dict[str, Any]] = {
        e.get("name"): e for e in (manifest.get("entries", []) or []) if e.get("name")
    }
    bias_zero_cache: Dict[str, bool] = {}
    bump_path: Optional[Path] = None
    if manifest_path:
        candidate = manifest_path.parent / "weights.bump"
        if candidate.exists():
            bump_path = candidate

    def load_kernel_map(kernel_id: str) -> Optional[Dict]:
        if kernel_id in kernel_map_cache:
            return kernel_map_cache[kernel_id]
        kernel_file = kernel_maps_dir / f"{kernel_id}.json"
        if kernel_file.exists():
            with open(kernel_file, "r") as f:
                kernel_map_cache[kernel_id] = json.load(f)
                return kernel_map_cache[kernel_id]
        # fallback to registry entry
        for k in registry.get("kernels", []):
            if k.get("id") == kernel_id:
                kernel_map_cache[kernel_id] = k
                return k
        kernel_map_cache[kernel_id] = {}
        return {}

    def kernel_supports_bias(kernel_id: str) -> bool:
        km = load_kernel_map(kernel_id)
        bias_inputs = {"bias", "bq", "bk", "bv", "bo", "b1", "b2"}
        for inp in km.get("inputs", []):
            name = inp.get("name", "")
            if name in bias_inputs or "bias" in name:
                return True
        for w in km.get("weights", []):
            name = w.get("name", "")
            if name == "bias" or name.startswith("b") or "bias" in name:
                return True
        return False

    def is_zero_bias_tensor(weight_name: str) -> bool:
        """
        Return True if a bias tensor is all zeros in weights.bump.
        Falls back to False on missing metadata/files.
        """
        if weight_name in bias_zero_cache:
            return bias_zero_cache[weight_name]
        if bump_path is None:
            bias_zero_cache[weight_name] = False
            return False
        entry = entry_by_name.get(weight_name)
        if not entry:
            bias_zero_cache[weight_name] = False
            return False
        dtype = str(entry.get("dtype", "")).lower()
        if dtype not in ("fp32", "f32", "float32"):
            bias_zero_cache[weight_name] = False
            return False
        size = _entry_size(entry)
        file_offset = _entry_offset(entry)
        if size <= 0 or file_offset is None:
            bias_zero_cache[weight_name] = False
            return False

        try:
            with open(bump_path, "rb") as f:
                f.seek(int(file_offset))
                remaining = size
                zero = True
                while remaining > 0:
                    chunk = f.read(min(remaining, 16384))
                    if not chunk:
                        break
                    # Fast path: any non-zero byte means tensor has non-zero values.
                    if any(b != 0 for b in chunk):
                        zero = False
                        break
                    remaining -= len(chunk)
                if remaining > 0:
                    zero = False
            bias_zero_cache[weight_name] = zero
            return zero
        except Exception:
            bias_zero_cache[weight_name] = False
            return False

    bias_key_by_op = {
        "qkv_packed_proj": "bqkv",
        "q_proj": "bq",
        "cross_q_proj": "cross_bq",
        "q_gate_proj": "bq",
        "k_proj": "bk",
        "v_proj": "bv",
        "cross_k_proj": "cross_bk",
        "cross_v_proj": "cross_bv",
        "out_proj": "bo",
        "cross_out_proj": "cross_bo",
        "mlp_gate_up": "b1",
        "mlp_up": "b1",
        "mlp_down": "b2",
        "projector_fc1": "mm0_b",
        "projector_fc2": "mm1_b",
    }

    config = manifest.get("config", {})
    out: List[Dict] = []
    inserted = 0
    skipped_zero = 0

    for op in ir_ops:
        out.append(op)
        op_type = op.get("op", "")
        bias_key = bias_key_by_op.get(op_type)
        if not bias_key:
            continue
        if bias_key not in op.get("weights", {}):
            continue
        bias_weight_ref = op["weights"].get(bias_key)
        bias_weight_name = None
        if isinstance(bias_weight_ref, str):
            bias_weight_name = bias_weight_ref
        elif isinstance(bias_weight_ref, dict):
            bias_weight_name = bias_weight_ref.get("name")
        if isinstance(bias_weight_name, str) and is_zero_bias_tensor(bias_weight_name):
            skipped_zero += 1
            continue

        # Prefill GEMM kernels bind optional bias directly, but decode lowering
        # rewrites token-row projections to GEMV kernels that do not take bias.
        # Keep those biases explicit so specialization cannot drop them.
        # Cross K/V still project the full encoder-memory matrix during decode;
        # their GEMM provider must retain bias so every encoder row receives it
        # before the token-major result is transposed to head-major storage.
        decode_needs_explicit_bias = mode == "decode" and op_type in {
            "q_proj",
            "cross_q_proj",
            "q_gate_proj",
            "k_proj",
            "v_proj",
            "out_proj",
            "cross_out_proj",
            "mlp_gate_up",
            "mlp_up",
            "mlp_down",
        }
        if kernel_supports_bias(op.get("kernel", "")) and not decode_needs_explicit_bias:
            continue

        if not has_bias_add:
            raise RuntimeError(
                f"HARD BIAS CONTRACT FAULT: layer={op.get('layer')} op={op_type} "
                f"requires bias_add for {bias_weight_name}, missing from kernel registry"
            )
        # The explicit bias node becomes the sole owner of this weight. Remove
        # it from the projection so providers that can fuse bias receive NULL
        # instead of applying the same tensor before bias_add applies it again.
        op["weights"].pop(bias_key, None)
        op["bias_application"] = "explicit_following_op"
        out_dim, _ = compute_matmul_dims(op_type, config)
        if op_type in _ATTENTION_PROJECTION_PORTS and config.get("head_dim") and config.get("embed_dim"):
            out_dim, _ = _attention_projection_shape(op, config)
        bias_op = {
            "kernel": "bias_add",
            "op": "bias_add",
            "layer": op.get("layer", -1),
            "section": op.get("section", ""),
            "weights": {bias_key: bias_weight_ref},
            "params": {},
            "bias_for": op_type,
            "_auto_inserted": True,
        }
        if out_dim is not None:
            bias_op["params"]["_output_dim"] = out_dim
        out.append(bias_op)
        inserted += 1

    # Each tagged bias_add must immediately follow the projection that relinquished
    # its bias binding. This also rejects a second add without confusing tied
    # tensors legitimately consumed by another layer.
    for index, add in enumerate(out):
        target = add.get("bias_for")
        if add.get("op") != "bias_add" or target not in _ATTENTION_PROJECTION_PORTS:
            continue
        projection = out[index - 1] if index else {}
        bias_port = _ATTENTION_PROJECTION_PORTS[target][1]
        if (projection.get("op") != target or projection.get("layer") != add.get("layer")
                or bias_port in projection.get("weights", {}) or not add.get("weights", {}).get(bias_port)):
            raise BuildDiagnosticError(
                f"HARD ATTENTION BIAS FAULT: layer={add.get('layer')} phase={mode} op={target} port={bias_port}",
                code="CKE-V8-ATTENTION-BIAS-OWNER", stage="bias_lowering",
                summary="Explicit attention projection bias has no unique adjacent owner",
                location={"layer": add.get("layer"), "operation": target, "phase": mode, "port": bias_port,
                          "tensor": add.get("weights", {}).get(bias_port)},
                remediation="Bind the bias once to the projection or its explicit bias_add.",
            )

    if inserted:
        print(f"  Inserted {inserted} bias_add ops (mode={mode})")
    if skipped_zero:
        print(f"  Skipped {skipped_zero} zero bias_add ops (mode={mode})")

    return out
