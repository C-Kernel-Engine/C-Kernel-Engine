"""Plan activation and weight memory layouts."""

from pathlib import Path
from typing import List, Dict, Optional
from template_operation_normalization_v8 import _extract_template_ops

from .configuration import (
    _dtype_size_bytes,
    _entry_offset,
    _entry_size,
    _ignored_manifest_weights,
    _is_vision_mrope_operation,
    _recurrent_state_shape,
    _resolve_kv_cache_dtype,
    _template_activation_bindings,
)
from .activations import (
    _align_up,
    _audio_activation_specs,
    _encoder_decoder_activation_specs,
    _layer_output_width_for_transpose,
    _logits_seq_for_layout,
    _materialize_compact_kv_layout,
    _resolve_logits_layout,
    _resolve_prefill_extent,
    _sanitize_macro,
    _template_activation_buffer_specs,
    build_activation_specs,
)
from .kernel_maps import (
    TEMPLATE_OP_WEIGHTS,
    WEIGHT_PATTERNS,
)
from .circuits import (
    _build_block_branch_plan,
    _collect_body_ops_for_validation,
    _normalize_block_footer_items,
    _required_kernel_call_arena_bytes,
    _resolve_body_ops_for_layer,
)


# ═══════════════════════════════════════════════════════════════════════════
# STAGE 4: MEMORY PLANNER (with aggressive validation)
# ═══════════════════════════════════════════════════════════════════════════

def generate_memory_layout(
    ir_lower_1_ops: List[Dict],
    manifest: Dict,
    registry: Dict,
    mode: str,
    context_len: int = None
) -> Dict:
    """
    Generate memory layout with AGGRESSIVE VALIDATION.

    Args:
        ir_lower_1_ops: List of IR Lower 1 ops (each is {kernel, op, section, layer,
                        inputs, outputs, scratch}). Inputs have type='weight' or
                        type='activation'.

    This function is a VALIDATION GATE:
    - HARD FAULT if any manifest weight is unused
    - HARD FAULT if any required weight is missing

    Steps:
    1. Build weight index from manifest entries (actual sizes)
    2. Extract weight usage from IR Lower 1 inputs (type='weight')
    3. Validate 100% weight coverage
    4. Plan activation buffers from IR Lower 1 outputs
    5. Return complete layout

    Returns:
        Layout dict with memory allocation plan and validation status

    Raises:
        RuntimeError: If validation fails (unused or missing weights)
    """
    print(f"\n{'='*60}")
    print("MEMORY PLANNER (with validation)")
    print(f"{'='*60}")

    config = manifest.get("config", {})
    entries = manifest.get("entries", [])
    template = manifest.get("template", {})
    num_layers = config.get("num_layers", 24)

    # ═══════════════════════════════════════════════════════════
    # STEP 1: Build weight index from manifest entries
    # ═══════════════════════════════════════════════════════════

    if "entries" not in manifest or (
        not entries and any(op.get("weights") for op in ir_lower_1_ops)
    ):
        raise RuntimeError(
            "HARD FAULT: Manifest has no entries for required weights!\n"
            "  Weighted operations require weight tensor entries.\n"
            "  Re-run converter with --bump-version=5"
        )

    all_weights = {}  # name -> {dtype, size, offset, ...}
    total_weight_size = 0

    # First pass: collect all entries and find min file_offset/offset (weights base)
    min_file_offset = None
    for entry in entries:
        fo = _entry_offset(entry)
        if min_file_offset is None or fo < min_file_offset:
            min_file_offset = fo

    weights_base_offset = min_file_offset or 0

    for entry in entries:
        name = entry["name"]
        size = _entry_size(entry)
        file_offset = _entry_offset(entry)

        # Compute relative offset from weights base
        relative_offset = file_offset - weights_base_offset

        all_weights[name] = {
            "name": name,
            "dtype": entry.get("dtype", "unknown"),
            "size": size,
            "file_offset": file_offset,
            "relative_offset": relative_offset,  # Offset relative to weights_base_offset
        }
        total_weight_size = max(total_weight_size, relative_offset + size)

    print(f"\n📦 Manifest weights:")
    print(f"  Total entries: {len(all_weights)}")
    print(f"  Weights base offset in file: {weights_base_offset}")
    print(f"  Total size: {total_weight_size / 1024 / 1024:.1f} MB")

    # ═══════════════════════════════════════════════════════════
    # STEP 2: Determine which weights SHOULD be used by template
    # ═══════════════════════════════════════════════════════════

    # Get template ops from template
    block_name = template.get("sequence", ["decoder"])[0]
    block = template.get("block_types", {}).get(block_name, {})

    header_ops = _extract_template_ops(block.get("header", []), config=config)
    body_def = block.get("body", {})
    body_ops = _collect_body_ops_for_validation(body_def, config)
    footer_ops = [item["op"] for item in _normalize_block_footer_items(block, config)]
    branch_plan = _build_block_branch_plan(block, config)

    print(f"\n📋 Template structure:")
    print(f"  Header ops: {header_ops}")
    print(f"  Body ops: {body_ops}")
    print(f"  Footer ops: {footer_ops}")

    # Calculate expected weights based on template
    expected_weights = set()
    weight_to_op = {}  # Track which op uses each weight

    # Header weights (run once)
    for op in header_ops:
        weight_refs = TEMPLATE_OP_WEIGHTS.get(op, [])
        for ref in weight_refs:
            patterns = WEIGHT_PATTERNS.get(ref, [ref])
            for pattern in patterns:
                weight_name = pattern  # Header weights don't have layer index
                if weight_name in all_weights:
                    expected_weights.add(weight_name)
                    weight_to_op[weight_name] = f"header:{op}"

    # Body weights (run per layer)
    for layer_idx in range(num_layers):
        layer_body_ops = _resolve_body_ops_for_layer(body_def, config, layer_idx) if isinstance(body_def, dict) else body_ops
        for op in layer_body_ops:
            weight_refs = TEMPLATE_OP_WEIGHTS.get(op, [])
            for ref in weight_refs:
                patterns = WEIGHT_PATTERNS.get(ref, [ref])
                for pattern in patterns:
                    weight_name = pattern.replace("{L}", str(layer_idx))
                    if weight_name in all_weights:
                        expected_weights.add(weight_name)
                        weight_to_op[weight_name] = f"layer.{layer_idx}:{op}"

    # Branch producer weights (run for selected layers only)
    for branch in branch_plan:
        branch_name = str(branch.get("name", "") or "")
        for layer_idx in branch.get("layers", []):
            for producer_item in branch.get("producer_items", []):
                if not isinstance(producer_item, dict):
                    continue
                op = str(producer_item.get("op", "") or "").strip()
                if not op:
                    continue
                explicit_refs = producer_item.get("weight_refs") if isinstance(producer_item.get("weight_refs"), dict) else {}
                if explicit_refs:
                    refs = explicit_refs.items()
                    for ref_name, pattern in refs:
                        if not isinstance(pattern, str):
                            continue
                        weight_name = pattern.replace("{L}", str(int(layer_idx)))
                        if weight_name in all_weights:
                            expected_weights.add(weight_name)
                            weight_to_op[weight_name] = f"branch:{branch_name}:{layer_idx}:{op}:{ref_name}"
                    continue
                for ref in TEMPLATE_OP_WEIGHTS.get(op, []):
                    patterns = WEIGHT_PATTERNS.get(ref, [ref])
                    for pattern in patterns:
                        weight_name = str(pattern).replace("{L}", str(int(layer_idx)))
                        if weight_name in all_weights:
                            expected_weights.add(weight_name)
                            weight_to_op[weight_name] = f"branch:{branch_name}:{layer_idx}:{op}"

    # Footer weights (run once)
    for op in footer_ops:
        weight_refs = TEMPLATE_OP_WEIGHTS.get(op, [])
        for ref in weight_refs:
            patterns = WEIGHT_PATTERNS.get(ref, [ref])
            for pattern in patterns:
                weight_name = pattern
                if weight_name in all_weights:
                    expected_weights.add(weight_name)
                    weight_to_op[weight_name] = f"footer:{op}"

    # ═══════════════════════════════════════════════════════════
    # STEP 3: Extract weights from IR Lower 1 weights field
    # ═══════════════════════════════════════════════════════════

    # IR Lower 1 ops preserve the original IR1 weights field
    ir1_used_weights = set()

    for ir_op in ir_lower_1_ops:
        weights = ir_op.get("weights", {})
        for wkey, winfo in weights.items():
            if isinstance(winfo, dict) and "name" in winfo:
                ir1_used_weights.add(winfo["name"])

    phase_cached_weights: set[str] = set()
    if mode == "decode" and bool(
        config.get("_template_uses_persistent_cross_kv_cache", False)
    ):
        phase_cached_weights = {
            weight
            for weight, owner in weight_to_op.items()
            if owner.endswith(":cross_k_proj") or owner.endswith(":cross_v_proj")
        }
    effective_used_weights = ir1_used_weights | phase_cached_weights

    # ═══════════════════════════════════════════════════════════
    # STEP 4: VALIDATION - Check weight coverage
    # ═══════════════════════════════════════════════════════════

    all_weight_names = set(all_weights.keys())

    # Weights in manifest that are NOT inference model weights.
    # tiny.* entries are parity-harness tensors emitted by tiny train init.
    non_model_weights = {"vocab_offsets", "vocab_strings", "vocab_merges", "vocab_scores", "vocab_types"}
    for wname in all_weight_names:
        if str(wname).startswith("tiny."):
            non_model_weights.add(wname)
    training_cfg = config.get("training") if isinstance(config.get("training"), dict) else {}
    tiny_cfg = training_cfg.get("tiny_parity") if isinstance(training_cfg.get("tiny_parity"), dict) else {}
    state_tensors = tiny_cfg.get("state_tensors") if isinstance(tiny_cfg.get("state_tensors"), dict) else {}
    for v in state_tensors.values():
        if isinstance(v, str) and v:
            non_model_weights.add(v)
    model_weights = all_weight_names - non_model_weights

    ignored_weight_reasons = _ignored_manifest_weights(template, config, model_weights)
    if ignored_weight_reasons:
        ignored_weights = set(ignored_weight_reasons)
        model_weights -= ignored_weights
        expected_weights -= ignored_weights
        reason_counts: Dict[str, int] = {}
        for reason in ignored_weight_reasons.values():
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        for reason, count in sorted(reason_counts.items()):
            print(f"  Ignoring {count} circuit-declared manifest weight(s): {reason}")

    # Weights expected but not used by IR1
    unused_by_ir1 = expected_weights - effective_used_weights

    # Weights in manifest but not used at all
    completely_unused = model_weights - expected_weights - effective_used_weights

    coverage = len(effective_used_weights) / len(model_weights) * 100 if model_weights else 0

    print(f"\n🔍 Weight validation:")
    print(f"  Model weights in manifest: {len(model_weights)}")
    print(f"  Expected by template: {len(expected_weights)}")
    print(f"  Used by IR1 kernels: {len(ir1_used_weights)}")
    if phase_cached_weights:
        print(f"  Populated by prefill cache phase: {len(phase_cached_weights)}")
    print(f"  Coverage: {coverage:.1f}%")

    # ═══════════════════════════════════════════════════════════
    # STEP 5: Report unused weights (potential bugs)
    # ═══════════════════════════════════════════════════════════

    validation_errors = []

    if unused_by_ir1:
        print(f"\n⚠️  WEIGHTS EXPECTED BUT NOT USED BY IR1 ({len(unused_by_ir1)}):")

        # Categorize unused weights
        header_unused = [w for w in unused_by_ir1 if weight_to_op.get(w, "").startswith("header:")]
        footer_unused = [w for w in unused_by_ir1 if weight_to_op.get(w, "").startswith("footer:")]
        body_unused = [w for w in unused_by_ir1 if "layer." in w]

        if header_unused:
            print(f"\n   Header weights (not processed by IR1):")
            for w in sorted(header_unused)[:10]:
                print(f"     - {w} (used by {weight_to_op.get(w, 'unknown')})")
            if len(header_unused) > 10:
                print(f"     ... and {len(header_unused) - 10} more")

            validation_errors.append(
                f"Header weights not used: {len(header_unused)} weights\n"
                f"   FIX: Add header ops to IR1 generation (tokenizer, embedding)"
            )

        if footer_unused:
            print(f"\n   Footer weights (not processed by IR1):")
            for w in sorted(footer_unused)[:10]:
                print(f"     - {w} (used by {weight_to_op.get(w, 'unknown')})")
            if len(footer_unused) > 10:
                print(f"     ... and {len(footer_unused) - 10} more")

            validation_errors.append(
                f"Footer weights not used: {len(footer_unused)} weights\n"
                f"   FIX: Add footer ops to IR1 generation (final_norm, projector, logits)"
            )

        if body_unused:
            print(f"\n   Body weights (not processed by IR1):")
            for w in sorted(body_unused)[:10]:
                print(f"     - {w} (used by {weight_to_op.get(w, 'unknown')})")
            if len(body_unused) > 10:
                print(f"     ... and {len(body_unused) - 10} more")

            validation_errors.append(
                f"Body weights not used: {len(body_unused)} weights\n"
                f"   FIX: Check body ops in IR1 are loading all required weights"
            )

    if completely_unused:
        print(f"\n⚠️  WEIGHTS IN MANIFEST BUT NOT IN TEMPLATE ({len(completely_unused)}):")
        for w in sorted(completely_unused)[:10]:
            print(f"     - {w}")
        if len(completely_unused) > 10:
            print(f"     ... and {len(completely_unused) - 10} more")

        validation_errors.append(
            f"Weights not mapped to any template op: {len(completely_unused)} weights\n"
            f"   FIX: Add TEMPLATE_OP_WEIGHTS mapping for these weight types"
        )

    # ═══════════════════════════════════════════════════════════
    # STEP 6: HARD FAULT if validation fails
    # ═══════════════════════════════════════════════════════════

    if validation_errors:
        print(f"\n{'='*60}")
        print("❌ HARD FAULT: WEIGHT VALIDATION FAILED")
        print(f"{'='*60}")

        for i, err in enumerate(validation_errors, 1):
            print(f"\n[{i}] {err}")

        print(f"\n" + "="*60)
        print("WHY THIS MATTERS:")
        print("  - Unused weights = broken inference (wrong output)")
        print("  - For backprop: gradients will be ZERO for these weights")
        print("  - Model will not learn/work correctly")
        print(f"{'='*60}")

        raise RuntimeError(
            f"Weight validation failed: {len(validation_errors)} issues found.\n"
            f"Fix the issues above before proceeding."
        )

    print(f"\n✅ All {len(model_weights)} model weights are mapped!")

    # ═══════════════════════════════════════════════════════════
    # STEP 7: Plan activation buffers from config + context_len
    # ═══════════════════════════════════════════════════════════

    embed_dim = config.get("embed_dim", 896)
    num_heads = config.get("num_heads", 14)
    num_kv_heads = config.get("num_kv_heads", 2)
    head_dim = config.get("head_dim", 64)
    intermediate_size = config.get("intermediate_size", 4864)
    vocab_size = config.get("vocab_size", 151936)
    uses_kv_cache = bool(config.get("_template_uses_kv_cache", True))
    uses_rope = bool(config.get("_template_uses_rope", True))
    has_logits = bool(config.get("_template_has_logits", True))
    _materialize_compact_kv_layout(config)
    kv_cache_dtype = _resolve_kv_cache_dtype(config)
    kv_elem_bytes = _dtype_size_bytes(kv_cache_dtype)

    head_dim = int(head_dim)
    num_heads = int(num_heads)
    num_kv_heads = int(num_kv_heads)
    def _positive_int_config(name: str, default: int) -> int:
        try:
            value = int(config.get(name, default) or default)
        except Exception:
            value = default
        return value if value > 0 else default

    max_q_head_dim = max(head_dim, _positive_int_config("max_q_head_dim", head_dim))
    max_k_head_dim = max(head_dim, _positive_int_config("max_k_head_dim", head_dim))
    max_v_head_dim = max(head_dim, _positive_int_config("max_v_head_dim", head_dim))
    kv_cache_head_dim = max(
        max_k_head_dim,
        max_v_head_dim,
        _positive_int_config("kv_cache_head_dim", head_dim),
    )
    max_attn_head_dim = max(max_q_head_dim, max_k_head_dim, max_v_head_dim, kv_cache_head_dim)
    kv_cache_token_stride_total = int(config.get("kv_cache_token_stride_total", 0) or 0)

    # Use provided context_len or default from config
    max_context = config.get("context_length", 32768)
    if context_len is None:
        context_len = max_context
    else:
        context_len = min(context_len, max_context)

    # Persistent state uses the full context capacity. Transient prefill rows
    # are bounded independently so long-context runtimes do not allocate every
    # activation as [context_capacity, ...].
    if mode == "decode":
        seq_len = 1
    else:
        seq_len = _resolve_prefill_extent(config, int(context_len))

    print(f"\n📊 Activation memory planning:")
    print(f"  Mode: {mode}")
    print(f"  Context capacity: {context_len}")
    print(f"  Execution extent (per pass): {seq_len}")

    # Calculate buffer sizes
    activation_buffers = []
    current_offset = 0

    def add_buffer(name, size, shape_desc, dtype="fp32", lifetime="call", mutable=True):
        nonlocal current_offset
        current_offset = _align_up(current_offset, 64)
        activation_buffers.append({
            "name": name,
            "size": size,
            "offset": current_offset,
            "shape": shape_desc,
            "dtype": dtype,
            "lifetime": lifetime,
            "mutable": mutable,
        })
        current_offset += size

    # ─────────────────────────────────────────────────────────────
    # HEADER buffers: tokenizer → embedding
    # ─────────────────────────────────────────────────────────────

    # Text input buffer: UTF-8 bytes (estimate 4 bytes per token avg)
    # For decode mode, only need 1 token; for prefill, need full context
    max_input_bytes = seq_len * 16  # conservative estimate (avg token ~4 bytes, pad for unicode)
    add_buffer("text_input", max_input_bytes, f"[{max_input_bytes}]", "u8")

    # Token IDs buffer: tokenizer output [seq_len] as int32
    token_ids_size = seq_len * 4  # int32
    add_buffer("token_ids", token_ids_size, f"[{seq_len}]", "i32")

    image_height = int(config.get("image_height", config.get("image_size", 0)) or 0)
    image_width = int(config.get("image_width", config.get("image_size", 0)) or 0)
    patch_size = int(config.get("patch_size", 0) or 0)
    vision_channels = int(config.get("vision_channels", 3) or 3)
    patch_dim = int(config.get("patch_dim", vision_channels * patch_size * patch_size) or 0)
    vision_num_patches = int(config.get("vision_num_patches", 0) or 0)
    if image_height > 0 and image_width > 0:
        add_buffer("image_input", vision_channels * image_height * image_width * 4, f"[{vision_channels}, {image_height}, {image_width}]")
    if vision_num_patches > 0 and patch_dim > 0:
        add_buffer("patch_scratch", vision_num_patches * patch_dim * 4, f"[{vision_num_patches}, {patch_dim}]")
    if vision_num_patches > 0:
        add_buffer("vision_positions", vision_num_patches * 4 * 4, f"[4, {vision_num_patches}]", "i32")

    for name, size, shape in _audio_activation_specs(config, seq_len, int(embed_dim)):
        add_buffer(name, size, shape)
    for name, size, shape in _encoder_decoder_activation_specs(
        config, seq_len, int(embed_dim), int(num_heads), int(head_dim), int(num_layers)
    ):
        add_buffer(name, size, shape)

    # Embedded input: embedding lookup output [seq_len, embed_dim]
    # For decode: [1, embed_dim], for prefill: [context_len, embed_dim]
    embedded_size = seq_len * embed_dim * 4
    backbone_hidden_size = int(config.get("backbone_hidden_size", 0) or 0)
    if backbone_hidden_size > 0:
        add_buffer("backbone_stream", seq_len * backbone_hidden_size * 4, f"[{seq_len}, {backbone_hidden_size}]")
    add_buffer("embedded_input", embedded_size, f"[{seq_len}, {embed_dim}]")

    # Layer input remains an FP32 semantic stream. Quantized projections use a
    # distinct physical view so inserting quantization cannot clobber a live
    # residual or auxiliary stream that happens to occupy layer_input.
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
    add_buffer("layer_input", embedded_size, f"[{seq_len}, {embed_dim}]")
    add_buffer(
        "main_stream_q8",
        q8k_size,
        f"[{seq_len}, Q8_K({quantized_stream_width})]",
        "q8_k",
    )

    # Residual buffer (for residual connections - stores input before layer processing)
    add_buffer("residual", embedded_size, f"[{seq_len}, {embed_dim}]")

    # ─────────────────────────────────────────────────────────────
    # BODY buffers: KV cache + RoPE (shared across all layers)
    # ─────────────────────────────────────────────────────────────

    # KV cache: [num_layers, 2, num_kv_heads, context_len, head_dim]
    # Stores K and V for all layers, indexed by position
    if uses_kv_cache:
        if kv_cache_token_stride_total > 0:
            total_kv_size = context_len * kv_cache_token_stride_total * kv_elem_bytes
            add_buffer("kv_cache", total_kv_size, f"[variable_kv, {context_len}, mixed_head_dim]", kv_cache_dtype, "sequence")
        else:
            kv_per_layer = num_kv_heads * context_len * kv_cache_head_dim * kv_elem_bytes
            total_kv_size = num_layers * 2 * kv_per_layer
            add_buffer("kv_cache", total_kv_size, f"[{num_layers}, 2, {num_kv_heads}, {context_len}, {kv_cache_head_dim}]", kv_cache_dtype, "sequence")

    # RoPE tables: precomputed cos/sin [2, context_len, rotary_dim/2]
    rotary_dim = int(config.get("rotary_dim", head_dim) or head_dim)
    layer_rotary = config.get("layer_rotary_dim")
    if isinstance(layer_rotary, list) and layer_rotary:
        rotary_dim = max(rotary_dim, max(int(v or 0) for v in layer_rotary))
    rope_half = int(rotary_dim) // 2
    if uses_rope:
        rope_size = context_len * rope_half * 4 * 2
        add_buffer("rope_cache", rope_size, f"[2, {context_len}, {rope_half}]", lifetime="model", mutable=False)

    # Layer scratch buffers (reused across layers)
    # Q output: [num_heads, seq_len, head_dim]
    q_size = num_heads * seq_len * max_q_head_dim * 4
    add_buffer("q_scratch", q_size, f"[{num_heads}, {seq_len}, {max_q_head_dim}]")

    # K output: [num_kv_heads, seq_len, max_k_head_dim]
    k_size = num_kv_heads * seq_len * max_k_head_dim * 4
    add_buffer("k_scratch", k_size, f"[{num_kv_heads}, {seq_len}, {max_k_head_dim}]")

    # V output: [num_kv_heads, seq_len, max_v_head_dim]
    v_size = num_kv_heads * seq_len * max_v_head_dim * 4
    add_buffer("v_scratch", v_size, f"[{num_kv_heads}, {seq_len}, {max_v_head_dim}]")

    # Attention output: [num_heads, seq_len, max_q_head_dim]
    attn_out_size = num_heads * seq_len * max_q_head_dim * 4
    q_gate_proj_dim = int(config.get("q_gate_proj_dim", config.get("attn_q_gate_proj_dim", 0)) or 0)
    if q_gate_proj_dim <= 0:
        q_gate_proj_dim = 2 * num_heads * max_q_head_dim
    attn_gate_dim = int(config.get("attn_gate_dim", max(q_gate_proj_dim - (num_heads * max_q_head_dim), 0)) or 0)
    if attn_gate_dim <= 0:
        attn_gate_dim = num_heads * max_q_head_dim
    add_buffer("attn_q_gate_packed", seq_len * q_gate_proj_dim * 4, f"[{seq_len}, {q_gate_proj_dim}]")
    add_buffer("attn_gate", seq_len * attn_gate_dim * 4, f"[{seq_len}, {attn_gate_dim}]")
    add_buffer("attn_scratch", attn_out_size, f"[{num_heads}, {seq_len}, {max_q_head_dim}]")

    kv_lora_rank = int(config.get("kv_lora_rank", 0) or 0)
    qk_nope_dim = int(config.get("qk_nope_head_dim", 0) or 0)
    qk_rope_dim = int(config.get("qk_rope_head_dim", 0) or 0)
    if kv_lora_rank > 0 and qk_rope_dim > 0:
        add_buffer("compressed_kv", seq_len * (kv_lora_rank + qk_rope_dim) * 4, f"[{seq_len}, {kv_lora_rank + qk_rope_dim}]")
        add_buffer("compressed_kv_normed", seq_len * kv_lora_rank * 4, f"[{seq_len}, {kv_lora_rank}]")
        if qk_nope_dim > 0:
            add_buffer("k_nope", num_heads * seq_len * qk_nope_dim * 4, f"[{num_heads}, {seq_len}, {qk_nope_dim}]")

    if bool(config.get("gemma4_per_layer_embedding", False)):
        per_layer_dim = int(config.get("per_layer_dim", 0) or 0)
        if per_layer_dim > 0 and num_layers > 0:
            per_layer_size = seq_len * num_layers * per_layer_dim * 4
            add_buffer("gemma4_per_layer_stream", per_layer_size, f"[{seq_len}, {num_layers}, {per_layer_dim}]")

    # MLP scratch: [seq_len, intermediate_size * 2]
    mlp_size = seq_len * intermediate_size * 2 * 4
    # Fused attention scratch needs more space (Q, attn_out, proj, qkv_scratch)
    # Formula: 3 * num_heads * seq_len * head_dim * 4 + qkv_scratch (embed_dim * 4 * tokens + overhead)
    # For safety, use at least 350KB for decode fused attention
    fused_attn_scratch = max(350 * 1024, 3 * num_heads * seq_len * max_attn_head_dim * 4 + embed_dim * 4 * seq_len * 4)
    # BF16 GeGLU needs 3 * seq_len * dim * 4 (input [a,b] + output)
    geglu_bf16_scratch = seq_len * intermediate_size * 3 * 4
    provider_scratch_reserve = _required_kernel_call_arena_bytes(
        ir_lower_1_ops, config, seq_len
    )
    scratch_size = max(
        mlp_size,
        fused_attn_scratch,
        geglu_bf16_scratch,
        provider_scratch_reserve,
    )
    add_buffer(
        "mlp_scratch",
        scratch_size,
        f"[max({seq_len}*{intermediate_size*2}, fused_attn, geglu_bf16, "
        f"provider_scratch({provider_scratch_reserve}))]",
    )

    # Match the out-of-place Q/K/V/attention transpose contract above.
    layer_out_width = _layer_output_width_for_transpose(
        embed_dim, num_heads, num_kv_heads,
        max_q_head_dim, max_k_head_dim, max_v_head_dim,
    )
    layer_out_size = seq_len * layer_out_width * 4
    add_buffer("layer_output", layer_out_size, f"[{seq_len}, {layer_out_width}]")

    projector_out_dim = int(config.get("projector_out_dim", 0) or 0)
    projector_total_out_dim = int(config.get("projector_total_out_dim", projector_out_dim) or 0)
    merged_tokens = int(config.get("vision_merged_tokens", 0) or 0)
    if projector_total_out_dim > 0 and merged_tokens > 0:
        add_buffer("vision_output", merged_tokens * projector_total_out_dim * 4, f"[{merged_tokens}, {projector_total_out_dim}]")

    recurrent_q = int(config.get("q_dim", 0) or 0)
    recurrent_k = int(config.get("k_dim", 0) or 0)
    recurrent_v = int(config.get("v_dim", 0) or 0)
    recurrent_inner = int(config.get("ssm_inner_size", 0) or 0)
    recurrent_gate = int(config.get("gate_dim", 0) or 0)
    recurrent_conv_history = int(config.get("ssm_conv_history", 0) or 0)
    recurrent_conv_channels = int(config.get("ssm_conv_channels", 0) or 0)
    recurrent_state_size = int(config.get("ssm_state_size", 0) or 0)
    recurrent_state_heads, recurrent_state_rows, recurrent_state_cols = _recurrent_state_shape(config)
    if any(v > 0 for v in (
        recurrent_q, recurrent_k, recurrent_v, recurrent_inner,
        recurrent_gate, recurrent_conv_channels, recurrent_state_size,
    )):
        packed_dim = max(recurrent_q + recurrent_k + recurrent_v, recurrent_inner, int(config.get("mamba_projection_size", 0) or 0))
        packed_size = seq_len * packed_dim * 4
        recurrent_inner_size = seq_len * recurrent_inner * 4
        gate_size = seq_len * recurrent_gate * 4
        beta_size = seq_len * recurrent_gate * 4
        rq_size = seq_len * recurrent_q * 4
        rk_size = seq_len * recurrent_k * 4
        rv_size = seq_len * recurrent_v * 4
        conv_input_width = max(1, recurrent_conv_history + seq_len)
        conv_input_size = max(1, recurrent_conv_channels) * conv_input_width * 4
        conv_qkv_size = seq_len * max(1, recurrent_conv_channels) * 4
        conv_state_stride = max(1, recurrent_conv_history) * max(1, recurrent_conv_channels) * 4
        ssm_state_stride = max(1, recurrent_state_heads) * max(1, recurrent_state_rows) * max(1, recurrent_state_cols) * 4
        conv_state_size = num_layers * conv_state_stride
        ssm_state_size = num_layers * ssm_state_stride
        add_buffer("recurrent_packed", packed_size, f"[{seq_len}, {packed_dim}]")
        add_buffer("recurrent_z", recurrent_inner_size, f"[{seq_len}, {recurrent_inner}]")
        add_buffer("recurrent_normed", recurrent_inner_size, f"[{seq_len}, {recurrent_inner}]")
        add_buffer("recurrent_g", gate_size, f"[{seq_len}, {recurrent_gate}]")
        add_buffer("recurrent_beta", beta_size, f"[{seq_len}, {recurrent_gate}]")
        add_buffer("recurrent_q", rq_size, f"[{seq_len}, {recurrent_q}]")
        add_buffer("recurrent_k", rk_size, f"[{seq_len}, {recurrent_k}]")
        add_buffer("recurrent_v", rv_size, f"[{seq_len}, {recurrent_v}]")
        add_buffer("recurrent_conv_input", conv_input_size, f"[{recurrent_conv_channels}, {recurrent_conv_history + seq_len}]")
        add_buffer("recurrent_conv_qkv_raw", conv_qkv_size, f"[{seq_len}, {recurrent_conv_channels}]")
        add_buffer("recurrent_conv_qkv", conv_qkv_size, f"[{seq_len}, {recurrent_conv_channels}]")
        add_buffer("recurrent_conv_state", conv_state_size, f"[{num_layers}, {recurrent_conv_history}, {recurrent_conv_channels}]", lifetime="sequence")
        add_buffer("recurrent_ssm_state", ssm_state_size, f"[{num_layers}, {recurrent_state_heads}, {recurrent_state_rows}, {recurrent_state_cols}]", lifetime="sequence")

    # ─────────────────────────────────────────────────────────────
    # FOOTER buffers: final output
    # ─────────────────────────────────────────────────────────────

    # Logits: [seq_len, vocab_size] - decode can be last-only or full
    logits_layout = _resolve_logits_layout(config, mode)
    if has_logits:
        logits_seq = _logits_seq_for_layout(logits_layout, mode, seq_len, context_len, config)
        logits_size = logits_seq * vocab_size * 4
        add_buffer("logits", logits_size, f"[{logits_seq}, {vocab_size}]")

    activation_config = dict(config)
    activation_config["execution_extent"] = seq_len
    declared_buffers = _template_activation_buffer_specs(template, activation_config)
    allocated_names = {buf["name"] for buf in activation_buffers}
    for spec in declared_buffers.values():
        if spec["name"] in allocated_names:
            raise RuntimeError(
                f"HARD CIRCUIT BUFFER FAULT: activation buffer {spec['name']!r} duplicates a built-in region"
            )
        add_buffer(spec["name"], spec["size"], spec["shape"], spec["dtype"],
                   spec["lifetime"], spec["mutable"])
        if spec["layer_stride_bytes"]:
            activation_buffers[-1]["layer_stride_bytes"] = spec["layer_stride_bytes"]
        allocated_names.add(spec["name"])

    total_activation_size = current_offset

    print(f"\n  Buffer breakdown:")
    for buf in activation_buffers:
        size_mb = buf["size"] / (1024 * 1024)
        print(f"    {buf['name']:<20} {buf['shape']:<40} {size_mb:>8.2f} MB")
    print(f"  {'─' * 70}")
    print(f"  {'Total':<20} {'':<40} {total_activation_size / (1024 * 1024):>8.2f} MB")

    # ═══════════════════════════════════════════════════════════
    # STEP 8: Build final layout
    # ═══════════════════════════════════════════════════════════

    # Build weight layout with relative offsets (relative to weights_base_offset)
    weight_layout = []
    for name in sorted(all_weights.keys()):
        w = all_weights[name]
        rel_off = w["relative_offset"]
        abs_off = weights_base_offset + rel_off
        weight_layout.append({
            "name": name,
            "dtype": w["dtype"],
            "size": w["size"],
            "offset": rel_off,  # Offset relative to weights_base_offset
            "abs_offset": abs_off,  # Offset relative to bump base (absolute)
            "define": f"W_{_sanitize_macro(name)}",
        })

    # Add context_len to config for codegen
    layout_config = dict(config)
    if context_len is not None:
        layout_config["context_length"] = context_len
        layout_config["context_len"] = context_len
    elif "context_length" not in layout_config:
        layout_config["context_length"] = layout_config.get("max_seq_len", 32768)
    # Persist resolved logits layout in layout config
    layout_config["logits_layout"] = logits_layout

    # Get bump_layout from manifest (written by converter)
    # This ensures codegen uses the same offsets as the converter
    bump_layout = manifest.get("bump_layout", {
        # Defaults if manifest doesn't have bump_layout (backward compat)
        "header_size": 128,
        "ext_metadata_size": 24,
        "data_start": 152,
        "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
    })

    activations_base = _align_up(weights_base_offset + total_weight_size, 64)
    for buf in activation_buffers:
        buf["define"] = f"A_{_sanitize_macro(buf.get('name', 'buffer'))}"
        buf["abs_offset"] = activations_base + buf.get("offset", 0)

    total_size = activations_base + total_activation_size
    total_size = _align_up(total_size, 64)

    layout = {
        "format": "memory-layout-v7",
        "version": 2,
        "mode": mode,
        "config": layout_config,
        # BUMP file layout constants - passed from converter via manifest
        # All downstream (codegen, C runtime) should use these, NOT hardcoded values
        "bump_layout": bump_layout,
        # Note: operations are NOT included here - use generate_ir_lower_2 for lowered ops with offsets
        "validation": {
            "status": "PASS",
            "total_weights": len(model_weights),
            "used_weights": len(ir1_used_weights),
            "coverage_percent": coverage,
        },
        "memory": {
            "weights": {
                "size": total_weight_size,
                "bump_size": total_weight_size,
                "base_offset": weights_base_offset,  # File offset where weights start
                "entries": weight_layout,
            },
            "activations": {
                "size": total_activation_size,
                "buffers": activation_buffers,
            },
            "arena": {
                "mode": "region",
                "weights_base": weights_base_offset,
                "activations_base": activations_base,
                "total_size": total_size,
            },
        },
    }

    print(f"\n✓ Memory layout complete")
    print(f"  Bump (weights): {total_weight_size / 1024 / 1024:.1f} MB")
    print(f"  Activations: {total_activation_size / 1024:.1f} KB")

    return layout


def generate_memory_layout_packed(
    ir_lower_1_ops: List[Dict],
    manifest: Dict,
    registry: Dict,
    mode: str,
    context_len: int = None,
    layer_limit: Optional[int] = None,
) -> Dict:
    """Generate a packed/streamed layout where weights + activations share one arena."""
    print(f"\n{'='*60}")
    print("MEMORY PLANNER (packed/streamed)")
    print(f"{'='*60}")

    config = dict(manifest.get("config", {}))
    if layer_limit:
        config["num_layers"] = int(layer_limit)

    entries = manifest.get("entries", [])
    if not entries:
        raise RuntimeError("Manifest entries missing; cannot build packed layout.")
    entry_by_name = {e["name"]: e for e in entries}

    # Validate: every used weight exists in manifest
    used_weights = set()
    for op in ir_lower_1_ops:
        for w in op.get("weights", {}).values():
            if isinstance(w, dict) and "name" in w:
                used_weights.add(w["name"])
    missing = [w for w in sorted(used_weights) if w not in entry_by_name]
    if missing:
        raise RuntimeError(f"Packed layout: missing {len(missing)} weights in manifest: {missing[:5]}")

    template_doc = manifest.get("template") if isinstance(manifest.get("template"), dict) else {}
    act_specs = build_activation_specs(
        config,
        mode,
        context_len,
        num_layers_override=layer_limit,
        template=template_doc,
    )
    seq_len = 1 if mode == "decode" else _resolve_prefill_extent(
        config,
        int(
            context_len
            if context_len is not None
            else config.get("context_length", 32768)
        ),
    )
    provider_scratch_reserve = _required_kernel_call_arena_bytes(
        ir_lower_1_ops, config, seq_len
    )
    if provider_scratch_reserve:
        mlp_spec = act_specs.get("mlp_scratch")
        if not isinstance(mlp_spec, dict):
            raise RuntimeError(
                "HARD SCRATCH CONTRACT FAULT: selected providers require workspace "
                "but the activation plan has no mlp_scratch arena"
            )
        mlp_spec["size"] = max(
            int(mlp_spec.get("size", 0) or 0),
            provider_scratch_reserve,
        )
        mlp_spec["shape"] = (
            f"max({mlp_spec.get('shape', '[mlp_scratch]')}, "
            f"provider_scratch({provider_scratch_reserve}))"
        )

    weight_offset = 0
    act_offset = 0
    weight_layout = []
    weight_offsets = {}
    activation_buffers = []
    act_offsets = {}

    weight_order = []
    seen_weights = set()
    for op in ir_lower_1_ops:
        for w in op.get("weights", {}).values():
            if not isinstance(w, dict):
                continue
            name = w.get("name")
            if not name or name in seen_weights:
                continue
            seen_weights.add(name)
            weight_order.append(name)

    def alloc_weight(name: str) -> None:
        nonlocal weight_offset
        if name in weight_offsets:
            return
        entry = entry_by_name[name]
        size = int(entry.get("size", entry.get("size_bytes", 0)))
        off = _align_up(weight_offset, 64)
        weight_offsets[name] = off
        weight_layout.append({
            "name": name,
            "dtype": entry.get("dtype", "unknown"),
            "size": size,
            "offset": off,
            "abs_offset": off,
            "file_offset": _entry_offset(entry),
            "define": f"W_{_sanitize_macro(name)}",
        })
        weight_offset = off + size

    def alloc_act(name: str) -> None:
        nonlocal act_offset
        if name in act_offsets:
            return
        spec = act_specs.get(name)
        if not spec:
            return
        off = _align_up(act_offset, 64)
        act_offsets[name] = off
        activation_buffers.append({
            "name": name,
            "size": spec["size"],
            "offset": off,
            "abs_offset": off,
            "shape": spec["shape"],
            "dtype": spec["dtype"],
            "lifetime": spec["lifetime"],
            "mutable": spec["mutable"],
            "define": f"A_{_sanitize_macro(name)}",
        })
        if spec.get("layer_stride_bytes"):
            activation_buffers[-1]["layer_stride_bytes"] = spec["layer_stride_bytes"]
        act_offset = off + spec["size"]

    # Allocate all weights first (in order of first use)
    for name in weight_order:
        alloc_weight(name)

    weights_end = _align_up(weight_offset, 64)
    act_offset = weights_end

    # Circuit-declared graph lifetimes are authoritative even when the packed
    # allocator does not recognize the operation names that use them.  This is
    # what permits a new multi-stream circuit to lower without an architecture
    # branch in the allocator.
    for name in template_doc.get("activation_buffers", {}):
        alloc_act(name)
    for target in _template_activation_bindings(template_doc).values():
        alloc_act(target)

    # Simulate op order (using same buffer naming logic as IR Lower 2)
    current_input_buffer = "token_ids"
    current_output_buffer = "embedded_input"
    qkv_input_buffer = "token_ids"

    for op in ir_lower_1_ops:
        op_type = op.get("op", "")
        kernel_type = op.get("kernel", "")

        if op_type in ("q_proj", "q_gate_proj", "k_proj", "v_proj"):
            if op_type == "q_proj":
                qkv_input_buffer = current_input_buffer
            alloc_act(qkv_input_buffer)
            if op_type == "q_proj":
                alloc_act("q_scratch")
            elif op_type == "q_gate_proj":
                alloc_act("attn_q_gate_packed")
            elif op_type == "k_proj":
                alloc_act("k_scratch")
            elif op_type == "v_proj":
                alloc_act("v_scratch")
        elif op_type == "split_q_gate":
            alloc_act("attn_q_gate_packed")
            alloc_act("q_scratch")
            alloc_act("attn_gate")
        elif op_type == "qkv_proj":
            qkv_input_buffer = current_input_buffer
            alloc_act(qkv_input_buffer)
            alloc_act("q_scratch")
            alloc_act("k_scratch")
            alloc_act("v_scratch")
        else:
            if "embedding" in kernel_type.lower():
                alloc_act("token_ids")
                alloc_act("embedded_input")
            elif op_type == "logits":
                alloc_act("logits")
            else:
                alloc_act(current_input_buffer)
                alloc_act(current_output_buffer)

            if op_type == "residual_add":
                alloc_act("residual")

        # Scratch buffers
        if op.get("scratch"):
            alloc_act("mlp_scratch")

        if op_type == "rope_qk":
            alloc_act("q_scratch")
            alloc_act("k_scratch")
            alloc_act("rope_cache")
        if op_type == "rope_q":
            alloc_act("q_scratch")
            alloc_act("rope_cache")
        if _is_vision_mrope_operation(op):
            alloc_act("q_scratch")
            alloc_act("k_scratch")
            alloc_act("vision_positions")
        if op_type in ("vision_position_ids", "position_ids_2d"):
            alloc_act("vision_positions")

        if op_type in ("kv_cache_store", "mla_kv_cache_store", "mla_kv_cache_batch_store"):
            alloc_act("k_scratch")
            alloc_act("v_scratch")
            alloc_act("kv_cache")
        if op_type == "kv_cache_store_shared_q":
            alloc_act("q_scratch")
            alloc_act("kv_cache")

        if op_type == "attn" or "attention" in kernel_type:
            alloc_act("q_scratch")
            alloc_act("k_scratch")
            alloc_act("v_scratch")
            alloc_act("attn_scratch")
        if op_type in ("attn_gate_sigmoid_mul", "attn_gate_softplus_mul"):
            alloc_act("attn_gate")
            alloc_act("attn_scratch")

        if op_type == "residual_add":
            alloc_act("residual")

        if op.get("section") == "body" and op_type == "rmsnorm":
            alloc_act("layer_input")
            alloc_act("residual")

        # Ping-pong update (same as generate_ir_lower_2)
        if "embedding" in kernel_type.lower():
            current_input_buffer = "embedded_input"
            current_output_buffer = "layer_input"
        elif op_type in ("q_proj", "q_gate_proj", "split_q_gate", "attn_gate_sigmoid_mul", "attn_gate_softplus_mul", "k_proj", "v_proj", "qkv_proj", "q_norm", "rope_qk", "rope_q", "mrope_qk", "vision_position_ids", "position_ids_2d", "bias_add") or \
                (mode == "prefill" and op_type in ("attn", "attn_sliding", "attn_shared_kv", "attn_sliding_shared_kv", "qsa_attention")):
            pass
        else:
            current_input_buffer, current_output_buffer = current_output_buffer, current_input_buffer

    # Ensure required buffers exist for runtime pointers
    alloc_act("main_stream_q8")
    alloc_act("kv_cache")
    alloc_act("rope_cache")
    alloc_act("logits")

    total_weight_bytes = weights_end
    total_activation_bytes = act_offset - weights_end
    total_size = _align_up(act_offset, 64)

    layout_config = dict(config)
    if context_len is not None:
        layout_config["context_length"] = context_len
        layout_config["context_len"] = context_len
    elif "context_length" not in layout_config:
        layout_config["context_length"] = layout_config.get("max_seq_len", 32768)

    layout = {
        "format": "memory-layout-v7",
        "version": 3,
        "mode": mode,
        "config": layout_config,
        "bump_layout": manifest.get("bump_layout", {
            "header_size": 128,
            "ext_metadata_size": 24,
            "data_start": 152,
        }),
        "memory": {
            "weights": {
                "size": total_weight_bytes,
                "bump_size": total_weight_bytes,
                "base_offset": 0,
                "entries": weight_layout,
            },
            "activations": {
                "size": total_activation_bytes,
                "buffers": activation_buffers,
            },
            "arena": {
                "mode": "packed",
                "weights_base": 0,
                "activations_base": weights_end,
                "total_size": total_size,
            },
        },
    }

    print(f"\n✓ Packed layout complete")
    print(f"  Total arena: {total_size / 1024 / 1024:.1f} MB")
    print(f"  Weights (used): {sum(e.get('size', 0) for e in weight_layout) / 1024 / 1024:.1f} MB")
    print(f"  Activations (allocated): {total_activation_bytes / 1024 / 1024:.1f} MB")

    return layout


def write_manifest_map(layout: Dict, manifest: Dict, output_path: Path) -> None:
    """Write weights_manifest.map with runtime offsets from layout."""
    weights = layout.get("memory", {}).get("weights", {}).get("entries", [])
    rt_by_name = {e["name"]: int(e.get("abs_offset", e.get("offset", 0))) for e in weights}
    # Preserve ordering by runtime offset (stream-friendly)
    ordered = sorted(weights, key=lambda e: int(e.get("abs_offset", e.get("offset", 0))))

    entry_by_name = {e["name"]: e for e in manifest.get("entries", [])}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        f.write("# ck-bumpwgt5-manifest-map v1\n")
        f.write("# name|dtype|file_offset|size|runtime_offset\n")
        for w in ordered:
            name = w["name"]
            m = entry_by_name.get(name)
            if not m:
                continue
            file_off = _entry_offset(m)
            size = _entry_size(m)
            dtype = m.get("dtype", w.get("dtype", "unknown"))
            rt_off = rt_by_name.get(name, 0)
            f.write(f"{name}|{dtype}|0x{file_off:016X}|0x{size:016X}|0x{rt_off:016X}\n")
