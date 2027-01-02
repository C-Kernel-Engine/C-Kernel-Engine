#!/usr/bin/env python3
from __future__ import annotations
"""
codegen_core_v8.py - Generate C code from lowered IR.

RESPONSIBILITIES:
1. Create memory layout from layout.json (structs, offsets, allocations)
2. Parse lowered IR and emit function calls (unrolled, one after another)
3. Pass pointers cleanly to all functions

If there are memory issues → fix the memory layout builder, not codegen.
If there are kernel issues → fix the IR lower, not codegen.

===============================================================================
HARDCODED VALUES & MODEL-SPECIFIC ASSUMPTIONS - TECHNICAL DEBT TRACKER
===============================================================================

This section documents values that are hardcoded in codegen but should come from
IR config or dedicated kernels. These WILL BREAK for non-Qwen2 models.

Delete entries from this list as they are properly fixed.

NOTE: Init ops (rope_init, etc.) now use init_call.json pattern:
  manifest.config → init.json → init_call.json → codegen emits calls
  This is the correct pattern for model-specific initialization.

┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. ROPE SCALING TYPE - MEDIUM                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: rope_precompute_cache kernel                                      │
│ Current: Standard RoPE only (no scaling)                                    │
│ Should be: Support for rope_scaling_type from config:                       │
│   - "linear": freq *= 1/scaling_factor                                      │
│   - "dynamic": NTK-aware dynamic scaling                                    │
│   - "yarn": YaRN (Yet another RoPE extensioN)                               │
│                                                                             │
│ Impact: Context extension won't work for models using scaled RoPE           │
│   - Llama 3.1 uses scaled RoPE for 128K context                             │
│   - Code Llama uses linear scaling                                          │
│                                                                             │
│ Fix: Extend rope_precompute_cache kernel to accept scaling_type param       │
│      init.json already has rope_scaling_type field ready to use             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. ROPE MEMORY LAYOUT - MEDIUM                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: init_call.json args for rope_precompute_cache                     │
│ Current: Half-dimension interleaved layout                                  │
│   sin_cache = cos_cache + MAX_SEQ_LEN * HEAD_DIM / 2                        │
│                                                                             │
│ Should be: Layout from config.get("rope_layout") or rotary_dim              │
│   - Some models use full HEAD_DIM (not HEAD_DIM/2)                          │
│   - Some use [cos, sin] interleaved per position                            │
│   - rotary_dim may be < head_dim (partial rotation)                         │
│                                                                             │
│ Impact: Wrong RoPE application for models with different layouts            │
│                                                                             │
│ Fix: generate_init_ir_lower_3() should read rotary_dim from config          │
│      and adjust buffer expressions accordingly                              │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. ACTIVATION FUNCTION - IR LOWER ISSUE (NOT CODEGEN)                       │
├─────────────────────────────────────────────────────────────────────────────┤
│ Status: Codegen is CORRECT - emits whatever kernel IR specifies             │
│ Fix needed in: build_ir_v7.py (IR Lower)                                  │
│                                                                             │
│ Issue: IR Lower hardcodes silu_mul -> swiglu mapping                        │
│ Should: Read hidden_act from config and map to correct kernel               │
│   - hidden_act: "silu" -> swiglu_forward                                    │
│   - hidden_act: "gelu" -> gelu_forward                                      │
│   - hidden_act: "relu" -> relu_forward                                      │
│                                                                             │
│ Impact: Non-SwiGLU models get wrong activation                              │
│   - GPT-2, GPT-Neo, OPT: GELU                                               │
│   - Qwen2, Llama, Mistral: SwiGLU (works today)                             │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. ATTENTION SOFTMAX SCALE - LOW                                            │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: Implicit in attention kernels                                     │
│ Hardcoded: 1/sqrt(head_dim) in kernel implementation                        │
│ Should be: config.get("attention_scale") or computed from head_dim          │
│                                                                             │
│ Impact: Minor - most models use 1/sqrt(d), but some override                │
│   - Falcon uses different scaling                                           │
│   - Some models use learned scale parameter                                 │
│                                                                             │
│ Fix: Attention kernel should accept scale parameter from IR                 │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. KV CACHE LAYOUT - MEDIUM                                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: do_init() line ~440, kv_cache_store kernel calls                  │
│ Hardcoded: Head-major layout [num_layers, 2, num_kv_heads, seq_len, head_d] │
│ Should be: config.get("kv_layout") or IR memory spec                        │
│                                                                             │
│ Impact: Incompatible with paged attention or different cache layouts        │
│   - vLLM uses paged KV cache                                                │
│   - Some implementations use [batch, layers, heads, seq, dim]               │
│                                                                             │
│ Fix: KV cache layout should be defined in memory_planner, not codegen       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. DEFAULT CONFIG VALUES (Qwen2-0.5B specific) - LOW                        │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: emit_memory_layout() lines ~96-103                                │
│ Hardcoded defaults:                                                         │
│   embed_dim: 896          (Qwen2-0.5B, Llama-7B uses 4096)                  │
│   num_heads: 14           (Qwen2-0.5B, Llama-7B uses 32)                    │
│   num_kv_heads: 2         (Qwen2-0.5B GQA 7:1, Llama-2 uses MHA)            │
│   head_dim: 64            (common, but some use 128)                        │
│   intermediate_size: 4864 (Qwen2-0.5B, Llama-7B uses 11008)                 │
│   vocab_size: 151936      (Qwen family, Llama uses 32000-128256)            │
│   context_length: 32768   (Qwen2, varies widely)                            │
│                                                                             │
│ Impact: LOW if config is properly provided (defaults only used as fallback) │
│ These are just defaults - real values should always come from manifest      │
│                                                                             │
│ Fix: Change defaults to more conservative/common values, or remove defaults │
│ and fail explicitly if config missing                                       │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. BUMP FILE LAYOUT DEFAULTS - LOW                                          │
├─────────────────────────────────────────────────────────────────────────────┤
│ Location: emit_memory_layout() lines ~68-72                                 │
│ Hardcoded defaults:                                                         │
│   header_size: 128                                                          │
│   ext_metadata_size: 24                                                     │
│   data_start: 152                                                           │
│                                                                             │
│ Impact: LOW - converter should always provide these in layout.json          │
│ These should NEVER be used; if they are, converter is broken                │
│                                                                             │
│ Fix: Remove defaults and fail explicitly if bump_layout missing             │
└─────────────────────────────────────────────────────────────────────────────┘

===============================================================================
WHAT CODEGEN DOES CORRECTLY (keep these patterns)
===============================================================================

✓ Reads ops directly from IR - emit_op() emits exactly what IR Lower provides
✓ Uses layout.json for memory offsets - no offset calculations in codegen
✓ Kernel function names from IR - doesn't hardcode which kernel to call
✓ Kernel declarations from ckernel_engine.h - no inline declarations
✓ Init ops from init_call.json - RoPE theta, etc. come from IR
✓ Layer count from config - unrolls based on num_layers from manifest
✓ Token offset from layout - gets from token_ids buffer in layout.json
✓ Weight offsets from layout - all W_* macros come from layout

===============================================================================
"""

import argparse
import copy
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

from codegen_capabilities_v8 import (
    profile_coordinates,
    activation_quantized_row_bytes_expr,
    is_q4_q6_q8_linear,
    resolved_activation_quantization_emission,
    resolved_quantized_linear_emission,
)

# =============================================================================
# PART 1: MEMORY LAYOUT IN C
# =============================================================================

def _sanitize_macro(name: str) -> str:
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


def _pick_first(config: Dict, keys: List[str], default=None):
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return default


def _normalize_model_config(config: Dict) -> Dict:
    """Normalize common model config aliases to canonical keys used by codegen."""
    out = dict(config)

    embed_dim = _pick_first(out, ["embed_dim", "hidden_size", "n_embd", "d_model"])
    num_heads = _pick_first(out, ["num_heads", "num_attention_heads", "n_head"])
    num_kv_heads = _pick_first(out, ["num_kv_heads", "num_key_value_heads", "n_kv_head"], default=num_heads)
    head_dim = _pick_first(out, ["head_dim"])
    intermediate = _pick_first(out, ["intermediate_size", "ffn_dim", "n_inner"])
    vocab_size = _pick_first(out, ["vocab_size", "n_vocab"])
    context_length = _pick_first(out, ["context_length", "max_position_embeddings", "context_window", "max_seq_len"])
    num_layers = _pick_first(out, ["num_layers", "n_layer"])

    missing = []
    if embed_dim is None:
        missing.append("embed_dim/hidden_size")
    if num_heads is None:
        missing.append("num_heads/num_attention_heads")
    if intermediate is None:
        missing.append("intermediate_size/ffn_dim")
    if vocab_size is None:
        missing.append("vocab_size")
    if context_length is None:
        missing.append("context_length/max_position_embeddings")
    if num_layers is None:
        missing.append("num_layers")
    if missing:
        raise ValueError(f"Missing required model config keys: {', '.join(missing)}")

    embed_dim = int(embed_dim)
    num_heads = int(num_heads)
    num_kv_heads = int(num_kv_heads)
    intermediate = int(intermediate)
    vocab_size = int(vocab_size)
    context_length = int(context_length)
    num_layers = int(num_layers)

    if head_dim is None:
        if num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError(f"Cannot derive head_dim from embed_dim={embed_dim}, num_heads={num_heads}")
        head_dim = embed_dim // num_heads
    head_dim = int(head_dim)

    rotary_dim = int(_pick_first(out, ["rotary_dim"], default=head_dim))
    rope_theta = float(_pick_first(out, ["rope_theta", "rope_base", "theta"], default=10000.0))
    rope_scaling_type = str(_pick_first(out, ["rope_scaling_type"], default="none"))
    rope_scaling_factor = float(_pick_first(out, ["rope_scaling_factor"], default=1.0))

    out.update({
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate,
        "vocab_size": vocab_size,
        "context_length": context_length,
        "num_layers": num_layers,
        "rotary_dim": rotary_dim,
        "rope_theta": rope_theta,
        "rope_scaling_type": rope_scaling_type,
        "rope_scaling_factor": rope_scaling_factor,
    })
    return out


def emit_memory_layout(layout: Dict, config: Dict) -> str:
    """Emit C code for memory layout from layout.json."""
    config = _normalize_model_config(config)

    weights = layout.get("memory", {}).get("weights", {})
    activations = layout.get("memory", {}).get("activations", {})

    weights_size = weights.get("size", 0)

    # Compute activations size from buffers
    act_size = 0
    for buf in activations.get("buffers", []):
        end = buf.get("offset", 0) + buf.get("size", 0)
        act_size = max(act_size, end)

    kv_cache_size = None
    for buf in activations.get("buffers", []):
        if buf.get("name") == "kv_cache":
            kv_cache_size = int(buf.get("size", 0))
            break

    num_layers = config["num_layers"]

    # Get bump_layout from layout (passed through from manifest via build_ir)
    bump_layout = layout.get("bump_layout", {})

    lines = []

    # Bump file layout constants (from converter via manifest → build_ir → layout.json)
    lines.append(f'''
/* ============================================================================
 * BUMP FILE LAYOUT (from converter)
 * ============================================================================
 * These constants define the .bump file structure:
 *   [0..BUMP_HEADER_SIZE)           : Header
 *   [BUMP_HEADER_SIZE..BUMP_DATA_START) : Extended metadata
 *   [BUMP_DATA_START..]             : dtype_table + weights
 * ============================================================================ */
#define BUMP_HEADER_SIZE {bump_layout.get("header_size", 128)}
#define BUMP_EXT_METADATA_SIZE {bump_layout.get("ext_metadata_size", 24)}
#define BUMP_DATA_START {bump_layout.get("data_start", 152)}
''')

    # Model dimensions
    # Extract RoPE params from init_call or config
    rotary_dim = config["rotary_dim"]
    rope_scaling_type = config["rope_scaling_type"]
    rope_scaling_factor = config["rope_scaling_factor"]
    # Models without RoPE (e.g. RWKV-7) must not allocate a context-sized
    # fallback table; at the recurrent-window ceiling that would be hundreds
    # of MiB of never-read memory.
    model_uses_rope = bool(config.get("_template_uses_rope", True))

    lines.append(f'''
/* ============================================================================
 * MODEL CONFIGURATION
 * ============================================================================ */
#define EMBED_DIM {config["embed_dim"]}
#define NUM_HEADS {config["num_heads"]}
#define NUM_KV_HEADS {config["num_kv_heads"]}
#define HEAD_DIM {config["head_dim"]}
#define ROTARY_DIM {rotary_dim}
#define INTERMEDIATE_SIZE {config["intermediate_size"]}
#define NUM_LAYERS {num_layers}
#define VOCAB_SIZE {config["vocab_size"]}
#define MAX_SEQ_LEN {config["context_length"]}
#define MODEL_USES_ROPE {1 if model_uses_rope else 0}
/* RoPE scaling: type={rope_scaling_type}, factor={rope_scaling_factor} */

/* Memory sizes */
#define WEIGHTS_SIZE {weights_size}ULL
#define ACTIVATIONS_SIZE {act_size}ULL
''')
    if kv_cache_size:
        lines.append(f"#define KV_CACHE_SIZE {kv_cache_size}ULL")
    else:
        lines.append("#define KV_CACHE_SIZE ((size_t)NUM_LAYERS * 2 * NUM_KV_HEADS * MAX_SEQ_LEN * HEAD_DIM * sizeof(float))")
    lines.append("")

    # Header offsets struct
    header_entries = [e for e in weights.get("entries", []) if "layer" not in e.get("name", "")]
    vocab_merges_size = 0
    vocab_strings_size = 0
    for e in header_entries:
        if e.get("name") == "vocab_merges":
            vocab_merges_size = int(e.get("size", 0))
        elif e.get("name") == "vocab_strings":
            vocab_strings_size = int(e.get("size", 0))
            break
    lines.append("/* Header weight offsets */")
    header_field_by_name: Dict[str, str] = {}
    used_header_fields = set()
    for e in header_entries:
        base = _sanitize_macro(e.get("name", "header_weight")).lower()
        field = base
        suffix = 2
        while field in used_header_fields:
            field = f"{base}_{suffix}"
            suffix += 1
        used_header_fields.add(field)
        header_field_by_name[e.get("name", "")] = field

    lines.append("typedef struct {")
    for e in header_entries:
        field = header_field_by_name.get(e.get("name", ""), _sanitize_macro(e.get("name", "header_weight")).lower())
        lines.append(f"    size_t {field};  /* {e.get('dtype', 'unknown')}, {e.get('size', 0)} bytes */")
    lines.append("} HeaderOffsets;")
    lines.append("")
    lines.append("static const HeaderOffsets L_HEADER = {")
    for e in header_entries:
        field = header_field_by_name.get(e.get("name", ""), _sanitize_macro(e.get("name", "header_weight")).lower())
        lines.append(f"    .{field} = {e.get('offset', 0)},")
    lines.append("};")
    lines.append("")
    if vocab_merges_size:
        lines.append(f"#define VOCAB_MERGES_COUNT {vocab_merges_size // (3 * 4)}")
    else:
        lines.append("#define VOCAB_MERGES_COUNT 0")
    if vocab_strings_size:
        lines.append(f"#define VOCAB_STRINGS_SIZE {vocab_strings_size}")
    else:
        lines.append("#define VOCAB_STRINGS_SIZE 0")
    lines.append("")

    # Layer offsets struct - union fields across all layers so mixed layer kinds
    # can share one compiled offsets table without generator-side special cases.
    layer_entries = [e for e in weights.get("entries", []) if e.get("name", "").startswith("layer.")]
    layer_weight_names = sorted(
        {
            e["name"].split(".", 2)[2]
            for e in layer_entries
            if len(e.get("name", "").split(".", 2)) == 3
        }
    )
    layer_field_by_name: Dict[str, str] = {}
    used_layer_fields = set()
    for name in layer_weight_names:
        base = _sanitize_macro(name).lower()
        field = base
        suffix = 2
        while field in used_layer_fields:
            field = f"{base}_{suffix}"
            suffix += 1
        used_layer_fields.add(field)
        layer_field_by_name[name] = field

    lines.append("/* Per-layer weight offsets */")
    lines.append("typedef struct {")
    for name in layer_weight_names:
        field = layer_field_by_name[name]
        lines.append(f"    size_t {field};")
    lines.append("} LayerOffsets;")
    lines.append("")

    # Layer offset values
    lines.append(f"static const LayerOffsets L_LAYERS[{num_layers}] = {{")
    for layer_idx in range(num_layers):
        layer_entries = [e for e in weights.get("entries", [])
                        if e.get("name", "").startswith(f"layer.{layer_idx}.")]
        lines.append(f"    [{layer_idx}] = {{")
        for e in layer_entries:
            name = e["name"].replace(f"layer.{layer_idx}.", "")
            field = layer_field_by_name[name]
            lines.append(f"        .{field} = {e.get('offset', 0)},")
        lines.append("    },")
    lines.append("};")
    lines.append("")

    # Memory allocation offsets
    weights_base = weights.get('base_offset', 0)
    arena = layout.get("memory", {}).get("arena", {})
    act_base = int(arena.get("activations_base", weights_base + weights_size))
    total_size = int(arena.get("total_size", act_base + act_size))
    layout_mode = arena.get("mode", "region")
    lines.append(f'''
/* Memory layout offsets (single contiguous allocation) */
#define BUMP_WEIGHTS_OFFSET {weights_base}
#define BUMP_ACT_OFFSET {act_base}
#define BUMP_TOTAL_SIZE {total_size}ULL
#define LAYOUT_MODE_PACKED {1 if layout_mode == "packed" else 0}
''')

    # Absolute offsets (single bump base)
    lines.append("/* Absolute offsets (bump base) */")
    for e in weights.get("entries", []):
        macro = e.get("define") or f"W_{_sanitize_macro(e.get('name', 'weight'))}"
        abs_off = e.get("abs_offset", weights_base + e.get("offset", 0))
        lines.append(f"#define {macro} {abs_off}")
    for buf in activations.get("buffers", []):
        macro = buf.get("define") or f"A_{_sanitize_macro(buf.get('name', 'buffer'))}"
        abs_off = buf.get("abs_offset", act_base + buf.get("offset", 0))
        lines.append(f"#define {macro} {abs_off}")
    lines.append("")

    return "\n".join(lines)


# =============================================================================
# PART 2: EMIT FUNCTION CALLS FROM IR LOWER
# =============================================================================

def _collect_layout_defines(layout: Dict) -> tuple[dict, int]:
    """Collect macro -> absolute offset mapping and total size from layout."""
    memory = layout.get("memory", {})
    weights = memory.get("weights", {})
    activations = memory.get("activations", {})
    arena = memory.get("arena", {})
    weights_base = int(weights.get("base_offset", 0))
    act_base = int(arena.get("activations_base", weights_base + int(weights.get("size", 0))))
    total_size = int(arena.get("total_size", act_base + int(activations.get("size", 0))))

    defines = {}
    for e in weights.get("entries", []):
        macro = e.get("define") or f"W_{_sanitize_macro(e.get('name', 'weight'))}"
        abs_off = int(e.get("abs_offset", weights_base + int(e.get("offset", 0))))
        defines[macro] = abs_off
    for buf in activations.get("buffers", []):
        macro = buf.get("define") or f"A_{_sanitize_macro(buf.get('name', 'buffer'))}"
        abs_off = int(buf.get("abs_offset", act_base + int(buf.get("offset", 0))))
        defines[macro] = abs_off

    defines["BUMP_WEIGHTS_OFFSET"] = weights_base
    defines["BUMP_ACT_OFFSET"] = act_base
    return defines, total_size


def _layout_with_minimum_total_size(layout: Dict, minimum_total_size: int) -> Dict:
    """Preserve layout offsets while sizing a combined decode/prefill arena."""
    out = copy.deepcopy(layout)
    arena = out.setdefault("memory", {}).setdefault("arena", {})
    arena["total_size"] = max(int(arena.get("total_size", 0)), int(minimum_total_size or 0))
    return out


def _layout_entries_by_define(layout: Dict, section: str) -> Dict[str, Dict]:
    memory = layout.get("memory", {})
    if section == "weights":
        entries = memory.get("weights", {}).get("entries", [])
    elif section == "activations":
        entries = memory.get("activations", {}).get("buffers", [])
    else:
        raise ValueError(f"unsupported layout section {section!r}")
    result: Dict[str, Dict] = {}
    for entry in entries:
        define = str(entry.get("define", "") or "").strip()
        if not define:
            raise RuntimeError(
                f"HARD COMBINED LAYOUT FAULT: {section} entry lacks a stable define."
            )
        if define in result:
            raise RuntimeError(
                f"HARD COMBINED LAYOUT FAULT: duplicate {section} define {define!r}."
            )
        result[define] = entry
    return result


def _select_combined_runtime_layout(decode_layout: Dict, prefill_layout: Dict) -> Dict:
    """Select one complete layout that safely serves decode and prefill.

    Combined generated C has one macro namespace, so increasing only arena.total_size
    is insufficient: every activation define must also point at a buffer large enough
    for both phases. The current planner emits a prefill layout that dominates decode;
    hard-fail instead of guessing if a future pair is not nested this way.
    """
    decode_weights = _layout_entries_by_define(decode_layout, "weights")
    prefill_weights = _layout_entries_by_define(prefill_layout, "weights")
    if set(decode_weights) != set(prefill_weights):
        raise RuntimeError(
            "HARD COMBINED LAYOUT FAULT: decode and prefill weight defines differ."
        )
    for define in sorted(decode_weights):
        decode_offset = int(decode_weights[define].get("abs_offset", -1))
        prefill_offset = int(prefill_weights[define].get("abs_offset", -1))
        if decode_offset != prefill_offset:
            raise RuntimeError(
                "HARD COMBINED LAYOUT FAULT: weight offset differs between phases; "
                f"define={define} decode={decode_offset} prefill={prefill_offset}."
            )

    decode_buffers = _layout_entries_by_define(decode_layout, "activations")
    prefill_buffers = _layout_entries_by_define(prefill_layout, "activations")
    missing = sorted(set(decode_buffers) - set(prefill_buffers))
    undersized = sorted(
        (define, int(decode_buffers[define].get("size", 0)), int(prefill_buffers[define].get("size", 0)))
        for define in set(decode_buffers) & set(prefill_buffers)
        if int(prefill_buffers[define].get("size", 0)) < int(decode_buffers[define].get("size", 0))
    )
    if missing or undersized:
        raise RuntimeError(
            "HARD COMBINED LAYOUT FAULT: prefill activation plan does not dominate decode; "
            f"missing={missing} undersized={undersized}. Run a unified memory planner."
        )
    return copy.deepcopy(prefill_layout)


def _max_bump_offset_from_ir(ir: Dict, defines: dict) -> tuple[int, set]:
    """Return max offset used with model->bump and any unknown macros."""
    ops = ir.get("ops", ir.get("operations", []))
    max_off = 0
    unknown = set()
    bump_pattern = re.compile(r"model->bump\\s*\\+\\s*([A-Za-z_][A-Za-z0-9_]*|\\d+)")

    for op in ops:
        for arg in op.get("args", []):
            expr = arg.get("expr", "")
            if "model->bump" not in expr:
                continue
            for m in bump_pattern.finditer(expr):
                tok = m.group(1)
                if tok.isdigit():
                    off = int(tok)
                else:
                    off = defines.get(tok)
                    if off is None:
                        unknown.add(tok)
                        continue
                if off > max_off:
                    max_off = off
    return max_off, unknown


def _guard_bump_offsets(layout: Dict, ir_list: List[Dict]) -> None:
    """Fail fast if any IR uses model->bump + offset beyond BUMP_TOTAL_SIZE."""
    defines, total_size = _collect_layout_defines(layout)
    max_off = 0
    unknown = set()
    for ir in ir_list:
        off, unk = _max_bump_offset_from_ir(ir, defines)
        if off > max_off:
            max_off = off
        unknown |= unk
    if max_off >= total_size:
        raise RuntimeError(
            f"Codegen guard failed: max bump offset {max_off} >= BUMP_TOTAL_SIZE {total_size}. "
            f"Check that decode and prefill use a shared layout."
        )
    if unknown:
        print(f"Warning: Unresolved bump macros in IR: {sorted(unknown)[:5]}")


def _normalize_arg_expr(expr: str) -> str:
    """Normalize lowered C expressions before emission.

    Lowered decode IR can carry kv-cache pointer math like:
      model->kv_cache + (layer*2)*NUM_KV_HEADS*MAX_SEQ_LEN*HEAD_DIM
    On large-context decoders that product can overflow 32-bit int at compile
    time before pointer arithmetic happens. Inject a 64-bit multiplicative seed
    into the product chain while keeping the rest of the lowered expression
    intact.
    """
    for marker in ("model->kv_cache + ", "model->kv_cache_f16 + "):
        if marker not in expr or "1ULL*" in expr:
            continue

        prefix, rest = expr.split(marker, 1)
        tail = ""
        if rest.endswith("))"):
            core = rest[:-2]
            tail = "))"
        elif rest.endswith(")"):
            core = rest[:-1]
            tail = ")"
        else:
            core = rest

        core = core.strip()
        if not core:
            return expr

        return f"{prefix}{marker}(1ULL*{core}){tail}"
    return expr


def _annotate_kv_transpose_roles(ops: list[dict]) -> None:
    """Mark each transpose_kv_to_head_major op as K or V within its layer."""
    layer_kv_count: dict[int, int] = {}
    for op in ops:
        if op.get("op") != "transpose_kv_to_head_major":
            continue
        layer = int(op.get("layer", 0))
        count = layer_kv_count.get(layer, 0)
        op["_is_k"] = (count == 0)
        layer_kv_count[layer] = count + 1


def _collect_lower3_issues(ir: Dict) -> tuple[int, int, int]:
    """Return (top_level_errors, ops_with_errors, ops_missing_args)."""
    ops = ir.get("operations")
    if not isinstance(ops, list):
        ops = ir.get("ops", [])
    if not isinstance(ops, list):
        ops = []
    ir_errors = ir.get("errors") if isinstance(ir.get("errors"), list) else []
    op_errors = [op for op in ops if isinstance(op, dict) and op.get("errors")]
    missing_args = [op for op in ops if isinstance(op, dict) and "args" not in op]
    return len(ir_errors), len(op_errors), len(missing_args)


CODEGEN_REQUIRED_CONTRACT_FIELDS: dict[str, tuple[str, ...]] = {
    "tokenizer_contract": ("tokenizer_type", "special_tokens"),
    "attention_contract": ("rope_type", "kv_layout"),
    "block_contract": ("norm_type", "mlp_formula", "activation"),
    "logits_contract": ("final_norm", "lm_head"),
    "quant_contract": ("kernel_select",),
    "runtime_invariants": ("required_call_args",),
}

ENCODER_CODEGEN_REQUIRED_CONTRACT_FIELDS: dict[str, tuple[str, ...]] = {
    "attention_contract": (
        "causal",
        "attn_variant",
        "kv_layout",
        "rope_layout",
    ),
    "block_contract": ("norm_type", "mlp_formula", "activation"),
}

AUDIO_FRONTEND_CODEGEN_REQUIRED_CONTRACT_FIELDS: dict[str, tuple[str, ...]] = {
    "audio_frontend": (
        "input_modality",
        "sample_encoding",
        "sample_rate",
        "n_fft",
        "hop_length",
        "output",
    ),
}

AUDIO_ENCODER_CODEGEN_REQUIRED_CONTRACT_FIELDS: dict[str, tuple[str, ...]] = {
    "audio_encoder": ("stem", "blocks", "width", "heads", "head_dimension"),
    "runtime_invariants": ("production_kernel_heap_allocation",),
}


def _validate_codegen_contract(config: Dict) -> list[str]:
    issues: list[str] = []
    contract = config.get("contract")
    if not isinstance(contract, dict):
        return ["missing config.contract object in lowered IR"]
    artifact_scope = str(config.get("artifact_scope") or "").strip().lower()
    if artifact_scope == "audio_transducer":
        required = {
            **AUDIO_FRONTEND_CODEGEN_REQUIRED_CONTRACT_FIELDS,
            "audio_encoder": ("stem", "blocks", "subsampling_factor", "attention"),
            "transducer": ("prediction_network", "joint_activation", "blank_token_id_config_key",
                           "durations_config_key", "max_symbols_per_step_config_key",
                           "blank_zero_duration_policy", "decoder_state_lifetime"),
            "runtime_invariants": ("production_kernel_heap_allocation", "lstm_scratch"),
        }
    elif artifact_scope == "audio_transcription":
        required = {
            **AUDIO_FRONTEND_CODEGEN_REQUIRED_CONTRACT_FIELDS,
            **AUDIO_ENCODER_CODEGEN_REQUIRED_CONTRACT_FIELDS,
            "decoder": ("width", "self_attention", "cross_attention", "ffn", "lm_head"),
        }
    elif artifact_scope == "audio_decoder":
        required = {
            "audio_decoder": ("input", "encoder_memory", "output"),
            "attention_contract": ("self_attention", "cross_attention", "kv_layout"),
            "tokenizer_contract": ("tokenizer_type", "bos_policy", "eos_policy"),
        }
    elif artifact_scope == "audio_frontend":
        required = AUDIO_FRONTEND_CODEGEN_REQUIRED_CONTRACT_FIELDS
    elif artifact_scope in {
        "audio_subsampling",
        "audio_encoder_block",
        "audio_encoder",
    }:
        required = AUDIO_ENCODER_CODEGEN_REQUIRED_CONTRACT_FIELDS
    elif artifact_scope == "encoder_only":
        required = ENCODER_CODEGEN_REQUIRED_CONTRACT_FIELDS
    else:
        required = CODEGEN_REQUIRED_CONTRACT_FIELDS
    for section, fields in required.items():
        sec = contract.get(section)
        if not isinstance(sec, dict):
            issues.append(f"missing contract section: {section}")
            continue
        for field in fields:
            if sec.get(field) is None:
                issues.append(f"missing contract field: {section}.{field}")
    if artifact_scope == "encoder_only":
        encoder_sections = [
            (name, value)
            for name, value in contract.items()
            if name.endswith("_encoder") and isinstance(value, dict)
        ]
        if not encoder_sections:
            issues.append("missing modality encoder contract section")
        else:
            for name, section in encoder_sections:
                for field in ("input_modality", "output"):
                    if section.get(field) is None:
                        issues.append(f"missing contract field: {name}.{field}")
    return issues


def _infer_logits_layout(config: Dict, layout: Dict) -> str:
    """Infer logits layout ('last' or 'full') from config/layout."""
    # TODO(contract): stop inferring in strict contract mode.
    # Logits layout should come from an explicit logits_contract in lowered call-IR.
    layout_cfg = str(config.get("logits_layout", "auto")).lower()
    if layout_cfg in {"last", "full"}:
        return layout_cfg
    vocab = int(config.get("vocab_size", 0))
    if vocab > 0:
        for buf in layout.get("memory", {}).get("activations", {}).get("buffers", []):
            if buf.get("name") == "logits":
                size = int(buf.get("size", 0))
                return "full" if size > vocab * 4 else "last"
    return "last"


VISION_DUMP_MODE = "vision_qwen3vl"


def _is_vision_mrope_operation(op: Dict) -> bool:
    """Use resolved semantics for vision M-RoPE diagnostics, never function names."""
    resolved = op.get("resolved_contract")
    semantics = resolved.get("semantics") if isinstance(resolved, dict) else None
    transform = semantics.get("position_transform") if isinstance(semantics, dict) else None
    if isinstance(semantics, dict):
        return bool(
            semantics.get("operator_family") == "vision_mrope"
            and isinstance(transform, dict)
            and transform.get("pairing") == "multi_section"
            and int(transform.get("position_rank", 0) or 0) == 4
        )
    return bool(
        op.get("op") in {"rope_qk", "mrope_qk"}
        and str((op.get("params") or {}).get("rope_mode", "")).strip().lower() == "vision"
    )

class VisionInputProbe(NamedTuple):
    """An existing post-call dump paired with a selected pre-call operand."""
    producer: str
    output: str
    written: str
    consumer: str
    slot: str
    function: str
    dimensions: tuple[str, ...]
    output_dimensions: tuple[str, ...]
    frontend: bool
    alternatives: tuple[str, ...] = ()

    def accepts(self, function: str) -> bool:
        return function == self.function or function in self.alternatives


# Diagnostic bindings only. Provider selection remains owned by the resolved IR.
VISION_INPUT_PROBES = {
    "patch_bias_input": VisionInputProbe(
        "add_stream", "main_inout", "patch_sum", "patch_bias_add", "x",
        "rowwise_bias_add", ("rows", "dim"), ("grid_h", "grid_w", "embed_dim"), True),
    "position_input": VisionInputProbe(
        "patch_bias_add", "x", "patch_bias", "position_embeddings", "x",
        "position_embeddings_add_tiled_2d_align_corners_ggml", ("grid_h", "grid_w", "embed_dim"),
        ("rows", "dim"), True, ("position_embeddings_add_tiled_2d_align_corners",)),
    "qkv_input": VisionInputProbe(
        "layernorm", "output", "ln1", "qkv_packed_proj", "A",
        "gemm_nt_q8_0_q8_0_contract", ("M", "K"), ("tokens", "d_model"), False),
}


def emit_op(
    op: Dict,
    seq_idx: int | None = None,
    debug: bool = False,
    profile: bool = False,
    dump: bool = False,
    dump_mode: str | None = None,
    op_instance_idx: int = 0,
    force_outproj_fp32_layers: set[int] | None = None,
    force_attn_proj_fp32_layers: set[int] | None = None,
    force_mlp_gate_up_fp32_layers: set[int] | None = None,
    force_mlp_gate_up_q8_contract_layers: set[int] | None = None,
) -> str:
    """Emit a single function call from an IR operation.

    Just read the op and emit the call. No special cases.
    IR Lower 3 provides call-ready args with exact expressions.

    If debug=True, emit printf statements to dump output buffer values.
    If profile=True, emit CK_PROFILE_BEGIN/END timing wrappers.
    """
    numerical_function = op.get("function", op.get("kernel", "unknown"))
    physical_execution = op.get("resolved_physical_execution")
    function = (
        str(physical_execution.get("function", "") or "")
        if isinstance(physical_execution, dict)
        else ""
    ) or numerical_function
    idx = op.get("idx", 0)
    layer = op.get("layer", -1)
    section = op.get("section", "")
    op_name = op.get("op", "unknown")
    args = op.get("args", [])
    # A prefill continuation projection has already validated and bound its
    # complete ABI. Decode diagnostic emitters specialize the ordinary ABI.
    linear_emission = None if op.get("use_bound_linear_call") else resolved_quantized_linear_emission(op)
    quantization_emission = resolved_activation_quantization_emission(op)
    if op_name.startswith("quantize_") and quantization_emission is None:
        raise RuntimeError(
            f"quantization op {op_name!r} requires resolved map-owned codegen capability"
        )
    force_outproj_fp32 = int(layer) in (force_outproj_fp32_layers or set())
    force_attn_proj_fp32 = int(layer) in (force_attn_proj_fp32_layers or set())
    force_mlp_gate_up_fp32 = int(layer) in (force_mlp_gate_up_fp32_layers or set())
    force_mlp_gate_up_q8_contract = int(layer) in (force_mlp_gate_up_q8_contract_layers or set())

    lines = []
    lines.append(f"    /* Op {idx}: {function} ({op_name}) layer={layer} section={section} */")
    args = [{**arg, "expr": _normalize_arg_expr(str(arg.get("expr", "0")))} for arg in args]
    # Persistent recurrent operands follow the active sequence pointer. The
    # lowered graph identifies their buffer and supplies a literal byte offset
    # within it; arbitrary expressions retain the old path and must not be
    # advertised as sequence-switch capable.
    from sequence_state_contract_v8 import recurrent_state_operand
    for arg in args:
        operand = recurrent_state_operand(arg)
        if operand:
            arg["expr"] = operand[2]

    def timed_inline_call() -> str:
        if profile:
            lines.insert(1, "    CK_PROFILE_BEGIN();")
            lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
        return "\n".join(lines)

    if op_name == "residual_save" and int(layer) >= 0:
        by_name = {str(arg.get("name", "")).lower(): str(arg.get("expr", "0")) for arg in args}
        src_expr = by_name.get("src")
        size_expr = by_name.get("size")
        checkpoint = "layer_input" if op_instance_idx == 0 else "after_attn"
        if src_expr and size_expr:
            lines.append(
                f'    ck_debug_import_checkpoint(model, {int(layer)}, "{checkpoint}", '
                f"(float*)({src_expr}), ((size_t)({size_expr})) / sizeof(float));"
            )
            lines.append(
                f'    ck_debug_export_hidden(model, {int(layer)}, "{checkpoint}", '
                f"(const float*)({src_expr}), ((size_t)({size_expr})) / sizeof(float));"
            )
            if dump and op_instance_idx == 0:
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(
                    f'    ck_dump_tensor((const float*)({src_expr}), {int(layer)}, "layer_input", '
                    f"((size_t)({size_expr})) / sizeof(float));"
                )
                lines.append("    #endif")

    def _return_lines(*, append_stop: bool = False) -> str:
        if append_stop and seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return timed_inline_call()

    if op_name == "transpose_kv_to_head_major":
        is_k = op.get("_is_k", True)
        scratch_name = "A_K_SCRATCH" if is_k else "A_V_SCRATCH"
        bridge = op.get("layout_bridge") or {}
        num_tokens = int(bridge.get("num_tokens", 0) or 0)
        num_kv_heads = int(bridge.get("num_kv_heads", 0) or 0)
        head_dim = int(bridge.get("head_dim", 0) or 0)
        if num_tokens <= 0 or num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError(f"layer {layer}: K/V layout bridge has unresolved geometry")
        lines.append(
            f"""    {{
        const int Hkv = {num_kv_heads};
        const int D = {head_dim};
        const int num_tokens = {num_tokens};
        float *buf = (float*)(model->bump + {scratch_name});
        float *_temp_buf = (float*)(model->bump + A_LAYER_OUTPUT);
        for (int t = 0; t < num_tokens; t++) {{
            for (int h = 0; h < Hkv; h++) {{
                memcpy(_temp_buf + h * num_tokens * D + t * D,
                       buf + t * Hkv * D + h * D,
                       D * sizeof(float));
            }}
        }}
        memcpy(buf, _temp_buf, (size_t)Hkv * num_tokens * D * sizeof(float));
        ck_debug_export_hidden(
            model,
            {layer},
            "{("k" if is_k else "v")}_head_major",
            (const float*)buf,
            Hkv * num_tokens * D
        );
    }}"""
        )
        if seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return timed_inline_call()

    if op_name == "transpose_cross_kv_to_head_major":
        kind = str(op.get("_cross_kv_kind", "key"))
        scratch_name = "A_CROSS_K_SCRATCH" if kind == "key" else "A_CROSS_V_SCRATCH"
        encoder_tokens = int(op.get("_cross_encoder_tokens", 0) or 0)
        num_heads = int(op.get("_cross_num_heads", 0) or 0)
        head_dim = int(op.get("_cross_head_dim", 0) or 0)
        if encoder_tokens <= 0 or num_heads <= 0 or head_dim <= 0:
            raise RuntimeError(
                "cross-K/V transpose requires explicit encoder-token and head geometry in call IR"
            )
        lines.append(
            f"""    {{
        const int H = {num_heads};
        const int T = {encoder_tokens};
        const int D = {head_dim};
        float *buf = (float*)(model->bump + {scratch_name});
        float *tmp = (float*)(model->bump + A_CROSS_LAYOUT_SCRATCH);
        for (int t = 0; t < T; ++t) {{
            for (int h = 0; h < H; ++h) {{
                memcpy(tmp + ((size_t)h*T + t)*D,
                       buf + ((size_t)t*H + h)*D,
                       (size_t)D*sizeof(float));
            }}
        }}
        memcpy(buf, tmp, (size_t)H*T*D*sizeof(float));
    }}"""
        )
        if seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return timed_inline_call()

    if op_name == "transpose_qkv_to_head_major":
        lines.append(
            """    {
        const int H = NUM_HEADS;
        const int D = HEAD_DIM;
        const int num_tokens = MAX_SEQ_LEN;
        float *buf = (float*)(model->bump + A_Q_SCRATCH);
        float *_temp_buf = (float*)(model->bump + A_LAYER_OUTPUT);
        for (int t = 0; t < num_tokens; t++) {
            for (int h = 0; h < H; h++) {
                memcpy(_temp_buf + h * num_tokens * D + t * D,
                       buf + t * H * D + h * D,
                       D * sizeof(float));
            }
        }
        memcpy(buf, _temp_buf, (size_t)H * num_tokens * D * sizeof(float));
    }"""
        )
        if seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return timed_inline_call()

    if op_name == "transpose_attn_out_to_token_major":
        lines.append(
            """    {
        const int H = NUM_HEADS;
        const int D = HEAD_DIM;
        const int num_tokens = MAX_SEQ_LEN;
        float *buf = (float*)(model->bump + A_ATTN_SCRATCH);
        float *_temp_buf = (float*)(model->bump + A_LAYER_OUTPUT);
        for (int h = 0; h < H; h++) {
            for (int t = 0; t < num_tokens; t++) {
                memcpy(_temp_buf + t * H * D + h * D,
                       buf + h * num_tokens * D + t * D,
                       D * sizeof(float));
            }
        }
        memcpy(buf, _temp_buf, (size_t)num_tokens * H * D * sizeof(float));
    }"""
        )
        if seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return timed_inline_call()

    if op_name == "quantize_input_0" and quantization_emission and quantization_emission["format"] == "q8_k":
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        x_expr = arg_expr_by_name.get("x") or arg_expr_by_name.get("x_q8")
        y_expr = arg_expr_by_name.get("y")
        k_expr = arg_expr_by_name.get("k")
        if x_expr and y_expr and k_expr:
            lines.append(f"    ck_debug_attn_proj_fp32_input = {x_expr};")
            lines.append(f"    ck_debug_recurrent_proj_fp32_input = {x_expr};")
            if profile:
                lines.append("    CK_PROFILE_BEGIN();")
            lines.append(f"    {function}(")
            lines.append(f"        {x_expr},")
            lines.append(f"        {y_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            if profile:
                lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    legacy_q8_recurrent = function == "gemv_q8_0_q8_0_contract"
    if op_name in {"recurrent_gate_proj", "recurrent_alpha_proj", "recurrent_beta_proj"} and (
        is_q4_q6_q8_linear(linear_emission) or legacy_q8_recurrent
    ):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_q8_expr = arg_expr_by_name.get("x_q8")
        x_expr = arg_expr_by_name.get("x")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        fp32_function = (
            linear_emission["fp32_activation_function"] if linear_emission else "gemv_q8_0"
        )
        q8_call_input = x_q8_expr if linear_emission else x_expr
        if y_expr and w_expr and q8_call_input and m_expr and k_expr:
            active_name = f"ck_debug_recurrent_proj_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = "
                f"((debug_recurrent_proj_fp32_layer == {layer}) && "
                f"(!debug_recurrent_proj_op_env || debug_recurrent_proj_op_env[0] == '\\0' || "
                f"strcmp(debug_recurrent_proj_op_env, \"all\") == 0 || "
                f"strcmp(debug_recurrent_proj_op_env, \"{op_name}\") == 0));"
            )
            lines.append(f"    if ({active_name} && ck_debug_recurrent_proj_fp32_input != NULL) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {fp32_function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append("            ck_debug_recurrent_proj_fp32_input,")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{fp32_function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    } else {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append(f"            {q8_call_input},")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")
            if dump:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "{op_name}", {m_expr});')
                lines.append("    #endif")
            hidden_label = {
                "recurrent_gate_proj": "z",
                "recurrent_alpha_proj": "alpha",
                "recurrent_beta_proj": "beta",
            }.get(op_name)
            if hidden_label:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append(
                    f'    ck_debug_export_hidden(model, {layer}, "{hidden_label}", '
                    f'(const float*){raw_expr}, {m_expr});'
                )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name in {"q_proj", "q_gate_proj", "k_proj", "v_proj"} and is_q4_q6_q8_linear(linear_emission):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x_q8")
        bias_expr = arg_expr_by_name.get("bias")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        fp32_function = linear_emission["fp32_activation_function"]
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            active_name = f"ck_debug_attn_proj_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = "
                f"((debug_attn_proj_fp32_layer == {layer}) && "
                f"(!debug_attn_proj_op_env || debug_attn_proj_op_env[0] == '\\0' || "
                f"strcmp(debug_attn_proj_op_env, \"all\") == 0 || "
                f"strcmp(debug_attn_proj_op_env, \"{op_name}\") == 0)) || "
                f"{1 if force_attn_proj_fp32 else 0};"
            )
            lines.append(f"    if ({active_name} && ck_debug_attn_proj_fp32_input != NULL) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {fp32_function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append("            ck_debug_attn_proj_fp32_input,")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{fp32_function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    } else {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append(f"            {x_expr},")
            if bias_expr:
                lines.append(f"            {bias_expr},")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")
            if dump:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                dump_label = "q_proj" if op_name == "q_gate_proj" else op_name
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "{dump_label}", {m_expr});')
                lines.append("    #endif")
            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            hidden_label = "q_proj" if op_name == "q_gate_proj" else op_name
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "{hidden_label}", '
                f'(const float*){raw_expr}, {m_expr});'
            )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name in {"q_proj", "q_gate_proj", "k_proj", "v_proj"} and function == "gemv_bf16":
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            if profile:
                lines.append("    CK_PROFILE_BEGIN();")
            lines.append("    gemv_bf16(")
            lines.append(f"        {y_expr},")
            lines.append(f"        {w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {m_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            if profile:
                lines.append(f'    CK_PROFILE_END("decode", "gemv_bf16", "{op_name}", {layer}, {profile_coordinates(op)});')
            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            hidden_label = "q_proj" if op_name == "q_gate_proj" else op_name
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "{hidden_label}", '
                f'(const float*){raw_expr}, {m_expr});'
            )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "quantize_out_proj_input" and quantization_emission and quantization_emission["format"] == "q8_k":
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        x_expr = arg_expr_by_name.get("x") or arg_expr_by_name.get("x_q8")
        y_expr = arg_expr_by_name.get("y")
        k_expr = arg_expr_by_name.get("k")
        rows_expr = arg_expr_by_name.get("rows")
        if x_expr and y_expr and k_expr:
            active_name = f"ck_debug_outproj_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = debug_outproj_fp32 || "
                f"(debug_outproj_fp32_layer == {layer}) || {1 if force_outproj_fp32 else 0};"
            )
            lines.append(f"    ck_debug_outproj_fp32_input = {x_expr};")
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "attn_out", '
                f'(const float*)({x_expr}), (int)({k_expr}));'
            )
            if rows_expr:
                lines.append(
                    f'    if ((int)({rows_expr}) > 1) ck_debug_export_hidden(model, {layer}, "attn_out_last", '
                    f'(const float*)(((const float*)({x_expr})) + (((size_t)({rows_expr}) - 1u) * (size_t)({k_expr}))), '
                    f'(int)({k_expr}));'
                )
            lines.append(f"    if (!{active_name}) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {x_expr},")
            lines.append(f"            {y_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "quantize_final_output" and quantization_emission and quantization_emission["format"] == "q8_k":
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        x_expr = arg_expr_by_name.get("x")
        y_expr = arg_expr_by_name.get("y")
        k_expr = arg_expr_by_name.get("k")
        rows_expr = arg_expr_by_name.get("rows")
        if x_expr and y_expr and k_expr and rows_expr:
            row_bytes_expr = activation_quantized_row_bytes_expr(
                quantization_emission, "_k"
            )
            lines.append(f"    ck_debug_lm_head_fp32_input = {x_expr};")
            lines.append("    if (!g_ck_skip_decode_logits && !debug_lm_head_fp32) {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.extend([
                "        {",
                f"            const float *_x_base = (const float*)({x_expr});",
                f"            uint8_t *_y_base = (uint8_t*)({y_expr});",
                f"            const int _k = (int)({k_expr});",
                f"            const int _rows = (int)({rows_expr});",
                f"            const size_t _row_bytes = {row_bytes_expr};",
                "            for (int _t = 0; _t < _rows; ++_t) {",
                f"                {function}(_x_base + (size_t)_t * (size_t)_k, (void*)(_y_base + (size_t)_t * _row_bytes), _k);",
                "            }",
                "        }",
            ])
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "logits" and is_q4_q6_q8_linear(linear_emission):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x_q8")
        bias_expr = arg_expr_by_name.get("bias")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        fp32_function = linear_emission["fp32_activation_function"]
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            lines.append("    if (!g_ck_skip_decode_logits) {")
            lines.append("        if (debug_lm_head_fp32 && ck_debug_lm_head_fp32_input != NULL) {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {fp32_function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append("            ck_debug_lm_head_fp32_input,")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{fp32_function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("        } else {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append(f"            {x_expr},")
            if bias_expr:
                lines.append(f"            {bias_expr},")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("        }")
            if dump:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("        #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "logits", {m_expr});')
                lines.append("        #endif")
            lines.append("    }")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "out_proj" and function == "gemv_bf16":
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex
        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            lines.append(
                f"    ck_debug_export_hidden(model, {layer}, \"attn_out\", "
                f"(const float*)({x_expr}), {k_expr});"
            )
            if profile:
                lines.append("    CK_PROFILE_BEGIN();")
            lines.append(f"    {function}(")
            lines.append(f"        {y_expr},")
            lines.append(f"        {w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {m_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            if profile:
                lines.append(f"    CK_PROFILE_END(\"decode\", \"{function}\", \"{op_name}\", {layer}, {profile_coordinates(op)});")
            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append(
                f"    ck_debug_export_hidden(model, {layer}, \"out_proj\", "
                f"(const float*){raw_expr}, {m_expr});"
            )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "out_proj" and is_q4_q6_q8_linear(linear_emission):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x_q8")
        bias_expr = arg_expr_by_name.get("bias")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        fp32_function = linear_emission["fp32_activation_function"]
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            active_name = f"ck_debug_outproj_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = debug_outproj_fp32 || "
                f"(debug_outproj_fp32_layer == {layer}) || {1 if force_outproj_fp32 else 0};"
            )
            lines.append(f"    if ({active_name} && ck_debug_outproj_fp32_input != NULL) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {fp32_function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append("            ck_debug_outproj_fp32_input,")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{fp32_function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    } else {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append(f"            {x_expr},")
            if bias_expr:
                lines.append(f"            {bias_expr},")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")

            if debug:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append(f'    {{ float *_dbg = (float*){raw_expr}; '
                            f'printf("[Op {idx} {op_name} L{layer}] out[0..4]: %f %f %f %f %f\\n", '
                            f'_dbg[0], _dbg[1], _dbg[2], _dbg[3], _dbg[4]); }}')

            if dump:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "attn_output", {m_expr});')
                lines.append("    #endif")
            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "out_proj", '
                f'(const float*){raw_expr}, {m_expr});'
            )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "quantize_mlp_down_input" and quantization_emission:
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        x_expr = arg_expr_by_name.get("x") or arg_expr_by_name.get("x_q8")
        y_expr = arg_expr_by_name.get("y")
        k_expr = arg_expr_by_name.get("k")
        if x_expr and y_expr and k_expr:
            active_name = f"ck_debug_mlp_down_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = debug_mlp_down_fp32 || "
                f"(debug_mlp_down_fp32_layer == {layer});"
            )
            lines.append(f"    ck_debug_mlp_down_fp32_input = {x_expr};")
            lines.append(f"    if (!{active_name}) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {x_expr},")
            lines.append(f"            {y_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "mlp_down" and is_q4_q6_q8_linear(linear_emission):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x_q8")
        bias_expr = arg_expr_by_name.get("bias")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")
        fp32_function = linear_emission["fp32_activation_function"]
        if y_expr and w_expr and x_expr and m_expr and k_expr:
            active_name = f"ck_debug_mlp_down_fp32_active_{seq_idx if seq_idx is not None else idx}"
            lines.append(
                f"    const int {active_name} = debug_mlp_down_fp32 || "
                f"(debug_mlp_down_fp32_layer == {layer});"
            )
            lines.append(f"    if ({active_name} && ck_debug_mlp_down_fp32_input != NULL) {{")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {fp32_function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append("            ck_debug_mlp_down_fp32_input,")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{fp32_function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    } else {")
            if profile:
                lines.append("        CK_PROFILE_BEGIN();")
            lines.append(f"        {function}(")
            lines.append(f"            {y_expr},")
            lines.append(f"            {w_expr},")
            lines.append(f"            {x_expr},")
            if bias_expr:
                lines.append(f"            {bias_expr},")
            lines.append(f"            {m_expr},")
            lines.append(f"            {k_expr}")
            lines.append("        );")
            if profile:
                lines.append(f'        CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            lines.append("    }")

            if debug:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append(f'    {{ float *_dbg = (float*){raw_expr}; '
                            f'printf("[Op {idx} {op_name} L{layer}] out[0..4]: %f %f %f %f %f\n", '
                            f'_dbg[0], _dbg[1], _dbg[2], _dbg[3], _dbg[4]); }}')

            if dump:
                raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "down_proj", {m_expr});')
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "ffn_down", {m_expr});')
                lines.append("    #endif")
            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "mlp_down", '
                f'(const float*){raw_expr}, {m_expr});'
            )
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    legacy_fp32_weight_format = {
        "gemv_q4_k": "q4_k",
        "gemv_q6_k": "q6_k",
    }.get(function)
    if op_name == "mlp_gate_up" and (
        is_q4_q6_q8_linear(linear_emission) or legacy_fp32_weight_format is not None
    ):
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        y_expr = arg_expr_by_name.get("y")
        w_expr = arg_expr_by_name.get("w")
        x_expr = arg_expr_by_name.get("x") or arg_expr_by_name.get("x_q8")
        m_expr = arg_expr_by_name.get("m")
        k_expr = arg_expr_by_name.get("k")

        if linear_emission is not None:
            block_elements = linear_emission["weight_block_elements"]
            block_bytes = linear_emission["weight_block_bytes"]
            fp32_function = linear_emission["fp32_activation_function"]
        elif legacy_fp32_weight_format == "q4_k":
            block_elements, block_bytes, fp32_function = 256, 144, function
        else:
            block_elements, block_bytes, fp32_function = 256, 210, function
        row_bytes_expr = (
            f"(((size_t)({k_expr}) / {block_elements}u) * {block_bytes}u)"
        )

        if y_expr and w_expr and x_expr and m_expr and k_expr and row_bytes_expr:
            half_expr = f"(({m_expr}) / 2)"
            gate_y_expr = y_expr
            up_y_expr = f"((float*)({y_expr}) + {half_expr})"
            gate_w_expr = w_expr
            up_w_expr = f"((const void*)((const uint8_t*)({w_expr}) + ((size_t)({half_expr}) * {row_bytes_expr})))"
            active_name = f"ck_debug_mlp_gate_up_fp32_active_{seq_idx if seq_idx is not None else idx}"
            q8_contract_name = f"ck_debug_mlp_gate_up_q8_contract_active_{seq_idx if seq_idx is not None else idx}"
            q8_contract_supported = linear_emission is not None

            if profile:
                lines.append("    CK_PROFILE_BEGIN();")
            lines.append(
                f"    const int {active_name} = debug_mlp_gate_up_fp32 || "
                f"(debug_mlp_gate_up_fp32_layer == {layer}) || "
                f"{1 if force_mlp_gate_up_fp32 else 0};"
            )
            lines.append(
                f"    const int {q8_contract_name} = "
                f"({1 if q8_contract_supported else 0}) && "
                f"(debug_mlp_gate_up_q8_contract || "
                f"(debug_mlp_gate_up_q8_contract_layer == {layer}) || "
                f"{1 if force_mlp_gate_up_q8_contract else 0});"
            )
            lines.append(f"    if ({q8_contract_name} && ck_debug_mlp_gate_up_fp32_input != NULL) {{")
            lines.append(f"    quantize_row_q8_k(ck_debug_mlp_gate_up_fp32_input, (void*)({x_expr}), {k_expr});")
            lines.append(f"    {function}(")
            lines.append(f"        {gate_y_expr},")
            lines.append(f"        {gate_w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append(f"    {function}(")
            lines.append(f"        {up_y_expr},")
            lines.append(f"        {up_w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append(f"    }} else if ({active_name} && ck_debug_mlp_gate_up_fp32_input != NULL) {{")
            lines.append(f"    {fp32_function}(")
            lines.append(f"        {gate_y_expr},")
            lines.append(f"        {gate_w_expr},")
            lines.append("        ck_debug_mlp_gate_up_fp32_input,")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append(f"    {fp32_function}(")
            lines.append(f"        {up_y_expr},")
            lines.append(f"        {up_w_expr},")
            lines.append("        ck_debug_mlp_gate_up_fp32_input,")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append("    } else {")
            lines.append(f"    {function}(")
            lines.append(f"        {gate_y_expr},")
            lines.append(f"        {gate_w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append(f"    {function}(")
            lines.append(f"        {up_y_expr},")
            lines.append(f"        {up_w_expr},")
            lines.append(f"        {x_expr},")
            lines.append(f"        {half_expr},")
            lines.append(f"        {k_expr}")
            lines.append("    );")
            lines.append("    }")
            if profile:
                lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')

            raw_expr = y_expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "mlp_gate", (const float*){raw_expr}, {half_expr});')
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "mlp_up", '
                f'(const float*)(((const float*){raw_expr}) + {half_expr}), {half_expr});'
            )

            if debug:
                lines.append(f'    {{ float *_dbg = (float*){raw_expr}; '
                            f'printf("[Op {idx} {op_name} L{layer}] out[0..4]: %f %f %f %f %f\\n", '
                            f'_dbg[0], _dbg[1], _dbg[2], _dbg[3], _dbg[4]); }}')

            if dump:
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "ffn_gate_up", {m_expr});')
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "gate_proj", {half_expr});')
                lines.append(f'    ck_dump_tensor((float*)(((float*){raw_expr}) + {half_expr}), {layer}, "up_proj", {half_expr});')
                lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "ffn_gate", {half_expr});')
                lines.append(f'    ck_dump_tensor((float*)(((float*){raw_expr}) + {half_expr}), {layer}, "ffn_up", {half_expr});')
                lines.append("    #endif")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if quantization_emission:
        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        x_expr = arg_expr_by_name.get("x")
        y_expr = arg_expr_by_name.get("y")
        k_expr = arg_expr_by_name.get("k")
        rows_expr = arg_expr_by_name.get("rows")
        row_bytes_expr = activation_quantized_row_bytes_expr(quantization_emission, "_k")

        if x_expr and y_expr and k_expr and rows_expr:
            active_name = None
            if op_name in {"quantize_input_1", "quantize_input_2"}:
                active_name = f"ck_debug_mlp_gate_up_fp32_active_{seq_idx if seq_idx is not None else idx}"
                lines.append(
                    f"    const int {active_name} = debug_mlp_gate_up_fp32 || "
                    f"(debug_mlp_gate_up_fp32_layer == {layer});"
                )
                lines.append(f"    ck_debug_mlp_gate_up_fp32_input = {x_expr};")
                lines.append(f"    if (!{active_name}) {{")
            if profile:
                lines.append("    CK_PROFILE_BEGIN();")
            lines.extend([
                "    {",
                f"        const float *_x_base = (const float*)({x_expr});",
                f"        uint8_t *_y_base = (uint8_t*)({y_expr});",
                f"        const int _k = (int)({k_expr});",
                f"        const int _rows = (int)({rows_expr});",
                f"        const size_t _row_bytes = {row_bytes_expr};",
                "        for (int _t = 0; _t < _rows; ++_t) {",
                f"            {function}(_x_base + (size_t)_t * (size_t)_k, (void*)(_y_base + (size_t)_t * _row_bytes), _k);",
                "        }",
                "    }",
            ])
            if profile:
                lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
            if active_name is not None:
                lines.append("    }")
            if seq_idx is not None:
                lines.append(f"    if (stop_seq == {seq_idx}) return;")
            return "\n".join(lines)

    if op_name == "mamba_selective_scan" and function == "mamba2_selective_scan_f32":
        by_name = {str(arg.get("name", "")).lower(): str(arg.get("expr", "0")) for arg in args}
        update_args = [
            by_name.get("state_init", "0"),
            by_name.get("x", "0"),
            by_name.get("dt", "0"),
            by_name.get("a", "0"),
            by_name.get("b", "0"),
            by_name.get("c", "0"),
            by_name.get("d", "0"),
            by_name.get("state_out", "0"),
            by_name.get("y", "0"),
            "1",
            by_name.get("num_heads", "0"),
            by_name.get("head_dim", "0"),
            by_name.get("state_dim", "0"),
            by_name.get("num_groups", "0"),
        ]
        if profile:
            lines.append(f"    CK_PROFILE_BEGIN();")
        lines.append("    mamba2_selective_state_update_decode_f32(")
        for i, expr in enumerate(update_args):
            comma = "," if i < len(update_args) - 1 else ""
            lines.append(f"        {expr}{comma}")
        lines.append("    );")
        if profile:
            lines.append(f'    CK_PROFILE_END("decode", "mamba2_selective_state_update_decode_f32", "{op_name}", {layer}, {profile_coordinates(op)});')
        if seq_idx is not None:
            lines.append(f"    if (stop_seq == {seq_idx}) return;")
        return "\n".join(lines)

    if op_name == "recurrent_core":
        pre_args = {
            str(arg.get("name", "")).lower(): str(arg.get("expr", ""))
            for arg in args
            if str(arg.get("name", "")) and str(arg.get("expr", ""))
        }
        state_in = pre_args.get("state_in")
        num_heads = pre_args.get("num_heads") or pre_args.get("groups")
        state_dim = pre_args.get("state_dim") or pre_args.get("head_dim")
        if state_in and num_heads and state_dim:
            raw_state_in = (
                state_in.replace("(const float*)", "")
                .replace("(float*)", "")
                .replace("(void*)", "")
                .strip()
            )
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "state_predelta", '
                f'(const float*){raw_state_in}, ({num_heads}) * ({state_dim}) * ({state_dim}));'
            )

    if profile:
        lines.append(f"    CK_PROFILE_BEGIN();")
    if not args:
        lines.append(f"    {function}();")
        if profile:
            lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')
        return _return_lines(append_stop=True)

    # Capture before in-place consumers can modify the operand.
    dump_vision = dump and dump_mode == VISION_DUMP_MODE
    if dump_vision:
        for name, probe in VISION_INPUT_PROBES.items():
            if op_name != probe.consumer or not probe.accepts(function):
                continue
            bound = {a["name"]: a["expr"] for a in args}
            count = " * ".join(f"({bound[key]})" for key in probe.dimensions)
            lines.extend([
                "    #ifdef CK_PARITY_DUMP",
                f'    if (ck_dump_filter_token_matches(getenv("CK_PARITY_OP_FILTER"), "{name}"))',
                f'        ck_dump_tensor({bound[probe.slot]}, {layer}, "{name}", {count});',
                "    #endif",
            ])

    lines.append(f"    {function}(")
    for i, arg in enumerate(args):
        expr = arg.get("expr", "0")
        comma = "," if i < len(args) - 1 else ""
        lines.append(f"        {expr}{comma}")
    lines.append("    );")
    if profile:
        lines.append(f'    CK_PROFILE_END("decode", "{function}", "{op_name}", {layer}, {profile_coordinates(op)});')

    arg_expr_by_name_for_hidden: Dict[str, str] = {}
    for arg in args:
        nm = str(arg.get("name", "")).lower()
        ex = str(arg.get("expr", ""))
        if nm and ex and nm not in arg_expr_by_name_for_hidden:
            arg_expr_by_name_for_hidden[nm] = ex

    def _hidden_arg(*names: str) -> str | None:
        for nm in names:
            ex = arg_expr_by_name_for_hidden.get(nm.lower())
            if ex:
                return ex
        return None

    def _hidden_raw(expr: str | None) -> str | None:
        if not expr:
            return None
        return expr.replace("(float*)", "").replace("(void*)", "").strip()

    def _mul_expr(*terms: str | None) -> str | None:
        non_empty = [t for t in terms if t and str(t) != "0"]
        if not non_empty:
            return None
        return " * ".join(f"({t})" for t in non_empty)

    def _hidden_count(*names: str, default: str = "EMBED_DIM") -> str:
        for nm in names:
            ex = arg_expr_by_name_for_hidden.get(nm.lower())
            if ex:
                return ex
        return default

    def _hidden_token_count() -> str | None:
        for nm in ("num_tokens", "tokens", "token_count", "rows", "n_tokens", "m"):
            ex = arg_expr_by_name_for_hidden.get(nm)
            if ex:
                return ex
        return None

    def _semantic_checkpoint_tensor(default: str) -> str:
        checkpoints = op.get("semantic_checkpoints")
        if not isinstance(checkpoints, list):
            return default
        tensors = [
            str(checkpoint.get("tensor", "")).strip()
            for checkpoint in checkpoints
            if isinstance(checkpoint, dict) and str(checkpoint.get("tensor", "")).strip()
        ]
        if default in tensors or not tensors:
            return default
        if len(tensors) == 1:
            return tensors[0]
        raise RuntimeError(
            f"operation {op_name!r} has ambiguous semantic checkpoint tensors {tensors}"
        )

    def _emit_hidden_export(expr: str | None, label: str, count_expr: str | None) -> None:
        raw_expr = _hidden_raw(expr)
        if raw_expr and count_expr:
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "{label}", '
                f'(const float*){raw_expr}, {count_expr});'
            )

    def _emit_hidden_export_last_row(
        expr: str | None,
        label: str,
        row_count_expr: str | None,
        row_stride_expr: str | None = None,
    ) -> None:
        raw_expr = _hidden_raw(expr)
        token_count_expr = _hidden_token_count()
        if raw_expr and row_count_expr and token_count_expr:
            stride_expr = row_stride_expr or row_count_expr
            lines.append(
                f'    if (({token_count_expr}) > 1) ck_debug_export_hidden(model, {layer}, "{label}_last", '
                f'(const float*)(((const float*){raw_expr}) + (((size_t)({token_count_expr}) - 1u) * (size_t)({stride_expr}))), '
                f'{row_count_expr});'
            )

    if op_name == "qkv_packed_proj":
        out_expr = _hidden_arg("output", "out", "c", "y")
        count_expr = _mul_expr(
            _hidden_arg("M", "rows", "tokens"),
            _hidden_arg("N", "out_dim"),
        )
        _emit_hidden_export(out_expr, "qkv_packed", count_expr)
        _emit_hidden_export_last_row(
            out_expr,
            "qkv_packed",
            _hidden_arg("N", "out_dim"),
        )
    elif op_name == "kv_a_proj":
        out_expr = _hidden_arg("output", "out", "c", "y")
        rows = _hidden_arg("M", "m", "rows", "tokens")
        width = _hidden_arg("N", "n", "out_dim")
        _emit_hidden_export(out_expr, "mla_kv_a", _mul_expr(rows, width))
        _emit_hidden_export_last_row(out_expr, "mla_kv_a", width)
    elif op_name == "kv_a_layernorm":
        out_expr = _hidden_arg("output", "out", "y")
        rows = _hidden_arg("tokens", "rows", "num_tokens")
        width = _hidden_arg("d_model", "kv_lora_rank")
        _emit_hidden_export(out_expr, "mla_kv_norm", _mul_expr(rows, width))
        _emit_hidden_export_last_row(out_expr, "mla_kv_norm", width)
    elif op_name == "kv_lora_decompress":
        rows = _hidden_arg("tokens", "rows", "num_tokens")
        heads = _hidden_arg("heads", "num_heads")
        _emit_hidden_export(
            _hidden_arg("k_nope"),
            "mla_k_nope",
            _mul_expr(rows, heads, _hidden_arg("qk_nope_dim")),
        )
        _emit_hidden_export(
            _hidden_arg("value", "v"),
            "mla_value",
            _mul_expr(rows, heads, _hidden_arg("v_dim", "v_head_dim")),
        )
    elif op_name == "partial_rope_concat":
        rows = _hidden_arg("tokens", "rows", "num_tokens")
        heads = _hidden_arg("heads", "num_heads")
        qk_width = (
            f"({_hidden_arg('qk_nope_dim')} + {_hidden_arg('qk_rope_dim')})"
            if _hidden_arg("qk_nope_dim") and _hidden_arg("qk_rope_dim")
            else None
        )
        count_expr = _mul_expr(rows, heads, qk_width)
        _emit_hidden_export(_hidden_arg("query", "q"), "mla_query", count_expr)
        _emit_hidden_export(_hidden_arg("key", "k"), "mla_key", count_expr)
    elif op_name == "mla_attention":
        _emit_hidden_export(
            _hidden_arg("output", "out"),
            "mla_context",
            _mul_expr(
                _hidden_arg("num_tokens", "tokens", "rows", "cache_len"),
                _hidden_arg("num_heads", "heads"),
                _hidden_arg("v_head_dim", "v_dim"),
            ),
        )
    elif op_name == "patchify":
        patch_h = f"(({_hidden_arg('H')}) / ({_hidden_arg('P')}))" if _hidden_arg("H") and _hidden_arg("P") else None
        patch_w = f"(({_hidden_arg('W')}) / ({_hidden_arg('P')}))" if _hidden_arg("W") and _hidden_arg("P") else None
        patch_dim = _mul_expr(_hidden_arg("C"), _hidden_arg("P"), _hidden_arg("P"))
        _emit_hidden_export(_hidden_arg("patches", "output", "out"), "vision_patchify", _mul_expr(patch_h, patch_w, patch_dim))
    elif op_name == "patch_projection_image":
        out_expr = _hidden_arg("output", "out", "c", "y")
        patch_h = (
            f"(({_hidden_arg('image_h', 'H')}) / ({_hidden_arg('patch_size', 'P')}))"
            if _hidden_arg("image_h", "H") and _hidden_arg("patch_size", "P")
            else None
        )
        patch_w = (
            f"(({_hidden_arg('image_w', 'W')}) / ({_hidden_arg('patch_size', 'P')}))"
            if _hidden_arg("image_w", "W") and _hidden_arg("patch_size", "P")
            else None
        )
        width_expr = _hidden_arg("out_channels", "N", "out_dim", "embed_dim")
        count_expr = _mul_expr(patch_h, patch_w, width_expr)
        _emit_hidden_export(out_expr, "vision_patch_projection", count_expr)
        _emit_hidden_export_last_row(out_expr, "vision_patch_projection", width_expr)
    elif op_name in ("patch_proj", "patch_proj_aux"):
        out_expr = _hidden_arg("output", "out", "c", "y")
        count_expr = _mul_expr(_hidden_arg("M", "rows", "tokens"), _hidden_arg("N", "out_dim", "embed_dim"))
        label = "vision_patch_proj_aux" if op_name == "patch_proj_aux" else "vision_patch_proj"
        _emit_hidden_export(out_expr, label, count_expr)
        _emit_hidden_export_last_row(out_expr, label, _hidden_arg("N", "out_dim", "embed_dim"))
    elif op_name in ("position_embeddings", "patch_bias_add", "add_stream"):
        out_expr = _hidden_arg("x", "main_inout", "output", "out", "c", "y")
        if op_name == "patch_bias_add":
            count_expr = _mul_expr(
                _hidden_arg("rows", "tokens", "num_tokens"),
                _hidden_arg("dim", "embed_dim"),
            )
        else:
            count_expr = _mul_expr(
                _hidden_arg("grid_h", "rows", "tokens"),
                _hidden_arg("grid_w"),
                _hidden_arg("embed_dim"),
            )
        label = {
            "position_embeddings": "vision_position_embeddings",
            "patch_bias_add": "vision_patch_bias",
            "add_stream": "vision_patch_sum",
        }.get(op_name, op_name)
        _emit_hidden_export(out_expr, label, count_expr)
    elif op_name == "spatial_merge":
        out_expr = _hidden_arg("output", "out", "c", "y")
        grid_h = _hidden_arg("grid_h")
        grid_w = _hidden_arg("grid_w")
        embed_dim = _hidden_arg("embed_dim")
        merge = _hidden_arg("merge_size")
        function = str(op.get("function") or "")
        if function == "spatial_average_pool_contiguous" and grid_h and grid_w and embed_dim and merge:
            count_expr = _mul_expr(f"({grid_h}) / ({merge})", f"({grid_w}) / ({merge})", embed_dim)
            valid = f"({grid_h}) > 0 && ({grid_w}) > 0 && ({embed_dim}) > 0 && ({merge}) > 0"
        elif function == "spatial_merge_2x2" and grid_h and grid_w and embed_dim:
            count_expr = _mul_expr(f"({grid_h}) / 2", f"({grid_w}) / 2", "4", embed_dim)
            valid = f"({grid_h}) > 0 && ({grid_w}) > 0 && ({embed_dim}) > 0"
        elif function == "spatial_merge_contiguous_tiled" and grid_h and grid_w and embed_dim and merge:
            count_expr = _mul_expr(f"(({grid_h}) * ({grid_w})) / (({merge}) * ({merge}))", merge, merge, embed_dim)
            valid = f"({grid_h}) > 0 && ({grid_w}) > 0 && ({embed_dim}) > 0 && ({merge}) > 0"
        else:
            count_expr = None
            valid = None
        if count_expr and valid:
            count_expr = f"(({valid}) ? ({count_expr}) : 0)"
        _emit_hidden_export(out_expr, "vision_spatial_merge", count_expr)
    elif op_name == "projector_prep":
        out_expr = _hidden_arg("output", "out", "c", "y")
        count_expr = _mul_expr(_hidden_arg("tokens", "rows", "M"), _hidden_arg("dim", "embed_dim", "K"))
        _emit_hidden_export(out_expr, "vision_projector_prep", count_expr)
        _emit_hidden_export_last_row(out_expr, "vision_projector_prep", _hidden_arg("dim", "embed_dim", "K"))
    elif op_name in ("projector_fc1", "projector_fc2"):
        out_expr = _hidden_arg("output", "out", "c", "y")
        count_expr = _mul_expr(_hidden_arg("M", "rows", "tokens"), _hidden_arg("N", "out_dim", "embed_dim"))
        label = "vision_projector_out" if op_name == "projector_fc2" else "vision_projector_fc1"
        _emit_hidden_export(out_expr, label, count_expr)
        _emit_hidden_export_last_row(out_expr, label, _hidden_arg("N", "out_dim", "embed_dim"))
    elif op_name in ("projector_gelu", "branch_gelu"):
        out_expr = _hidden_arg("data", "x", "output", "out")
        label = "vision_projector_gelu" if op_name == "projector_gelu" else "vision_branch_gelu"
        _emit_hidden_export(out_expr, label, _hidden_arg("n", "dim", "elements"))
    elif op_name == "split_qkv_packed":
        rows = _hidden_arg("rows", "num_tokens", "tokens")
        _emit_hidden_export(_hidden_arg("q"), "q_proj", _mul_expr(rows, _hidden_arg("q_dim")))
        _emit_hidden_export(_hidden_arg("k"), "k_proj", _mul_expr(rows, _hidden_arg("k_dim")))
        _emit_hidden_export(_hidden_arg("v"), "v_proj", _mul_expr(rows, _hidden_arg("v_dim")))
    elif op_name in ("q_proj", "k_proj", "v_proj"):
        # Quantized providers with specialized emission export their outputs
        # before returning. Keep the generic fallback observable as well, for
        # providers such as compact Q5_K GEMV that use the call-ready ABI.
        if function.startswith("gemm_"):
            projection_count = _mul_expr(
                _hidden_arg("M", "rows", "tokens"),
                _hidden_arg("N", "out_dim"),
            )
        else:
            projection_count = _hidden_arg("M", "N", "out_dim")
        _emit_hidden_export(
            _hidden_arg("y", "output", "out", "c"),
            op_name,
            projection_count,
        )
    elif op_name == "attention_gate_projection":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "attn_gate",
            _mul_expr(
                _hidden_arg("rows", "num_tokens", "tokens"),
                _hidden_arg("N", "n", "gate_dim"),
            ),
        )
    elif op_name == "split_q_gate":
        _emit_hidden_export(
            _hidden_arg("gate"),
            "attn_gate",
            _mul_expr(_hidden_arg("rows", "num_tokens", "tokens"), _hidden_arg("gate_dim")),
        )
    elif op_name == "bias_add" and op.get("bias_for") in {
        "q_proj",
        "k_proj",
        "v_proj",
    }:
        # Decode keeps Q/K/V bias as separate operations while prefill providers
        # fuse it. Export the shared post-bias boundary for phase-safe X-ray.
        label = f"{op['bias_for']}_post_bias"
        _emit_hidden_export(_hidden_arg("a", "y", "output", "out"), label, _hidden_arg("n", "N"))
    elif op_name in ("rope_qk", "mrope_qk"):
        q_count = _mul_expr(
            _hidden_arg("num_heads"),
            _hidden_arg("num_tokens", "tokens", "rows"),
            _hidden_arg("aligned_head_dim", "head_dim"),
        )
        k_count = _mul_expr(
            _hidden_arg("num_kv_heads", "num_heads"),
            _hidden_arg("num_tokens", "tokens", "rows"),
            _hidden_arg("aligned_head_dim", "head_dim"),
        )
        _emit_hidden_export(_hidden_arg("q"), "rope_q", q_count)
        _emit_hidden_export(_hidden_arg("k"), "rope_k", k_count)
    elif op_name == "v_norm":
        _emit_hidden_export(
            _hidden_arg("output", "out", "y"), "v_norm",
            _mul_expr(
                _hidden_arg("num_kv_heads", "num_heads"),
                _hidden_arg("num_tokens", "tokens", "rows"),
                _hidden_arg("aligned_head_dim", "head_dim"),
            ),
        )
    elif op_name in ("rope_q", "rope_k"):
        tensor_name = "q" if op_name == "rope_q" else "k"
        heads_name = "num_heads" if op_name == "rope_q" else "num_kv_heads"
        count = _mul_expr(
            _hidden_arg(heads_name),
            _hidden_arg("num_tokens", "tokens", "rows"),
            _hidden_arg("aligned_head_dim", "head_dim"),
        )
        _emit_hidden_export(_hidden_arg(tensor_name), op_name, count)
    elif op_name in ("out_proj", "attn_out_proj"):
        out_expr = _hidden_arg("output", "out", "c", "y")
        count_expr = _mul_expr(
            _hidden_arg("M", "rows", "tokens", "_m"),
            _hidden_arg("N", "out_dim", "embed_dim", "_output_dim"),
        )
        _emit_hidden_export(out_expr, "out_proj", count_expr)
        _emit_hidden_export_last_row(out_expr, "out_proj", _hidden_arg("N", "out_dim", "embed_dim"))
    elif op_name in (
        "attn",
        "attn_sliding",
        "attn_shared_kv",
        "attn_sliding_shared_kv",
        "qsa_attention",
    ):
        out_expr = _hidden_arg("out_token", "output", "out", "c", "y")
        count_expr = _mul_expr(
            _hidden_arg("num_heads", "query_heads"),
            _hidden_arg("num_tokens", "q_tokens", "tokens", "rows"),
            _hidden_arg("aligned_head_dim", "head_dim"),
        )
        _emit_hidden_export(
            out_expr,
            _semantic_checkpoint_tensor("attn_pregate"),
            count_expr,
        )
        if dump and out_expr:
            lines.append("    #ifdef CK_PARITY_DUMP")
            if function.startswith("attention_forward_full_head_major"):
                heads = _hidden_arg("num_heads", "query_heads")
                rows = _hidden_arg("num_tokens", "q_tokens", "tokens", "rows")
                logical_width = _hidden_arg("head_dim")
                physical_width = _hidden_arg("aligned_head_dim") or logical_width
                if not all((heads, rows, logical_width, physical_width)):
                    raise ValueError("full head-major attention parity dump requires resolved geometry")
                lines.append(
                    f'    ck_dump_tensor_head_major_token_major_strided((float*){_hidden_raw(out_expr)}, '
                    f'{layer}, "kqv_out", {heads}, {rows}, {logical_width}, {physical_width});'
                )
            else:
                lines.append(
                    f'    ck_dump_tensor((float*){_hidden_raw(out_expr)}, {layer}, '
                    '"kqv_out", NUM_HEADS * HEAD_DIM);'
                )
            lines.append("    #endif")
    elif op_name in ("attn_gate_sigmoid_mul", "attn_gate_softplus_mul"):
        out_expr = _hidden_arg("output", "out", "y")
        count_expr = _mul_expr(
            _hidden_arg("num_heads"),
            _hidden_arg("rows", "num_tokens", "tokens"),
            _hidden_arg("state_dim", "aligned_head_dim", "head_dim"),
        )
        _emit_hidden_export(out_expr, "attn_out", count_expr)
    elif op_name == "hyper_stream_expand":
        output = _hidden_arg("output", "out")
        count = _mul_expr(
            _hidden_arg("rows", "tokens"),
            _hidden_arg("streams"),
            _hidden_arg("hidden_dim", "embed_dim"),
        )
        _emit_hidden_export(output, "hyper_stream", count)
    elif op_name in {"hyper_mix_attn", "hyper_mix_mlp", "hyper_mix_final"}:
        mixed = _hidden_arg("mixed_output", "output", "out")
        injection = _hidden_arg("injection_output")
        normalized = _hidden_arg("normalized_scratch")
        dynamic = _hidden_arg("dynamic_scratch")
        gate = _hidden_arg("mix_scratch")
        rows = _hidden_arg("rows", "tokens")
        hidden = _hidden_arg("hidden_dim", "embed_dim")
        streams = _hidden_arg("streams")
        dynamic_dim = _hidden_arg("dynamic_dim")
        if op_name == "hyper_mix_attn":
            checkpoint_prefix = "attn_hyper"
            mixed_label = "attn_mixed_input"
            injection_label = "attn_injection_weights"
        elif op_name == "hyper_mix_mlp":
            checkpoint_prefix = "mlp_hyper"
            mixed_label = "mlp_mixed_input"
            injection_label = "mlp_injection_weights"
        else:
            checkpoint_prefix = "final_hyper"
            mixed_label = "final_hidden"
            injection_label = "final_injection_weights"
        _emit_hidden_export(
            normalized,
            f"{checkpoint_prefix}_norm",
            _mul_expr(rows, streams, hidden),
        )
        _emit_hidden_export(
            dynamic,
            f"{checkpoint_prefix}_dynamic",
            _mul_expr(rows, dynamic_dim),
        )
        _emit_hidden_export(
            gate,
            f"{checkpoint_prefix}_gate",
            _mul_expr(rows, streams, hidden),
        )
        _emit_hidden_export(mixed, mixed_label, _mul_expr(rows, hidden))
        _emit_hidden_export(injection, injection_label, _mul_expr(rows, streams))
    elif op_name in {"hyper_inject_attn", "hyper_inject_mlp"}:
        output = _hidden_arg("output", "out")
        label = "after_attn_hyper" if op_name == "hyper_inject_attn" else "layer_out"
        count = _mul_expr(
            _hidden_arg("rows", "tokens"),
            _hidden_arg("streams"),
            _hidden_arg("hidden_dim", "embed_dim"),
        )
        _emit_hidden_export(output, label, count)
    elif op_name == "ple_ngram_embed":
        output = _hidden_arg("output", "embedding_output")
        ngram_history = _hidden_arg("ngram_size")
        if ngram_history:
            ngram_history = f"(({_hidden_raw(ngram_history)}) - 1)"
        count = _mul_expr(
            _hidden_arg("rows", "tokens"),
            ngram_history,
            _hidden_arg("heads_per_ngram"),
            _hidden_arg("head_dim"),
        )
        _emit_hidden_export(output, "ple_embedding", count)
    elif op_name in {"ple_key_proj", "ple_value_proj"}:
        output = _hidden_arg("C", "output", "out", "y")
        rows = _hidden_arg("M", "m", "rows", "tokens")
        width = _hidden_arg("N", "n", "out_dim")
        label = "ple_key_projected" if op_name == "ple_key_proj" else "ple_value_projected"
        _emit_hidden_export(output, label, _mul_expr(rows, width))
    elif op_name == "ple_gate_conv_inject":
        output = _hidden_arg("hyper_output", "output", "out")
        key_norm = _hidden_arg("key_norm_scratch")
        query_norm = _hidden_arg("query_norm_scratch")
        gated = _hidden_arg("gated_scratch")
        conv_norm = _hidden_arg("conv_norm_scratch")
        count = _mul_expr(
            _hidden_arg("rows", "tokens"),
            _hidden_arg("streams"),
            _hidden_arg("hidden_dim", "embed_dim"),
        )
        _emit_hidden_export(key_norm, "ple_key_normed", count)
        _emit_hidden_export(query_norm, "ple_query_normed", count)
        _emit_hidden_export(gated, "ple_gated_value", count)
        _emit_hidden_export(conv_norm, "ple_conv_normed", count)
        _emit_hidden_export(output, "ple_layer_out", count)
    elif op_name == "residual_add":
        out_expr = _hidden_arg("output", "out", "c", "y")
        residual_expr = _hidden_arg("b")
        row_dim = _hidden_arg("aligned_embed_dim", "embed_dim", "dim") or "EMBED_DIM"
        count_expr = _mul_expr(_hidden_arg("tokens", "num_tokens", "rows"), row_dim)
        if op_instance_idx == 0 and residual_expr:
            _emit_hidden_export(residual_expr, "after_attn_residual", count_expr)
            _emit_hidden_export_last_row(residual_expr, "after_attn_residual", row_dim)
        elif op_instance_idx == 1 and residual_expr:
            _emit_hidden_export(residual_expr, "ffn_residual", count_expr)
            _emit_hidden_export_last_row(residual_expr, "ffn_residual", row_dim)
        if out_expr:
            if op_instance_idx == 0:
                _emit_hidden_export(out_expr, "after_attn", count_expr)
                _emit_hidden_export_last_row(out_expr, "after_attn", row_dim)
            elif op_instance_idx == 1:
                _emit_hidden_export(out_expr, "layer_out", count_expr)
                _emit_hidden_export_last_row(out_expr, "layer_out", row_dim)
    elif op_name == "layernorm":
        out_expr = _hidden_arg("output", "out", "x", "y")
        count_expr = _mul_expr(
            _hidden_arg("tokens", "num_tokens", "rows"),
            _hidden_arg("d_model", "embed_dim", "dim"),
        )
        if str(section or "") == "footer":
            label = "post_ln"
        elif op_instance_idx == 0:
            label = "ln1"
        elif op_instance_idx == 1:
            label = "ffn_inp_normed"
        else:
            label = "layernorm"
        _emit_hidden_export(out_expr, label, count_expr)
        _emit_hidden_export_last_row(
            out_expr,
            label,
            _hidden_arg("d_model", "embed_dim", "dim"),
        )
    elif op_name == "block_rmsnorm":
        out_expr = _hidden_arg("output", "out", "x", "y")
        input_expr = _hidden_arg("input", "x")
        count_expr = _mul_expr(
            _hidden_arg("tokens", "num_tokens", "rows"),
            _hidden_arg("d_model", "aligned_embed_dim", "embed_dim", "dim"),
        ) or "EMBED_DIM"
        label = "block_rmsnorm" if op_instance_idx == 0 else "ffn_norm"
        if op_instance_idx == 1:
            _emit_hidden_export(input_expr, "ffn_input", count_expr)
            _emit_hidden_export_last_row(input_expr, "ffn_input", "EMBED_DIM")
        _emit_hidden_export(out_expr, label, count_expr)
        _emit_hidden_export_last_row(out_expr, label, "EMBED_DIM")
    elif op_name in {"rmsnorm", "attn_norm"}:
        out_expr = _hidden_arg("output", "out", "x", "y")
        count_expr = _mul_expr(
            _hidden_arg("tokens", "num_tokens", "rows"),
            _hidden_arg("d_model", "aligned_embed_dim", "embed_dim", "dim"),
        ) or "EMBED_DIM"
        if op_name == "attn_norm":
            _emit_hidden_export(out_expr, "attn_norm", count_expr)
            _emit_hidden_export_last_row(out_expr, "attn_norm", "EMBED_DIM")
        elif op_instance_idx == 0:
            _emit_hidden_export(out_expr, "block_rmsnorm", count_expr)
            _emit_hidden_export_last_row(out_expr, "block_rmsnorm", "EMBED_DIM")
        elif op_instance_idx == 1:
            _emit_hidden_export(out_expr, "ffn_norm", count_expr)
            _emit_hidden_export_last_row(out_expr, "ffn_norm", "EMBED_DIM")
        else:
            _emit_hidden_export(out_expr, "rmsnorm", "EMBED_DIM")
            _emit_hidden_export_last_row(out_expr, "rmsnorm", "EMBED_DIM")
    elif op_name == "post_attention_norm":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y"))
        if out_expr:
            count_expr = _mul_expr(
                _hidden_arg("tokens", "num_tokens", "rows"),
                _hidden_arg("d_model", "aligned_embed_dim", "embed_dim", "dim"),
            ) or "EMBED_DIM"
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "post_attn_norm", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "post_attn_norm", "EMBED_DIM")
    elif op_name in ("ffn_norm", "post_ffn_norm"):
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y"))
        if out_expr:
            count_expr = _mul_expr(
                _hidden_arg("tokens", "num_tokens", "rows"),
                _hidden_arg("d_model", "aligned_embed_dim", "embed_dim", "dim"),
            ) or "EMBED_DIM"
            _emit_hidden_export(out_expr, op_name, count_expr)
            _emit_hidden_export_last_row(out_expr, op_name, "EMBED_DIM")
    elif op_name == "moe_router":
        output = _hidden_arg("C", "output", "out", "y")
        rows = _hidden_arg("M", "m", "rows", "tokens")
        width = _hidden_arg("N", "n", "n_experts")
        _emit_hidden_export(output, "moe_router_logits", _mul_expr(rows, width))
        _emit_hidden_export_last_row(output, "moe_router_logits", width)
    elif op_name in ("group_limited_topk_router", "full_softmax_topk_router"):
        indices = _hidden_arg("indices")
        weights = _hidden_arg("weights")
        rows = _hidden_arg("rows", "M", "m", "tokens")
        width = _hidden_arg("top_k")
        raw_indices = _hidden_raw(indices)
        count = _mul_expr(rows, width)
        if raw_indices and count:
            lines.append(
                f'    ck_debug_export_hidden_i32(model, {layer}, "moe_selected_experts", '
                f'(const int32_t*){raw_indices}, {count});'
            )
        _emit_hidden_export(weights, "moe_routing_weights", _mul_expr(rows, width))
        _emit_hidden_export_last_row(weights, "moe_routing_weights", width)
    elif op_name in ("moe_swiglu_expert_mlp", "moe_swiglu_packed_expert_mlp"):
        output = _hidden_arg("output", "out")
        rows = _hidden_arg("rows", "M", "m", "tokens")
        width = _hidden_arg("hidden_dim", "embed_dim") or "EMBED_DIM"
        _emit_hidden_export(output, "moe_routed_output", _mul_expr(rows, width))
        _emit_hidden_export_last_row(output, "moe_routed_output", width)
    elif op_name in ("shared_swiglu_expert_mlp", "gated_shared_swiglu_expert_mlp"):
        output = _hidden_arg("output", "out")
        rows = _hidden_arg("rows", "M", "m", "tokens")
        width = _hidden_arg("hidden_dim", "embed_dim") or "EMBED_DIM"
        _emit_hidden_export(output, "moe_combined_output", _mul_expr(rows, width))
        _emit_hidden_export_last_row(output, "moe_combined_output", width)
    elif op_name == "farskip_routed_shared_combine":
        rows = _hidden_arg("rows", "M", "m", "tokens")
        width = _hidden_arg("hidden_dim", "embed_dim") or "EMBED_DIM"
        main_output = _hidden_arg("main_output")
        routed_free_output = _hidden_arg("routed_free_output")
        _emit_hidden_export(main_output, "layer_out", _mul_expr(rows, width))
        _emit_hidden_export_last_row(main_output, "layer_out", width)
        _emit_hidden_export(routed_free_output, "routed_free_out", _mul_expr(rows, width))
        _emit_hidden_export_last_row(routed_free_output, "routed_free_out", width)
    elif op_name == "mlp_gate_up":
        out_expr = _hidden_arg("output", "out", "c", "y")
        rows_expr = _hidden_arg("m", "M", "rows", "tokens")
        width_expr = _hidden_arg("n", "N", "out_dim")
        count_expr = _mul_expr(rows_expr, width_expr) or width_expr or rows_expr
        _emit_hidden_export(out_expr, "mlp_gate_up", count_expr)
        _emit_hidden_export_last_row(out_expr, "mlp_gate_up", width_expr or count_expr)
    elif op_name == "qk_norm":
        q_expr = _hidden_raw(_hidden_arg("q"))
        k_expr = _hidden_raw(_hidden_arg("k"))
        tokens = _hidden_arg("num_tokens", "tokens", "rows")
        if not tokens:
            raise ValueError("qk_norm capture requires the provider's token extent")
        q_count = _mul_expr(_hidden_arg("num_heads") or "NUM_HEADS", tokens, _hidden_arg("aligned_head_dim", "head_dim") or "HEAD_DIM")
        k_count = _mul_expr(_hidden_arg("num_kv_heads") or "NUM_KV_HEADS", tokens, _hidden_arg("aligned_head_dim", "head_dim") or "HEAD_DIM")
        if q_expr and q_count:
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "qk_norm_q", (const float*){q_expr}, {q_count});')
        if k_expr and k_count:
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "qk_norm_k", (const float*){k_expr}, {k_count});')
    elif op_name in ("q_norm", "k_norm"):
        tensor_name = "q" if op_name == "q_norm" else "k"
        label = "qk_norm_q" if op_name == "q_norm" else "qk_norm_k"
        heads_name = "num_heads" if op_name == "q_norm" else "num_kv_heads"
        tensor = _hidden_raw(_hidden_arg(tensor_name))
        count = _mul_expr(
            _hidden_arg(heads_name),
            _hidden_arg("num_tokens", "tokens", "rows"),
            _hidden_arg("aligned_head_dim", "head_dim"),
        )
        if tensor and count:
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "{label}", '
                f'(const float*){tensor}, {count});'
            )
    elif op_name == "rope_qk":
        q_expr = _hidden_raw(_hidden_arg("q"))
        k_expr = _hidden_raw(_hidden_arg("k"))
        q_count = _mul_expr(_hidden_arg("num_heads") or "NUM_HEADS", _hidden_arg("aligned_head_dim", "head_dim") or "HEAD_DIM")
        k_count = _mul_expr(_hidden_arg("num_kv_heads") or "NUM_KV_HEADS", _hidden_arg("aligned_head_dim", "head_dim") or "HEAD_DIM")
        if q_expr and q_count:
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "rope_q", (const float*){q_expr}, {q_count});')
        if k_expr and k_count:
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "rope_k", (const float*){k_expr}, {k_count});')
    elif op_name in ("silu_mul", "swiglu"):
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y", "data"))
        if out_expr:
            width_expr = _hidden_arg("dim", "n", "intermediate_dim")
            count_expr = _mul_expr(
                _hidden_arg("tokens", "num_tokens", "rows"),
                width_expr,
            ) or _hidden_count("dim", "n", "intermediate_dim", default="INTERMEDIATE_DIM")
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "mlp_swiglu", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "mlp_swiglu", width_expr or count_expr)
    elif op_name == "geglu":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y", "data"))
        if out_expr:
            width_expr = _hidden_count("dim", "n", "intermediate_dim", default="INTERMEDIATE_DIM")
            count_expr = _mul_expr(_hidden_token_count(), width_expr) or width_expr
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "mlp_geglu", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "mlp_geglu", width_expr)
    elif op_name == "mlp_up":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "c", "y"))
        if out_expr:
            rows_expr = _hidden_arg("m", "M", "rows")
            width_expr = _hidden_arg("n", "N", "out_dim", "intermediate_dim")
            count_expr = _mul_expr(rows_expr, width_expr) or width_expr or rows_expr or "INTERMEDIATE_DIM"
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "mlp_up", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "mlp_up", width_expr or count_expr)
    elif op_name == "gelu":
        out_expr = _hidden_raw(_hidden_arg("data", "x", "output", "out"))
        if out_expr:
            count_expr = _hidden_count("n", "dim", default="INTERMEDIATE_DIM")
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "ffn_gelu", (const float*){out_expr}, {count_expr});')
    elif op_name == "relu2":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y"))
        if out_expr:
            count_expr = _hidden_count("n", "dim", "intermediate_dim", default="INTERMEDIATE_DIM")
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "relu2", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "relu2", count_expr)
    elif op_name == "mlp_down":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "c", "y"))
        if out_expr:
            rows_expr = _hidden_arg("m", "M", "rows")
            width_expr = _hidden_arg("n", "N", "out_dim", "embed_dim")
            count_expr = _mul_expr(rows_expr, width_expr) or width_expr or rows_expr or "EMBED_DIM"
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "mlp_down", (const float*){out_expr}, {count_expr});')
            _emit_hidden_export_last_row(out_expr, "mlp_down", width_expr or count_expr)
    elif op_name == "mamba_in_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "mamba_in_proj",
            _hidden_count("m", "M", "rows", "out_dim", default="0"),
        )
    elif op_name == "mamba_in_proj_split":
        _emit_hidden_export(_hidden_arg("gate", "z"), "mamba_gate", _hidden_count("intermediate_dim", "inner_dim", default="INTERMEDIATE_SIZE"))
        _emit_hidden_export(_hidden_arg("hidden_bc", "conv_qkv", "x"), "mamba_hidden_bc", _hidden_count("conv_dim", default="0"))
        _emit_hidden_export(_hidden_arg("dt"), "mamba_dt_raw", _hidden_count("num_heads", default="0"))
    elif op_name == "mamba_conv1d_silu":
        _emit_hidden_export(_hidden_arg("conv_out", "out", "y"), "mamba_conv", _hidden_count("conv_dim", default="0"))
    elif op_name == "mamba_dt_softplus":
        _emit_hidden_export(_hidden_arg("dt_out", "out", "y"), "mamba_dt", _hidden_count("num_heads", default="0"))
    elif op_name == "mamba_selective_scan":
        _emit_hidden_export(_hidden_arg("y", "out"), "mamba_scan_y", _mul_expr(_hidden_arg("num_heads") or "0", _hidden_arg("head_dim") or "0"))
    elif op_name == "mamba_rmsnorm_gate":
        _emit_hidden_export(_hidden_arg("out", "y"), "mamba_normed", _hidden_count("inner_dim", "intermediate_dim", default="INTERMEDIATE_SIZE"))
    elif op_name == "mamba_out_proj":
        _emit_hidden_export(_hidden_arg("output", "out", "c", "y"), "mamba_out_proj", "EMBED_DIM")
    elif op_name == "gemma4_per_layer_prepare":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "per_layer_input", "y"))
        if out_expr:
            count_expr = _hidden_count("tokens", "rows", "n", default="1")
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "gemma4_per_layer_prepare", '
                f'(const float*){out_expr}, ({count_expr}) * NUM_LAYERS * 256);'
            )
            _emit_hidden_export_last_row(out_expr, "gemma4_per_layer_prepare", "NUM_LAYERS * 256", "NUM_LAYERS * 256")
    elif op_name == "gemma4_per_layer_embed":
        out_expr = _hidden_raw(_hidden_arg("hidden", "output", "out", "x", "y"))
        if out_expr:
            count_expr = _hidden_count("tokens", "rows", "num_tokens", default="1")
            lines.append(
                f'    ck_debug_export_hidden(model, {layer}, "gemma4_per_layer_embed", '
                f'(const float*){out_expr}, ({count_expr}) * EMBED_DIM);'
            )
            _emit_hidden_export_last_row(out_expr, "gemma4_per_layer_embed", "EMBED_DIM")
    elif op_name == "recurrent_qkv_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "linear_attn_qkv_mixed",
            _hidden_count("m", "n", "rows", "dim", default="0"),
        )
    elif op_name == "recurrent_gate_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "z",
            _hidden_count("m", "n", "rows", "dim", default="0"),
        )
    elif op_name == "recurrent_alpha_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "alpha",
            _mul_expr(_hidden_arg("m", "M", "rows"), _hidden_arg("n", "N", "dim"))
            or _hidden_count("n", "N", "dim", "m", "M", "rows", default="0"),
        )
    elif op_name == "recurrent_beta_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "beta",
            _mul_expr(_hidden_arg("m", "M", "rows"), _hidden_arg("n", "N", "dim"))
            or _hidden_count("n", "N", "dim", "m", "M", "rows", default="0"),
        )
    elif op_name == "recurrent_dt_gate":
        gate_count = _mul_expr(_hidden_arg("rows"), _hidden_arg("num_heads"), _hidden_arg("state_dim")) or _mul_expr(_hidden_arg("rows"), _hidden_arg("dim"))
        _emit_hidden_export(
            _hidden_arg("gate", "output", "out"),
            "gate",
            gate_count,
        )
    elif op_name == "recurrent_conv_state_update":
        q_dim = _hidden_arg("q_dim")
        k_dim = _hidden_arg("k_dim")
        v_dim = _hidden_arg("v_dim")
        history_len = _hidden_arg("history_len")
        num_tokens = _hidden_arg("num_tokens")
        width_expr = f"({history_len}) + ({num_tokens})" if history_len and num_tokens else None
        channel_expr = f"({q_dim}) + ({k_dim}) + ({v_dim})" if q_dim and k_dim and v_dim else None
        _emit_hidden_export(
            _hidden_arg("conv_x"),
            "conv_input",
            _mul_expr(_hidden_arg("num_seqs"), channel_expr, width_expr),
        )
    elif op_name == "recurrent_ssm_conv":
        _emit_hidden_export(
            _hidden_arg("out", "output"),
            "conv_output_raw",
            _mul_expr(_hidden_arg("num_tokens"), _hidden_arg("num_channels")),
        )
    elif op_name == "recurrent_silu":
        _emit_hidden_export(
            _hidden_arg("out", "output"),
            "conv_output_silu",
            _mul_expr(_hidden_arg("rows"), _hidden_arg("dim")),
        )
    elif op_name == "recurrent_split_conv_qkv":
        rows_expr = _hidden_arg("rows")
        q_dim = _hidden_arg("q_dim")
        k_dim = _hidden_arg("k_dim")
        v_dim = _hidden_arg("v_dim")
        _emit_hidden_export(_hidden_arg("q"), "q_conv", _mul_expr(rows_expr, q_dim))
        _emit_hidden_export(_hidden_arg("k"), "k_conv", _mul_expr(rows_expr, k_dim))
        _emit_hidden_export(_hidden_arg("v"), "v_conv_predelta", _mul_expr(rows_expr, v_dim))
    elif op_name == "recurrent_qk_l2_norm":
        rows_expr = _hidden_arg("rows")
        _emit_hidden_export(_hidden_arg("q"), "q_conv_predelta", _mul_expr(rows_expr, _hidden_arg("q_dim")))
        _emit_hidden_export(_hidden_arg("k"), "k_conv_predelta", _mul_expr(rows_expr, _hidden_arg("k_dim")))
    elif op_name == "recurrent_core":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "attn_output",
            _mul_expr(_hidden_arg("tokens", "num_tokens", "rows"), _hidden_arg("num_heads", "groups"), _hidden_arg("state_dim", "head_dim")),
        )
        _emit_hidden_export(
            _hidden_arg("state_out"),
            "new_state",
            _mul_expr(_hidden_arg("num_heads", "groups"), _hidden_arg("state_dim", "head_dim"), _hidden_arg("state_dim", "head_dim")),
        )
    elif op_name == "recurrent_norm_gate":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "final_output",
            _mul_expr(_hidden_arg("rows", "tokens"), _hidden_arg("num_heads", "groups"), _hidden_arg("head_dim", "state_dim")),
        )
    elif op_name == "recurrent_out_proj":
        _emit_hidden_export(
            _hidden_arg("output", "out", "c", "y"),
            "linear_attn_out",
            _mul_expr(
                _hidden_arg("M", "m", "rows", "tokens", "_m"),
                _hidden_arg("N", "n", "out_dim", "embed_dim", "_output_dim"),
            ),
        )
    elif op_name == "final_rmsnorm":
        out_expr = _hidden_raw(_hidden_arg("output", "out", "x", "y"))
        if out_expr:
            lines.append(f'    ck_debug_export_hidden(model, {layer}, "final_hidden", (const float*){out_expr}, EMBED_DIM);')
    elif op_name == "logits":
        output = _hidden_arg("output", "out", "c", "y")
        if function.startswith("gemm_"):
            vocab_size = _hidden_arg("N", "n", "vocab_size")
        else:
            vocab_size = _hidden_arg("M", "m", "N", "n", "vocab_size")
        _emit_hidden_export(output, "logits", vocab_size)

    # Add debug output if enabled
    if debug:
        # Find output buffer (usually the arg with "output" or "C" in name, or casted to non-const float*)
        output_expr = None
        for arg in args:
            name = arg.get("name", "").lower()
            source = arg.get("source", "").lower()
            expr = arg.get("expr", "")
            # Output args are typically non-const float pointers
            if "(float*)" in expr and "const" not in expr:
                output_expr = expr
                break
            if "output" in name or "output" in source or name == "c":
                output_expr = expr
                break

        if output_expr:
            # Remove cast to get raw pointer
            raw_expr = output_expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append(f'    {{ float *_dbg = (float*){raw_expr}; '
                        f'printf("[Op {idx} {op_name} L{layer}] out[0..4]: %f %f %f %f %f\\n", '
                        f'_dbg[0], _dbg[1], _dbg[2], _dbg[3], _dbg[4]); }}')

    # Add parity dump if enabled
    if dump:
        # Normalize op names to the same family used by parity_test.py.
        dump_op_map = {
            "dense_embedding_lookup": "token_embedding",
            "attn_norm": "attn_norm",
            "q_proj": "q_proj",
            "k_proj": "k_proj",
            "v_proj": "v_proj",
            "attn_sliding": "attn_output",
            "out_proj": "attn_output",
            "post_attention_norm": "attn_post_norm",
            "ffn_norm": "ffn_norm",
            "mlp_gate_up": "ffn_gate_up",
            "silu_mul": "ffn_swiglu",
            "geglu": "ffn_gate_par",
            "mlp_down": "down_proj",
            "post_ffn_norm": "ffn_post_norm",
            "final_rmsnorm": "final_norm",
            "logits": "logits",
            "recurrent_qkv_proj": "linear_attn_qkv_mixed",
            "recurrent_gate_proj": "z",
            "recurrent_core": "attn_output",
            "recurrent_norm_gate": "final_output",
            "recurrent_out_proj": "linear_attn_out",
        }
        dump_name = dump_op_map.get(op_name)

        arg_expr_by_name = {}
        for arg in args:
            nm = str(arg.get("name", "")).lower()
            ex = str(arg.get("expr", ""))
            if nm and ex and nm not in arg_expr_by_name:
                arg_expr_by_name[nm] = ex

        def _get_arg(*names: str) -> str | None:
            for nm in names:
                ex = arg_expr_by_name.get(nm.lower())
                if ex:
                    return ex
            return None

        def _mul_expr(*terms: str | None) -> str | None:
            used = [f"({t})" for t in terms if t]
            if not used:
                return None
            return " * ".join(used)

        def _div_expr(lhs: str | None, rhs: str | None) -> str | None:
            if not lhs or not rhs:
                return None
            return f"({lhs}) / ({rhs})"

        def _same_op(*names: str) -> bool:
            lowered = {str(op_name or "").strip().lower(), str(function or "").strip().lower()}
            return any(str(name).strip().lower() in lowered for name in names)

        def _emit_dump(expr: str | None, name: str, size_expr: str | None) -> None:
            if not expr or not size_expr:
                return
            raw_expr = expr.replace("(float*)", "").replace("(void*)", "").strip()
            lines.append("    #ifdef CK_PARITY_DUMP")
            lines.append(f'    ck_dump_tensor((float*){raw_expr}, {layer}, "{name}", {size_expr});')
            lines.append("    #endif")

        tokens = _get_arg("tokens", "num_tokens", "token_count") or "1"
        embed_dim = _get_arg("aligned_embed_dim", "d_model", "embed_dim") or "EMBED_DIM"
        m_dim = _get_arg("m")
        n_dim = _get_arg("n")
        num_heads = _get_arg("num_heads") or "NUM_HEADS"
        num_kv_heads = _get_arg("num_kv_heads") or "NUM_KV_HEADS"
        head_dim = _get_arg("aligned_head_dim", "head_dim") or "HEAD_DIM"

        if dump_vision:
            if _same_op("patch_projection_image"):
                patch_h = _div_expr(_get_arg("image_h", "H"), _get_arg("patch_size", "P"))
                patch_w = _div_expr(_get_arg("image_w", "W"), _get_arg("patch_size", "P"))
                size_expr = _mul_expr(
                    patch_h,
                    patch_w,
                    _get_arg("out_channels", "N", "out_dim", "embed_dim"),
                )
                _emit_dump(
                    _get_arg("output", "out", "c", "y"),
                    "patch_proj",
                    size_expr,
                )
                return _return_lines(append_stop=True)
            if _same_op("patchify"):
                patch_h = _div_expr(_get_arg("H"), _get_arg("P"))
                patch_w = _div_expr(_get_arg("W"), _get_arg("P"))
                patch_dim = _mul_expr(_get_arg("C"), _get_arg("P"), _get_arg("P"))
                _emit_dump(_get_arg("patches"), "patchify", _mul_expr(patch_h, patch_w, patch_dim))
                return _return_lines(append_stop=True)
            if _same_op("patch_proj"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "patch_proj", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("patch_proj_aux"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "patch_proj_aux", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("add_stream"):
                _emit_dump(
                    _get_arg("main_inout", "output", "out", "x"),
                    "patch_sum",
                    _mul_expr(_get_arg("grid_h"), _get_arg("grid_w"), _get_arg("embed_dim")),
                )
                return _return_lines(append_stop=True)
            if _same_op("patch_bias_add"):
                _emit_dump(_get_arg("x"), "patch_bias", _mul_expr(_get_arg("rows"), _get_arg("dim")))
                return _return_lines(append_stop=True)
            if _same_op("position_embeddings"):
                _emit_dump(_get_arg("x"), "inp_pos_emb", _mul_expr(_get_arg("grid_h"), _get_arg("grid_w"), _get_arg("embed_dim")))
                return _return_lines(append_stop=True)
            if _same_op(
                "layernorm",
                "layernorm_fp32_exact",
                "layernorm_naive_serial_matched_precision",
                "layernorm_forward_unrolled_slice",
                "layernorm_forward_rolled_slice",
            ):
                dump_label = None
                if str(section or "") == "footer":
                    dump_label = "post_ln"
                elif op_instance_idx == 0:
                    dump_label = "ln1"
                elif op_instance_idx == 1:
                    dump_label = "ffn_inp_normed"
                if dump_label is not None:
                    _emit_dump(
                        _get_arg("output", "out", "x"),
                        dump_label,
                        _mul_expr(_get_arg("num_tokens_in_slice", "tokens", "num_tokens"), _get_arg("d_model", "embed_dim", "aligned_embed_dim")),
                    )
                    return _return_lines(append_stop=True)
            if _same_op("split_qkv_packed"):
                q_expr = _get_arg("q")
                k_expr = _get_arg("k")
                v_expr = _get_arg("v")
                rows = _get_arg("rows")
                q_heads = _get_arg("num_heads")
                kv_heads = _get_arg("num_kv_heads")
                q_head_dim = _div_expr(_get_arg("q_dim"), q_heads) if _get_arg("q_dim") and q_heads else None
                k_head_dim = _div_expr(_get_arg("k_dim"), kv_heads) if _get_arg("k_dim") and kv_heads else None
                v_head_dim = _div_expr(_get_arg("v_dim"), kv_heads) if _get_arg("v_dim") and kv_heads else None
                if q_expr and rows and q_heads and q_head_dim:
                    raw_q = q_expr.replace("(float*)", "").replace("(void*)", "").strip()
                    lines.append("    #ifdef CK_PARITY_DUMP")
                    lines.append(
                        f'    ck_dump_tensor_head_major_token_major((float*){raw_q}, {layer}, "Qcur", {q_heads}, {rows}, {q_head_dim});'
                    )
                    lines.append("    #endif")
                if k_expr and rows and kv_heads and k_head_dim:
                    raw_k = k_expr.replace("(float*)", "").replace("(void*)", "").strip()
                    lines.append("    #ifdef CK_PARITY_DUMP")
                    lines.append(
                        f'    ck_dump_tensor_head_major_token_major((float*){raw_k}, {layer}, "Kcur", {kv_heads}, {rows}, {k_head_dim});'
                    )
                    lines.append("    #endif")
                if v_expr and rows and kv_heads and v_head_dim:
                    raw_v = v_expr.replace("(float*)", "").replace("(void*)", "").strip()
                    lines.append("    #ifdef CK_PARITY_DUMP")
                    lines.append(
                        f'    ck_dump_tensor_head_major_token_major((float*){raw_v}, {layer}, "Vcur", {kv_heads}, {rows}, {v_head_dim});'
                    )
                    lines.append("    #endif")
                return _return_lines(append_stop=True)
            if _is_vision_mrope_operation(op):
                q_expr = _get_arg("q")
                k_expr = _get_arg("k")
                rows = _get_arg("num_tokens")
                q_heads = _get_arg("num_heads")
                kv_heads = _get_arg("num_kv_heads")
                head_dim_expr = _get_arg("aligned_head_dim", "head_dim")
                if q_expr and rows and q_heads and head_dim_expr:
                    raw_q = q_expr.replace("(float*)", "").replace("(void*)", "").strip()
                    lines.append("    #ifdef CK_PARITY_DUMP")
                    lines.append(
                        f'    ck_dump_tensor_head_major_token_major((float*){raw_q}, {layer}, "Qcur_rope", {q_heads}, {rows}, {head_dim_expr});'
                    )
                    lines.append("    #endif")
                if k_expr and rows and kv_heads and head_dim_expr:
                    raw_k = k_expr.replace("(float*)", "").replace("(void*)", "").strip()
                    lines.append("    #ifdef CK_PARITY_DUMP")
                    lines.append(
                        f'    ck_dump_tensor_head_major_token_major((float*){raw_k}, {layer}, "Kcur_rope", {kv_heads}, {rows}, {head_dim_expr});'
                    )
                    lines.append("    #endif")
                return _return_lines(append_stop=True)
            if _same_op("out_proj"):
                size_expr = _mul_expr(m_dim, n_dim) if function.startswith("gemm_") and m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "attn_out", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("spatial_merge", "spatial_merge_contiguous_tiled") and str(section or "") == "footer":
                size_expr = _mul_expr(_get_arg("grid_h"), _get_arg("grid_w"), _get_arg("embed_dim"))
                _emit_dump(_get_arg("output", "out", "c", "y"), "projector_in", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("residual_add"):
                out_expr = _get_arg("output", "out", "c", "y")
                size_expr = _mul_expr(tokens, embed_dim)
                if op_instance_idx == 0:
                    _emit_dump(out_expr, "attn_residual", size_expr)
                    _emit_dump(out_expr, "ffn_inp", size_expr)
                    return _return_lines(append_stop=True)
                if op_instance_idx == 1:
                    _emit_dump(out_expr, "post_ffn", size_expr)
                    _emit_dump(out_expr, "layer_out", size_expr)
                    return _return_lines(append_stop=True)
            if _same_op("mlp_up"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "ffn_up_b", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("projector_fc1"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "ffn_up_b", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("gelu"):
                _emit_dump(_get_arg("data", "x", "output", "out"), "ffn_gelu", _get_arg("n", "dim"))
                return _return_lines(append_stop=True)
            if _same_op("projector_gelu"):
                _emit_dump(_get_arg("data", "x", "output", "out"), "ffn_gelu", _get_arg("n", "dim"))
                return _return_lines(append_stop=True)
            if _same_op("mlp_down"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "ffn_out", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("projector_fc2"):
                size_expr = _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim)
                _emit_dump(_get_arg("output", "out", "c", "y"), "projector_out", size_expr)
                return _return_lines(append_stop=True)
            if _same_op("branch_concat", "feature_concat"):
                size_expr = _mul_expr(
                    _get_arg("rows"),
                    _get_arg("main_dim"),
                )
                branch_total = _mul_expr(_get_arg("rows"), _get_arg("branch_slice_dim"), _get_arg("num_branch_slices"))
                if size_expr and branch_total:
                    size_expr = f"({size_expr}) + ({branch_total})"
                else:
                    size_expr = _mul_expr(_get_arg("rows"), _get_arg("dst_dim", "out_dim", "embed_dim"))
                _emit_dump(_get_arg("output", "out", "c", "y"), "vision_output", size_expr)
                return _return_lines(append_stop=True)

        if op_name == "v_norm":
            out_expr = _get_arg("output", "out", "y")
            if out_expr and tokens and num_kv_heads and head_dim:
                raw_v = out_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(
                    f'    ck_dump_tensor_head_major_token_major((float*){raw_v}, {layer}, '
                    f'"Vcur_normed", {num_kv_heads}, {tokens}, {head_dim});'
                )
                lines.append("    #endif")
        elif op_name == "qk_norm":
            q_expr = _get_arg("q")
            k_expr = _get_arg("k")
            q_size = _mul_expr(_get_arg("num_tokens", "tokens") or tokens, num_heads, head_dim)
            k_size = _mul_expr(_get_arg("num_tokens", "tokens") or tokens, num_kv_heads, head_dim)
            _emit_dump(q_expr, "qcur_normed", q_size)
            _emit_dump(k_expr, "kcur_normed", k_size)
        elif op_name in ("rope_qk", "mrope_qk"):
            q_expr = _get_arg("q")
            k_expr = _get_arg("k")
            rows = _get_arg("num_tokens", "tokens") or tokens
            if q_expr and rows and num_heads and head_dim:
                raw_q = q_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(
                    f'    ck_dump_tensor_head_major_token_major((float*){raw_q}, {layer}, '
                    f'"Qcur_rope", {num_heads}, {rows}, {head_dim});'
                )
                lines.append("    #endif")
            if k_expr and rows and num_kv_heads and head_dim:
                raw_k = k_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(
                    f'    ck_dump_tensor_head_major_token_major((float*){raw_k}, {layer}, '
                    f'"Kcur_rope", {num_kv_heads}, {rows}, {head_dim});'
                )
                lines.append("    #endif")
        elif op_name in ("attn_gate_sigmoid_mul", "attn_gate_softplus_mul"):
            out_expr = _get_arg("output", "out", "y")
            rows = _get_arg("rows", "num_tokens", "tokens") or tokens
            state_dim = _get_arg("state_dim", "aligned_head_dim", "head_dim") or head_dim
            if out_expr and rows and num_heads and state_dim:
                raw_out = out_expr.replace("(float*)", "").replace("(void*)", "").strip()
                lines.append("    #ifdef CK_PARITY_DUMP")
                lines.append(
                    f'    ck_dump_tensor_head_major_token_major((float*){raw_out}, {layer}, '
                    f'"attn_gated", {num_heads}, {rows}, {state_dim});'
                )
                lines.append("    #endif")
        elif op_name in ("rmsnorm", "layernorm"):
            dump_label = None
            if str(section or "") == "footer":
                dump_label = "final_norm"
            elif op_instance_idx == 0:
                dump_label = "attn_norm"
            elif op_instance_idx == 1:
                dump_label = "ffn_norm"
            if dump_label is not None:
                _emit_dump(_get_arg("output", "out", "x", "y"), dump_label, _mul_expr(tokens, embed_dim))
        elif op_name == "residual_add":
            out_expr = _get_arg("output", "out", "c", "y")
            size_expr = _mul_expr(tokens, embed_dim)
            if op_instance_idx == 0:
                _emit_dump(out_expr, "attn_residual", size_expr)
                _emit_dump(out_expr, "ffn_inp", size_expr)
            elif op_instance_idx == 1:
                _emit_dump(out_expr, "post_ffn", size_expr)
                _emit_dump(out_expr, "layer_out", size_expr)
        elif op_name == "recurrent_alpha_proj":
            _emit_dump(
                _get_arg("output", "out", "c", "y"),
                "alpha",
                _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim),
            )
        elif op_name == "recurrent_beta_proj":
            _emit_dump(
                _get_arg("output", "out", "c", "y"),
                "beta",
                _mul_expr(m_dim, n_dim) if m_dim and n_dim else (m_dim or n_dim),
            )
        elif op_name == "recurrent_dt_gate":
            gate_count = _mul_expr(_get_arg("rows"), _get_arg("num_heads"), _get_arg("state_dim")) or _mul_expr(_get_arg("rows"), _get_arg("dim"))
            _emit_dump(_get_arg("gate", "output", "out"), "gate", gate_count)
        elif op_name == "recurrent_conv_state_update":
            q_dim = _get_arg("q_dim")
            k_dim = _get_arg("k_dim")
            v_dim = _get_arg("v_dim")
            _emit_dump(
                _get_arg("conv_x"),
                "conv_input",
                _mul_expr(
                    _get_arg("num_seqs"),
                    f"({q_dim}) + ({k_dim}) + ({v_dim})" if q_dim and k_dim and v_dim else None,
                    f"({_get_arg('history_len')}) + ({_get_arg('num_tokens')})",
                ),
            )
        elif op_name == "recurrent_ssm_conv":
            _emit_dump(_get_arg("out"), "conv_output_raw", _mul_expr(_get_arg("num_tokens"), _get_arg("num_channels")))
        elif op_name == "recurrent_silu":
            _emit_dump(_get_arg("out"), "conv_output_silu", _mul_expr(_get_arg("rows"), _get_arg("dim")))
        elif op_name == "recurrent_split_conv_qkv":
            rows = _get_arg("rows")
            q_dim = _get_arg("q_dim")
            k_dim = _get_arg("k_dim")
            v_dim = _get_arg("v_dim")
            _emit_dump(_get_arg("q"), "q_conv", _mul_expr(rows, q_dim))
            _emit_dump(_get_arg("k"), "k_conv", _mul_expr(rows, k_dim))
            _emit_dump(_get_arg("v"), "v_conv_predelta", _mul_expr(rows, v_dim))
        elif op_name == "recurrent_qk_l2_norm":
            rows = _get_arg("rows")
            _emit_dump(_get_arg("q"), "q_conv_predelta", _mul_expr(rows, _get_arg("q_dim")))
            _emit_dump(_get_arg("k"), "k_conv_predelta", _mul_expr(rows, _get_arg("k_dim")))
        elif op_name == "gemma4_per_layer_embed":
            _emit_dump(
                _get_arg("hidden", "output", "out"),
                "gemma4_per_layer_embed",
                _mul_expr(tokens, embed_dim),
            )
        elif dump_name:
            out_expr = _get_arg("output", "out", "c", "y", "out_token")
            size_expr = None

            if op_name in ("dense_embedding_lookup", "attn_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
                size_expr = _mul_expr(tokens, embed_dim)
            elif op_name in ("q_proj", "k_proj", "v_proj", "out_proj", "mlp_gate_up", "mlp_down", "logits"):
                if function.startswith("gemm_") and m_dim and n_dim:
                    size_expr = _mul_expr(m_dim, n_dim)
                else:
                    size_expr = m_dim or n_dim
            elif op_name in ("recurrent_qkv_proj", "recurrent_gate_proj", "recurrent_out_proj"):
                size_expr = m_dim or n_dim
            elif op_name == "recurrent_core":
                size_expr = _mul_expr(tokens, _get_arg("num_heads", "groups"), _get_arg("state_dim", "head_dim"))
            elif op_name == "recurrent_norm_gate":
                size_expr = _mul_expr(_get_arg("rows", "tokens"), _get_arg("num_heads", "groups"), _get_arg("head_dim", "state_dim"))
            elif op_name == "attn_sliding":
                size_expr = _mul_expr(tokens, num_heads, head_dim)
            elif op_name in ("geglu", "silu_mul"):
                dim = _get_arg("dim")
                size_expr = _mul_expr(tokens, dim) if dim else (m_dim or n_dim)

            _emit_dump(out_expr, dump_name, size_expr)

    if seq_idx is not None:
        lines.append(f"    if (stop_seq == {seq_idx}) return;")

    return "\n".join(lines)


def emit_decode_function(
    ops: List[Dict],
    token_offset: int,
    token_base: str,
    config: Optional[Dict] = None,
    debug: bool = False,
    profile: bool = False,
    dump: bool = False,
    scale_embeddings_sqrt_dim: bool = False,
    function_name: str = "ck_decode",
    store_token: bool = True,
    advance_position: bool = True,
    entry_contract: Optional[Dict] = None,
) -> str:
    """Emit the decode function with all ops unrolled."""
    config = config or {}
    outproj_policy = str(config.get("out_proj_input_policy") or "").strip().lower()
    debug_outproj_default = 1 if outproj_policy in {"fp32", "fp32_input", "force_fp32"} else 0
    lines = []
    prologue = """
/* ============================================================================
 * DECODE - Unrolled from IR Lower
 * ============================================================================ */
static void __CK_DECODE_FUNCTION__(CKModel *model, int32_t token) {
    uint8_t *MEM = (uint8_t*)model->bump;
    uint8_t *ACT = (uint8_t*)model->activations;
    (void)ACT;
    const char *stop_env = getenv("CK_STOP_OP");
    int stop_seq = stop_env ? atoi(stop_env) : -1;
    const char *debug_outproj_env = getenv("CK_V7_DEBUG_OUTPROJ_FP32");
    int debug_outproj_fp32 = debug_outproj_env ? (atoi(debug_outproj_env) != 0) : 0;
    const char *debug_outproj_layer_env = getenv("CK_V7_DEBUG_OUTPROJ_FP32_LAYER");
    int debug_outproj_fp32_layer = debug_outproj_layer_env ? atoi(debug_outproj_layer_env) : -1;
    const float *ck_debug_outproj_fp32_input = NULL;
    const char *debug_mlp_down_env = getenv("CK_V7_DEBUG_MLP_DOWN_FP32");
    int debug_mlp_down_fp32 = debug_mlp_down_env ? (atoi(debug_mlp_down_env) != 0) : 0;
    const char *debug_mlp_down_layer_env = getenv("CK_V7_DEBUG_MLP_DOWN_FP32_LAYER");
    int debug_mlp_down_fp32_layer = debug_mlp_down_layer_env ? atoi(debug_mlp_down_layer_env) : -1;
    const float *ck_debug_mlp_down_fp32_input = NULL;
    const char *debug_mlp_gate_up_env = getenv("CK_V8_DEBUG_MLP_GATE_UP_FP32");
    int debug_mlp_gate_up_fp32 = debug_mlp_gate_up_env ? (atoi(debug_mlp_gate_up_env) != 0) : 0;
    const char *debug_mlp_gate_up_layer_env = getenv("CK_V8_DEBUG_MLP_GATE_UP_FP32_LAYER");
    int debug_mlp_gate_up_fp32_layer = debug_mlp_gate_up_layer_env ? atoi(debug_mlp_gate_up_layer_env) : -1;
    const char *debug_mlp_gate_up_q8_contract_env = getenv("CK_V8_DEBUG_MLP_GATE_UP_Q8_CONTRACT");
    int debug_mlp_gate_up_q8_contract = debug_mlp_gate_up_q8_contract_env ? (atoi(debug_mlp_gate_up_q8_contract_env) != 0) : 0;
    const char *debug_mlp_gate_up_q8_contract_layer_env = getenv("CK_V8_DEBUG_MLP_GATE_UP_Q8_CONTRACT_LAYER");
    int debug_mlp_gate_up_q8_contract_layer = debug_mlp_gate_up_q8_contract_layer_env ? atoi(debug_mlp_gate_up_q8_contract_layer_env) : -1;
    const float *ck_debug_mlp_gate_up_fp32_input = NULL;
    const char *debug_attn_proj_layer_env = getenv("CK_V8_DEBUG_ATTN_PROJ_FP32_LAYER");
    int debug_attn_proj_fp32_layer = debug_attn_proj_layer_env ? atoi(debug_attn_proj_layer_env) : -1;
    const char *debug_attn_proj_op_env = getenv("CK_V8_DEBUG_ATTN_PROJ_FP32_OP");
    const float *ck_debug_attn_proj_fp32_input = NULL;
    const char *debug_recurrent_proj_layer_env = getenv("CK_V8_DEBUG_RECURRENT_PROJ_FP32_LAYER");
    int debug_recurrent_proj_fp32_layer = debug_recurrent_proj_layer_env ? atoi(debug_recurrent_proj_layer_env) : -1;
    const char *debug_recurrent_proj_op_env = getenv("CK_V8_DEBUG_RECURRENT_PROJ_FP32_OP");
    const float *ck_debug_recurrent_proj_fp32_input = NULL;
    const char *debug_lm_head_env = getenv("CK_V8_DEBUG_LM_HEAD_FP32");
    int debug_lm_head_fp32 = debug_lm_head_env ? (atoi(debug_lm_head_env) != 0) : 0;
    const float *ck_debug_lm_head_fp32_input = NULL;
    #ifdef CK_PARITY_DUMP
    ck_dump_set_token(model->pos);
    #endif
"""
    prologue = prologue.replace("__CK_DECODE_FUNCTION__", function_name)
    if entry_contract is not None:
        from embedded_entry_contract_v8 import validate_embedded_decode_entry
        validate_embedded_decode_entry(entry_contract, ops, config)
        if function_name != entry_contract["name"] or store_token:
            raise ValueError("embedded entry signature disagrees with its contract")
        prologue = prologue.replace("CKModel *model, int32_t token", "CKModel *model")
    prologue = prologue.replace(
        "int debug_outproj_fp32 = debug_outproj_env ? (atoi(debug_outproj_env) != 0) : 0;",
        f"int debug_outproj_fp32 = debug_outproj_env ? (atoi(debug_outproj_env) != 0) : {debug_outproj_default};",
    )
    lines.append(prologue)
    force_outproj_fp32_layers: set[int] = set()
    raw_outproj_layers = config.get("out_proj_fp32_layers")
    if raw_outproj_layers is None:
        raw_outproj_layers = config.get("out_proj_fp32_layer")
    if isinstance(raw_outproj_layers, (list, tuple, set)):
        for raw_layer in raw_outproj_layers:
            try:
                force_outproj_fp32_layers.add(int(raw_layer))
            except Exception:
                pass
    elif raw_outproj_layers is not None:
        try:
            force_outproj_fp32_layers.add(int(raw_outproj_layers))
        except Exception:
            pass
    force_attn_proj_fp32_layers: set[int] = set()
    raw_attn_proj_layers = config.get("attn_proj_fp32_layers")
    if raw_attn_proj_layers is None:
        raw_attn_proj_layers = config.get("attn_qkv_fp32_layers")
    if raw_attn_proj_layers is None:
        raw_attn_proj_layers = config.get("attn_proj_fp32_layer")
    if isinstance(raw_attn_proj_layers, (list, tuple, set)):
        for raw_layer in raw_attn_proj_layers:
            try:
                force_attn_proj_fp32_layers.add(int(raw_layer))
            except Exception:
                pass
    elif raw_attn_proj_layers is not None:
        try:
            force_attn_proj_fp32_layers.add(int(raw_attn_proj_layers))
        except Exception:
            pass
    force_mlp_gate_up_fp32_layers: set[int] = set()
    raw_mlp_gate_up_layers = config.get("mlp_gate_up_fp32_layers")
    if raw_mlp_gate_up_layers is None:
        raw_mlp_gate_up_layers = config.get("mlp_gate_up_fp32_layer")
    if isinstance(raw_mlp_gate_up_layers, (list, tuple, set)):
        for raw_layer in raw_mlp_gate_up_layers:
            try:
                force_mlp_gate_up_fp32_layers.add(int(raw_layer))
            except Exception:
                pass
    elif raw_mlp_gate_up_layers is not None:
        try:
            force_mlp_gate_up_fp32_layers.add(int(raw_mlp_gate_up_layers))
        except Exception:
            pass
    force_mlp_gate_up_q8_contract_layers: set[int] = set()
    raw_mlp_gate_up_q8_contract_layers = config.get("mlp_gate_up_q8_contract_layers")
    if raw_mlp_gate_up_q8_contract_layers is None:
        raw_mlp_gate_up_q8_contract_layers = config.get("mlp_gate_up_q8_contract_layer")
    if isinstance(raw_mlp_gate_up_q8_contract_layers, (list, tuple, set)):
        for raw_layer in raw_mlp_gate_up_q8_contract_layers:
            try:
                force_mlp_gate_up_q8_contract_layers.add(int(raw_layer))
            except Exception:
                pass
    elif raw_mlp_gate_up_q8_contract_layers is not None:
        try:
            force_mlp_gate_up_q8_contract_layers.add(int(raw_mlp_gate_up_q8_contract_layers))
        except Exception:
            pass
    if profile:
        lines.append("    CK_PROFILE_VARS();")
    if store_token:
        lines.append(f"    /* Store token at offset {token_offset} (from layout) */")
        lines.append(f"    *(int32_t*)({token_base} + {token_offset}) = token;")
    elif entry_contract is None:
        lines.append("    (void)token;")
    lines.append("")

    vision_dump_mode = None
    if any(_is_vision_mrope_operation(op) for op in ops):
        vision_dump_mode = VISION_DUMP_MODE

    embed_scale_emitted = False
    op_counts: Dict[tuple[int, str], int] = {}
    for seq_idx, op in enumerate(ops):
        bypass_lookup = entry_contract is not None and seq_idx in entry_contract["skip_indices"]
        key = (int(op.get("layer", -1)), str(op.get("op", "")))
        op_instance_idx = op_counts.get(key, 0)
        op_counts[key] = op_instance_idx + 1
        if not bypass_lookup:
            lines.append(
                emit_op(
                    op,
                    seq_idx,
                    debug=debug,
                    profile=profile,
                    dump=dump,
                    dump_mode=vision_dump_mode,
                    op_instance_idx=op_instance_idx,
                    force_outproj_fp32_layers=force_outproj_fp32_layers,
                    force_attn_proj_fp32_layers=force_attn_proj_fp32_layers,
                    force_mlp_gate_up_fp32_layers=force_mlp_gate_up_fp32_layers,
                    force_mlp_gate_up_q8_contract_layers=force_mlp_gate_up_q8_contract_layers,
                )
            )
        if entry_contract is not None:
            connection = entry_contract["after_operations"].get(str(seq_idx))
            if connection is not None:
                lines.append("    if (g_bridge_deepstack_active) {")
                lines.append(emit_op(connection, debug=debug, profile=profile, dump=dump))
                lines.append("    }")
        if (scale_embeddings_sqrt_dim
                and not embed_scale_emitted
                and op.get("op") == "dense_embedding_lookup"
                and int(op.get("layer", -1)) == -1):
            lines.append("""    /* Gemma embedding contract:
     * llama.cpp applies inp_scaled = inp_embd * sqrt(n_embd) before layer-0.
     * Keep this in generated decode path so every new token follows the same rule.
     */
    {
        const float emb_scale = sqrtf((float)EMBED_DIM);
        float *emb = (float*)(model->bump + A_EMBEDDED_INPUT);
        for (int i = 0; i < EMBED_DIM; ++i) {
            emb[i] *= emb_scale;
        }
    }
    #ifdef CK_PARITY_DUMP
    ck_dump_tensor((float*)(model->bump + A_EMBEDDED_INPUT), -1, "inp_scaled", EMBED_DIM);
    #endif""")
            embed_scale_emitted = True
        lines.append("")

    if advance_position:
        lines.append("    model->pos++;")
        lines.append("    if (!model->bridge_has_explicit_positions) model->rope_pos++;")
    lines.append("}")
    return "\n".join(lines)


# =============================================================================
# PART 3: CLEAN API WITH POINTER PASSING
# =============================================================================

def emit_init_call(op: Dict) -> str:
    """Emit a single init op call from lowered init IR.

    Handles two cases:
    1. Ops with c_code field - emit the C code directly (tokenizer_init, etc.)
    2. Ops with function/args - emit as function call (rope_init, etc.)
    """
    # Case 1: Direct C code (tokenizer_init, etc.)
    c_code = op.get("c_code")
    if c_code:
        if isinstance(c_code, dict):
            # Return the init portion of the c_code
            return c_code.get("init", "    /* No init code */")
        else:
            return c_code

    # Case 2: Function call (rope_init, etc.)
    func = op.get("function", "unknown")
    args = op.get("args", [])
    arg_exprs = [_normalize_arg_expr(str(arg.get("expr", "0"))) for arg in args]
    return f"    {func}({', '.join(arg_exprs)});"


def get_init_free_code(init_call: Dict) -> str:
    """Get cleanup code for init ops that have free code."""
    if not init_call:
        return ""

    ops = init_call.get("operations", [])
    free_lines = []
    for op in ops:
        c_code = op.get("c_code")
        if isinstance(c_code, dict) and c_code.get("free"):
            free_lines.append(c_code["free"])

    return "\n".join(free_lines)


def emit_model_and_api(
    init_call: Dict = None,
    profile: bool = False,
    logits_stride: int = 0,
    dump: bool = False,
    layout: Dict | None = None,
    config: Dict | None = None,
    decode_ops: list[Dict] | None = None,
) -> str:
    """Emit model struct and clean API functions.

    Args:
        init_call: Lowered init IR (init_call.json) with call-ready ops.
                   If provided, emits init ops from IR (no hardcoding).
                   If None, emits empty init (no rope precompute).

    IMPORTANT: Codegen is DUMB. All tokenizer-specific code comes from IR.
    - Tokenizer struct field: from op["c_code"]["struct_field"]
    - Tokenizer init code: from op["c_code"]["init"]
    - Tokenizer free code: from op["c_code"]["free"]
    - Tokenizer API functions: from op["c_code"]["api_functions"]

    INIT ORDERING:
    - Pre-weights init (rope_init): Runs in do_init() BEFORE weights loaded.
      These ops have function/args but no c_code.
    - Post-weights init (tokenizer_init): Runs AFTER do_load_manifest().
      These ops have c_code that reads from bump memory (needs loaded weights).
    """
    logits_stride = int(logits_stride)
    from sequence_state_contract_v8 import (
        resolve_sequence_state_contract, validate_sequence_reset_regions,
    )
    from sequence_state_codegen_v8 import emit_sequence_state_api

    reset_regions = validate_sequence_reset_regions(layout or {})
    sequence_state_contract = resolve_sequence_state_contract(layout or {}, config or {}, decode_ops)
    sequence_state_api = emit_sequence_state_api(sequence_state_contract) if sequence_state_contract else ""
    sequence_state_release = "    ck_sequence_release_all();\n" if sequence_state_contract else ""
    if logits_stride > 0:
        decode_logits_copy = f"""
    /* Copy logits from position 0 to position token_pos in the logits buffer.
     * This makes the logits buffer match what ck_chat.py expects:
     * logits[token_pos * LOGITS_STRIDE .. (token_pos+1) * LOGITS_STRIDE] */
    if (token_pos > 0) {{
        memmove(
            g_model->logits + (size_t)token_pos * {logits_stride},
            g_model->logits,
            VOCAB_SIZE * sizeof(float)
        );
    }}
    if (output) memcpy(output, g_model->logits + (size_t)token_pos * {logits_stride}, VOCAB_SIZE * sizeof(float));"""
    else:
        decode_logits_copy = """
    /* Last-only logits layout */
    if (output) memcpy(output, g_model->logits, VOCAB_SIZE * sizeof(float));"""

    # Generate init ops code from lowered IR
    # Separate into pre-weights (rope, etc.) and post-weights (tokenizer, etc.)
    pre_weights_init_code = ""
    post_weights_init_code = ""
    free_ops_code = ""
    tokenizer_struct_field = ""
    tokenizer_api_functions = ""
    tokenizer_include = ""
    stop_tokens_api = ""

    if init_call:
        # Generate stop tokens API from the resolved imported tokenizer and
        # generation metadata, regardless of whether the source was GGUF or
        # safetensors.
        special_tokens = init_call.get("special_tokens", {})
        if special_tokens:
            eos_id = special_tokens.get("eos_token_id")
            bos_id = special_tokens.get("bos_token_id")
            vocab_size = (config or {}).get("vocab_size")
            if vocab_size is not None and (
                type(vocab_size) is not int or vocab_size <= 0 or vocab_size > 0x7FFFFFFF
            ):
                raise ValueError(f"invalid model vocabulary size: {vocab_size!r}")

            def checked_id(token_id: object, name: str, *, optional: bool = False) -> int:
                if (type(token_id) is not int or token_id < (-1 if optional else 0)
                    or token_id > 0x7FFFFFFF
                    or (token_id >= 0 and vocab_size is not None
                        and token_id >= vocab_size)):
                    raise ValueError(f"invalid {name} token ID: {token_id!r}")
                return token_id

            eos_id = checked_id(-1 if eos_id is None else eos_id, "eos_token_id", optional=True)
            bos_id = checked_id(-1 if bos_id is None else bos_id, "bos_token_id", optional=True)
            declared_stops = special_tokens.get("stop_token_ids")
            if declared_stops is not None:
                if not isinstance(declared_stops, list):
                    raise ValueError("invalid imported stop_token_ids")
                stop_ids = list(dict.fromkeys(
                    checked_id(token_id, "stop_token_ids") for token_id in declared_stops
                ))
            else:
                stop_ids = [eos_id] if eos_id >= 0 else []

            stop_tokens_api = f"""
/* ============================================================================
 * STOP TOKENS API - Resolved imported metadata
 * ============================================================================
 * These token IDs signal end-of-generation. Orchestrator should check if
 * sampled token matches any stop token and terminate the autoregressive loop.
 */
static const int32_t g_stop_tokens[] = {{ {', '.join(str(x) for x in stop_ids) if stop_ids else '-1'} }};
static const int g_num_stop_tokens = {len(stop_ids)};
static const int32_t g_eos_token_id = {eos_id if eos_id is not None else -1};
static const int32_t g_bos_token_id = {bos_id if bos_id is not None else -1};

/* Get number of stop tokens */
CK_EXPORT int ck_model_get_num_stop_tokens(void) {{
    return g_num_stop_tokens;
}}

/* Get stop tokens array (read-only) */
CK_EXPORT const int32_t* ck_model_get_stop_tokens(void) {{
    return g_stop_tokens;
}}

/* Check if a token is a stop token */
CK_EXPORT int ck_model_is_stop_token(int32_t token_id) {{
    for (int i = 0; i < g_num_stop_tokens; i++) {{
        if (g_stop_tokens[i] == token_id) return 1;
    }}
    return 0;
}}

/* Get EOS token ID (-1 if not set) */
CK_EXPORT int32_t ck_model_get_eos_token_id(void) {{
    return g_eos_token_id;
}}

/* Get BOS token ID (-1 if not set) */
CK_EXPORT int32_t ck_model_get_bos_token_id(void) {{
    return g_bos_token_id;
}}
"""
        ops = init_call.get("operations", [])
        if ops:
            pre_weights_lines = ["    /* Pre-weights init ops (do not depend on loaded weights) */"]
            post_weights_lines = ["    /* Post-weights init ops (depend on loaded weights) */"]
            free_lines = []
            for op in ops:
                if not op.get("errors"):
                    c_code = op.get("c_code")
                    if isinstance(c_code, dict):
                        # Post-weights init: ops with c_code (tokenizer_init reads from bump)
                        post_weights_lines.append(emit_init_call(op))
                        if c_code.get("free"):
                            free_lines.append(c_code["free"])
                        if c_code.get("struct_field"):
                            tokenizer_struct_field = c_code["struct_field"]
                        if c_code.get("api_functions"):
                            tokenizer_api_functions = c_code["api_functions"]
                        if c_code.get("include"):
                            tokenizer_include = c_code["include"]
                    else:
                        # Pre-weights init: ops without c_code (rope_init, etc.)
                        pre_weights_lines.append(emit_init_call(op))
                else:
                    pre_weights_lines.append(f"    /* ERROR: {op.get('function')} - {op.get('errors')} */")

            # Only include if we have actual ops
            if len(pre_weights_lines) > 1:
                pre_weights_init_code = "\n".join(pre_weights_lines)
            if len(post_weights_lines) > 1:
                post_weights_init_code = "\n".join(post_weights_lines)
            if free_lines:
                free_ops_code = "\n".join(free_lines)

    # Provide placeholder comments if no ops
    init_ops_code = pre_weights_init_code if pre_weights_init_code else "    /* No pre-weights init ops */"
    if not post_weights_init_code:
        post_weights_init_code = "    /* No post-weights init ops (no tokenizer) */"

    # Build optional tokenizer struct field (comes from IR, not hardcoded)
    tokenizer_field_line = ""
    if tokenizer_struct_field:
        tokenizer_field_line = f"    {tokenizer_struct_field}"

    # Build optional tokenizer include (comes from IR, not hardcoded)
    tokenizer_include_line = ""
    if tokenizer_include:
        tokenizer_include_line = tokenizer_include

    # Profile dump calls (guarded by #ifdef CK_PROFILE)
    profile_dump_after_decode = ""
    profile_dump_after_prefill = ""
    profile_dump_api = ""
    if profile:
        profile_dump_after_decode = """
#ifdef CK_PROFILE
    _ck_profile_dump();
#endif"""
        profile_dump_after_prefill = """
#ifdef CK_PROFILE
    _ck_profile_dump();
#endif"""
        profile_dump_api = """
/* Profile dump API */
CK_EXPORT void ck_model_profile_dump(void) {
#ifdef CK_PROFILE
    _ck_profile_dump();
#endif
}
"""

    layout = layout or {}
    config = config or {}
    decode_kv_dtype = str(
        config.get("decode_kv_cache_dtype", "fp32") or "fp32"
    ).strip().lower()
    if decode_kv_dtype in {"fp16", "f16"}:
        debug_kv_pointer = "g_model->kv_cache_f16"
        debug_kv_ctype = "uint16_t"
        debug_kv_dtype = 1
    elif decode_kv_dtype in {"bf16", "bfloat16"}:
        debug_kv_pointer = "g_model->kv_cache_f16"
        debug_kv_ctype = "uint16_t"
        debug_kv_dtype = 2
    else:
        debug_kv_pointer = "g_model->kv_cache"
        debug_kv_ctype = "float"
        debug_kv_dtype = 0
    layer_k_offsets = config.get("layer_k_cache_offset")
    layer_v_offsets = config.get("layer_v_cache_offset")
    compact_kv_declared = (
        bool(config.get("kv_cache_layer_stride_variable"))
        or any(
            key in config
            for key in (
                "layer_k_cache_offset",
                "layer_v_cache_offset",
                "kv_cache_token_stride_total",
            )
        )
    )
    compact_kv_debug = (
        isinstance(layer_k_offsets, list)
        and isinstance(layer_v_offsets, list)
        and int(config.get("num_layers", 0) or 0) > 0
        and len(layer_k_offsets) == int(config.get("num_layers", 0) or 0)
        and len(layer_v_offsets) == int(config.get("num_layers", 0) or 0)
    )
    if compact_kv_declared and not compact_kv_debug:
        raise ValueError("compact KV debug export requires complete per-layer K/V offsets")
    debug_kv_head_count = "NUM_KV_HEADS"
    if compact_kv_debug:
        num_layers = int(config["num_layers"])
        layer_k_dims = config.get("layer_k_head_dim")
        layer_v_dims = config.get("layer_v_head_dim")
        if (
            not isinstance(layer_k_dims, list)
            or not isinstance(layer_v_dims, list)
            or len(layer_k_dims) != num_layers
            or len(layer_v_dims) != num_layers
        ):
            raise ValueError("compact KV debug export requires per-layer K/V dimensions")
        debug_kv_offset_decls = (
            "static const int64_t g_layer_k_cache_offset[NUM_LAYERS] = {"
            + ", ".join(str(int(value)) for value in layer_k_offsets)
            + "};\n"
            "static const int64_t g_layer_v_cache_offset[NUM_LAYERS] = {"
            + ", ".join(str(int(value)) for value in layer_v_offsets)
            + "};\n"
            "static const int32_t g_layer_k_head_dim[NUM_LAYERS] = {"
            + ", ".join(str(int(value)) for value in layer_k_dims)
            + "};\n"
            "static const int32_t g_layer_v_head_dim[NUM_LAYERS] = {"
            + ", ".join(str(int(value)) for value in layer_v_dims)
            + "};"
        )
        layer_kv_heads = config.get("layer_num_kv_heads")
        if layer_kv_heads is not None:
            if (not isinstance(layer_kv_heads, list) or len(layer_kv_heads) != num_layers
                    or any(type(heads) is not int or heads <= 0 for heads in layer_kv_heads)):
                raise ValueError("compact KV debug export requires valid per-layer K/V head counts")
            debug_kv_offset_decls += (
                "\nstatic const int32_t g_layer_num_kv_heads[NUM_LAYERS] = {"
                + ", ".join(str(value) for value in layer_kv_heads) + "};"
            )
            debug_kv_head_count = "g_layer_num_kv_heads[layer]"
        debug_kv_layer_guard = (
            "    if (g_layer_k_cache_offset[layer] < 0 || "
            "g_layer_v_cache_offset[layer] < 0) return -8;\n"
            "    if (g_layer_k_head_dim[layer] <= 0 || "
            "g_layer_k_head_dim[layer] != g_layer_v_head_dim[layer] || "
            "g_layer_v_cache_offset[layer] - g_layer_k_cache_offset[layer] != "
            f"(int64_t){debug_kv_head_count} * g_layer_k_head_dim[layer]) return -9;\n"
        )
        debug_kv_head_dim = "g_layer_k_head_dim[layer]"
        debug_kv_k_base = (
            "(size_t)g_layer_k_cache_offset[layer] * (size_t)MAX_SEQ_LEN"
        )
        debug_kv_v_base = (
            "(size_t)g_layer_v_cache_offset[layer] * (size_t)MAX_SEQ_LEN"
        )
    else:
        debug_kv_offset_decls = ""
        debug_kv_layer_guard = ""
        debug_kv_head_dim = "HEAD_DIM"
        debug_kv_k_base = (
            "(size_t)(layer * 2) * (size_t)NUM_KV_HEADS * head_stride"
        )
        debug_kv_v_base = (
            "(size_t)(layer * 2 + 1) * (size_t)NUM_KV_HEADS * head_stride"
        )
    encoder_memory_api = ""
    audio_prompt_api = ""
    uses_persistent_cross_kv_cache = bool(
        config.get("_template_uses_persistent_cross_kv_cache", False)
    )
    dynamic_encoder_memory_length = bool(
        config.get("dynamic_encoder_memory_length", False)
    )
    if bool(config.get("uses_cross_attention", False)):
        encoder_tokens = int(config.get("encoder_memory_length", 0) or 0)
        encoder_dim = int(config.get("embed_dim", 0) or 0)
        encoder_buffers = [
            row
            for row in layout.get("memory", {}).get("activations", {}).get("buffers", [])
            if row.get("name") == "encoder_memory"
        ]
        if encoder_tokens <= 0 or encoder_dim <= 0:
            raise RuntimeError(
                "cross-attention artifacts require positive encoder memory dimensions"
            )
        if len(encoder_buffers) != 1:
            raise RuntimeError(
                "cross-attention artifacts require exactly one encoder_memory buffer"
            )
        encoder_buffer = encoder_buffers[0]
        expected_bytes = encoder_tokens * encoder_dim * 4
        if (
            encoder_buffer.get("dtype") != "fp32"
            or int(encoder_buffer.get("size", 0) or 0) != expected_bytes
            or encoder_buffer.get("define") != "A_ENCODER_MEMORY"
        ):
            raise RuntimeError(
                "encoder_memory layout does not match the declared FP32 cross-attention contract"
            )
        encoder_token_guard = (
            f"tokens <= 0 || tokens > {encoder_tokens}"
            if dynamic_encoder_memory_length
            else f"tokens != {encoder_tokens}"
        )
        encoder_memory_api = f"""
/* Immutable encoder context consumed by encoder-decoder cross-attention. */
CK_EXPORT int ck_model_set_encoder_memory(const float *data, int tokens, int dim) {{
    if (!g_model || !data) return -1;
    if ({encoder_token_guard} || dim != {encoder_dim}) return -2;
    memcpy(
        g_model->bump + A_ENCODER_MEMORY,
        data,
        (size_t)tokens * (size_t){encoder_dim} * sizeof(float)
    );
    g_model->encoder_memory_tokens = tokens;
    g_model->encoder_kv_ready = 0;
    return 0;
}}

CK_EXPORT int ck_model_get_encoder_memory_tokens(void) {{
    return {"g_model ? g_model->encoder_memory_tokens : 0" if dynamic_encoder_memory_length else str(encoder_tokens)};
}}
CK_EXPORT int ck_model_get_encoder_memory_capacity(void) {{ return {encoder_tokens}; }}
CK_EXPORT int ck_model_get_encoder_memory_dim(void) {{ return {encoder_dim}; }}
"""
    audio_prompt_tokens = config.get("audio_decoder_prompt_tokens", [])
    if audio_prompt_tokens:
        if (
            not isinstance(audio_prompt_tokens, list)
            or not all(isinstance(token, str) and token for token in audio_prompt_tokens)
        ):
            raise RuntimeError("audio decoder prompt tokens must be non-empty strings")
        prompt_literals = ",\n    ".join(
            json.dumps(token, ensure_ascii=True) for token in audio_prompt_tokens
        )
        audio_prompt_api = f"""
/* Artifact-owned default prompt for native encoder-decoder sessions. */
static const char *g_audio_decoder_prompt_tokens[] = {{
    {prompt_literals}
}};

CK_EXPORT int ck_model_audio_prompt_token_count(void) {{
    return (int)(sizeof(g_audio_decoder_prompt_tokens) /
                 sizeof(g_audio_decoder_prompt_tokens[0]));
}}

CK_EXPORT int32_t ck_model_audio_prompt_token_id(int index) {{
    if (!g_model || !g_model->tokenizer || index < 0 ||
        index >= ck_model_audio_prompt_token_count()) return -1;
    const char *wanted = g_audio_decoder_prompt_tokens[index];
    const int32_t id = ck_tokenizer_lookup(g_model->tokenizer, wanted);
    const char *actual = id >= 0 ? ck_tokenizer_id_to_token(g_model->tokenizer, id) : NULL;
    return actual && strcmp(actual, wanted) == 0 ? id : -1;
}}
"""
    recurrent_reset_lines: list[str] = []
    prefill_policy = str(config.get("prefill_policy") or "").strip().lower()
    force_sequential_prefill = prefill_policy in {"sequential_decode", "decode"}
    if force_sequential_prefill:
        prefill_guard = " && (getenv(\"CK_V8_FORCE_BATCHED_PREFILL\") && atoi(getenv(\"CK_V8_FORCE_BATCHED_PREFILL\")) != 0)"
    else:
        prefill_guard = " && !(getenv(\"CK_V8_FORCE_DECODE_PREFILL\") && atoi(getenv(\"CK_V8_FORCE_DECODE_PREFILL\")) != 0)"
    prefill_append_row_group = config.get("prefill_append_row_group", 1)
    if type(prefill_append_row_group) is not int or prefill_append_row_group < 1:
        raise RuntimeError("prefill append row group must be positive")
    prefill_append_min_prefix = config.get("prefill_append_min_prefix", 0)
    if type(prefill_append_min_prefix) is not int or prefill_append_min_prefix < 0:
        raise RuntimeError("prefill append minimum prefix must be nonnegative")
    prefill_append_alignment = config.get("prefill_append_alignment", 1)
    if type(prefill_append_alignment) is not int or prefill_append_alignment < 1:
        raise RuntimeError("prefill append alignment must be positive")
    prefill_count_guard = (
        "count > 0" if uses_persistent_cross_kv_cache else
        "(count > 1 || (count == 1 && g_model->pos > 0))"
        if prefill_append_row_group > 1 else "count > 1"
    )
    prefill_append_guard = (
        f"        if (g_model->pos > 0 && g_model->pos % {prefill_append_row_group} != 0) return -3;\n"
        if prefill_append_row_group > 1 else ""
    )
    if prefill_append_min_prefix:
        prefill_append_guard += (
            f"        if (g_model->pos > 0 && g_model->pos < "
            f"{prefill_append_min_prefix}) return -3;\n"
        )
    resident = config.get("prefill_resident_alignment")
    embed_entry = "CK_EXPORT int ck_model_embed_tokens(const int32_t *tokens, int count)"
    resident_wrappers = ""
    if resident is not None:
        if (type(resident) is not int or resident < 1 or
                not prefill_append_min_prefix or prefill_append_alignment % resident or
                resident % prefill_append_row_group or uses_persistent_cross_kv_cache):
            raise RuntimeError("invalid resident append alignment")
        embed_entry = "static int ck_embed_phase(const int32_t *tokens, int count, int alignment)"
        prefill_append_guard += (
            "        if (g_model->pos > 0 && g_model->pos % alignment != 0) return -3;\n"
        )
        resident_wrappers = f"""
CK_EXPORT int ck_model_embed_tokens(const int32_t *tokens, int count) {{
    return ck_embed_phase(tokens, count, {prefill_append_alignment});
}}

#ifdef CK_HAS_PREFILL
CK_EXPORT int ck_model_resident_append_alignment(void) {{
    return {resident};
}}

CK_EXPORT int ck_model_embed_resident_suffix(const int32_t *tokens, int count) {{
    if (!g_model || g_model->pos < {prefill_append_min_prefix} ||
        g_model->pos % {resident} != 0 || count < 2) return -3;
    return ck_embed_phase(tokens, count, {resident});
}}
#endif
"""
    elif prefill_append_alignment > 1:
        prefill_append_guard += (
            f"        if (g_model->pos > 0 && g_model->pos % "
            f"{prefill_append_alignment} != 0) return -3;\n"
        )
    prefill_append_comment = (
        "        /* -3: an unsupported numerical split leaves state untouched. */\n"
        if prefill_append_row_group > 1 or prefill_append_min_prefix or
        prefill_append_alignment > 1 else ""
    )
    decode_encoder_cache_guard = (
        "    if (!g_model->encoder_kv_ready) return -2;\n"
        if uses_persistent_cross_kv_cache
        else ""
    )
    all_layout_macros: list[str] = []
    for entry in (layout or {}).get("memory", {}).get("weights", {}).get("entries", []):
        all_layout_macros.append(entry.get("define") or f"W_{_sanitize_macro(entry.get('name', 'weight'))}")
    for entry in (layout or {}).get("memory", {}).get("activations", {}).get("buffers", []):
        all_layout_macros.append(entry.get("define") or f"A_{_sanitize_macro(entry.get('name', 'buffer'))}")
    for buf in reset_regions:
        name = buf.get("name")
        if name == "kv_cache":
            continue  # The active KV pointer is cleared above.
        size = buf.get("size")
        if not isinstance(size, int) or size <= 0:
            raise RuntimeError(f"sequence buffer {name!r} has no proven reset extent")
        if name in ("recurrent_conv_state", "recurrent_ssm_state"):
            target = f"g_model->{name}"
        else:
            # Additional circuit-declared sequence state remains in the model
            # arena until a sequence-switch contract explicitly owns it.
            if sequence_state_contract is not None:
                raise RuntimeError(f"sequence buffer {name!r} is not switch-owned")
            macro = buf.get("define")
            expected_macro = f"A_{_sanitize_macro(name)}"
            if macro != expected_macro or all_layout_macros.count(macro) != 1:
                raise RuntimeError(f"sequence buffer {name!r} has no checked arena binding")
            target = f"g_model->bump + {macro}"
        recurrent_reset_lines.append(f"    memset({target}, 0, {size});")
    recurrent_reset_code = "\n".join(recurrent_reset_lines)
    if recurrent_reset_code:
        recurrent_reset_code += "\n"

    return f'''
/* ============================================================================
 * MODEL STRUCT
 * ============================================================================ */
typedef struct {{
    uint8_t *bump;           /* Single contiguous allocation */
    size_t bump_size;
    ck_bump_alloc_t bump_alloc;
    uint8_t *bump_weights;   /* Weights section */
    float *activations;      /* Activations section */
    float *kv_cache;         /* KV cache section */
    uint16_t *kv_cache_f16;  /* Packed FP16 KV cache section */
    float *recurrent_conv_state; /* Active sequence convolution history */
    float *recurrent_ssm_state;  /* Active sequence recurrent matrix */
    float *rope_cos;         /* RoPE cos table */
    float *rope_sin;         /* RoPE sin table */
    float *logits;           /* Output logits */
    int pos;                 /* Current KV slot / active token count */
    int rope_pos;            /* Text-position counter used by RoPE */
    int encoder_kv_ready;    /* Immutable cross-attention projections populated */
    int encoder_memory_tokens; /* Active rows within compiled encoder capacity */
    int bridge_has_explicit_positions;
    int32_t bridge_positions[4];
    int32_t *encoded_ids;    /* Complete prompt, independent of prefill tile size */
{tokenizer_field_line}
}} CKModel;

static CKModel *g_model = NULL;
static ck_manifest_map_t *g_manifest = NULL;
static int g_ck_skip_decode_logits = 0;
static const atomic_int *g_ck_cancel_flag = NULL;
typedef void (*ck_model_progress_callback_v8)(void *, int32_t, int32_t, int32_t, int32_t);
static ck_model_progress_callback_v8 g_ck_progress_callback = NULL;
static void *g_ck_progress_user_data = NULL;

static inline void ck_model_progress_report(int32_t completed_layers,
                                            int32_t total_layers, int32_t chunk_tokens,
                                            int32_t chunk_start_position) {{
    if (g_ck_progress_callback)
        g_ck_progress_callback(g_ck_progress_user_data, completed_layers,
                               total_layers, chunk_tokens, chunk_start_position);
}}

static int ck_model_cancel_requested(void) {{
    return g_ck_cancel_flag && atomic_load_explicit(g_ck_cancel_flag, memory_order_relaxed);
}}
{debug_kv_offset_decls}

/* Weight pointer macros */
#define W_PTR(off) ((void*)(g_model->bump_weights + (off)))
#define W_FLOAT(off) ((float*)(g_model->bump_weights + (off)))
/* Manifest runtime offsets are absolute (bump base) */
#define MANIFEST_OFFSETS_ABSOLUTE 1

/* Kernel declarations from ckernel_engine.h (included above) */

/* ============================================================================
 * INIT / LOAD / FREE
 * ============================================================================ */
#ifdef _WIN32
#define CK_EXPORT __declspec(dllexport)
#else
#define CK_EXPORT __attribute__((visibility("default")))
#endif
{sequence_state_api}

/* Forward declarations */
static void ck_decode(CKModel *model, int32_t token);
static void ck_prefill(CKModel *model, const int32_t *tokens, int count);
#ifdef CK_HAS_PREFILL
static void ck_prepare_prefill_weights(CKModel *model);
#endif
static int ck_trace_pos_enabled(void);
static void ck_trace_pos(const char *stage, int32_t token, int count, int before_pos, int after_pos);

static int ck_debug_import_checkpoint(CKModel *model, int layer, const char *checkpoint, float *data, size_t count) {{
    const char *path = getenv("CK_DEBUG_IMPORT_HIDDEN");
    const char *layer_text = getenv("CK_DEBUG_IMPORT_LAYER");
    const char *wanted_checkpoint = getenv("CK_DEBUG_IMPORT_CHECKPOINT");
    if (!path || !path[0] || !layer_text || !layer_text[0] ||
        !wanted_checkpoint || !wanted_checkpoint[0] ||
        !model || !checkpoint || !data || count == 0) return 0;
    char *end = NULL;
    long wanted = strtol(layer_text, &end, 10);
    if (end == layer_text || *end != '\\0' || wanted != layer ||
        strcmp(wanted_checkpoint, checkpoint) != 0) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) {{
        fprintf(stderr, "[CK X-ray] cannot open checkpoint input: %s\\n", path);
        return -1;
    }}
    const size_t got = fread(data, sizeof(float), count, f);
    const int extra = fgetc(f);
    fclose(f);
    if (got != count || extra != EOF) {{
        fprintf(stderr,
                "[CK X-ray] checkpoint input size mismatch layer=%d checkpoint=%s expected=%zu got=%zu extra=%d\\n",
                layer, checkpoint, count, got, extra != EOF);
        return -1;
    }}
    fprintf(stderr, "[CK X-ray] imported layer %d checkpoint %s (%zu floats)\\n",
            layer, checkpoint, count);
    return 1;
}}

static int ck_debug_hidden_name_in_list(const char *list, const char *name) {{
    if (!list || !list[0] || !name) return 1;
    const size_t name_len = strlen(name);
    const char *cursor = list;
    while (*cursor) {{
        while (*cursor == ',' || *cursor == ' ' || *cursor == '\t') cursor++;
        const char *start = cursor;
        while (*cursor && *cursor != ',') cursor++;
        const char *end = cursor;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        if ((size_t)(end - start) == name_len && memcmp(start, name, name_len) == 0) return 1;
        if (*cursor == ',') cursor++;
    }}
    return 0;
}}

static void ck_debug_export_hidden(CKModel *model, int layer, const char *name, const float *data, int count) {{
    const char *dir = getenv("CK_DEBUG_EXPORT_HIDDEN");
    if (!dir || !dir[0] || !model || !name || !data || count <= 0) return;
    const char *layer_filter = getenv("CK_DEBUG_EXPORT_HIDDEN_LAYER");
    if (layer_filter && layer_filter[0]) {{
        char *end = NULL;
        long wanted = strtol(layer_filter, &end, 10);
        if (end != layer_filter && layer != (int)wanted) return;
    }}
    const char *name_filter = getenv("CK_DEBUG_EXPORT_HIDDEN_NAME");
    if (name_filter && name_filter[0] && strcmp(name_filter, name) != 0) return;
    const char *name_filters = getenv("CK_DEBUG_EXPORT_HIDDEN_NAMES");
    if (name_filters && name_filters[0] && !ck_debug_hidden_name_in_list(name_filters, name)) return;
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/tok_%04d_layer_%03d_%s.f32",
                     dir, model->pos, layer, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    (void)fwrite(data, sizeof(float), (size_t)count, f);
    fclose(f);
}}

static void ck_debug_export_hidden_i32(CKModel *model, int layer, const char *name, const int32_t *data, int count) {{
    const char *dir = getenv("CK_DEBUG_EXPORT_HIDDEN");
    if (!dir || !dir[0] || !model || !name || !data || count <= 0) return;
    const char *layer_filter = getenv("CK_DEBUG_EXPORT_HIDDEN_LAYER");
    if (layer_filter && layer_filter[0]) {{
        char *end = NULL;
        long wanted = strtol(layer_filter, &end, 10);
        if (end != layer_filter && layer != (int)wanted) return;
    }}
    const char *name_filter = getenv("CK_DEBUG_EXPORT_HIDDEN_NAME");
    if (name_filter && name_filter[0] && strcmp(name_filter, name) != 0) return;
    const char *name_filters = getenv("CK_DEBUG_EXPORT_HIDDEN_NAMES");
    if (name_filters && name_filters[0] && !ck_debug_hidden_name_in_list(name_filters, name)) return;
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/tok_%04d_layer_%03d_%s.i32",
                     dir, model->pos, layer, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    (void)fwrite(data, sizeof(int32_t), (size_t)count, f);
    fclose(f);
}}

static int do_init(const char *weights_path) {{
    if (g_model) return 0;
    g_model = calloc(1, sizeof(CKModel));
    if (!g_model) {{
        fprintf(stderr, "ck_model_init: failed to allocate CKModel struct (%zu bytes)\\n", sizeof(CKModel));
        return -1;
    }}

    if (ck_bump_alloc_init(&g_model->bump_alloc, weights_path,
                           BUMP_TOTAL_SIZE, BUMP_WEIGHTS_OFFSET, BUMP_ACT_OFFSET) != 0) {{
        fprintf(stderr,
                "ck_model_init: failed to allocate bump arena (%zu bytes, %.2f MiB)\\n",
                (size_t)BUMP_TOTAL_SIZE,
                (double)BUMP_TOTAL_SIZE / (1024.0 * 1024.0));
        free(g_model);
        g_model = NULL;
        return -1;
    }}
    g_model->bump = g_model->bump_alloc.base;
    g_model->bump_size = g_model->bump_alloc.total_size;
    memset(g_model->bump + BUMP_ACT_OFFSET, 0, g_model->bump_size - BUMP_ACT_OFFSET);

    g_model->bump_weights = g_model->bump; /* Manifest runtime offsets are absolute. */
    g_model->activations = (float*)(g_model->bump + BUMP_ACT_OFFSET);
#if defined(A_KV_CACHE) && A_KV_CACHE > 0
    g_model->kv_cache = (float*)(g_model->bump + A_KV_CACHE);
    g_model->kv_cache_f16 = (uint16_t*)(g_model->bump + A_KV_CACHE);
#else
    g_model->kv_cache = NULL;
    g_model->kv_cache_f16 = NULL;
#endif
#ifdef A_RECURRENT_CONV_STATE
    g_model->recurrent_conv_state = (float*)(g_model->bump + A_RECURRENT_CONV_STATE);
#endif
#ifdef A_RECURRENT_SSM_STATE
    g_model->recurrent_ssm_state = (float*)(g_model->bump + A_RECURRENT_SSM_STATE);
#endif
#if defined(A_ROPE_CACHE) && A_ROPE_CACHE > 0
    g_model->rope_cos = (float*)(g_model->bump + A_ROPE_CACHE);
#elif MODEL_USES_ROPE
    size_t rope_cache_elems = (size_t)MAX_SEQ_LEN * (size_t)ROTARY_DIM;
    g_model->rope_cos = (float*)calloc(rope_cache_elems, sizeof(float));
    if (!g_model->rope_cos) {{
        fprintf(stderr, "ck_model_init: failed to allocate RoPE cache (%zu floats)\\n", rope_cache_elems);
        ck_bump_alloc_free(&g_model->bump_alloc);
        free(g_model);
        g_model = NULL;
        return -1;
    }}
#else
    g_model->rope_cos = NULL;
#endif
#if (defined(A_ROPE_CACHE) && A_ROPE_CACHE > 0) || MODEL_USES_ROPE
    g_model->rope_sin = g_model->rope_cos + (size_t)MAX_SEQ_LEN * ROTARY_DIM / 2;
#else
    g_model->rope_sin = NULL;
#endif
#if defined(A_LOGITS) && A_LOGITS > 0
    g_model->logits = (float*)(g_model->bump + A_LOGITS);
#else
    g_model->logits = NULL;
#endif
    g_model->pos = 0;
    g_model->rope_pos = 0;
    g_model->encoder_memory_tokens = {encoder_tokens if bool(config.get("uses_cross_attention", False)) and not dynamic_encoder_memory_length else 0};
    g_model->bridge_has_explicit_positions = 0;

{init_ops_code}

    return 0;
}}
''' + f'''
static int build_manifest_path(const char *weights_path, char *out, size_t out_sz) {{
    const char *slash = strrchr(weights_path, '/');
#ifdef _WIN32
    const char *bslash = strrchr(weights_path, '\\\\');
    if (!slash || (bslash && bslash > slash)) slash = bslash;
#endif
    if (slash) {{
        size_t dir_len = (size_t)(slash - weights_path + 1);
        const char *fname = "weights_manifest.map";
        size_t need = dir_len + strlen(fname) + 1;
        if (need > out_sz) return -1;
        memcpy(out, weights_path, dir_len);
        memcpy(out + dir_len, fname, strlen(fname) + 1);
        return 0;
    }}
    if (strlen("weights_manifest.map") + 1 > out_sz) return -1;
    strcpy(out, "weights_manifest.map");
    return 0;
}}

static int do_load_manifest(const char *weights_path, const char *manifest_path) {{
    int materialize_weights = ck_bump_alloc_needs_weight_materialization(&g_model->bump_alloc);
    #if MANIFEST_OFFSETS_ABSOLUTE
    g_manifest = ck_open_weights_manifest_v8(g_model->bump, weights_path, manifest_path, materialize_weights);
    #else
    g_manifest = ck_open_weights_manifest_v8(g_model->bump_weights, weights_path, manifest_path, materialize_weights);
    #endif
    return g_manifest ? 0 : -1;
}}

/* Post-weights initialization (tokenizer, etc.)
 * MUST be called AFTER do_load_manifest() because these ops read from bump memory */
static int do_post_weights_init(void) {{
{post_weights_init_code}
    return 0;
}}

static void print_omp_info(void) {{
#ifdef _OPENMP
    int max_threads = omp_get_max_threads();
    const char *env = getenv("OMP_NUM_THREADS");
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    fprintf(stderr, "[OpenMP]   Threads: %d (OMP_NUM_THREADS=%s) | CPU cores: %ld\\n",
            max_threads, env ? env : "auto", ncpu);
#else
    fprintf(stderr, "[OpenMP]   Disabled (compiled without -fopenmp)\\n");
#endif
}}

/* Combined init + load (ck_chat.py expects this signature) */
CK_EXPORT int ck_model_init(const char *weights_path) {{
    char manifest_path[4096];
    if (do_init(weights_path) != 0) return -1;
    if (build_manifest_path(weights_path, manifest_path, sizeof(manifest_path)) != 0) return -1;
    if (do_load_manifest(weights_path, manifest_path) != 0) return -1;
    if (do_post_weights_init() != 0) return -1;  /* Tokenizer errors are fatal */
    print_omp_info();
#ifdef CK_PARALLEL_DECODE
    ck_parallel_decode_init();
#endif
#ifdef CK_PARALLEL_PREFILL
    ck_parallel_prefill_init();
#endif
#ifdef CK_HAS_PREFILL
    ck_prepare_prefill_weights(g_model);
#endif
#ifdef CK_PARITY_DUMP
    ck_dump_init(NULL);  /* Initialize parity dumping to ck_parity_dumps/dump.bin */
#endif
    return 0;
}}

/* Explicit manifest path (preferred) */
CK_EXPORT int ck_model_init_with_manifest(const char *weights_path, const char *manifest_path) {{
    if (do_init(weights_path) != 0) return -1;
    if (do_load_manifest(weights_path, manifest_path) != 0) return -1;
    if (do_post_weights_init() != 0) return -1;  /* Tokenizer errors are fatal */
    print_omp_info();
#ifdef CK_PARALLEL_DECODE
    ck_parallel_decode_init();
#endif
#ifdef CK_PARALLEL_PREFILL
    ck_parallel_prefill_init();
#endif
#ifdef CK_HAS_PREFILL
    ck_prepare_prefill_weights(g_model);
#endif
#ifdef CK_PARITY_DUMP
    ck_dump_init(NULL);
#endif
    return 0;
}}

CK_EXPORT void ck_model_free(void) {{
    if (!g_model) return;
#ifdef CK_PARALLEL_DECODE
    ck_parallel_decode_shutdown();
#endif
#ifdef CK_PARALLEL_PREFILL
    ck_parallel_prefill_shutdown();
#endif
#ifdef CK_PARITY_DUMP
    ck_dump_close();  /* Close parity dump file */
#endif
{free_ops_code}
    free(g_model->encoded_ids);
    if (g_manifest) {{
        ck_unload_manifest_map(g_manifest);
        g_manifest = NULL;
    }}
#if !defined(A_ROPE_CACHE) || A_ROPE_CACHE == 0
    free(g_model->rope_cos);
#endif
{sequence_state_release}    ck_bump_alloc_free(&g_model->bump_alloc);
    free(g_model);
    g_model = NULL;
}}

CK_EXPORT void ck_model_kv_cache_reset(void) {{
    if (!g_model) return;
    int before_pos = g_model->pos;
    if (g_model->kv_cache && KV_CACHE_SIZE > 0) {{
        memset(g_model->kv_cache, 0, KV_CACHE_SIZE);
    }}
{recurrent_reset_code}    g_model->pos = 0;
    g_model->rope_pos = 0;
    g_model->bridge_has_explicit_positions = 0;
    ck_trace_pos("kv_reset", -1, 0, before_pos, g_model->pos);
}}

CK_EXPORT int ck_model_kv_cache_enable(int capacity) {{
    /* KV cache is always enabled in v7 */
    (void)capacity;
    return 0;
}}

/* Bounded X-ray ABI: export one layer and only currently valid KV rows.
 * The file is diagnostic evidence, not a runtime checkpoint format. */
CK_EXPORT int ck_model_debug_export_kv(const char *path, int layer) {{
    if (!g_model || !path || !path[0] || !{debug_kv_pointer}) return -1;
    if (layer < 0 || layer >= NUM_LAYERS || g_model->pos < 0 || g_model->pos > MAX_SEQ_LEN) return -2;
{debug_kv_layer_guard}
    const size_t cache_head_dim = (size_t)({debug_kv_head_dim});
    FILE *f = fopen(path, "wb");
    if (!f) return -3;
    const uint32_t header[8] = {{
        UINT32_C(0x564b5843), UINT32_C(2), (uint32_t)layer, (uint32_t)g_model->pos,
        (uint32_t)({debug_kv_head_count}), (uint32_t)MAX_SEQ_LEN, (uint32_t)cache_head_dim, UINT32_C({debug_kv_dtype})
    }};
    if (fwrite(header, sizeof(header), 1, f) != 1) {{ fclose(f); return -4; }}
    const size_t head_stride = (size_t)MAX_SEQ_LEN * cache_head_dim;
    const size_t valid_bytes = (size_t)g_model->pos * cache_head_dim * sizeof({debug_kv_ctype});
    const {debug_kv_ctype} *layer_k = {debug_kv_pointer} + {debug_kv_k_base};
    const {debug_kv_ctype} *layer_v = {debug_kv_pointer} + {debug_kv_v_base};
    for (int h = 0; h < {debug_kv_head_count}; ++h) {{
        if (fwrite(layer_k + (size_t)h * head_stride, valid_bytes, 1, f) != 1) {{ fclose(f); return -5; }}
    }}
    for (int h = 0; h < {debug_kv_head_count}; ++h) {{
        if (fwrite(layer_v + (size_t)h * head_stride, valid_bytes, 1, f) != 1) {{ fclose(f); return -6; }}
    }}
    fclose(f);
    return 0;
}}

/* Compatibility ABI for existing FP16-only X-ray consumers. */
CK_EXPORT int ck_model_debug_export_kv_f16(const char *path, int layer) {{
    if (UINT32_C({debug_kv_dtype}) != UINT32_C(1)) return -7;
    return ck_model_debug_export_kv(path, layer);
}}

static int ck_trace_pos_enabled(void) {{
    const char *env = getenv("CK_TRACE_POS");
    return env && atoi(env) != 0;
}}

static void ck_trace_pos(const char *stage, int32_t token, int count, int before_pos, int after_pos) {{
    if (!ck_trace_pos_enabled()) return;
    fprintf(stderr,
            "[CK_TRACE_POS] %s token=%d count=%d before_pos=%d after_pos=%d rope_pos=%d\\n",
            stage ? stage : "?",
            (int)token,
            count,
            before_pos,
            after_pos,
            g_model ? g_model->rope_pos : -1);
}}

/* ============================================================================
 * PUBLIC API (compatible with ck_chat.py)
 * ============================================================================ */

/* Embed tokens (prefill) - stores embeddings in activation buffer */
CK_EXPORT void ck_model_set_cancel_flag(const atomic_int *flag) {{
    g_ck_cancel_flag = flag;
}}

CK_EXPORT void ck_model_set_progress_callback(
        ck_model_progress_callback_v8 callback, void *user_data) {{
    g_ck_progress_callback = callback;
    g_ck_progress_user_data = user_data;
}}

/* One means that external prefill appends have no grouped-row boundary. */
CK_EXPORT int ck_model_prefill_append_row_group(void) {{
    return {prefill_append_row_group};
}}

CK_EXPORT int ck_model_prefill_append_min_prefix(void) {{
    return {prefill_append_min_prefix};
}}

CK_EXPORT int ck_model_prefill_append_alignment(void) {{
    return {prefill_append_alignment};
}}

{embed_entry} {{
    if (!g_model || !tokens || count <= 0) return -1;
    if (g_model->pos < 0 || g_model->pos > MAX_SEQ_LEN ||
        count > MAX_SEQ_LEN - g_model->pos) return -3;
    if (ck_model_cancel_requested()) return -2;
    int before_pos = g_model->pos;
    ck_trace_pos("embed_begin", tokens[0], count, before_pos, g_model->pos);

#ifdef CK_HAS_PREFILL
    /* Use batched prefill for multiple tokens, and for aligned singleton
     * continuation when the selected prefill provider has grouped rows. */
    if ({prefill_count_guard}{prefill_guard}) {{
{prefill_append_comment}{prefill_append_guard}
        ck_prefill(g_model, tokens, count);{profile_dump_after_prefill}
        ck_parallel_prefill_release_transient_caches();
        if (ck_model_cancel_requested()) return -2;
        ck_trace_pos("embed_prefill_end", tokens[count - 1], count, before_pos, g_model->pos);
        return 0;
    }}
#endif

    /* Single token or no prefill: process one by one via decode */
    for (int i = 0; i < count; i++) {{
        if (ck_model_cancel_requested()) {{
            g_ck_skip_decode_logits = 0;
            return -2;
        }}
        g_ck_skip_decode_logits = (i + 1 < count);
        ck_decode(g_model, tokens[i]);
    }}
    g_ck_skip_decode_logits = 0;{profile_dump_after_decode}
    if (ck_model_cancel_requested()) return -2;
    ck_trace_pos("embed_decode_end", tokens[count - 1], count, before_pos, g_model->pos);
    return 0;
}}

{resident_wrappers}/* Forward pass (after embed_tokens) */
CK_EXPORT int ck_model_forward(float *output) {{
    if (!g_model) return -1;
    /* Logits are already computed by embed_tokens/decode */
    if (output) memcpy(output, g_model->logits, VOCAB_SIZE * sizeof(float));
    return 0;
}}

/* Decode single token */
CK_EXPORT int ck_model_decode(int32_t token, float *output) {{
    if (!g_model) return -1;
{decode_encoder_cache_guard}    /* Capture position before decode (ck_decode increments pos at end) */
    int token_pos = g_model->pos;
    ck_trace_pos("decode_begin", token, 1, token_pos, g_model->pos);
    g_ck_skip_decode_logits = 0;
    ck_decode(g_model, token);{profile_dump_after_decode}{decode_logits_copy}
    ck_trace_pos("decode_end", token, 1, token_pos, g_model->pos);
    return 0;
}}

/* Getters */
CK_EXPORT int ck_model_get_vocab_size(void) {{ return VOCAB_SIZE; }}
CK_EXPORT int ck_model_get_vocab_strings_size(void) {{
#ifdef VOCAB_STRINGS_SIZE
    return VOCAB_STRINGS_SIZE;
#else
    return 0;
#endif
}}
CK_EXPORT const int32_t* ck_model_get_vocab_offsets(void) {{
#ifdef W_VOCAB_OFFSETS
    return g_model ? (const int32_t*)(g_model->bump + W_VOCAB_OFFSETS) : NULL;
#else
    return NULL;
#endif
}}
CK_EXPORT const uint8_t* ck_model_get_vocab_strings(void) {{
#ifdef W_VOCAB_STRINGS
    return g_model ? (const uint8_t*)(g_model->bump + W_VOCAB_STRINGS) : NULL;
#else
    return NULL;
#endif
}}
CK_EXPORT int ck_model_get_num_merges(void) {{
#ifdef VOCAB_MERGES_COUNT
    return VOCAB_MERGES_COUNT;
#else
    return 0;
#endif
}}
CK_EXPORT int ck_model_get_context_window(void) {{ return MAX_SEQ_LEN; }}
CK_EXPORT int ck_model_get_active_tokens(void) {{ return g_model ? g_model->pos : 0; }}
CK_EXPORT int ck_model_get_logits_stride(void) {{ return {logits_stride}; }}
CK_EXPORT float* ck_model_get_logits(void) {{ return g_model ? g_model->logits : NULL; }}
CK_EXPORT uintptr_t ck_model_get_base_ptr(void) {{ return (uintptr_t)(g_model ? g_model->bump : NULL); }}

{encoder_memory_api}
{audio_prompt_api}
{tokenizer_api_functions}
{stop_tokens_api}
{profile_dump_api}
'''

# =============================================================================
# MAIN
# =============================================================================

def _emit_prepared_embedding_decode_api() -> str:
    return '''
/* Advance the usual decoder state from one caller-prepared embedding row. */
CK_EXPORT int ck_model_decode_prepared_embedding(
    const float *embedding, size_t elements, float *output, size_t output_elements) {
    if (!g_model || !embedding || elements != EMBED_DIM ||
        (output ? output_elements < VOCAB_SIZE : output_elements != 0) ||
        g_model->pos < 0 || g_model->pos >= MAX_SEQ_LEN) return -1;
    if (ck_model_cancel_requested()) return -2;
    for (size_t i = 0; i < elements; ++i) {
        if (!isfinite(embedding[i])) return -1;
    }
    memmove(g_model->bump + A_EMBEDDED_INPUT, embedding, elements * sizeof(float));
    g_ck_skip_decode_logits = 0;
    ck_decode_embedded(g_model);
    if (ck_model_cancel_requested()) return -2;
    if (output) memmove(output, g_model->logits, VOCAB_SIZE * sizeof(float));
    return 0;
}
'''


def generate(
    ir_path: Path,
    layout_path: Path,
    debug: bool = False,
    init_call: Dict = None,
    profile: bool = False,
    dump: bool = False,
    strict_contracts: bool = False,
    minimum_total_size: int = 0,
    layout_override: Optional[Dict] = None,
    batch_row_layout: Optional[Dict] = None,
    prefill_continuation_ops: Optional[List[Dict]] = None,
    prefill_tail_ops: Optional[List[Dict]] = None,
) -> str:
    """Generate complete C code.

    Args:
        ir_path: Path to lowered IR JSON
        layout_path: Path to layout JSON
        debug: If True, emit printf statements to dump tensor values after each op
        init_call: Lowered init IR dict (from init_call.json) with call-ready ops
        profile: If True, emit CK_PROFILE timing wrappers around each kernel call
        dump: If True, emit parity dump calls for llama.cpp comparison

    If debug=True, emit printf statements to dump tensor values after each op.
    """
    with open(ir_path) as f:
        ir = json.load(f)
    if layout_override is None:
        with open(layout_path) as f:
            layout = json.load(f)
    else:
        layout = copy.deepcopy(layout_override)
    layout = _layout_with_minimum_total_size(layout, minimum_total_size)

    config = ir.get("config", {})
    # Prefer layout config for global dimensions (context length, etc.)
    layout_config = layout.get("config", {})
    if layout_config:
        merged = dict(config)
        merged.update(layout_config)
        config = merged
    config = _normalize_model_config(config)
    logits_layout = _infer_logits_layout(config, layout)
    vocab_size = int(config.get("vocab_size", 0))
    logits_stride = vocab_size if logits_layout == "full" else 0
    ops = ir.get("ops", ir.get("operations", []))  # Support both "ops" and "operations"
    _annotate_kv_transpose_roles(ops)
    scale_embeddings_sqrt_dim = bool(config.get("scale_embeddings_sqrt_dim", False))
    memory = layout.get("memory", ir.get("memory", {}))  # Use layout memory for offsets

    # Extract RoPE params from init_call config for header comment
    rope_theta = config["rope_theta"]
    rotary_dim = config["rotary_dim"]
    rope_scaling_type = config["rope_scaling_type"]
    rope_scaling_factor = config["rope_scaling_factor"]
    rope_init_kernel = "rope_precompute_cache"
    rope_qk_kernel = "rope_forward_qk"

    if init_call:
        init_config = init_call.get("config", {})
        rope_theta = init_config.get("rope_theta", rope_theta)
        rotary_dim = init_config.get("rotary_dim", rotary_dim)
        rope_scaling_type = init_config.get("rope_scaling_type", rope_scaling_type)
        rope_scaling_factor = init_config.get("rope_scaling_factor", rope_scaling_factor)
        # Infer init kernel from lowered init ops (if present)
        for op in init_call.get("operations", []):
            if op.get("op") == "rope_init":
                rope_init_kernel = op.get("function", op.get("kernel", rope_init_kernel))
                break
    elif "rope_theta" in config:
        rope_theta = config.get("rope_theta", rope_theta)
        rotary_dim = config.get("rotary_dim", rotary_dim)
        rope_scaling_type = config.get("rope_scaling_type", rope_scaling_type)
        rope_scaling_factor = config.get("rope_scaling_factor", rope_scaling_factor)

    # Infer rope_qk kernel from IR ops (if present)
    for op in ops:
        if op.get("op") == "rope_qk":
            rope_qk_kernel = op.get("function", op.get("kernel", rope_qk_kernel))
            break

    rope_cache_layout = "head_dim/2" if rope_init_kernel == "rope_precompute_cache_split" else "rotary_dim/2"

    # Fail fast if IR Lower 3 has errors or missing args
    # TODO(contract): add semantic contract enforcement here (unknown rope/norm/mlp/
    # tokenizer semantics should fail before C emission; no best-guess fallbacks).
    ir_error_count, op_error_count, missing_args_count = _collect_lower3_issues(ir)
    if ir_error_count or op_error_count or missing_args_count:
        raise RuntimeError(
            f"IR Lower 3 invalid: {ir_error_count} issues, "
            f"{op_error_count} ops with errors, {missing_args_count} ops missing args"
        )
    if strict_contracts:
        contract_issues = _validate_codegen_contract(config)
        if contract_issues:
            joined = "; ".join(contract_issues)
            raise RuntimeError(f"Strict contract check failed: {joined}")

    # Get token offset from layout
    token_offset = 16
    token_base = "ACT"
    for buf in memory.get("activations", {}).get("buffers", []):
        if buf.get("name") == "token_ids":
            abs_off = buf.get("abs_offset")
            if abs_off is not None:
                token_offset = abs_off
                token_base = "MEM"
            else:
                token_offset = buf.get("offset", 16)
                token_base = "ACT"
            break

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    # Extract tokenizer include from init_call (if present)
    # Codegen is DUMB - we read the include from IR, not hardcode it.
    # TODO(contract): require explicit tokenizer_contract in lowered IR and reject
    # unknown tokenizer class / special-token policy in strict mode.
    tokenizer_include = ""
    if init_call:
        for op in init_call.get("operations", []):
            c_code = op.get("c_code", {})
            if isinstance(c_code, dict) and c_code.get("include"):
                tokenizer_include = c_code["include"]
                break

    parts = []
    parts.append(f'''/*
 * Auto-generated by codegen_core_v8.py
 * Generated: {now}
 * Model: {config.get("model", "unknown")}
 * Mode: {ir.get("mode", "decode")}
 * Layers: {config.get("num_layers", 0)} (unrolled)
 * RoPE: theta={rope_theta}, rotary={rotary_dim}, scaling={rope_scaling_type}/{rope_scaling_factor}
 * RoPE kernels: init={rope_init_kernel}, qk={rope_qk_kernel}, cache={rope_cache_layout}
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <math.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "ckernel_alloc.h"
#include "ckernel_model_load_v8.h"
#include "ckernel_engine.h"  /* Kernel declarations */
#include "ck_speed_profiles.h"
{tokenizer_include}

/* Parity dump instrumentation for llama.cpp comparison */
{"#define CK_PARITY_DUMP 1" if dump else "/* undef CK_PARITY_DUMP */"}
#ifdef CK_PARITY_DUMP
#include "ck_parity_dump.h"
#endif

/* Thread-pool parallel GEMV dispatch (persistent pthread workers) */
#define CK_PARALLEL_DECODE 1
#include "ck_parallel_decode_v8.h"

/* Thread-pool parallel GEMM dispatch for prefill (row-splitting) */
#define CK_PARALLEL_PREFILL 1
#include "ck_parallel_prefill_v8.h"
''')

    # Emit profiling infrastructure (all #ifdef CK_PROFILE guarded)
    if profile:
        parts.append('''
/* ============================================================================
 * PROFILING INFRASTRUCTURE (CK_PROFILE)
 * ============================================================================ */
#ifdef CK_PROFILE
#include <time.h>

typedef struct {
    const char *mode;       /* "prefill" or "decode" */
    const char *kernel;     /* e.g. "gemv_q5_0_q8_0" */
    const char *op;         /* e.g. "q_proj", "mlp_gate_up" */
    int layer;
    double start_us;
    double end_us;
    double time_us;
    double cpu_time_us;
    int call_idx;
    const char *section;
} CKProfileEntry;

#define CK_PROFILE_MAX_ENTRIES 16384
static CKProfileEntry _ck_profile_entries[CK_PROFILE_MAX_ENTRIES];
static int _ck_profile_count = 0;
static int _ck_profile_dropped = 0;
static int _ck_profile_token_id = 0;
static double _ck_profile_origin_us = -1.0;

static inline void _ck_profile_log(const char *mode, const char *kernel,
                                    const char *op, int layer, int call_idx, const char *section,
                                    struct timespec t0, struct timespec t1,
                                    struct timespec cpu_t0, struct timespec cpu_t1) {
    if (_ck_profile_count >= CK_PROFILE_MAX_ENTRIES) { ++_ck_profile_dropped; return; }
    double us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
    double cpu_us = (cpu_t1.tv_sec - cpu_t0.tv_sec) * 1e6
                  + (cpu_t1.tv_nsec - cpu_t0.tv_nsec) / 1e3;
    double start_us = t0.tv_sec * 1e6 + t0.tv_nsec / 1e3;
    double end_us = t1.tv_sec * 1e6 + t1.tv_nsec / 1e3;
    if (_ck_profile_origin_us < 0.0) _ck_profile_origin_us = start_us;
    _ck_profile_entries[_ck_profile_count++] = (CKProfileEntry){
        mode, kernel, op, layer,
        start_us - _ck_profile_origin_us, end_us - _ck_profile_origin_us,
        us, cpu_us, call_idx, section
    };
}

static void _ck_profile_dump_json(FILE *f) {
    fprintf(f, "{\\n  \\"entries\\": [\\n");
    for (int i = 0; i < _ck_profile_count; i++) {
        CKProfileEntry *e = &_ck_profile_entries[i];
        fprintf(f, "    {\\"mode\\":\\"%s\\",\\"kernel\\":\\"%s\\",\\"op\\":\\"%s\\","
                "\\"layer\\":%d,\\"start_us\\":%.1f,\\"end_us\\":%.1f,"
                "\\"time_us\\":%.1f,\\"cpu_time_us\\":%.1f,"
                "\\"call_idx\\":%d,\\"section\\":\\"%s\\",\\"token_id\\":%d}%s\\n",
                e->mode, e->kernel, e->op, e->layer, e->start_us, e->end_us,
                e->time_us, e->cpu_time_us,
                e->call_idx, e->section, _ck_profile_token_id,
                i < _ck_profile_count - 1 ? "," : "");
    }
    fprintf(f, "  ],\\n  \\"total_entries\\": %d,\\"dropped_entries\\": %d,\\n  \\"token_id\\": %d\\n}\\n",
            _ck_profile_count, _ck_profile_dropped, _ck_profile_token_id);
}

static void _ck_profile_dump(void) {
    const char *csv_path = getenv("CK_PROFILE_CSV");
    const char *json_path = getenv("CK_PROFILE_JSON");
    if (csv_path) {
        FILE *f = fopen(csv_path, _ck_profile_token_id == 0 ? "w" : "a");
        if (f) {
            if (_ck_profile_token_id == 0) {
                fprintf(f, "mode,kernel,op,layer,start_us,end_us,time_us,cpu_time_us,token_id\\n");
            }
            for (int i = 0; i < _ck_profile_count; i++) {
                CKProfileEntry *e = &_ck_profile_entries[i];
                fprintf(f, "%s,%s,%s,%d,%.1f,%.1f,%.1f,%.1f,%d\\n",
                        e->mode, e->kernel, e->op, e->layer,
                        e->start_us, e->end_us,
                        e->time_us, e->cpu_time_us,
                        _ck_profile_token_id);
            }
            fclose(f);
        }
    }
    if (json_path) {
        FILE *f = fopen(json_path, "w");
        if (f) { _ck_profile_dump_json(f); fclose(f); }
    }
    if (!csv_path && !json_path) {
        fprintf(stderr, "mode,kernel,op,layer,start_us,end_us,time_us,cpu_time_us,token_id\\n");
        for (int i = 0; i < _ck_profile_count; i++) {
            CKProfileEntry *e = &_ck_profile_entries[i];
            fprintf(stderr, "%s,%s,%s,%d,%.1f,%.1f,%.1f,%.1f,%d\\n",
                    e->mode, e->kernel, e->op, e->layer,
                    e->start_us, e->end_us,
                    e->time_us, e->cpu_time_us,
                    _ck_profile_token_id);
        }
    }
    _ck_profile_count = 0;
    _ck_profile_dropped = 0;
    _ck_profile_origin_us = -1.0;
    _ck_profile_token_id++;
}

#define CK_PROFILE_VARS() struct timespec _pt0, _pt1, _pct0, _pct1;
#define CK_PROFILE_BEGIN() \\
    clock_gettime(CLOCK_MONOTONIC, &_pt0); \\
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &_pct0);
#define CK_PROFILE_END(mode, kernel, op, layer, idx, section) \\
    clock_gettime(CLOCK_MONOTONIC, &_pt1); \\
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &_pct1); \\
    _ck_profile_log(mode, kernel, op, layer, idx, section, _pt0, _pt1, _pct0, _pct1);
#else
#define CK_PROFILE_VARS()
#define CK_PROFILE_BEGIN()
#define CK_PROFILE_END(mode, kernel, op, layer, idx, section)
#endif
''')

    parts.append(emit_memory_layout(layout, config))
    parts.append(
        emit_model_and_api(
            init_call=init_call,
            profile=profile,
            logits_stride=logits_stride,
            dump=dump,
            layout=layout,
            config=config,
            decode_ops=ops,
        )
    )  # Pass lowered init IR for init ops
    parts.append(
        emit_decode_function(
            ops,
            token_offset,
            token_base,
            config=config,
            debug=debug,
            profile=profile,
            dump=dump,
            scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim,
        )
    )
    embedded_entry = ir.get("embedded_decode_entry")
    if embedded_entry is not None:
        from embedded_entry_contract_v8 import validate_embedded_decode_entry
        validate_embedded_decode_entry(embedded_entry, ops, config)
        parts.append("static int g_bridge_prefix_tokens;\n")
        if embedded_entry["after_operations"]:
            parts.append("static int g_bridge_deepstack_active;\n"
                         f"static float g_bridge_deepstack_slices[{embedded_entry['deepstack_elements']}];\n")
        parts.append(emit_decode_function(
            ops, token_offset, token_base, config=config, debug=debug,
            profile=profile, dump=dump, function_name=embedded_entry["name"],
            store_token=False, entry_contract=embedded_entry,
            scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim))
        if config.get("prepared_embedding_decode"):
            if embedded_entry["after_operations"]:
                raise ValueError("prepared embedding decode requires an entry without visual residuals")
            parts.append(_emit_prepared_embedding_decode_api())
    if prefill_continuation_ops is not None:
        if len(prefill_continuation_ops) != len(ops):
            raise RuntimeError(
                "prefill continuation must preserve the complete decode operation sequence"
            )
        parts.append(
            emit_decode_function(
                prefill_continuation_ops,
                token_offset,
                token_base,
                config=config,
                debug=debug,
                profile=profile,
                dump=dump,
                scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim,
                function_name="ck_decode_prefill_continuation",
            )
        )
        parts.append('''
/* Optional one-row staged append with the map-resolved prefill phase. */
CK_EXPORT int ck_model_decode_prefill_phase(int32_t token, float *output) {
    if (!g_model || token < 0 || token >= VOCAB_SIZE ||
        g_model->pos < 0 || g_model->pos >= MAX_SEQ_LEN) return -1;
    if (ck_model_cancel_requested()) return -2;
    g_ck_skip_decode_logits = 0;
    ck_decode_prefill_continuation(g_model, token);
    if (ck_model_cancel_requested()) return -2;
    if (output) memcpy(output, g_model->logits, VOCAB_SIZE * sizeof(float));
    return 0;
}
''')
    if prefill_tail_ops is not None:
        if len(prefill_tail_ops) != len(ops):
            raise RuntimeError("prefill tail must preserve the complete decode operation sequence")
        parts.append(emit_decode_function(
            prefill_tail_ops, token_offset, token_base, config=config,
            debug=debug, profile=profile, dump=dump,
            scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim,
            function_name="ck_decode_prefill_tail_continuation",
        ))

    if logits_stride == 0:
        from batch_decode_contract_v8 import (
            resolve_two_row_batch_contract, resolve_mixed_prefill_local_stages)
        from batch_decode_codegen_v8 import emit_two_row_batch_api, emit_full_layer_batch_api

        # The combined arena uses prefill-sized buffers, while this entry runs
        # one decode row. Retain the separately planned decode-row capacities
        # for checked recurrent snapshots; the combined layout still owns the
        # actual pointer defines and persistent-state contract.
        if batch_row_layout is None:
            with open(layout_path) as row_layout_file:
                row_layout = json.load(row_layout_file)
        else:
            row_layout = batch_row_layout
        batch_contract = resolve_two_row_batch_contract(
            ops, layout, config, row_layout=row_layout)
        if batch_contract:
            full_layer = batch_contract.get("full_layer_plan")
            if full_layer:
                phase_aware = resolve_mixed_prefill_local_stages(
                    ops, prefill_continuation_ops, full_layer)
                for number, stage in enumerate(full_layer["stages"]):
                    if stage["kind"] != "local":
                        continue
                    parts.append(emit_decode_function(
                        ops[stage["start"]:stage["stop"]], token_offset, token_base,
                        config=config,
                        scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim if stage["start"] == 0 else False,
                        function_name=f"ck_batch_stage_{number}",
                        store_token=stage["start"] == 0,
                        advance_position=stage is full_layer["stages"][-1],
                    ))
                    if phase_aware:
                        parts.append(emit_decode_function(
                            prefill_continuation_ops[stage["start"]:stage["stop"]],
                            token_offset, token_base, config=config,
                            scale_embeddings_sqrt_dim=(
                                scale_embeddings_sqrt_dim if stage["start"] == 0 else False),
                            function_name=f"ck_batch_prefill_stage_{number}",
                            store_token=stage["start"] == 0,
                            advance_position=stage is full_layer["stages"][-1],
                        ))
                parts.append(emit_full_layer_batch_api(
                    full_layer, prefill_phase=phase_aware))
            else:
                parts.append(emit_decode_function(
                    ops[:batch_contract["prefix_len"]], token_offset, token_base,
                    config=config, scale_embeddings_sqrt_dim=scale_embeddings_sqrt_dim,
                    function_name="ck_batch_decode_prefix", advance_position=False,
                ))
                extension = batch_contract.get("layer_extension")
                if extension:
                    parts.append(emit_decode_function(
                        ops[batch_contract["suffix_start"]:extension["cut"]],
                        token_offset, token_base, config=config,
                        function_name="ck_batch_decode_before_gateup",
                        store_token=False, advance_position=False,
                    ))
                    parts.append(emit_decode_function(
                        ops[extension["post_cut"]:], token_offset, token_base,
                        config=config, function_name="ck_batch_decode_after_gateup",
                        store_token=False,
                    ))
                else:
                    parts.append(emit_decode_function(
                        ops[batch_contract["suffix_start"]:], token_offset, token_base,
                        config=config, function_name="ck_batch_decode_suffix",
                        store_token=False,
                    ))
                parts.append(emit_two_row_batch_api(batch_contract))

    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Generate C code from IR")
    # New API (single mode)
    parser.add_argument("--ir", help="Lowered IR JSON (single mode)")
    parser.add_argument("--layout", help="Layout JSON (single mode)")
    # Legacy API (decode + prefill combined)
    parser.add_argument("--decode", help="Lowered decode IR JSON")
    parser.add_argument("--prefill", help="Lowered prefill IR JSON (optional)")
    # Init IR (rope_init, etc.)
    parser.add_argument("--init", help="Init IR JSON (rope_init, etc.) - uses rope_theta from here")
    # Output
    parser.add_argument("-o", "--output", required=True, help="Output C file")
    # Debug
    parser.add_argument("--debug", action="store_true", help="Emit debug printf for tensor values")
    # Profile
    parser.add_argument("--profile", action="store_true", help="Emit CK_PROFILE timing wrappers")
    # Parity Dump
    parser.add_argument("--parity-dump", action="store_true",
                       help="Emit parity dump calls for llama.cpp comparison")
    parser.add_argument(
        "--strict-contracts",
        action="store_true",
        help="Require full semantic contract in lowered IR config before C emission",
    )
    args = parser.parse_args()

    # Handle legacy API (--decode/--prefill)
    if args.decode:
        decode_ir = Path(args.decode)
        # Infer layout path from decode IR path
        layout_decode = decode_ir.parent / "layout_decode.json"
        if not layout_decode.exists():
            print(f"Error: Could not find layout at {layout_decode}")
            sys.exit(1)

        # Load lowered init IR (init_call.json) if available
        init_call_obj = None
        init_call_path = Path(args.init) if args.init else decode_ir.parent / "init_call.json"
        if init_call_path.exists():
            with open(init_call_path) as f:
                init_call_obj = json.load(f)
            print(f"  Loaded init_call IR from {init_call_path}")
            init_ops = init_call_obj.get("operations", [])
            if init_ops:
                init_config = init_call_obj.get("config", {})
                rope_theta = init_config.get("rope_theta")
                rotary_dim = init_config.get("rotary_dim", init_config.get("head_dim"))
                rope_scaling_type = init_config.get("rope_scaling_type")
                rope_scaling_factor = init_config.get("rope_scaling_factor")
                print(f"  - {len(init_ops)} init ops (rope_theta={rope_theta}, rotary={rotary_dim}, scaling={rope_scaling_type}/{rope_scaling_factor})")
        else:
            # Try legacy init.json path
            init_path = decode_ir.parent / "init.json"
            if init_path.exists():
                print(f"  Warning: Found init.json but not init_call.json - run build_ir with --init-output to generate")
            else:
                print(f"  Warning: No init_call.json found at {init_call_path}, init ops will be empty")

        # Load IRs for guard
        with open(decode_ir) as f:
            decode_obj = json.load(f)
        prefill_obj = None
        if args.prefill:
            prefill_ir = Path(args.prefill)
            if prefill_ir.exists():
                with open(prefill_ir) as f:
                    prefill_obj = json.load(f)
                pe_ir_err, pe_op_err, pe_missing = _collect_lower3_issues(prefill_obj)
                if pe_ir_err or pe_op_err or pe_missing:
                    raise RuntimeError(
                        f"Prefill IR Lower 3 invalid: {pe_ir_err} issues, "
                        f"{pe_op_err} ops with errors, {pe_missing} ops missing args"
                    )
        with open(layout_decode) as f:
            layout_obj = json.load(f)
        minimum_total_size = 0
        combined_layout_obj = layout_obj
        if prefill_obj is not None:
            minimum_total_size = int(
                prefill_obj.get("memory", {}).get("arena", {}).get("total_size", 0) or 0
            )
            layout_prefill = prefill_ir.parent / "layout_prefill.json"
            if not layout_prefill.exists():
                raise RuntimeError(
                    f"HARD COMBINED LAYOUT FAULT: prefill IR requires {layout_prefill}."
                )
            with open(layout_prefill) as f:
                prefill_layout_obj = json.load(f)
            combined_layout_obj = _select_combined_runtime_layout(
                layout_obj, prefill_layout_obj
            )
        ir_list = [decode_obj] + ([prefill_obj] if prefill_obj else [])
        _guard_bump_offsets(combined_layout_obj, ir_list)

        # Generate decode code
        code = generate(
            decode_ir,
            layout_decode,
            debug=args.debug,
            init_call=init_call_obj,
            profile=args.profile,
            dump=args.parity_dump,
            strict_contracts=args.strict_contracts,
            minimum_total_size=minimum_total_size,
            layout_override=combined_layout_obj,
        )

        # Generate prefill code if provided
        prefill_code = ""
        if args.prefill:
            prefill_ir = Path(args.prefill)
            if prefill_ir.exists():
                try:
                    from codegen_prefill_v8 import generate_prefill
                    prefill_code = generate_prefill(prefill_ir, profile=args.profile, dump=args.parity_dump)
                    print(f"  + Prefill code generated")
                except ImportError as e:
                    print(f"Warning: Could not import prefill codegen: {e}")
                except Exception as e:
                    if args.strict_contracts:
                        raise
                    # TODO(contract): in strict mode, do not continue after prefill
                    # codegen failures. Bubble hard error to avoid partial runtimes.
                    print(f"Warning: Prefill codegen failed: {e}")

        # Combine decode + prefill
        if prefill_code:
            # Add CK_HAS_PREFILL define at the top (after initial includes)
            # Find where to insert (after the first #include block)
            insert_marker = "#include <math.h>"
            if insert_marker in code:
                code = code.replace(
                    insert_marker,
                    insert_marker + "\n\n/* Prefill support enabled */\n#define CK_HAS_PREFILL 1"
                )
            # Append prefill function at the end
            code = code + "\n\n" + prefill_code

        with open(args.output, 'w') as f:
            f.write(code)
        print(f"Generated: {args.output}")

    # Handle new API (--ir/--layout)
    elif args.ir and args.layout:
        # Guard for single IR + layout
        with open(args.ir) as f:
            ir_obj = json.load(f)
        with open(args.layout) as f:
            layout_obj = json.load(f)
        _guard_bump_offsets(layout_obj, [ir_obj])

        # Load init_call.json for stop tokens API (if available)
        init_call_obj = None
        init_call_path = Path(args.init) if args.init else Path(args.ir).parent / "init_call.json"
        if init_call_path.exists():
            with open(init_call_path) as f:
                init_call_obj = json.load(f)

        code = generate(
            Path(args.ir),
            Path(args.layout),
            debug=args.debug,
            init_call=init_call_obj,
            profile=args.profile,
            dump=args.parity_dump,
            strict_contracts=args.strict_contracts,
        )
        with open(args.output, 'w') as f:
            f.write(code)
        print(f"Generated: {args.output}")

    else:
        print("Error: Must provide either --ir/--layout or --decode")
        sys.exit(1)


if __name__ == "__main__":
    main()
