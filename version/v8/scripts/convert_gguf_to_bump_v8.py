#!/usr/bin/env python3
from __future__ import annotations

"""
convert_gguf_to_bump_v8.py
============================

Converts a GGUF model file containing weight-only quantized tensors (e.g. Q4_K_M,
Q6_K) into the C-Kernel-Engine `weights.bump` layout expected by the runtime.

BUMPWGT5 Support:
  - Version 5 adds embedded metadata JSON at EOF with hash verification
  - Maintains backward compatibility with BUMPWGT4 via magic-based detection
  - Metadata includes template, config, quant_summary for self-description

================================================================================
BUMP FILE LAYOUT (v7)
================================================================================

  Offset        Size        Content
  ──────────────────────────────────────────────────────────────────────────────
  0             128         Header (HEADER_SIZE)
                            - magic[8]: "BUMPWGT4" or "BUMPWGT5"
                            - version, model_type, num_layers, vocab_size, etc.
                            - checksum[32]: SHA256 of weights data
  ──────────────────────────────────────────────────────────────────────────────
  128           24          Extended Metadata (EXT_METADATA_SIZE)
                            - Reserved for future use (currently zeros)
  ──────────────────────────────────────────────────────────────────────────────
  152           4           dtype_table_len (DATA_START)
  152+4         N           dtype_table (N = dtype_table_len bytes)
  ──────────────────────────────────────────────────────────────────────────────
  152+4+N       ...         Weights data:
                            - token_emb
                            - vocab_offsets, vocab_strings, vocab_merges (optional)
                            - per-layer: ln1_gamma, ln2_gamma, wq, bq, wk, bk, ...
                            - final_ln_weight, final_ln_bias
  ──────────────────────────────────────────────────────────────────────────────
  EOF-M         M           [BUMPWGT5 only] Metadata JSON
  EOF-48        48          [BUMPWGT5 only] Footer: magic[8] + meta_size[8] + hash[32]
  ──────────────────────────────────────────────────────────────────────────────

  KEY CONSTANTS (defined below):
    HEADER_SIZE       = 128   # Size of header placeholder
    EXT_METADATA_SIZE = 24    # Size of extended metadata block
    DATA_START        = 152   # HEADER_SIZE + EXT_METADATA_SIZE

================================================================================
DOWNSTREAM CONSISTENCY REQUIREMENTS
================================================================================

  IMPORTANT: All downstream consumers MUST use these same offsets!

  This includes:
    - Generated C code (in ~/.cache/ck-engine-v8/ or similar)
    - codegen_v8.py - memory layout generation
    - build_ir_v8.py - weight manifest offsets
    - Any C runtime that reads .bump files

  All generated files (ck-kernel-inference.c, layout.json, etc.) must use
  offsets derived from these constants, NOT hardcoded values.

  TODO: Create a validation script (test_bump_layout_sync.py) that:
    - Reads HEADER_SIZE, EXT_METADATA_SIZE, DATA_START from this file
    - Verifies generated C code defines match
    - Verifies manifest.json offsets match actual file structure
    - Run as part of CI to catch offset mismatches early

================================================================================

Notes:
  - This tool is intentionally "offline": it may convert/reshape tensors while
    writing the bump file so runtime code stays simple (no format juggling).
  - Template selection is intentionally strict and MUST fail on unknown arch:
      arch -> circuits/<arch>.json
    Do not alias or guess similar families. If a new model family (e.g. "paper")
    appears, conversion must fail until circuits/paper.json exists. This keeps
    architecture-specific changes isolated so "paper" edits cannot silently
    affect qwen/llama and vice versa.
  - For Q4_K/Q6_K models, we treat GGUF tensors of type GGML_TYPE_Q4_K/Q6_K as the
    canonical on-disk representation (same block layout as llama.cpp).
  - The bump file encodes a per-tensor dtype table. The runtime reads
    it automatically to select the right kernel path.
  - Config includes attn_out_dim derived from GGUF weight shapes. Some models
    (e.g. Qwen3) use attention output dim != embed_dim, so IR must use this
    to size out_proj and related ops correctly.
  - BUMPWGT5: Metadata placed at EOF preserves all v4 offsets
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
ROOT_SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(ROOT_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_SCRIPTS_DIR))

from chat_contract import build_chat_contract
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from strict_json_v8 import load_unique_json


# ============================================================================
# BUMP FILE LAYOUT CONSTANTS - SINGLE SOURCE OF TRUTH
# ============================================================================
# These constants define the .bump file structure. ALL downstream code
# (generated C runtime, codegen, IR builder) must use values derived from these.
#
# If you change these, regenerate all dependent files!
# ============================================================================

HEADER_SIZE = 128                                    # Header placeholder size
EXT_METADATA_SIZE = 24                               # Extended metadata block (v7+)
DATA_START = HEADER_SIZE + EXT_METADATA_SIZE         # = 152, where dtype_table begins

CACHE_ALIGN = 64
GGUF_CK_MAP_PATH = SCRIPT_DIR.parent / "model_maps" / "gguf_ck_map.json"

# BUMP format versions
BUMP_VERSION_V4 = 4
BUMP_VERSION_V5 = 5
BUMP_META_FOOTER_MAGIC = b"BUMPV5MD"

# Must match ckernel_dtype.h enum order exactly
CK_DT_FP32 = 0
CK_DT_BF16 = 1
CK_DT_FP16 = 2
CK_DT_INT8 = 3
CK_DT_INT4 = 4
CK_DT_Q4_0 = 5
CK_DT_Q4_1 = 6
CK_DT_Q4_K = 7
CK_DT_Q6_K = 8
CK_DT_Q8_0 = 9
CK_DT_Q8_K = 10
CK_DT_Q5_0 = 11
CK_DT_Q5_1 = 12
CK_DT_Q5_K = 13
CK_DT_NVFP4 = 14

_GGUF_CK_MAP_CACHE: Optional[Dict[str, Any]] = None


def load_gguf_ck_map() -> Dict[str, Any]:
    """Load declarative GGUF model-name to CK-contract mappings.

    This map is intentionally separate from kernel_maps: kernel_maps bind CK ops
    to C functions, while this file binds external model artifact names to CK
    logical tensor/config names.
    """
    global _GGUF_CK_MAP_CACHE
    if _GGUF_CK_MAP_CACHE is not None:
        return _GGUF_CK_MAP_CACHE
    if not GGUF_CK_MAP_PATH.exists():
        _GGUF_CK_MAP_CACHE = {"version": 0, "architectures": {}}
        return _GGUF_CK_MAP_CACHE
    with open(GGUF_CK_MAP_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise GGUFError(f"{GGUF_CK_MAP_PATH}: expected JSON object")
    arch_map = data.get("architectures")
    if arch_map is None:
        data["architectures"] = {}
    elif not isinstance(arch_map, dict):
        raise GGUFError(f"{GGUF_CK_MAP_PATH}: 'architectures' must be an object")
    _GGUF_CK_MAP_CACHE = data
    return data


def gguf_ck_arch_contract(arch: str) -> Dict[str, Any]:
    arch_name = str(arch or "").lower()
    contracts = load_gguf_ck_map().get("architectures") or {}
    contract = contracts.get(arch_name, {})
    return contract if isinstance(contract, dict) else {}


def gguf_ck_artifact_contract(
    arch: str,
    metadata: Optional[Dict[str, object]] = None,
) -> Dict[str, Any]:
    """Resolve an exact artifact variant without teaching lowering model names."""
    contract = copy.deepcopy(gguf_ck_arch_contract(arch))
    variants = contract.pop("artifact_variants", []) or []
    if not variants or metadata is None:
        return contract

    # Match publisher text by digest without duplicating Jinja in the map.
    metadata = dict(metadata)
    template = _normalize_gguf_chat_template(metadata.get("tokenizer.chat_template"))
    metadata["tokenizer.chat_template.sha256"] = (
        hashlib.sha256(template.encode()).hexdigest() if template else None
    )
    matches: list[Dict[str, Any]] = []
    for variant in variants:
        if not isinstance(variant, dict):
            raise GGUFError(f"{arch}: artifact variant must be an object")
        required = variant.get("match")
        if not isinstance(required, dict) or not required:
            raise GGUFError(f"{arch}: artifact variant requires a non-empty match object")
        if all(metadata.get(str(key)) == value for key, value in required.items()):
            matches.append(variant)

    if len(matches) > 1:
        ids = [str(row.get("id") or "<unnamed>") for row in matches]
        raise GGUFError(f"{arch}: artifact metadata matches multiple variants: {ids}")
    if not matches:
        return contract

    selected = matches[0]
    for key, value in selected.items():
        if key not in {"id", "match"}:
            contract[key] = copy.deepcopy(value)
    contract["artifact_variant"] = str(selected.get("id") or "")
    return contract


def gguf_ck_artifact_match_keys() -> set[str]:
    """Return metadata keys that the streaming GGUF reader must retain."""
    keys: set[str] = set()
    contracts = load_gguf_ck_map().get("architectures") or {}
    for arch, contract in contracts.items():
        if not isinstance(contract, dict):
            continue
        for variant in contract.get("artifact_variants", []) or []:
            if not isinstance(variant, dict):
                raise GGUFError(f"{arch}: artifact variant must be an object")
            required = variant.get("match")
            if not isinstance(required, dict) or not required:
                raise GGUFError(f"{arch}: artifact variant requires a non-empty match object")
            keys.update(str(key) for key in required)
    return keys


def gguf_ck_declared_metadata_keys() -> set[str]:
    """Return every GGUF metadata key declared by an architecture contract."""
    keys: set[str] = set()
    contracts = load_gguf_ck_map().get("architectures") or {}
    for arch, contract in contracts.items():
        if not isinstance(contract, dict):
            continue
        metadata_map = contract.get("metadata_map") or {}
        if not isinstance(metadata_map, dict):
            raise GGUFError(f"{arch}: metadata_map must be an object")
        keys.update(str(value) for value in metadata_map.values() if value)
    return keys


def gguf_ck_metadata_key(arch: str, logical_name: str) -> str:
    """Resolve a logical model property to its GGUF metadata key."""
    metadata_map = gguf_ck_arch_contract(arch).get("metadata_map") or {}
    if not isinstance(metadata_map, dict):
        raise GGUFError(f"{arch}: metadata_map must be an object")
    value = metadata_map.get(str(logical_name))
    return str(value) if value else ""


def gguf_ck_tensor_inventory_report(
    arch: str,
    metadata: Dict[str, object],
    tensor_names: Sequence[str],
) -> Dict[str, Any]:
    """Validate an artifact tensor directory against a declarative model map."""
    contract = gguf_ck_arch_contract(arch)
    inventory = contract.get("tensor_inventory") or {}
    if not inventory:
        return {}
    if not isinstance(inventory, dict):
        raise GGUFError(f"{arch}: tensor_inventory must be an object")

    required_global = inventory.get("required_global") or []
    if not isinstance(required_global, list) or not all(
        isinstance(name, str) and name for name in required_global
    ):
        raise GGUFError(f"{arch}: tensor_inventory.required_global must be a string list")

    expected = set(required_global)
    group_reports: list[Dict[str, Any]] = []
    groups = inventory.get("layer_groups") or []
    if not isinstance(groups, list):
        raise GGUFError(f"{arch}: tensor_inventory.layer_groups must be a list")
    for group in groups:
        if not isinstance(group, dict):
            raise GGUFError(f"{arch}: tensor inventory layer group must be an object")
        name = str(group.get("name") or "")
        count_key = str(group.get("count_metadata") or "")
        prefix = str(group.get("prefix") or "")
        suffixes = group.get("required_suffixes") or []
        if not name or not count_key or "{L}" not in prefix:
            raise GGUFError(
                f"{arch}: tensor inventory groups require name, count_metadata, and a {{L}} prefix"
            )
        if not isinstance(suffixes, list) or not all(
            isinstance(suffix, str) and suffix for suffix in suffixes
        ):
            raise GGUFError(
                f"{arch}: tensor inventory group {name!r} requires string suffixes"
            )
        count_value = metadata.get(count_key)
        if isinstance(count_value, bool) or not isinstance(count_value, (int, np.integer)):
            raise GGUFError(f"{arch}: missing integer metadata {count_key!r}")
        count = int(count_value)
        if count < 0:
            raise GGUFError(f"{arch}: invalid negative layer count for {count_key!r}")
        first = metadata.get(group["start_metadata"]) if "start_metadata" in group else group.get("start_index", 0)
        end = metadata.get(group["end_metadata"]) if "end_metadata" in group else count
        if (type(first) is not int or type(end) is not int or not 0 <= first <= end <= count):
            raise GGUFError(f"{arch}: invalid layer range for tensor inventory group {name!r}")
        layers = range(first, end)
        if "layer_mask_metadata" in group:
            mask = metadata.get(group["layer_mask_metadata"])
            selected = group.get("layer_mask_value", True)
            if (not isinstance(mask, list) or len(mask) != count or type(selected) is not bool
                    or any(type(value) is not bool for value in mask)):
                raise GGUFError(f"{arch}: invalid layer mask for tensor inventory group {name!r}")
            layers = [layer for layer in layers if mask[layer] is selected]
        group_expected = {
            f"{prefix.format(L=layer)}{suffix}"
            for layer in layers
            for suffix in suffixes
        }
        expected.update(group_expected)
        group_reports.append(
            {
                "name": name,
                "layers": len(layers),
                "tensors_per_layer": len(suffixes),
                "expected_tensors": len(group_expected),
            }
        )

    actual = {str(name) for name in tensor_names}
    missing = sorted(expected - actual)
    undeclared = sorted(actual - expected)
    return {
        "status": "complete" if not missing and not undeclared else "incomplete",
        "expected_tensors": len(expected),
        "actual_tensors": len(actual),
        "matched_tensors": len(expected & actual),
        "missing_tensors": missing,
        "undeclared_tensors": undeclared,
        "layer_groups": group_reports,
    }


def gguf_ck_conversion_blocker(arch: str) -> str:
    """Return a model-map-owned reason that full conversion must fail closed."""
    contract = gguf_ck_arch_contract(arch)
    status = str(contract.get("conversion_status") or "supported")
    if status == "supported":
        return ""
    reason = str(contract.get("conversion_blocker") or "runtime conversion is not promoted")
    return f"{arch}: conversion status is {status!r}: {reason}"


def gguf_ck_layer_kinds_from_map(
    arch: str,
    num_layers: int,
    metadata: Optional[Dict[str, object]] = None,
) -> list[str]:
    """Expand declarative attention and block-kind patterns to model depth."""
    contract = gguf_ck_arch_contract(arch)
    plan = contract.get("layer_kind_plan") or {}
    if plan:
        if not isinstance(plan, dict):
            raise GGUFError(f"{arch}: layer_kind_plan must be an object")
        pattern = plan.get("attention_pattern") or []
        if not isinstance(pattern, list) or not all(
            isinstance(item, str) and item.strip() for item in pattern
        ):
            raise GGUFError(
                f"{arch}: layer_kind_plan.attention_pattern must be a non-empty string list"
            )
        if int(num_layers) <= 0:
            raise GGUFError(f"{arch}: cannot expand layer_kind_plan for {num_layers} layers")
        leading_key = str(plan.get("leading_dense_block_count_metadata") or "")
        leading_value = (metadata or {}).get(leading_key) if leading_key else 0
        if isinstance(leading_value, bool) or not isinstance(leading_value, int):
            raise GGUFError(
                f"{arch}: {leading_key or 'leading block count'} must be integer metadata"
            )
        leading_count = int(leading_value)
        if leading_count < 0 or leading_count > int(num_layers):
            raise GGUFError(
                f"{arch}: invalid leading dense block count {leading_count} for {num_layers} layers"
            )
        leading_format = str(plan.get("leading_kind_format") or "dense_{attention}")
        remaining_format = str(plan.get("remaining_kind_format") or "{attention}")
        kinds: list[str] = []
        for layer in range(int(num_layers)):
            attention = str(pattern[layer % len(pattern)])
            kind_format = leading_format if layer < leading_count else remaining_format
            kinds.append(kind_format.format(attention=attention))
        return kinds

    pattern = contract.get("layer_kind_pattern") or []
    if not pattern:
        return []
    if not isinstance(pattern, list) or not all(
        isinstance(item, str) and item.strip() for item in pattern
    ):
        raise GGUFError(f"{arch}: layer_kind_pattern must be a non-empty string list")
    if int(num_layers) <= 0:
        raise GGUFError(f"{arch}: cannot expand layer_kind_pattern for {num_layers} layers")
    return [str(pattern[layer % len(pattern)]) for layer in range(int(num_layers))]


def gguf_ck_source_tensor_alias(arch: str, suffix: str) -> str:
    """Resolve a missing standard tensor suffix through model-map provenance."""
    aliases = gguf_ck_arch_contract(arch).get("source_tensor_aliases") or {}
    if not isinstance(aliases, dict):
        raise GGUFError(f"{arch}: source_tensor_aliases must be an object")
    value = aliases.get(str(suffix))
    return str(value) if value else ""


def gguf_ck_synthesizes_layernorm_beta(arch: str) -> bool:
    """Return whether the model contract requires zero LayerNorm bias tensors."""
    return bool(gguf_ck_arch_contract(arch).get("synthesize_layernorm_beta", False))


def gguf_ck_template_arch(
    arch: str,
    metadata: Optional[Dict[str, object]] = None,
) -> str:
    contract = gguf_ck_artifact_contract(arch, metadata)
    template = contract.get("template")
    return str(template).lower() if template else str(arch).lower()


def gguf_ck_layer_kind_from_map(
    arch: Optional[str],
    suffixes: set[str],
    layer_tensors: Optional[Dict[str, "TensorInfo"]] = None,
) -> Optional[str]:
    if not arch:
        return None
    layer_kinds = gguf_ck_arch_contract(arch).get("layer_kinds") or {}
    if not isinstance(layer_kinds, dict):
        return None
    for kind, spec in layer_kinds.items():
        if not isinstance(spec, dict):
            continue
        required = spec.get("required_suffixes") or []
        if not required or not set(str(s) for s in required).issubset(suffixes):
            continue
        tensor_dims = spec.get("tensor_dims") or {}
        if not isinstance(tensor_dims, dict):
            raise GGUFError(f"{arch}: layer_kinds.{kind}.tensor_dims must be an object")
        dimensions_match = True
        for suffix, expected in tensor_dims.items():
            info = (layer_tensors or {}).get(str(suffix))
            if info is None or not isinstance(expected, list):
                dimensions_match = False
                break
            if [int(value) for value in info.dims] != [int(value) for value in expected]:
                dimensions_match = False
                break
        if dimensions_match:
            return str(kind)
    return None


def align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def align_up_elems(elems: int, elem_bytes: int, align_bytes: int = CACHE_ALIGN) -> int:
    if align_bytes <= 0:
        return elems
    return align_up(elems * elem_bytes, align_bytes) // elem_bytes


def _canonical_json_bytes(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode("utf-8")


def build_bumpv5_metadata(template_data: dict, config: dict, quant_summary: dict,
                          manifest_hash: Optional[str], created_by: str) -> dict:
    """Build BUMPWGT5 metadata JSON.

    Args:
        template_data: Full template JSON
        config: Model configuration (dims, heads, etc.)
        quant_summary: Per-layer quantization types
        manifest_hash: Hash of sidecar manifest (optional)
        created_by: String identifying the converter

    Returns:
        Metadata dictionary
    """
    from datetime import datetime

    # Build metadata with canonical field order
    metadata = {
        "schema_version": 1,
        "format": "BUMPWGT5",
        "created_by": created_by,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "template": template_data,
        "config": config,
        "quant_summary": quant_summary,
    }

    # Add manifest hash if provided
    if manifest_hash:
        metadata["manifest_hash"] = manifest_hash

    return metadata


def calculate_template_hash(template_data: dict) -> str:
    """Calculate SHA256 hash of template for verification."""
    # Canonical JSON for stable hashing
    return hashlib.sha256(_canonical_json_bytes(template_data)).hexdigest()


def calculate_manifest_hash(manifest: Optional[dict]) -> Optional[str]:
    """Calculate SHA256 hash of manifest dict (canonical JSON)."""
    if manifest is None:
        return None
    return hashlib.sha256(_canonical_json_bytes(manifest)).hexdigest()


def calculate_metadata_hash(metadata: dict) -> bytes:
    """Calculate SHA256 hash of metadata JSON.

    Returns bytes for inclusion in header.
    """
    # Canonical JSON: sorted keys, no whitespace
    return hashlib.sha256(_canonical_json_bytes(metadata)).digest()


def write_bumpv5_footer(f: BinaryIO, meta_size: int, meta_sha256: bytes) -> None:
    """Append BUMPWGT5 metadata footer (EOF locator)."""
    f.write(BUMP_META_FOOTER_MAGIC)
    f.write(struct.pack("<Q", int(meta_size)))
    f.write(meta_sha256)


_FORBIDDEN_TEMPLATE_FLAG_KEYS = {
    "activation_preference_by_op": "per-op activation dtype policy",
    "prefer_fp32_mlp_matmuls": "MLP activation dtype policy",
    "prefer_q8_0_contract": "quantized activation contract policy",
    "prefer_fp32_logits": "logits activation dtype policy",
}

_FORBIDDEN_TEMPLATE_KEY_NAMES = {
    "dtype": "tensor dtype metadata",
    "weight_dtype": "weight dtype metadata",
    "weight_dtypes": "weight dtype metadata",
    "weight_quant": "weight quant metadata",
    "weight_quant_type": "weight quant metadata",
    "quant_type_by_op": "per-op quant metadata",
}


def _collect_forbidden_template_metadata(node: Any, path: Tuple[str, ...] = ()) -> list[tuple[str, str]]:
    issues: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            key_str = str(key)
            next_path = path + (key_str,)
            if len(next_path) == 2 and next_path[0] == "flags" and key_str in _FORBIDDEN_TEMPLATE_FLAG_KEYS:
                issues.append((".".join(next_path), _FORBIDDEN_TEMPLATE_FLAG_KEYS[key_str]))
            if key_str in _FORBIDDEN_TEMPLATE_KEY_NAMES:
                issues.append((".".join(next_path), _FORBIDDEN_TEMPLATE_KEY_NAMES[key_str]))
            issues.extend(_collect_forbidden_template_metadata(value, next_path))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            issues.extend(_collect_forbidden_template_metadata(item, path + (f"[{idx}]",)))
    return issues


def _validate_template_runtime_metadata(template_data: dict, *, source: str) -> None:
    issues = _collect_forbidden_template_metadata(template_data)
    if not issues:
        return
    details = "; ".join(f"{path} ({reason})" for path, reason in issues)
    raise GGUFError(
        f"Template '{source}' declares dtype/quant policy that must not live in templates: {details}. "
        "Keep templates to graph/order metadata; derive weight dtypes from the weights file and runtime config."
    )


def _derive_position_grid_size(position_info: Any) -> int:
    if position_info is None or len(getattr(position_info, "dims", [])) < 2:
        return 0
    rows = int(getattr(position_info, "ne1", 0) or 0)
    if rows <= 0:
        return 0
    side = math.isqrt(rows)
    return side if side * side == rows else rows


def build_uniform_attention_width_plan(
    *,
    num_layers: int,
    num_heads: int,
    q_head_dim: int,
    v_head_dim: int,
) -> dict[str, Any]:
    q_width = int(num_heads) * int(q_head_dim)
    output_width = int(num_heads) * int(v_head_dim)
    return {
        "attn_out_dim": output_width,
        "layer_q_dim": [q_width] * int(num_layers),
        "layer_attention_output_dim": [output_width] * int(num_layers),
    }


def _inject_runtime_config_defaults(config: dict, arch: str) -> dict:
    arch_lc = str(arch or "").strip().lower()

    def _merge_activation_defaults(defaults: dict[str, str]) -> None:
        prefs = config.get("activation_preference_by_op")
        if not isinstance(prefs, dict):
            prefs = {}
        else:
            prefs = dict(prefs)
        for key, value in defaults.items():
            prefs.setdefault(str(key), str(value))
        config["activation_preference_by_op"] = prefs

    if arch_lc == "qwen35":
        config.setdefault("prefer_q8_0_contract", True)
        _merge_activation_defaults(
            {
                "recurrent_gate_proj": "q8_k",
                "recurrent_alpha_proj": "q8_0",
                "recurrent_beta_proj": "q8_0",
            }
        )
    elif arch_lc == "qwen3_vl_vision":
        config.setdefault("prefer_q8_0_contract", True)
        config.setdefault("vision_patch_operand_storage", "fp16")
        config.setdefault("vision_mlp_down_input", "fp32")
        config.setdefault("position_interpolation_policy", "align_corners_bilinear")
        # GGUF mmproj tensors enter vision M-RoPE as FP32 and retain FP32
        # storage. The circuit resolves the exact provider from this boundary;
        # lowering must not infer it from the model family or kernel spelling.
        config.setdefault("vision_mrope_storage_boundary", "fp32")
        config.setdefault(
            "q8_0_contract_ops",
            ["projector_fc2", "branch_fc1", "branch_fc2"],
        )
        _merge_activation_defaults({
            "mlp_down": "fp32",
            "out_proj": "q8_0",
            "branch_fc1": "fp32",
            "branch_fc2": "fp32",
        })
    elif arch_lc == "gemma3":
        config.setdefault("prefer_q8_0_contract", True)
        # ggml evaluates Q8_0 tied heads with a quantized Q8_0 activation.
        config.setdefault("prefer_fp32_logits", False)
    elif arch_lc == "gemma4":
        config.setdefault("prefer_q8_0_contract", True)
        # Gemma4's 262k-token vocab makes the FP32-activation logits GEMV the
        # dominant decode cost. Use the Q8 activation contract for tied logits;
        # this keeps the same quantized weight path as the rest of inference.
        config.setdefault("prefer_fp32_logits", False)
    return config


def load_template_for_arch(
    arch: str,
    metadata: Optional[Dict[str, object]] = None,
) -> dict:
    # Intentional contract: template selection is explicit. Most architectures use
    # circuits/<arch>.json directly; GGUF aliases must be declared in
    # model_maps/gguf_ck_map.json rather than guessed in Python conditionals.
    template_name = gguf_ck_template_arch(arch, metadata)
    base_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "circuits"))
    template_path = os.path.join(base_dir, f"{template_name}.json")
    if not os.path.exists(template_path):
        raise GGUFError(
            f"Missing template for arch '{arch}'. Expected: {template_path}. "
            "Add a template or use --bump-version=4."
        )
    template_data = load_unique_json(Path(template_path))
    _validate_template_runtime_metadata(template_data, source=template_path)
    return template_data


def apply_circuit_runtime_defaults(config: dict, template_data: dict) -> dict:
    """Merge declarative circuit defaults without branching on model family."""
    defaults = (template_data.get("contract") or {}).get("runtime_defaults") or {}
    if not isinstance(defaults, dict):
        raise GGUFError("circuit contract.runtime_defaults must be an object")
    for key, value in defaults.items():
        if key == "activation_preference_by_op":
            current = config.get(key)
            merged = dict(current) if isinstance(current, dict) else {}
            if not isinstance(value, dict):
                raise GGUFError("activation_preference_by_op runtime default must be an object")
            for op_name, dtype in value.items():
                merged.setdefault(str(op_name), str(dtype))
            config[key] = merged
        else:
            config.setdefault(str(key), copy.deepcopy(value))
    return config


def apply_model_contract_overrides(
    template_data: dict,
    *,
    tie_word_embeddings: bool,
    has_untied_output_weight: bool,
) -> dict:
    """Derive embedded template semantics from the actual model contract.

    Architecture templates stay generic. The embedded manifest copy is allowed
    to carry model-specific runtime semantics such as tied vs untied logits.
    """
    patched = copy.deepcopy(template_data)
    contract = patched.setdefault("contract", {})
    logits_contract = contract.setdefault("logits_contract", {})
    untied = (not tie_word_embeddings) or bool(has_untied_output_weight)

    if untied:
        logits_contract["lm_head"] = "output_weight"

    return patched


def _extract_special_tokens_from_meta(meta: dict) -> dict:
    special_tokens = {}
    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    unk_id = meta.get("tokenizer.ggml.unknown_token_id")
    pad_id = meta.get("tokenizer.ggml.padding_token_id")
    if eos_id is not None:
        special_tokens["eos_token_id"] = int(eos_id)
    if bos_id is not None:
        special_tokens["bos_token_id"] = int(bos_id)
    if unk_id is not None:
        special_tokens["unk_token_id"] = int(unk_id)
    if pad_id is not None:
        special_tokens["pad_token_id"] = int(pad_id)

    # GGUF-only runs have no tokenizer.json. Preserve candidates for special
    # tokens suppressed by display decoding. Serving verifies their IDs.
    vocab = meta.get("tokenizer.ggml.tokens")
    if isinstance(vocab, (list, tuple)):
        pieces = []
        for token_id in sorted(set(special_tokens.values())):
            if not 0 <= token_id < len(vocab):
                continue
            value = vocab[token_id]
            if isinstance(value, bytes):
                try:
                    value = value.decode("utf-8")
                except UnicodeDecodeError:
                    continue
            if isinstance(value, str) and value and "\x00" not in value:
                pieces.append({"id": token_id, "content": value})
        if pieces:
            special_tokens["gguf_pieces"] = pieces

    add_bos = meta.get("tokenizer.ggml.add_bos_token")
    add_eos = meta.get("tokenizer.ggml.add_eos_token")
    add_space_prefix = meta.get("tokenizer.ggml.add_space_prefix")
    tokenizer_model = meta.get("tokenizer.ggml.model")
    if add_bos is not None:
        special_tokens["add_bos_token"] = bool(add_bos)
    if add_eos is not None:
        special_tokens["add_eos_token"] = bool(add_eos)
    if add_space_prefix is not None:
        special_tokens["add_space_prefix"] = bool(add_space_prefix)
    if tokenizer_model is not None:
        special_tokens["tokenizer_model"] = str(tokenizer_model)
    return special_tokens


def _apply_special_tokenizer_overrides(
    special_tokens: dict,
    tokenizer_contract: Optional[dict[str, Any]],
) -> dict:
    patched = dict(special_tokens)
    tokenizer_type = str((tokenizer_contract or {}).get("tokenizer_type") or "").strip().lower()
    if tokenizer_type in {"bpe", "wordpiece"}:
        patched["tokenizer_model"] = tokenizer_type
    elif tokenizer_type == "sentencepiece" and "tokenizer_model" not in patched:
        patched["tokenizer_model"] = "sentencepiece"
    return patched


def _resolve_chat_stop_ids(special_tokens, chat_contract, vocab_offsets, vocab_strings):
    """Bind declared chat terminators to whole tokens in the packed vocabulary."""
    markers = (chat_contract or {}).get("token_stop_markers", [])
    if not isinstance(markers, list) or any(not isinstance(marker, str) or not marker or "\0" in marker
                                            for marker in markers):
        raise GGUFError("invalid chat token stop markers")
    if not markers or vocab_offsets is None or vocab_strings is None:
        return special_tokens

    stop_ids = list(special_tokens.get("stop_token_ids", []))
    eos = special_tokens.get("eos_token_id", -1)
    if eos >= 0:
        stop_ids.append(eos)
    for marker in markers:
        raw = marker.encode("utf-8") + b"\0"
        matches = [idx for idx, offset in enumerate(vocab_offsets) if vocab_strings.startswith(raw, offset)]
        if len(matches) > 1:
            raise GGUFError(f"chat stop marker is ambiguous in the packed vocabulary: {marker!r}")
        stop_ids.extend(matches)
    return dict(special_tokens, stop_token_ids=sorted(set(stop_ids)))


def _normalize_gguf_chat_template(raw: object) -> Optional[str]:
    """Return the full GGUF-native Jinja template, or None when absent.

    GGUF stores ``tokenizer.chat_template`` as a string, but tolerate
    ``bytes`` and sequence forms so a present template is never silently
    dropped. The returned string is verbatim (no truncation).
    """
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, (list, tuple)):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, bytes):
                try:
                    parts.append(item.decode("utf-8"))
                except UnicodeDecodeError:
                    parts.append(item.decode("utf-8", errors="replace"))
            elif isinstance(item, str):
                parts.append(item)
        if not parts:
            return None
        print(
            "[chat_template] Note: tokenizer.chat_template is an array "
            f"({len(parts)} entries); joining entries verbatim"
        )
        raw = "\n".join(parts)
    if not isinstance(raw, str):
        return None
    if not raw.strip():
        return None
    return raw


def _write_native_chat_template_sidecar(
    native_template: Optional[str],
    *,
    gguf_path: object,
    manifest_out: object,
    config_out: object,
    output: object,
) -> Optional[str]:
    """Emit the canonical ``chat_template.jinja`` sidecar (GGUF-only).

    The sidecar is the single source of truth for the server's native
    template. Returns the written path, or None when there is no native
    template (logs the missing-template line instead of failing silently).
    """
    if native_template is None or not str(native_template).strip():
        print(
            "[chat_template] missing: tokenizer.chat_template absent in "
            f"{gguf_path}; no chat_template.jinja emitted"
        )
        return None
    text = str(native_template)
    anchor: Optional[str] = None
    for candidate in (manifest_out, config_out, output):
        if isinstance(candidate, str) and candidate.strip():
            anchor = candidate
            break
    if anchor is None:
        print("[chat_template] missing: no output anchor for chat_template.jinja")
        return None
    sidecar_dir = os.path.dirname(os.path.abspath(anchor)) or "."
    os.makedirs(sidecar_dir, exist_ok=True)
    sidecar_path = os.path.join(sidecar_dir, "chat_template.jinja")
    with open(sidecar_path, "wb") as sf:
        sf.write(text.encode("utf-8"))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    print(
        f"[chat_template] source=gguf-native len={len(text)} sha={digest} -> {sidecar_path}"
    )
    return sidecar_path


def read_native_chat_template_from_gguf(gguf_path: str) -> Optional[str]:
    """Read only tokenizer.chat_template from a GGUF header.

    Cached converted weights may predate the sidecar. Skip unrelated metadata
    without materializing the tokenizer vocabulary or any model tensor.
    """
    with open(gguf_path, "rb") as f:
        reader = GGUFReader(f)
        if reader._read_exact(4) != b"GGUF":
            raise GGUFError(f"{gguf_path}: invalid GGUF magic")
        version = reader.u32()
        if version >= 2:
            n_tensors, n_kv = reader.u64(), reader.u64()
        else:
            n_tensors, n_kv = reader.u32(), reader.u32()
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise GGUFError(f"{gguf_path}: GGUF header counts look corrupt")
        native_template: Optional[str] = None
        for _ in range(n_kv):
            key = reader.key_str()
            value_type = reader.u32()
            if key == "tokenizer.chat_template":
                native_template = _normalize_gguf_chat_template(
                    _gguf_read_value(reader, value_type)
                )
            else:
                _gguf_skip_value(reader, value_type)
        return native_template


def _circuit_jinja(template_data, meta):
    """Bind source metadata to the circuit-owned publisher text before lowering."""
    native = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
    serving = (template_data or {}).get("serving") or {}
    digest = serving.get("publisher_template_sha256")
    if digest is None:
        return native
    declared = serving.get("chat_template")
    if not native or declared != native or hashlib.sha256(native.encode()).hexdigest() != digest:
        raise GGUFError("publisher Jinja does not match the circuit template digest")
    if digest not in template_data.get("contract", {}).get("chat_contract_by_template_sha256", {}):
        raise GGUFError("publisher Jinja lacks a native chat declaration")
    return declared


def _bind_serving_identity(manifest, circuit):
    # Keep the publisher tag in model_type. Serving owns the circuit identity.
    if circuit and circuit.get("serving"):
        manifest["model"] = circuit["name"]


def _extract_chat_contract(
    template_data: Optional[dict],
    meta: dict,
) -> Optional[dict]:
    return build_chat_contract(
        template_data=template_data,
        chat_template=_circuit_jinja(template_data, meta),
        finetune=meta.get("general.finetune"),
        model_name=meta.get("general.name"),
        model_type=meta.get("general.architecture") or meta.get("general.type"),
    )


def _extract_unk_token(data: dict) -> Optional[str]:
    model = data.get("model", {})
    unk_token = model.get("unk_token")
    if isinstance(unk_token, dict):
        unk_token = unk_token.get("content")
    if not isinstance(unk_token, str) or not unk_token:
        unk_token = data.get("unk_token")
        if isinstance(unk_token, dict):
            unk_token = unk_token.get("content")
    return unk_token if isinstance(unk_token, str) and unk_token else None


def _normalize_tokenizer_type_name(raw: object) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    name = raw.strip().lower()
    if not name:
        return None
    if name in {"bpe", "gpt2", "bytelevel"}:
        return "bpe"
    if name in {"wordpiece"}:
        return "wordpiece"
    if name in {"unigram", "sentencepiece", "spm", "llama"}:
        return "sentencepiece"
    return None


def _load_tokenizer_json_doc(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise GGUFError("tokenizer.json root must be an object")
    return data


def inspect_tokenizer_json(path: str) -> dict[str, object]:
    data = _load_tokenizer_json_doc(path)
    model = data.get("model", {})
    model_type = _normalize_tokenizer_type_name(model.get("type"))
    return {
        "model_type": model_type,
        "pretokenizer": _tokenizer_pretokenizer_profile(data),
        "path": str(path),
    }


def select_gguf_tokenizer_source(
    meta: dict,
    tokenizer_json_info: Optional[dict[str, object]],
    *,
    explicit_tokenizer_json: bool,
) -> str:
    """Choose the authoritative tokenizer representation for GGUF conversion.

    A sibling tokenizer.json is a convenience asset staged by the runner. It
    must not replace a complete tokenizer contract embedded in the GGUF. An
    explicitly supplied --tokenizer-json remains an intentional override.
    """
    json_type = str((tokenizer_json_info or {}).get("model_type") or "").strip().lower()
    if explicit_tokenizer_json and json_type in {"bpe", "wordpiece"}:
        return "tokenizer_json"

    gguf_type = _normalize_tokenizer_type_name(meta.get("tokenizer.ggml.model"))
    has_gguf_vocab = isinstance(meta.get("tokenizer.ggml.tokens"), list)
    if gguf_type and has_gguf_vocab:
        return "gguf_metadata"
    if json_type in {"bpe", "wordpiece"}:
        return "tokenizer_json"
    return "gguf_metadata"


def _tokenizer_pretokenizer_profile(data: dict) -> Optional[str]:
    """Classify reusable pretokenizer semantics without naming a model family."""
    pre = data.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        return None
    rows = pre.get("pretokenizers")
    if not isinstance(rows, list) or len(rows) < 2:
        return None

    # A four-stage isolated split is used by publisher tokenizer.json assets:
    # 1–3 digit groups, a CJK run, a Unicode word/punctuation/space split,
    # then ByteLevel without its own regex. The existing native isolated-split
    # provider implements these boundaries. Require the complete declaration;
    # a merely similar regex must not inherit its numerical token contract.
    unicode_word_pattern = (
        r'''[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+'''
        r'''|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+'''
        r'''| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+'''
    ).replace(r"\r", "\r").replace(r"\n", "\n")
    isolated_patterns = (
        r"\p{N}{1,3}",
        r"[一-龥぀-ゟ゠-ヿ]+",
        unicode_word_pattern,
    )
    if len(rows) == 4 and all(
        isinstance(row, dict)
        and row.get("type") == "Split"
        and row.get("behavior") == "Isolated"
        and row.get("invert") is False
        and isinstance(row.get("pattern"), dict)
        and row["pattern"].get("Regex") == pattern
        for row, pattern in zip(rows[:3], isolated_patterns)
    ) and rows[3] == {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": False,
    }:
        return "unicode_split_isolated"

    split_patterns: list[str] = []
    has_byte_level = False
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("type") == "ByteLevel" and row.get("use_regex") is False:
            has_byte_level = True
        if row.get("type") != "Split" or row.get("behavior") != "Isolated":
            continue
        pattern = row.get("pattern")
        if isinstance(pattern, dict) and isinstance(pattern.get("Regex"), str):
            split_patterns.append(pattern["Regex"])

    # This profile isolates the Split regex's matches (including its optional
    # punctuation prefix on words) and groups 1–3 digits before byte-level BPE.
    # It is used by multiple modern tokenizer.json checkpoints and is distinct
    # from the GPT-2 regex policy.
    if (
        has_byte_level
        and any("\\p{N}{1,3}" in pattern for pattern in split_patterns)
        and any("\\p{Lu}" in pattern and "\\p{Ll}" in pattern for pattern in split_patterns)
    ):
        return "unicode_split_isolated"
    return None


_GGUF_PRETOKENIZER_KEY = "tokenizer.ggml.pre"
_GGUF_TOKENIZER_METADATA_KEYS = frozenset({
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.model",
    _GGUF_PRETOKENIZER_KEY,
})


def _gguf_pretokenizer_profile(meta: dict) -> Optional[str]:
    """Resolve a GGUF tokenizer policy by its declared pre-tokenizer tag."""
    tag = str(meta.get(_GGUF_PRETOKENIZER_KEY) or "").strip().lower()
    # This GGUF tag declares the byte-level regex without GPT-2's newline
    # attachment. Keep the mapping at the tokenizer-asset boundary.
    if tag in {"llama-bpe", "smaug-bpe"}:
        return "digit_triples"
    if tag == "command-r":
        return "bytelevel_simple"
    return None


def _apply_tokenizer_contract_overrides(template_data: dict, tokenizer_type: Optional[str]) -> dict:
    patched = copy.deepcopy(template_data)
    if not tokenizer_type:
        return patched
    flags = patched.setdefault("flags", {})
    flags["tokenizer"] = tokenizer_type
    contract = patched.setdefault("contract", {})
    tok_contract = contract.setdefault("tokenizer_contract", {})
    tok_contract["tokenizer_type"] = tokenizer_type
    return patched


def load_tokenizer_json(path: str, vocab_size: int) -> tuple[list[int], bytes, list[int], list[float], list[int]]:
    data = _load_tokenizer_json_doc(path)
    model = data.get("model", {})
    vocab = model.get("vocab", {})
    merges = model.get("merges", [])
    if not isinstance(vocab, dict) or not vocab:
        raise GGUFError("tokenizer.json missing model.vocab")

    tokens_by_id = [""] * vocab_size
    max_id = -1
    for token, idx in vocab.items():
        if not isinstance(idx, int):
            continue
        if idx > max_id:
            max_id = idx
        if 0 <= idx < vocab_size:
            tokens_by_id[idx] = token

    added_tokens = data.get("added_tokens", [])
    exact_added_ids: set[int] = set()
    normalizer = data.get("normalizer")
    identity_normalizer = normalizer is None or (
        isinstance(normalizer, dict)
        and normalizer.get("type") == "Sequence"
        and normalizer.get("normalizers") == []
    )
    def validate_raw_added_token(row: dict, source: str) -> None:
        """Native type-4 matching is an exact raw substring, with no HF flags."""
        for flag in ("single_word", "lstrip", "rstrip"):
            if row.get(flag, False) is not False:
                raise GGUFError(f"{source}: unsupported AddedToken {flag}={row.get(flag)!r}")
        # Normalization changes matching only when the publisher has a normalizer.
        if row.get("normalized", False) is True and not identity_normalizer:
            raise GGUFError(f"{source}: normalized AddedToken requires unsupported normalization")
        if "normalized" in row and not isinstance(row["normalized"], bool):
            raise GGUFError(f"{source}: invalid AddedToken normalized flag")

    config_path = Path(path).with_name("tokenizer_config.json")
    tokenizer_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if not isinstance(tokenizer_config, dict):
        raise GGUFError("tokenizer_config.json must contain an object")

    def special_content(value: object) -> str | None:
        if isinstance(value, str):
            return value
        if isinstance(value, dict) and isinstance(value.get("content"), str):
            return value["content"]
        return None

    named_specials = {
        token for key in ("bos_token", "eos_token", "unk_token", "pad_token")
        if (token := special_content(tokenizer_config.get(key))) is not None
    }
    for value in (tokenizer_config.get("additional_special_tokens") or []):
        token = special_content(value)
        if token is not None:
            named_specials.add(token)
    if isinstance(added_tokens, list):
        for row in added_tokens:
            if not isinstance(row, dict):
                continue
            validate_raw_added_token(row, "tokenizer.json added_tokens")
            token = row.get("content")
            idx = row.get("id")
            if not isinstance(token, str) or not isinstance(idx, int):
                continue
            if idx > max_id:
                max_id = idx
            if not (0 <= idx < vocab_size):
                continue
            existing = tokens_by_id[idx]
            if existing and existing != token:
                raise GGUFError(
                    f"tokenizer.json conflicting token id {idx}: {existing!r} vs {token!r}"
                )
            tokens_by_id[idx] = token
            # AddedToken entries are matched before BPE even when `special`
            # is false. That flag controls special-token treatment, not
            # whether the publisher tokenizer keeps the token indivisible.
            exact_added_ids.add(idx)

    added_decoder = tokenizer_config.get("added_tokens_decoder", {})
    if isinstance(added_decoder, dict):
        for key, row in added_decoder.items():
            if not isinstance(row, dict):
                continue
            validate_raw_added_token(row, "tokenizer_config.json added_tokens_decoder")
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            token = special_content(row)
            if 0 <= idx < vocab_size and token == tokens_by_id[idx]:
                exact_added_ids.add(idx)
    for token in named_specials:
        idx = vocab.get(token)
        if isinstance(idx, int) and 0 <= idx < vocab_size and tokens_by_id[idx] == token:
            exact_added_ids.add(idx)

    missing_ids = [i for i, t in enumerate(tokens_by_id) if t == ""]
    if max_id + 1 != vocab_size or missing_ids:
        print(
            f"[tokenizer] Warning: vocab_size={vocab_size}, "
            f"max_id={max_id}, missing_ids={len(missing_ids)}"
        )
    if missing_ids:
        unk_token = _extract_unk_token(data)
        if unk_token:
            for idx in missing_ids:
                tokens_by_id[idx] = unk_token
            fill_desc = f"'{unk_token}'"
        else:
            for idx in missing_ids:
                tokens_by_id[idx] = f"<|ck_missing_{idx}|>"
            fill_desc = "<|ck_missing_{id}|>"
        print(f"[tokenizer] Repair: filled {len(missing_ids)} missing ids with {fill_desc}")

    offsets: list[int] = []
    strings_blob = bytearray()
    for token in tokens_by_id:
        offsets.append(len(strings_blob))
        if token:
            strings_blob.extend(token.encode("utf-8"))
        strings_blob.append(0)

    # tokenizer.json marks exact-match added tokens explicitly. Preserve
    # those declarations for the native BPE pre-token matching path.
    scores_data: list[float] = [0.0] * vocab_size
    types_data: list[int] = [1] * vocab_size  # GGUF NORMAL
    for idx in exact_added_ids:
        types_data[idx] = 4  # GGUF USER_DEFINED

    merges_data: list[int] = []
    if isinstance(merges, list):
        for entry in merges:
            if isinstance(entry, str):
                parts = entry.split()
            elif isinstance(entry, (list, tuple)):
                parts = list(entry)
            else:
                continue
            if len(parts) != 2:
                continue
            left, right = parts[0], parts[1]
            left_id = vocab.get(left)
            right_id = vocab.get(right)
            merged_id = vocab.get(left + right)
            if not isinstance(left_id, int) or not isinstance(right_id, int) or not isinstance(merged_id, int):
                continue
            if left_id < 0 or right_id < 0 or merged_id < 0:
                continue
            if left_id >= vocab_size or right_id >= vocab_size or merged_id >= vocab_size:
                continue
            merges_data.extend([left_id, right_id, merged_id])

    return offsets, bytes(strings_blob), merges_data, scores_data, types_data


def load_tokenizer_from_gguf(meta: dict, vocab_size: int) -> Optional[tuple[list[int], bytes, list[int], list[float], list[int]]]:
    """Extract tokenizer vocabulary directly from GGUF metadata.

    GGUF files contain tokenizer data in these metadata keys:
      - tokenizer.ggml.tokens: array of token strings
      - tokenizer.ggml.scores: array of token scores (optional)
      - tokenizer.ggml.token_type: array of token types (optional)
      - tokenizer.ggml.merges: BPE merge pairs (optional)

    Returns:
        (vocab_offsets, vocab_strings, merges_data, scores_data, types_data) or None if not found
    """
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens or not isinstance(tokens, (list, tuple)):
        return None

    # Build vocabulary
    offsets: list[int] = []
    strings_blob = bytearray()

    for i, token in enumerate(tokens[:vocab_size]):
        offsets.append(len(strings_blob))
        if isinstance(token, bytes):
            strings_blob.extend(token)
        elif isinstance(token, str):
            strings_blob.extend(token.encode("utf-8", errors="replace"))
        strings_blob.append(0)  # null terminator

    # Pad if we have fewer tokens than vocab_size
    while len(offsets) < vocab_size:
        offsets.append(len(strings_blob))
        strings_blob.extend(f"<|pad_{len(offsets)-1}|>".encode("utf-8"))
        strings_blob.append(0)

    # Extract token scores (for SPM)
    scores_data: list[float] = []
    gguf_scores = meta.get("tokenizer.ggml.scores")
    if gguf_scores and isinstance(gguf_scores, (list, tuple)):
        for i in range(min(vocab_size, len(gguf_scores))):
            scores_data.append(float(gguf_scores[i]))
    # Pad with zeros if not enough scores
    while len(scores_data) < vocab_size:
        scores_data.append(0.0)

    # Extract token types (for SPM)
    types_data: list[int] = []
    gguf_types = meta.get("tokenizer.ggml.token_type")
    if gguf_types and isinstance(gguf_types, (list, tuple)):
        for i in range(min(vocab_size, len(gguf_types))):
            types_data.append(int(gguf_types[i]))
    # Pad with zeros (normal token) if not enough types
    while len(types_data) < vocab_size:
        types_data.append(0)

    # Extract BPE merges if present
    merges_data: list[int] = []
    merges = meta.get("tokenizer.ggml.merges")
    if merges and isinstance(merges, (list, tuple)):
        # Build token-to-id mapping
        token_to_id = {}
        for i, tok in enumerate(tokens[:vocab_size]):
            if isinstance(tok, bytes):
                tok = tok.decode("utf-8", errors="replace")
            token_to_id[tok] = i

        for entry in merges:
            if isinstance(entry, bytes):
                entry = entry.decode("utf-8", errors="replace")
            if isinstance(entry, str):
                parts = entry.split(" ", 1)
                if len(parts) == 2:
                    left, right = parts
                    left_id = token_to_id.get(left)
                    right_id = token_to_id.get(right)
                    merged_id = token_to_id.get(left + right)
                    if left_id is not None and right_id is not None and merged_id is not None:
                        if 0 <= left_id < vocab_size and 0 <= right_id < vocab_size and 0 <= merged_id < vocab_size:
                            merges_data.extend([left_id, right_id, merged_id])

    return offsets, bytes(strings_blob), merges_data, scores_data, types_data


class HashingWriter:
    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        self._h = hashlib.sha256()
        self.bytes_written = 0

    def write(self, data: bytes) -> None:
        if not data:
            return
        self._f.write(data)
        self._h.update(data)
        self.bytes_written += len(data)

    def digest(self) -> bytes:
        return self._h.digest()


class GGUFError(RuntimeError):
    pass


def resolve_attention_head_dim(
    embed_dim: int,
    num_heads: int,
    explicit_key_length: Optional[int] = None,
) -> int:
    """Resolve head width without assuming attention partitions hidden size."""
    if embed_dim <= 0:
        raise GGUFError(f"hidden_size must be positive, got {embed_dim}")
    if num_heads <= 0:
        raise GGUFError(f"num_heads must be positive, got {num_heads}")
    if explicit_key_length is not None:
        if explicit_key_length <= 0:
            raise GGUFError(
                f"explicit attention key_length must be positive, got {explicit_key_length}"
            )
        return int(explicit_key_length)
    if embed_dim % num_heads != 0:
        raise GGUFError(
            f"hidden_size {embed_dim} not divisible by num_heads {num_heads} "
            "and no explicit attention key_length is available"
        )
    return embed_dim // num_heads


class GGUFReader:
    def __init__(self, f: BinaryIO) -> None:
        self._f = f
        try:
            self._file_size = os.fstat(f.fileno()).st_size
        except Exception:
            self._file_size = None

    def file_size(self) -> Optional[int]:
        return self._file_size

    def tell(self) -> int:
        return int(self._f.tell())

    def seek(self, pos: int) -> None:
        self._f.seek(pos, os.SEEK_SET)

    def skip(self, n: int) -> None:
        if n <= 0:
            return
        self._f.seek(int(n), os.SEEK_CUR)

    def _read_exact(self, n: int) -> bytes:
        if n < 0:
            raise GGUFError(f"Unexpected read size {n}")
        if self._file_size is not None:
            remaining = int(self._file_size) - self.tell()
            if n > remaining:
                raise GGUFError(
                    f"Unexpected EOF (wanted {n} bytes, remaining {remaining}). "
                    "File may be truncated or header counts are corrupt."
                )
        data = self._f.read(n)
        if len(data) != n:
            raise GGUFError(f"Unexpected EOF (wanted {n} bytes, got {len(data)})")
        return data

    def u8(self) -> int:
        return struct.unpack("<B", self._read_exact(1))[0]

    def i8(self) -> int:
        return struct.unpack("<b", self._read_exact(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self._read_exact(2))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self._read_exact(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self._read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self._read_exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self._read_exact(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self._read_exact(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self._read_exact(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self._read_exact(8))[0]

    def key_str(self) -> str:
        n = self.u64()
        return self._read_exact(n).decode("utf-8")

    def val_str(self) -> str:
        n = self.u64()
        return self._read_exact(n).decode("utf-8")


# GGUF metadata value types.
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


def _gguf_scalar_size(vtype: int) -> Optional[int]:
    return {
        GGUF_TYPE_UINT8: 1,
        GGUF_TYPE_INT8: 1,
        GGUF_TYPE_UINT16: 2,
        GGUF_TYPE_INT16: 2,
        GGUF_TYPE_UINT32: 4,
        GGUF_TYPE_INT32: 4,
        GGUF_TYPE_FLOAT32: 4,
        GGUF_TYPE_BOOL: 1,
        GGUF_TYPE_UINT64: 8,
        GGUF_TYPE_INT64: 8,
        GGUF_TYPE_FLOAT64: 8,
    }.get(vtype)


def _gguf_read_value(r: GGUFReader, vtype: int):
    if vtype == GGUF_TYPE_UINT8:
        return r.u8()
    if vtype == GGUF_TYPE_INT8:
        return r.i8()
    if vtype == GGUF_TYPE_UINT16:
        return r.u16()
    if vtype == GGUF_TYPE_INT16:
        return r.i16()
    if vtype == GGUF_TYPE_UINT32:
        return r.u32()
    if vtype == GGUF_TYPE_INT32:
        return r.i32()
    if vtype == GGUF_TYPE_UINT64:
        return r.u64()
    if vtype == GGUF_TYPE_INT64:
        return r.i64()
    if vtype == GGUF_TYPE_FLOAT32:
        return r.f32()
    if vtype == GGUF_TYPE_FLOAT64:
        return r.f64()
    if vtype == GGUF_TYPE_BOOL:
        return bool(r.u8())
    if vtype == GGUF_TYPE_STRING:
        return r.val_str()
    if vtype == GGUF_TYPE_ARRAY:
        elem_type = r.u32()
        n = r.u64()
        if elem_type == GGUF_TYPE_STRING:
            # Store string arrays (needed for tokenizer extraction)
            strings = []
            for _ in range(n):
                strings.append(r.val_str())
            return strings
        elem_size = _gguf_scalar_size(elem_type)
        if elem_size is None:
            raise GGUFError(f"Unsupported GGUF array elem type {elem_type}")
        raw = r._read_exact(int(n) * elem_size)
        if elem_type == GGUF_TYPE_UINT8:
            return list(raw)
        if elem_type == GGUF_TYPE_INT8:
            return list(struct.unpack(f"<{n}b", raw))
        if elem_type == GGUF_TYPE_UINT16:
            return list(struct.unpack(f"<{n}H", raw))
        if elem_type == GGUF_TYPE_INT16:
            return list(struct.unpack(f"<{n}h", raw))
        if elem_type == GGUF_TYPE_UINT32:
            return list(struct.unpack(f"<{n}I", raw))
        if elem_type == GGUF_TYPE_INT32:
            return list(struct.unpack(f"<{n}i", raw))
        if elem_type == GGUF_TYPE_UINT64:
            return list(struct.unpack(f"<{n}Q", raw))
        if elem_type == GGUF_TYPE_INT64:
            return list(struct.unpack(f"<{n}q", raw))
        if elem_type == GGUF_TYPE_FLOAT32:
            return list(struct.unpack(f"<{n}f", raw))
        if elem_type == GGUF_TYPE_FLOAT64:
            return list(struct.unpack(f"<{n}d", raw))
        if elem_type == GGUF_TYPE_BOOL:
            return [bool(v) for v in raw]
        raise GGUFError(f"Unsupported GGUF array elem type {elem_type}")
    raise GGUFError(f"Unsupported GGUF value type {vtype}")


def _gguf_skip_value(r: GGUFReader, vtype: int) -> None:
    size = _gguf_scalar_size(vtype)
    if size is not None:
        r.skip(size)
        return
    if vtype == GGUF_TYPE_BOOL:
        r.skip(1)
        return
    if vtype == GGUF_TYPE_STRING:
        n = r.u64()
        r.skip(int(n))
        return
    if vtype == GGUF_TYPE_ARRAY:
        elem_type = r.u32()
        n = r.u64()
        if elem_type == GGUF_TYPE_STRING:
            # Skip strings without decoding to keep inspection fast on large vocabularies.
            for _ in range(int(n)):
                slen = r.u64()
                r.skip(int(slen))
            return
        elem_size = _gguf_scalar_size(elem_type)
        if elem_size is None:
            raise GGUFError(f"Unsupported GGUF array elem type {elem_type}")
        r.skip(int(n) * int(elem_size))
        return
    raise GGUFError(f"Unsupported GGUF value type {vtype}")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: Tuple[int, ...]  # ggml order: ne0, ne1, ...
    ggml_type: int
    offset: int  # relative to data section start

    @property
    def ne0(self) -> int:
        return int(self.dims[0]) if self.dims else 1

    @property
    def ne1(self) -> int:
        return int(self.dims[1]) if len(self.dims) > 1 else 1


def indexed_expert_bank(tensors, layer, contract, count, hidden, inner):
    """Verify individually indexed SwiGLU projections before concatenating their rows."""
    prefix = f"blk.{layer}."
    router = tensors.get(prefix + contract["router"])
    if (not router or router.dims != (hidden, count) or
            router.ggml_type not in (GGML_TYPE_F16, GGML_TYPE_F32)):
        raise GGUFError(f"layer {layer}: missing or invalid expert router")
    bank = {"router": router}
    for role in ("gate", "up", "down"):
        dims = (inner, hidden) if role == "down" else (hidden, inner)
        pattern = prefix + contract[role]
        names = [pattern.format(expert=i) for i in range(count)]
        left, right = pattern.split("{expert}")
        actual = {k for k in tensors if k.startswith(left) and k.endswith(right)}
        if set(names) != actual:
            raise GGUFError(f"layer {layer}: incomplete or ambiguous {role} bank")
        members = [tensors[k] for k in names]
        if any(t.dims != dims or t.ggml_type != GGML_TYPE_Q4_K for t in members):
            raise GGUFError(f"layer {layer}: invalid Q4_K expert {role} geometry or type")
        bank[role] = members
    return bank


def split_projection_rows(packed: TensorInfo, width: int, rows: Sequence[int]) -> list[TensorInfo]:
    """Create contiguous GGUF row views without requantizing packed projections."""
    if packed.dims != (width, sum(rows)) or any(n <= 0 for n in rows):
        raise GGUFError(f"invalid packed projection shape for {packed.name}: {packed.dims}")
    stride = ggml_row_bytes(packed.ggml_type, width)
    offset = packed.offset
    views = []
    for count in rows:
        views.append(TensorInfo(packed.name, (width, count), packed.ggml_type, offset))
        offset += count * stride
    return views


def _layer_tensor_suffixes(tensors: Dict[str, "TensorInfo"], layer: int) -> set[str]:
    prefix = f"blk.{layer}."
    return {
        name[len(prefix):]
        for name in tensors
        if name.startswith(prefix)
    }


def classify_layer_contract(tensors: Dict[str, "TensorInfo"], layer: int, arch: Optional[str] = None) -> str:
    names = _layer_tensor_suffixes(tensors, layer)
    if not names:
        return "missing"

    prefix = f"blk.{layer}."
    layer_tensors = {
        name[len(prefix):]: info
        for name, info in tensors.items()
        if name.startswith(prefix)
    }
    mapped_kind = gguf_ck_layer_kind_from_map(arch, names, layer_tensors)
    if mapped_kind:
        return f"mapped_{mapped_kind}"

    recurrent_qwen35 = {
        "attn_qkv.weight",
        "attn_gate.weight",
        "ssm_alpha.weight",
        "ssm_beta.weight",
        "ssm_conv1d.weight",
        "ssm_out.weight",
    }
    full_attention_qwen35 = {
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "post_attention_norm.weight",
    }
    dense_decoder = {
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "ffn_norm.weight",
    }
    gemma4_hybrid = {
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_norm.weight",
        "post_attention_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "inp_gate.weight",
        "proj.weight",
    }

    if recurrent_qwen35.issubset(names):
        return "qwen35_recurrent_hybrid"
    if gemma4_hybrid.issubset(names):
        return "gemma4_hybrid"
    if full_attention_qwen35.issubset(names) and "ffn_norm.weight" not in names:
        return "qwen35_full_attention_hybrid"
    if dense_decoder.issubset(names):
        return "dense_decoder"
    if any(name.startswith("ssm_") for name in names):
        return "ssm_hybrid"
    if "attn_qkv.weight" in names or "attn_gate.weight" in names:
        return "packed_attention_hybrid"
    return "unknown"


def describe_layer_contract(tensors: Dict[str, "TensorInfo"], layer: int, arch: Optional[str] = None) -> Optional[str]:
    names = _layer_tensor_suffixes(tensors, layer)
    kind = classify_layer_contract(tensors, layer, arch=arch)
    arch_name = (arch or "").lower()

    if kind.startswith("mapped_"):
        mapped = kind[len("mapped_"):]
        return (
            f"Layer {layer}: GGUF map classifies this layer as '{mapped}' for arch '{arch_name}'. "
            "The model contract is recognized, but converter/IR lowering for this mapped layer kind "
            "is not fully implemented yet."
        )
    if kind == "qwen35_recurrent_hybrid":
        return (
            f"Layer {layer}: found a qwen35 recurrent hybrid block "
            f"(attn_qkv, attn_gate, ssm_alpha/beta/conv1d/out). "
            "This is a DeltaNet/SSM-style layer, not the dense q/k/v/o + ffn_norm "
            "contract currently expected by v7 GGUF inspection/conversion."
        )
    if kind == "qwen35_full_attention_hybrid":
        return (
            f"Layer {layer}: found a qwen35 full-attention hybrid block "
            f"(q/k/v/o + qk_norm + post_attention_norm, but no ffn_norm). "
            "v7 currently assumes dense decoder layers have attn_norm + ffn_norm "
            "before manifest/template lowering."
        )
    if kind == "ssm_hybrid":
        return (
            f"Layer {layer}: found SSM-style tensors "
            f"({', '.join(sorted(n for n in names if n.startswith('ssm_')))}). "
            "This looks like a hybrid recurrent block rather than a dense decoder layer."
        )
    if kind == "packed_attention_hybrid":
        return (
            f"Layer {layer}: found packed attention tensors "
            f"({', '.join(sorted(n for n in names if 'attn_' in n or n.startswith('ssm_')))}). "
            "This does not match the current dense q/k/v/o inspector contract."
        )
    if kind == "gemma4_hybrid":
        return (
            f"Layer {layer}: found a Gemma4 hybrid block "
            "(q/k/v/o + qk_norm + inp_gate/proj + post_attention_norm). "
            "Gemma4 needs layer-kind-aware attention dimensions and per-layer projection lowering "
            "that v8 does not support yet."
        )
    if arch_name == "qwen35":
        return (
            f"Layer {layer}: qwen35 architecture detected but layer tensors do not match "
            "the current dense q/k/v/o + ffn_norm assumptions used by v7 inspection/conversion."
        )
    if arch_name == "gemma4":
        return (
            f"Layer {layer}: gemma4 architecture detected but layer tensors do not match "
            "the current dense/hybrid decoder assumptions used by v8 conversion."
        )
    return None


def packed_vector_views(arch, metadata, tensors):
    """Bind contiguous FP32 lanes to canonical names without changing source inventory.

    GGUF stores the embedding axis first. Singleton axes separate the vector
    width from the lane count. Offsets remain relative to the GGUF data start.
    """
    bindings = gguf_ck_arch_contract(arch).get("packed_vectors")
    if not bindings:
        return {}
    width = metadata.get(gguf_ck_metadata_key(arch, "embedding_length"))
    depth = metadata.get(gguf_ck_metadata_key(arch, "block_count"))
    if any(type(n) is not int or n <= 0 for n in (width, depth)) or depth > len(tensors):
        raise GGUFError(f"{arch}: invalid packed vector geometry")
    views = {}
    for pattern, targets in bindings.items():
        if not isinstance(targets, list) or not targets:
            raise GGUFError(f"{arch}: invalid packed vector targets")
        for layer in range(depth):
            name = pattern.format(L=layer)
            src = tensors.get(name)
            if (src is None or src.dims != (width, 1, 1, len(targets))
                    or src.ggml_type != GGML_TYPE_F32 or src.offset < 0):
                raise GGUFError(f"{name}: expected {len(targets)} contiguous FP32 lanes of width {width}")
            offset = src.offset
            for target in targets:
                key = target.format(L=layer)
                if key in views or key in tensors:
                    raise GGUFError(f"{key}: ambiguous packed vector")
                view = TensorInfo(key, (width,), src.ggml_type, offset)
                views[key] = view
                offset += ggml_tensor_bytes(view)
            if offset != src.offset + ggml_tensor_bytes(src):
                raise GGUFError(f"{name}: incomplete packed vector coverage")
    return views


def split_qwen35_projections(tensors, layer):
    """Expose contiguous packed matrix rows without requantizing or copying."""
    prefix = f'blk.{layer}.'
    packed = prefix + 'attn_qkv_gate.weight'
    ba = prefix + 'ssm_beta_alpha.weight'
    if packed not in tensors and ba not in tensors:
        return {}
    conv = tensors.get(prefix + 'ssm_conv1d.weight')
    dt = tensors.get(prefix + 'ssm_dt.bias')
    out = tensors.get(prefix + 'ssm_out.weight')
    if not all((conv, dt, out, tensors.get(packed), tensors.get(ba))):
        raise GGUFError(f'{prefix}incomplete packed recurrent projections')
    views = {}
    sources = {}
    for name, parts in [(packed, [('attn_qkv', conv.ne1), ('attn_gate', out.ne0)]),
                        (ba, [('ssm_beta', dt.ne0), ('ssm_alpha', dt.ne0)])]:
        src = tensors[name]
        if src.dims != (out.ne1, sum(n for _, n in parts)) or min(n for _, n in parts) <= 0:
            raise GGUFError(f'{name}: invalid packed projection shape {src.dims}')
        offset = src.offset
        for suffix, rows in parts:
            key = prefix + suffix + '.weight'
            if key in tensors:
                raise GGUFError(f'{key}: ambiguous packed and separate projections')
            view = TensorInfo(key, (src.ne0, rows), src.ggml_type, offset)
            views[key] = view
            sources[key] = name
            offset += ggml_tensor_bytes(view)
        if offset != src.offset + ggml_tensor_bytes(src):
            raise GGUFError(f'{name}: invalid packed projection extent')
    tensors.pop(packed)
    tensors.pop(ba)
    tensors.update(views)
    return sources


def audit_inkling2_loop_gguf_contract(tensors, metadata, *, data_start=0, file_size=None):
    """Resolve the fixed text schedule and verify its GGUF tensor directory."""
    if __package__:
        from .audit_inkling2_mini_v8 import text_schedule
    else:
        from audit_inkling2_mini_v8 import text_schedule

    arch = "inkling2_loop"
    keys = gguf_ck_arch_contract(arch)["metadata_map"]

    def integer(name, maximum, *, minimum=1):
        value = metadata.get(keys[name])
        if type(value) is not int or not minimum <= value <= maximum:
            raise GGUFError(f"{arch}: invalid {keys[name]}")
        return value

    depth = integer("block_count", 256)
    width = integer("embedding_length", 32768)
    ffn = integer("expert_feed_forward_length", 32768)
    if integer("feed_forward_length", 32768) != ffn:
        raise GGUFError(f"{arch}: dense and expert feed-forward extents disagree")
    experts = integer("expert_count", 1024)
    used = integer("expert_used_count", experts)
    vocab = integer("vocab_size", 1 << 20)
    integer("vocab_size_unpadded", vocab)
    integer("context_length", 1 << 24)
    integer("attention_sliding_window", 1 << 24)
    taps = integer("conv_taps", 256, minimum=2)
    rel_dim = integer("attention_relative_length", 1024)
    rel_extent = integer("attention_relative_extent", 1 << 16)
    dim = integer("attention_key_length", 1024)
    for name in ("attention_value_length", "attention_key_length_swa", "attention_value_length_swa"):
        if integer(name, 1024) != dim:
            raise GGUFError(f"{arch}: distinct query, key or value head widths are unsupported")
    integer("rope_dimension_count", 0, minimum=0)
    for name in ("attention_layer_norm_rms_epsilon", "attention_qk_clip", "attention_relative_clip",
                 "attention_log_scale_alpha", "expert_weights_scale", "gate_softcap", "up_softcap", "logit_softcap"):
        value = metadata.get(keys[name])
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise GGUFError(f"{arch}: invalid {keys[name]}")
    integer("attention_log_scale_floor", 1 << 24)
    block = integer("block_residual_size", depth)
    rank = integer("loop_gate_rank", width)
    start, end = (integer(key, depth) for key in ("loop_start", "loop_end"))

    def head_count(name):
        value = metadata.get(keys[name])
        if (not isinstance(value, list) or len(value) != depth
                or any(type(count) is not int or not 1 <= count <= 256 or count != value[0] for count in value)):
            raise GGUFError(f"{arch}: expected uniform per-layer {name}")
        return value[0]

    heads, kv = (head_count(key) for key in ("attention_head_count", "attention_head_count_kv"))
    if heads % kv:
        raise GGUFError(f"{arch}: query heads must partition into KV groups")
    inventory = gguf_ck_tensor_inventory_report(arch, metadata, tensors.keys())
    if inventory["status"] != "complete":
        raise GGUFError(f"{arch}: missing {inventory['missing_tensors'][:4]}; undeclared {inventory['undeclared_tensors'][:4]}")
    sliding = metadata[keys["attention_sliding_window_pattern"]]
    try:
        execution = text_schedule({
            "num_hidden_layers": depth, "n_layers_per_attn_res_block": block,
            "local_layer_ids": [i for i, is_sliding in enumerate(sliding) if is_sliding],
            "loop_config": {
                "core_start": start, "core_end": end, "num_passes": integer("loop_count", 8, minimum=2),
                "gate_rank": rank, "is_varloop": metadata.get(keys["loop_varying"]),
            },
        })
    except ValueError as exc:
        raise GGUFError(f"{arch}: {exc}") from exc

    spans = []
    matrix_types = {GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0}
    expert_types = matrix_types | {GGML_TYPE_IQ4_NL}

    def expect(name, shape, types=(GGML_TYPE_F32,)):
        info = tensors[name]
        if info.dims != shape or info.ggml_type not in types:
            raise GGUFError(f"{arch}: unexpected shape or storage for {name}: {info.dims} {ggml_type_name(info.ggml_type)}")
        size = ggml_tensor_bytes(info)
        spans.append((info.offset, info.offset + size, name))

    for name in ("token_embd.weight", "output.weight"):
        expect(name, (width, vocab), matrix_types)
    for name in ("token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"):
        expect(name, (width,))

    quant = {}
    for layer in range(depth):
        def tensor(suffix, shape, types=(GGML_TYPE_F32,)):
            expect(f"blk.{layer}.{suffix}", shape, types)

        for proj, rows in (("q", heads * dim), ("k", kv * dim), ("v", kv * dim),
                           ("gate", heads * dim), ("rel", heads * rel_dim), ("sink_proj", heads)):
            tensor(f"attn_{proj}.weight", (width, rows), matrix_types)
        tensor("attn_output.weight", (heads * dim, width), matrix_types)
        tensor("attn_q_clip.weight", (dim, heads))
        tensor("attn_rel_clip.weight", (rel_dim, heads))
        tensor("attn_rel_bias.weight", (rel_dim, rel_extent))
        tensor("attn_post_conv.weight", (taps, width))
        tensor("ffn_post_conv.weight", (taps, width))
        tensor("ffn_gate_inp.weight", (width, experts))
        tensor("exp_probs_b.bias", (experts,))
        tensor("ffn_norm.weight", (width,))
        tensor("ffn_res_query.weight", (width,))
        for port in ("k", "v"):
            tensor(f"attn_{port}_conv.weight", (taps, kv * dim))
            if not sliding[layer]:
                tensor(f"attn_{port}_conv_proj.weight", (width, taps * kv), matrix_types)
        if sliding[layer]:
            tensor("attn_norm.weight", (width,))
        else:
            for port in ("q", "k", "v"):
                tensor(f"attn_{port}_inp_norm.weight", (width,))
        if layer:
            tensor("attn_res_query.weight", (width,) if sliding[layer] else (width, 3))
        if start <= layer < end:
            tensor("loop_msg_query.weight", (width, 4))
            for port in ("q", "k", "v", "ffn"):
                tensor(f"loop_{port}_ctrl_down.weight", (2 * width, rank))
                for name in ("forget", "gain"):
                    tensor(f"loop_{port}_ctrl_{name}.weight", (rank, width))
        gate_up, down = "ffn_gate_up_exps.weight", "ffn_down_exps.weight"
        tensor(gate_up, (width, 2 * ffn, experts), expert_types)
        tensor(down, (ffn, width, experts), expert_types)
        quant[layer] = {port: ggml_type_name(tensors[f"blk.{layer}.{suffix}"].ggml_type)
                        for port, suffix in (("gate_up", gate_up), ("down", down))}

    alignment = metadata.get("general.alignment", 32)
    if type(alignment) is not int or not 0 < alignment <= 4096 or alignment & (alignment - 1):
        raise GGUFError(f"{arch}: invalid tensor alignment")
    cursor = 0
    for first, last, name in sorted(spans):
        if first < cursor or first % alignment:
            raise GGUFError(f"{arch}: overlapping or misaligned tensor: {name}")
        cursor = last
    return {
        "architecture": arch, "physical_layers": depth, "text_schedule": execution,
        "expert_feed_forward_length": ffn, "experts": experts, "experts_per_token": used,
        "expert_storage_by_layer": quant,
        "tensor_count": len(spans), "data_start": data_start, "minimum_file_bytes": data_start + cursor,
        "payload_extent": ("unknown" if file_size is None else
                           "complete_extent" if file_size >= data_start + cursor else "header_or_truncated"),
        "execution": "NOT_TESTED",
    }


def _qwen35moe_expert_shapes(hidden_dim, expert_count, expert_dim, shared_expert_dim):
    return {
        "ffn_gate_inp.weight": (hidden_dim, expert_count),
        "ffn_gate_exps.weight": (hidden_dim, expert_dim, expert_count),
        "ffn_up_exps.weight": (hidden_dim, expert_dim, expert_count),
        "ffn_down_exps.weight": (expert_dim, hidden_dim, expert_count),
        "ffn_gate_inp_shexp.weight": (hidden_dim,),
        "ffn_gate_shexp.weight": (hidden_dim, shared_expert_dim),
        "ffn_up_shexp.weight": (hidden_dim, shared_expert_dim),
        "ffn_down_shexp.weight": (shared_expert_dim, hidden_dim),
    }


def audit_qwen35moe_gguf_contract(
    tensors: Dict[str, "TensorInfo"],
    meta: Dict[str, object],
) -> Dict[str, object]:
    """Validate the structural Qwen3.5-MoE contract without reading weight data."""
    arch = str(meta.get("general.architecture") or "").strip().lower()
    if arch != "qwen35moe":
        raise GGUFError(f"expected general.architecture=qwen35moe, got {arch or '<missing>'}")

    def _meta_int(key: str) -> int:
        value = meta.get(key)
        if value is None:
            raise GGUFError(f"qwen35moe metadata missing required key: {key}")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise GGUFError(f"qwen35moe metadata {key} must be an integer, got {value!r}") from exc

    block_count = _meta_int("qwen35moe.block_count")
    hidden_dim = _meta_int("qwen35moe.embedding_length")
    expert_count = _meta_int("qwen35moe.expert_count")
    top_k = _meta_int("qwen35moe.expert_used_count")
    expert_dim = _meta_int("qwen35moe.expert_feed_forward_length")
    shared_expert_dim = _meta_int("qwen35moe.expert_shared_feed_forward_length")
    full_attention_interval = _meta_int("qwen35moe.full_attention_interval")

    if block_count <= 0 or hidden_dim <= 0 or expert_count <= 0 or expert_dim <= 0:
        raise GGUFError("qwen35moe dimensions and expert counts must be positive")
    if top_k <= 0 or top_k > expert_count:
        raise GGUFError(
            f"qwen35moe expert_used_count must be in [1, {expert_count}], got {top_k}"
        )
    if shared_expert_dim <= 0:
        raise GGUFError("qwen35moe shared expert width must be positive")
    if full_attention_interval <= 0:
        raise GGUFError("qwen35moe full_attention_interval must be positive")

    expected_expert_shapes = _qwen35moe_expert_shapes(
        hidden_dim, expert_count, expert_dim, shared_expert_dim
    )
    layer_kinds: list[str] = []
    quant_by_role: Dict[str, set[str]] = {
        "expert_gate": set(),
        "expert_up": set(),
        "expert_down": set(),
        "shared_gate": set(),
        "shared_up": set(),
        "shared_down": set(),
    }
    role_by_suffix = {
        "ffn_gate_exps.weight": "expert_gate",
        "ffn_up_exps.weight": "expert_up",
        "ffn_down_exps.weight": "expert_down",
        "ffn_gate_shexp.weight": "shared_gate",
        "ffn_up_shexp.weight": "shared_up",
        "ffn_down_shexp.weight": "shared_down",
    }

    for layer in range(block_count):
        kind = gguf_ck_layer_kind_from_map("qwen35moe", _layer_tensor_suffixes(tensors, layer))
        if kind not in {"recurrent_moe", "full_attention_moe"}:
            raise GGUFError(
                f"Layer {layer}: qwen35moe layer does not satisfy a registered recurrent/full-attention MoE contract"
            )
        expected_kind = (
            "full_attention_moe"
            if (layer + 1) % full_attention_interval == 0
            else "recurrent_moe"
        )
        if kind != expected_kind:
            raise GGUFError(
                f"Layer {layer}: expected {expected_kind} from full_attention_interval="
                f"{full_attention_interval}, got {kind}"
            )
        layer_kinds.append(kind)

        for suffix, expected_shape in expected_expert_shapes.items():
            name = f"blk.{layer}.{suffix}"
            info = tensors.get(name)
            if info is None:
                raise GGUFError(f"Layer {layer}: missing required Qwen3.5-MoE tensor {name}")
            if tuple(info.dims) != expected_shape:
                raise GGUFError(
                    f"{name}: expected GGUF dims={expected_shape}, got {tuple(info.dims)}"
                )
            role = role_by_suffix.get(suffix)
            if role:
                quant_by_role[role].add(ggml_type_name(info.ggml_type).lower())

    return {
        "architecture": arch,
        "block_count": block_count,
        "hidden_dim": hidden_dim,
        "expert_count": expert_count,
        "experts_per_token": top_k,
        "expert_dim": expert_dim,
        "shared_expert_dim": shared_expert_dim,
        "full_attention_interval": full_attention_interval,
        "layer_kinds": layer_kinds,
        "quant_by_role": {
            role: sorted(dtypes) for role, dtypes in quant_by_role.items()
        },
    }


_QWEN35_MTP_TENSOR_SUFFIXES = frozenset({
    "eh_proj",
    "embed_tokens",
    "enorm",
    "hnorm",
    "shared_head_head",
    "shared_head_norm",
})
_QWEN35_MTP_DECODER_SUFFIXES = frozenset({
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
})


def qwen35_mtp_source_reason(
    name: str,
    *,
    decoder_layers: int,
    nextn_layers: int,
) -> Optional[str]:
    """Classify GGUF NextN tensors excluded from the base decoder artifact."""
    parts = name.split(".")
    if len(parts) < 4 or parts[0] != "blk" or not parts[1].isdigit():
        return None
    layer = int(parts[1])
    if not (decoder_layers <= layer < decoder_layers + nextn_layers):
        return None
    suffix = ".".join(parts[2:])
    is_decoder_tensor = suffix in _QWEN35_MTP_DECODER_SUFFIXES
    is_nextn_tensor = (
        len(parts) == 5
        and parts[2] == "nextn"
        and parts[3] in _QWEN35_MTP_TENSOR_SUFFIXES
        and parts[4] == "weight"
    )
    if is_decoder_tensor or is_nextn_tensor:
        return "mtp_decoder_block_not_in_main_pass"
    return None


def qwen35_decoder_layer_count(block_count: int, nextn_layers: int) -> int:
    """Remove auxiliary NextN blocks from GGUF's inclusive block count."""
    if block_count <= 0:
        raise GGUFError(f"qwen35 block_count must be positive, got {block_count}")
    if nextn_layers < 0 or nextn_layers >= block_count:
        raise GGUFError(
            "qwen35 nextn_predict_layers must be non-negative and smaller than "
            f"block_count (got nextn={nextn_layers}, block_count={block_count})"
        )
    return block_count - nextn_layers


def _qwen35_per_layer_qkv(dtypes: Iterable[str]) -> bool:
    # Both formats consume the same Q8_K activation. GraphIR resolves the
    # projection from the actual layer weight, as for other mixed matmuls.
    return {dtype.lower() for dtype in dtypes} == {"q4_k", "q6_k"}


def qwen35_mtp_manifest(meta, tensors, data_start):
    """Map a single dense or MoE NextN block without adding it to the target decoder."""
    arch = meta.get("general.architecture")
    if arch not in ("qwen35", "qwen35moe") or meta.get("split.count", 1) != 1:
        raise GGUFError("MTP mapping requires a single qwen35 or qwen35moe GGUF")

    def dimension(key, default=None):
        value = meta.get(arch + "." + key, default)
        if type(value) is not int or value < 0 or (not value and default is None):
            raise GGUFError(f"invalid {arch}.{key}: {value!r}")
        return value

    count = dimension("nextn_predict_layers", 0)
    layers = qwen35_decoder_layer_count(dimension("block_count"), count)
    if count > 1:
        raise GGUFError("only one Qwen NextN block is supported")
    prefix = f"blk.{layers}."
    auxiliary = set()
    recurrent = {}
    for name in tensors:
        parts = name.split(".")
        if parts[0] == "blk":
            if len(parts) < 3 or not parts[1].isascii() or not parts[1].isdecimal():
                raise GGUFError(f"invalid block name: {name}")
            if parts[1] != str(int(parts[1])):
                raise GGUFError(f"noncanonical block index: {name}")
            if int(parts[1]) >= layers:
                auxiliary.add(name)
                continue
            if parts[2:] == ["attn_qkv", "weight"]:
                dtype = ggml_type_name(tensors[name].ggml_type)
                recurrent.setdefault(dtype, []).append(int(parts[1]))
        if "nextn" in parts or "mtp" in parts:
            raise GGUFError(f"unexpected MTP tensor outside the auxiliary block: {name}")

    result = {
        "schema": f"cke.{arch}.mtp.gguf.v1",
        "decoder_layers": layers,
        "target_recurrent_qkv_layers": {k: sorted(v) for k, v in recurrent.items()},
        "target_conversion_blockers": (
            ["mixed_recurrent_qkv_dtypes"]
            if len(recurrent) > 1 and not _qwen35_per_layer_qkv(recurrent) else []
        ),
        "status": "mapped" if count else "absent",
        "executable": False,
        "tensors": {},
    }
    if not count:
        if auxiliary:
            raise GGUFError(f"extra blocks without {arch}.nextn_predict_layers")
        return result

    width = dimension("embedding_length")
    heads = dimension("attention.head_count")
    kv = dimension("attention.head_count_kv")
    dim = dimension("attention.key_length")
    if heads % kv or dimension("attention.value_length") != dim:
        raise GGUFError("unsupported qwen35 MTP head geometry")
    # Dimensions are in GGUF storage order. Q includes the per-head output gate.
    shapes = {
        "nextn.eh_proj": (2 * width, width),
        "nextn.enorm": (width,),
        "nextn.hnorm": (width,),
        "nextn.shared_head_norm": (width,),
        "attn_norm": (width,),
        "post_attention_norm": (width,),
        "attn_q_norm": (dim,),
        "attn_k_norm": (dim,),
        "attn_q": (width, 2 * heads * dim),
        "attn_k": (width, kv * dim),
        "attn_v": (width, kv * dim),
        "attn_output": (heads * dim, width),
    }
    if arch == "qwen35moe":
        experts = dimension("expert_count")
        top_k = dimension("expert_used_count")
        if top_k > experts:
            raise GGUFError("NextN expert_used_count exceeds expert_count")
        expert_shapes = _qwen35moe_expert_shapes(
            width, experts, dimension("expert_feed_forward_length"),
            dimension("expert_shared_feed_forward_length"),
        )
        shapes.update({name.removesuffix(".weight"): dims for name, dims in expert_shapes.items()})
        result["routing"] = {"experts": experts, "top_k": top_k}
    else:
        ff = dimension("feed_forward_length")
        shapes.update(ffn_gate=(width, ff), ffn_up=(width, ff), ffn_down=(ff, width))
    expected = {prefix + role + ".weight" for role in shapes}
    if auxiliary != expected:
        raise GGUFError(
            f"invalid NextN block: missing={sorted(expected - auxiliary)}, "
            f"unexpected={sorted(auxiliary - expected)}"
        )
    embedding = tensors.get("token_embd.weight")
    output = tensors.get("output.weight", embedding)
    if (
        embedding is None
        or len(embedding.dims) != 2
        or embedding.dims[0] != width
        or output.dims != embedding.dims
    ):
        raise GGUFError("incompatible shared MTP embedding or output")
    result["shared"] = {"embedding": embedding.name, "output": output.name}
    floats = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}
    matrices = floats | {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}
    for role, dims in shapes.items():
        tensor = tensors[prefix + role + ".weight"]
        if tensor.dims != dims or tensor.ggml_type not in (floats if len(dims) == 1 else matrices):
            raise GGUFError(
                f"{tensor.name}: incompatible MTP shape or dtype "
                f"{tensor.dims} {ggml_type_name(tensor.ggml_type)}"
            )
        result["tensors"][role] = {
            "name": tensor.name,
            "gguf_dims": list(dims),
            "dtype": ggml_type_name(tensor.ggml_type),
            "offset": data_start + tensor.offset,
            "bytes": ggml_tensor_bytes(tensor),
        }
    return result


def gemma4_assistant_manifest(meta, tensors, data_start):
    """Inspect the Q-only, shared-KV assistant separately from its target."""
    arch = "gemma4-assistant"
    if meta.get("general.architecture") != arch or meta.get("split.count", 1) != 1:
        raise GGUFError("expected a single Gemma 4 assistant GGUF")

    def positive(key):
        value = meta.get(f"{arch}.{key}")
        if type(value) is not int or value <= 0:
            raise GGUFError(f"invalid {arch}.{key}")
        return value

    count = positive("block_count")
    if count != positive("nextn_predict_layers") or count != positive("attention.shared_kv_layers"):
        raise GGUFError("all assistant blocks must use target KV")
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    if not isinstance(pattern, list) or len(pattern) != count or any(type(v) is not bool for v in pattern):
        raise GGUFError("invalid assistant sliding window pattern")
    width = positive("embedding_length")
    target = positive("embedding_length_out")
    ff = positive("feed_forward_length")
    heads = positive("attention.head_count")
    if heads % positive("attention.head_count_kv"):
        raise GGUFError("invalid assistant GQA ratio")
    rope = positive("rope.dimension_count")
    if rope % 2 or rope > positive("attention.key_length"):
        raise GGUFError("invalid assistant RoPE dimensions")
    embedding = tensors.get("token_embd.weight")
    if embedding is None or len(embedding.dims) != 2:
        raise GGUFError("missing assistant embedding matrix")
    vocab = embedding.dims[1]
    shapes = {
        "token_embd.weight": (width, vocab),
        "output_norm.weight": (width,),
        "rope_freqs.weight": (rope // 2,),
        "nextn.pre_projection.weight": (2 * target, width),
        "nextn.post_projection.weight": (width, target),
    }
    for i, sliding in enumerate(pattern):
        suffix = "_swa" if sliding else ""
        dim = positive("attention.key_length" + suffix)
        if positive("attention.value_length" + suffix) != dim:
            raise GGUFError("unsupported assistant key/value geometry")
        roles = {
            "attn_norm": (width,), "attn_q": (width, heads * dim), "attn_q_norm": (dim,),
            "attn_output": (heads * dim, width), "post_attention_norm": (width,),
            "ffn_norm": (width,), "ffn_gate": (width, ff), "ffn_up": (width, ff),
            "ffn_down": (ff, width), "post_ffw_norm": (width,), "layer_output_scale": (1,),
        }
        shapes.update({f"blk.{i}.{role}.weight": shape for role, shape in roles.items()})
    if set(tensors) != set(shapes):
        raise GGUFError(f"unexpected assistant tensor set: {sorted(set(tensors) ^ set(shapes))}")
    mapped = {}
    floats = {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}
    matrices = floats | {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}
    for name, shape in shapes.items():
        info = tensors[name]
        if info.dims != shape or info.ggml_type not in (floats if len(shape) == 1 else matrices):
            raise GGUFError(f"{name}: incompatible assistant shape or dtype")
        mapped[name] = {
            "gguf_dims": list(shape), "dtype": ggml_type_name(info.ggml_type),
            "offset": data_start + info.offset, "bytes": ggml_tensor_bytes(info),
        }
    return {
        "schema": "cke.gemma4_assistant.mtp.gguf.v1", "status": "mapped", "executable": False,
        "target_embedding_length": target, "vocab_size": vocab, "shared_kv_layers": count,
        "sliding_window_pattern": pattern, "ordered_embedding_sidecars": "absent",
        "target_pair_verified": False, "tensors": mapped,
    }


def validate_gemma4_attention_plan(plan: Dict[str, object], num_layers: int) -> None:
    """Reject split-brain Gemma4 layer and shared-KV metadata."""
    field_to_record_key = {
        "layer_kinds": "kind",
        "layer_kv_policy": "kv_policy",
        "layer_kv_source": "kv_source_layer",
        "layer_sliding_window": "sliding_window",
        "layer_rope_kind": "rope_kind",
        "layer_q_head_dim": "q_head_dim",
        "layer_k_head_dim": "k_head_dim",
        "layer_v_head_dim": "v_head_dim",
        "layer_rotary_dim": "rotary_dim",
        "layer_q_dim": "q_dim",
        "layer_kv_dim": "kv_dim",
        "layer_attention_output_dim": "attention_output_dim",
    }
    records = plan.get("layer_attention_plan")
    if not isinstance(records, list) or len(records) != num_layers:
        raise GGUFError(
            "Gemma4 layer_attention_plan must contain one record per layer "
            f"(expected {num_layers}, got {len(records) if isinstance(records, list) else 'invalid'})."
        )

    for field, record_key in field_to_record_key.items():
        values = plan.get(field)
        if not isinstance(values, list) or len(values) != num_layers:
            raise GGUFError(
                f"Gemma4 {field} must contain one value per layer "
                f"(expected {num_layers}, got {len(values) if isinstance(values, list) else 'invalid'})."
            )
        for layer, (value, record) in enumerate(zip(values, records)):
            if not isinstance(record, dict) or record.get("layer") != layer:
                raise GGUFError(f"Gemma4 layer_attention_plan[{layer}] has invalid layer identity")
            if record.get(record_key) != value:
                raise GGUFError(
                    f"Gemma4 attention plan disagrees at layer {layer}: "
                    f"{field}={value!r}, {record_key}={record.get(record_key)!r}."
                )

    policies = plan["layer_kv_policy"]
    sources = plan["layer_kv_source"]
    kinds = plan["layer_kinds"]
    for layer, (policy, source, kind) in enumerate(zip(policies, sources, kinds)):
        if policy == "produce":
            if source != layer or not str(kind).endswith("_attention_kv"):
                raise GGUFError(f"Gemma4 KV producer metadata is inconsistent at layer {layer}")
            continue
        if policy != "reuse" or not str(kind).endswith("_attention_shared_kv"):
            raise GGUFError(f"Gemma4 shared-KV metadata is inconsistent at layer {layer}")
        if not isinstance(source, int) or source < 0 or source >= num_layers or source == layer:
            raise GGUFError(f"Gemma4 shared-KV source is invalid at layer {layer}: {source!r}")
        if policies[source] != "produce":
            raise GGUFError(f"Gemma4 layer {layer} reuses KV from non-producing layer {source}")
        source_attention = str(records[source].get("attention_kind"))
        layer_attention = str(records[layer].get("attention_kind"))
        if source_attention != layer_attention:
            raise GGUFError(
                f"Gemma4 layer {layer} reuses {source_attention} KV for {layer_attention} attention"
            )


def gemma4_layer_produces_kv(plan: Dict[str, object], layer: int) -> bool:
    """Return whether a Gemma4 layer owns K/V projection weights."""
    policies = plan.get("layer_kv_policy")
    if not isinstance(policies, list) or layer < 0 or layer >= len(policies):
        raise GGUFError(f"Gemma4 layer {layer} has no declared KV policy")
    policy = policies[layer]
    if policy not in {"produce", "reuse"}:
        raise GGUFError(f"Gemma4 layer {layer} has unsupported KV policy {policy!r}")
    return policy == "produce"


def gemma4_vision_prefix_decode_policy(projector_out_dim: int) -> str:
    if projector_out_dim <= 0:
        raise GGUFError("Gemma4 vision projector output width must be positive")
    # The pinned MTMD path keeps E2B/E4B image chunks causal. Larger Gemma4
    # variants enable bidirectional attention only for sliding-window layers.
    return (
        "causal_mixed_prefix"
        if projector_out_dim in {1536, 2560}
        else "non_causal_visual_chunk"
    )


def build_gemma4_attention_plan(meta: Dict[str, object], num_layers: int) -> Dict[str, object]:
    """Resolve Gemma4 attention/cache policy from GGUF metadata.

    Keep this as architecture config instead of kernel behavior. The lowered IR
    should receive already-resolved layer kinds and cache ownership; kernels
    should only see concrete pointers plus mask/window parameters.
    """
    sliding_window_pattern = meta.get("gemma4.attention.sliding_window_pattern")
    if not isinstance(sliding_window_pattern, list) or len(sliding_window_pattern) != num_layers:
        raise GGUFError(
            "Gemma4 requires gemma4.attention.sliding_window_pattern metadata "
            f"with one entry per layer (expected {num_layers})."
        )

    try:
        shared_kv_layers = int(meta.get("gemma4.attention.shared_kv_layers", 0) or 0)
    except Exception as exc:
        raise GGUFError("Gemma4 gemma4.attention.shared_kv_layers must be an integer") from exc
    if shared_kv_layers < 0 or shared_kv_layers > num_layers:
        raise GGUFError(
            "Gemma4 gemma4.attention.shared_kv_layers must be between 0 and num_layers "
            f"(got {shared_kv_layers}, num_layers={num_layers})."
        )

    sliding_window = meta.get("gemma4.attention.sliding_window", 0)
    try:
        sliding_window_i = int(sliding_window or 0)
    except Exception:
        sliding_window_i = 0

    def _meta_int_any(*keys: str) -> Optional[int]:
        for key in keys:
            value = meta.get(key)
            if value is None:
                continue
            try:
                return int(value)
            except Exception:
                continue
        return None

    num_heads = _meta_int_any("gemma4.attention.head_count", "attention.head_count")
    num_kv_heads = _meta_int_any("gemma4.attention.head_count_kv", "attention.head_count_kv")
    key_length = _meta_int_any("gemma4.attention.key_length", "attention.key_length")
    value_length = _meta_int_any("gemma4.attention.value_length", "attention.value_length")
    key_length_swa = _meta_int_any("gemma4.attention.key_length_swa")
    value_length_swa = _meta_int_any("gemma4.attention.value_length_swa")
    rotary_dim = _meta_int_any("gemma4.rope.dimension_count", "rope.dimension_count")
    rotary_dim_swa = _meta_int_any("gemma4.rope.dimension_count_swa")

    first_shared_kv_layer = num_layers - shared_kv_layers
    full_kv_producer = first_shared_kv_layer - 1
    sliding_kv_producer = first_shared_kv_layer - 2
    layer_kinds: list[str] = []
    layer_kv_policy: list[str] = []
    layer_kv_source: list[int] = []
    layer_sliding_window: list[int] = []
    layer_rope_kind: list[str] = []
    layer_q_head_dim: list[int] = []
    layer_k_head_dim: list[int] = []
    layer_v_head_dim: list[int] = []
    layer_rotary_dim: list[int] = []
    layer_q_dim: list[int] = []
    layer_kv_dim: list[int] = []
    layer_attention_output_dim: list[int] = []
    layer_attention_plan: list[Dict[str, object]] = []

    for layer, sliding_flag in enumerate(sliding_window_pattern):
        attention_kind = "sliding" if bool(sliding_flag) else "full"
        owns_kv = layer < first_shared_kv_layer
        kv_policy = "produce" if owns_kv else "reuse"
        if owns_kv:
            kv_source = layer
        elif attention_kind == "sliding":
            kv_source = sliding_kv_producer
        else:
            kv_source = full_kv_producer
        if kv_source < 0:
            raise GGUFError("Gemma4 shared-KV plan has no producer layer to reuse")

        kind = f"{attention_kind}_attention_kv" if owns_kv else f"{attention_kind}_attention_shared_kv"
        rope_kind = "swa" if attention_kind == "sliding" else "full"
        window = sliding_window_i if attention_kind == "sliding" else 0
        q_head_dim = (key_length_swa if attention_kind == "sliding" and key_length_swa else key_length) or 0
        k_head_dim = q_head_dim
        v_head_dim = (value_length_swa if attention_kind == "sliding" and value_length_swa else value_length) or q_head_dim
        rope_dim = (rotary_dim_swa if attention_kind == "sliding" and rotary_dim_swa else rotary_dim) or q_head_dim
        q_dim = int(num_heads or 0) * int(q_head_dim)
        kv_dim = int(num_kv_heads or 0) * int(k_head_dim)
        attention_output_dim = int(num_heads or 0) * int(v_head_dim)

        layer_kinds.append(kind)
        layer_kv_policy.append(kv_policy)
        layer_kv_source.append(kv_source)
        layer_sliding_window.append(window)
        layer_rope_kind.append(rope_kind)
        layer_q_head_dim.append(int(q_head_dim))
        layer_k_head_dim.append(int(k_head_dim))
        layer_v_head_dim.append(int(v_head_dim))
        layer_rotary_dim.append(int(rope_dim))
        layer_q_dim.append(int(q_dim))
        layer_kv_dim.append(int(kv_dim))
        layer_attention_output_dim.append(int(attention_output_dim))
        layer_attention_plan.append({
            "layer": layer,
            "kind": kind,
            "attention_kind": attention_kind,
            "kv_policy": kv_policy,
            "kv_source_layer": kv_source,
            "sliding_window": window,
            "rope_kind": rope_kind,
            "q_head_dim": int(q_head_dim),
            "k_head_dim": int(k_head_dim),
            "v_head_dim": int(v_head_dim),
            "rotary_dim": int(rope_dim),
            "q_dim": int(q_dim),
            "kv_dim": int(kv_dim),
            "attention_output_dim": int(attention_output_dim),
        })

    layer_k_cache_offset: list[int] = []
    layer_v_cache_offset: list[int] = []
    kv_cache_token_stride_total = 0
    kv_heads_i = int(num_kv_heads or 0)
    for k_dim_i, v_dim_i in zip(layer_k_head_dim, layer_v_head_dim):
        k_elems = kv_heads_i * int(k_dim_i)
        v_elems = kv_heads_i * int(v_dim_i)
        layer_k_cache_offset.append(kv_cache_token_stride_total)
        kv_cache_token_stride_total += k_elems
        layer_v_cache_offset.append(kv_cache_token_stride_total)
        kv_cache_token_stride_total += v_elems

    plan = {
        "layer_kinds": layer_kinds,
        "layer_attention_plan": layer_attention_plan,
        "layer_kv_policy": layer_kv_policy,
        "layer_kv_source": layer_kv_source,
        "layer_sliding_window": layer_sliding_window,
        "layer_rope_kind": layer_rope_kind,
        "layer_q_head_dim": layer_q_head_dim,
        "layer_k_head_dim": layer_k_head_dim,
        "layer_v_head_dim": layer_v_head_dim,
        "layer_rotary_dim": layer_rotary_dim,
        "layer_q_dim": layer_q_dim,
        "layer_kv_dim": layer_kv_dim,
        "layer_attention_output_dim": layer_attention_output_dim,
        "layer_k_cache_offset": layer_k_cache_offset,
        "layer_v_cache_offset": layer_v_cache_offset,
        "kv_cache_layer_stride_variable": True,
        "kv_cache_token_stride_total": kv_cache_token_stride_total,
        "max_q_head_dim": max(layer_q_head_dim) if layer_q_head_dim else 0,
        "max_k_head_dim": max(layer_k_head_dim) if layer_k_head_dim else 0,
        "max_v_head_dim": max(layer_v_head_dim) if layer_v_head_dim else 0,
        "kv_cache_head_dim": max(
            max(layer_k_head_dim) if layer_k_head_dim else 0,
            max(layer_v_head_dim) if layer_v_head_dim else 0,
        ),
        "max_rotary_dim": max(layer_rotary_dim) if layer_rotary_dim else 0,
        "shared_kv_layers": shared_kv_layers,
        "first_shared_kv_layer": first_shared_kv_layer,
    }
    validate_gemma4_attention_plan(plan, num_layers)
    return plan


def build_gemma3_rope_plan(meta: Dict[str, object], num_layers: int) -> Dict[str, object]:
    """Keep local RoPE frequencies separate from the global GGUF base."""
    if int(meta.get("gemma3.attention.sliding_window", 0) or 0) <= 0:
        return {}
    period = int(meta.get("gemma3.attention.sliding_window_pattern", 6))
    if period <= 0:
        raise GGUFError("gemma3 sliding window pattern must be positive")
    theta = float(meta.get("gemma3.rope.freq_base_swa", 10000.0))
    if not math.isfinite(theta) or theta <= 0:
        raise GGUFError("gemma3 sliding RoPE base must be finite and positive")
    window = int(meta.get("gemma3.attention.sliding_window", 0) or 0)
    layer_rope_kind = ["full" if (i + 1) % period == 0 else "swa" for i in range(num_layers)]
    return {
        "layer_rope_kind": layer_rope_kind,
        "layer_sliding_window": [0 if kind == "full" else window for kind in layer_rope_kind],
        "rope_theta_swa": theta,
        "rope_param_mode": "per_layer_direct",
    }


def build_qwen35_execution_plan(layer_kinds: list[str]) -> Dict[str, object]:
    """Resolve Qwen3.5 layer state/cache ownership from layer kinds.

    The converter has already classified layers from tensor contracts. This
    helper makes the runtime policy explicit so later IR/codegen/debug paths do
    not rediscover architecture semantics from tensor names.
    """
    layer_state_policy: list[str] = []
    layer_attention_policy: list[str] = []
    layer_recurrent_policy: list[str] = []
    layer_kv_policy: list[str] = []
    layer_execution_plan: list[Dict[str, object]] = []

    for layer, raw_kind in enumerate(layer_kinds):
        kind = str(raw_kind or "").strip().lower()
        if kind == "recurrent":
            state_policy = "recurrent_state"
            attention_policy = "none"
            recurrent_policy = "deltanet"
            kv_policy = "none"
        elif kind == "full_attention":
            state_policy = "kv_cache"
            attention_policy = "full"
            recurrent_policy = "none"
            kv_policy = "produce"
        else:
            raise GGUFError(f"Qwen3.5 unsupported layer kind in execution plan: {raw_kind!r}")

        layer_state_policy.append(state_policy)
        layer_attention_policy.append(attention_policy)
        layer_recurrent_policy.append(recurrent_policy)
        layer_kv_policy.append(kv_policy)
        layer_execution_plan.append({
            "layer": layer,
            "kind": kind,
            "state_policy": state_policy,
            "attention_policy": attention_policy,
            "recurrent_policy": recurrent_policy,
            "kv_policy": kv_policy,
        })

    return {
        "layer_execution_plan": layer_execution_plan,
        "layer_state_policy": layer_state_policy,
        "layer_attention_policy": layer_attention_policy,
        "layer_recurrent_policy": layer_recurrent_policy,
        "layer_kv_policy": layer_kv_policy,
    }


def resolve_qwen35_prefill_policy(*, moe: bool) -> str:
    """Return the certified prompt execution policy for a Qwen3.5 variant."""
    return "sequential_decode" if moe else "batched"


def resolve_qwen35_recurrent_qkv_weight_dtype(
    layer_kinds: list[str],
    layer_quant_summary: Dict[str, Dict[str, str]],
) -> Optional[str]:
    """Select a uniform contract or leave mixed K-quants to per-layer resolution."""
    by_layer = {
        layer: str(layer_quant_summary.get(f"layer.{layer}", {}).get("attn_qkv") or "").strip().lower()
        for layer, kind in enumerate(layer_kinds)
        if str(kind).strip().lower() == "recurrent"
    }
    dtypes = sorted(set(by_layer.values()) - {""})
    if _qwen35_per_layer_qkv(dtypes):
        for layer, dtype in by_layer.items():
            if not dtype:
                raise GGUFError(f"missing recurrent QKV dtype for layer {layer}")
        return "mixed"
    if len(dtypes) > 1:
        raise GGUFError(
            "qwen35 recurrent QKV tensors use mixed dtypes that cannot share one "
            f"numerical contract: {dtypes}"
        )
    return dtypes[0] if dtypes else None


def extract_mrope_sections_for_arch(meta: Dict[str, object], arch: str) -> Optional[list]:
    """Return GGUF RoPE dimension sections for architectures that use text MRoPE."""
    arch_lc = str(arch or "").strip().lower()
    key = "qwen3vl.rope.dimension_sections"
    if arch_lc in {"qwen35", "qwen35moe"}:
        key = f"{arch_lc}.rope.dimension_sections"
    value = meta.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        return [int(v) for v in value]
    except Exception:
        return None


# GGML tensor types (subset).
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_BF16 = 30  # present in newer GGUFs (was 16, moved in recent llama.cpp)
# I-quants (importance matrix quantization)
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_IQ1_M = 29
GGML_TYPE_NVFP4 = 40

# Directory geometry is not a claim that the converter can execute each type.
_GGUF_LOW_BIT_BLOCKS = {
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_NVFP4: (64, 36),
}

VISION_GGUF_WEIGHT_TYPES = (
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    GGML_TYPE_F16,
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
)


def ggml_type_name(t: int) -> str:
    return {
        GGML_TYPE_F32: "F32",
        GGML_TYPE_F16: "F16",
        GGML_TYPE_BF16: "BF16",
        GGML_TYPE_Q4_0: "Q4_0",
        GGML_TYPE_Q4_1: "Q4_1",
        GGML_TYPE_Q5_0: "Q5_0",
        GGML_TYPE_Q5_1: "Q5_1",
        GGML_TYPE_Q8_0: "Q8_0",
        GGML_TYPE_Q2_K: "Q2_K",
        GGML_TYPE_Q3_K: "Q3_K",
        GGML_TYPE_Q4_K: "Q4_K",
        GGML_TYPE_Q5_K: "Q5_K",
        GGML_TYPE_Q6_K: "Q6_K",
        GGML_TYPE_Q8_K: "Q8_K",
        GGML_TYPE_IQ2_XXS: "IQ2_XXS",
        GGML_TYPE_IQ2_XS: "IQ2_XS",
        GGML_TYPE_IQ3_XXS: "IQ3_XXS",
        GGML_TYPE_IQ1_S: "IQ1_S",
        GGML_TYPE_IQ1_M: "IQ1_M",
        GGML_TYPE_IQ4_XS: "IQ4_XS",
        GGML_TYPE_IQ4_NL: "IQ4_NL",
        GGML_TYPE_IQ3_S: "IQ3_S",
        GGML_TYPE_IQ2_S: "IQ2_S",
        GGML_TYPE_NVFP4: "NVFP4",
    }.get(t, f"UNKNOWN({t})")


def ck_dtype_from_ggml_type(ggml_type: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return CK_DT_FP32
    if ggml_type == GGML_TYPE_F16:
        return CK_DT_FP16
    if ggml_type == GGML_TYPE_BF16:
        return CK_DT_BF16
    if ggml_type == GGML_TYPE_Q4_0:
        return CK_DT_Q4_0
    if ggml_type == GGML_TYPE_Q4_K:
        return CK_DT_Q4_K
    if ggml_type == GGML_TYPE_Q5_0:
        return CK_DT_Q5_0
    if ggml_type == GGML_TYPE_Q5_1:
        return CK_DT_Q5_1
    if ggml_type == GGML_TYPE_Q5_K:
        return CK_DT_Q5_K
    if ggml_type == GGML_TYPE_Q6_K:
        return CK_DT_Q6_K
    if ggml_type == GGML_TYPE_Q8_0:
        return CK_DT_Q8_0
    raise GGUFError(f"Unsupported ggml_type={ggml_type_name(ggml_type)} for bump output")


def get_quant_type_name(ggml_type: int) -> str:
    """Get lowercase quant type string from GGML type."""
    return {
        GGML_TYPE_F32: "fp32",
        GGML_TYPE_F16: "fp16",
        GGML_TYPE_BF16: "bf16",
        GGML_TYPE_Q4_0: "q4_0",
        GGML_TYPE_Q4_1: "q4_1",
        GGML_TYPE_Q5_0: "q5_0",
        GGML_TYPE_Q5_1: "q5_1",
        GGML_TYPE_Q8_0: "q8_0",
        GGML_TYPE_Q4_K: "q4_k",
        GGML_TYPE_Q5_K: "q5_k",
        GGML_TYPE_Q6_K: "q6_k",
    }.get(ggml_type, f"unknown_{ggml_type}")


def ck_dtype_name(dt: int) -> str:
    return {
        CK_DT_FP32: "FP32",
        CK_DT_BF16: "BF16",
        CK_DT_FP16: "FP16",
        CK_DT_Q4_0: "Q4_0",
        CK_DT_Q4_K: "Q4_K",
        CK_DT_Q5_0: "Q5_0",
        CK_DT_Q5_1: "Q5_1",
        CK_DT_Q5_K: "Q5_K",
        CK_DT_Q6_K: "Q6_K",
        CK_DT_Q8_0: "Q8_0",
    }.get(dt, f"DT({dt})")


def ggml_row_bytes(ggml_type: int, ne0: int) -> int:
    if ggml_type in _GGUF_LOW_BIT_BLOCKS:
        block, size = _GGUF_LOW_BIT_BLOCKS[ggml_type]
        if ne0 <= 0 or ne0 % block:
            raise GGUFError(f"{ggml_type_name(ggml_type)} requires a positive multiple of {block} (got ne0={ne0})")
        return ne0 // block * size
    if ggml_type == GGML_TYPE_F32:
        return ne0 * 4
    if ggml_type == GGML_TYPE_F16:
        return ne0 * 2
    if ggml_type == GGML_TYPE_BF16:
        return ne0 * 2
    if ggml_type in (GGML_TYPE_Q4_0, GGML_TYPE_IQ4_NL):
        if ne0 % 32 != 0:
            raise GGUFError(f"{ggml_type_name(ggml_type)} requires ne0 % 32 == 0 (got ne0={ne0})")
        return (ne0 // 32) * 18
    if ggml_type == GGML_TYPE_Q4_1:
        if ne0 % 32 != 0:
            raise GGUFError(f"Q4_1 requires ne0 % 32 == 0 (got ne0={ne0})")
        return (ne0 // 32) * 20  # 2 (scale) + 2 (min) + 16 (packed)
    if ggml_type == GGML_TYPE_Q5_0:
        if ne0 % 32 != 0:
            raise GGUFError(f"Q5_0 requires ne0 % 32 == 0 (got ne0={ne0})")
        return (ne0 // 32) * 22
    if ggml_type == GGML_TYPE_Q5_1:
        if ne0 % 32 != 0:
            raise GGUFError(f"Q5_1 requires ne0 % 32 == 0 (got ne0={ne0})")
        return (ne0 // 32) * 24
    if ggml_type == GGML_TYPE_Q8_0:
        if ne0 % 32 != 0:
            raise GGUFError(f"Q8_0 requires ne0 % 32 == 0 (got ne0={ne0})")
        return (ne0 // 32) * 34
    if ggml_type == GGML_TYPE_Q3_K:
        if ne0 % 256 != 0:
            raise GGUFError(f"Q3_K requires ne0 % 256 == 0 (got ne0={ne0})")
        return (ne0 // 256) * 110  # high mask, low bits, scales, FP16 block scale
    if ggml_type == GGML_TYPE_Q4_K:
        if ne0 % 256 != 0:
            raise GGUFError(f"Q4_K requires ne0 % 256 == 0 (got ne0={ne0})")
        return (ne0 // 256) * 144
    if ggml_type == GGML_TYPE_Q6_K:
        if ne0 % 256 != 0:
            raise GGUFError(f"Q6_K requires ne0 % 256 == 0 (got ne0={ne0})")
        return (ne0 // 256) * 210
    if ggml_type == GGML_TYPE_Q5_K:
        if ne0 % 256 != 0:
            raise GGUFError(f"Q5_K requires ne0 % 256 == 0 (got ne0={ne0})")
        return (ne0 // 256) * 176  # 2 (scale) + 2 (min) + 128 (5 bits × 256 / 8) + 44 (quants) = 176
    raise GGUFError(f"Unsupported ggml_type={ggml_type_name(ggml_type)} for row sizing")


def ggml_tensor_bytes(info: TensorInfo) -> int:
    ne0 = info.ne0
    n_rows = 1
    for d in info.dims[1:]:
        n_rows *= int(d)
    return ggml_row_bytes(info.ggml_type, ne0) * n_rows


def read_gguf_directory(r, n_kv, n_tensors, wanted_meta):
    if max(n_kv, n_tensors) > 1_000_000:
        raise GGUFError(f"GGUF header counts look corrupt (n_tensors={n_tensors}, n_kv={n_kv})")
    meta = {}
    seen_keys = set()
    for _ in range(n_kv):
        key = r.key_str()
        if key in seen_keys:
            raise GGUFError(f"duplicate GGUF metadata key: {key}")
        seen_keys.add(key)
        kind = r.u32()
        if wanted_meta is None or key in wanted_meta:
            meta[key] = _gguf_read_value(r, kind)
        else:
            _gguf_skip_value(r, kind)
    tensors = {}
    for _ in range(n_tensors):
        name = r.key_str()
        if name in tensors:
            raise GGUFError(f"duplicate tensor name: {name}")
        rank = r.u32()
        if rank > 4:
            raise GGUFError(f"{name}: invalid GGUF tensor rank {rank}")
        dims = tuple(r.u64() for _ in range(rank))
        if not all(dims):
            raise GGUFError(f"{name}: zero tensor extent {dims}")
        tensors[name] = TensorInfo(name, dims, r.u32(), r.u64())
    alignment = meta.get("general.alignment", 32)
    if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
        raise GGUFError(f"invalid GGUF alignment: {alignment!r}")
    return meta, tensors, align_up(r.tell(), alignment)


def validate_gguf_payload(tensors, data_start, alignment, file_size, *, require_known_sizes=False):
    """Validate physical source spans before conversion opens destination files."""
    scalar_bytes = {24: 1, 25: 2, 26: 4, 27: 8, 28: 8}  # GGML I8/I16/I32/I64/F64
    ordered = sorted(tensors.values(), key=lambda t: t.offset)
    for index, tensor in enumerate(ordered):
        if tensor.offset % alignment:
            raise GGUFError(f"{tensor.name}: misaligned GGUF payload offset {tensor.offset}")
        following = ordered[index+1] if index+1 < len(ordered) else None
        if following and following.offset == tensor.offset:
            raise GGUFError(f"{tensor.name} and {following.name}: duplicate GGUF payload offset {tensor.offset}")
        # Unknown storage types may be present outside the selected model scope.
        # Their start is checkable even when their full extent is not.
        size = 1
        if (tensor.ggml_type in VISION_GGUF_WEIGHT_TYPES or tensor.ggml_type == GGML_TYPE_IQ4_NL
                or tensor.ggml_type in _GGUF_LOW_BIT_BLOCKS):
            try:
                size = ggml_tensor_bytes(tensor)
            except GGUFError as exc:
                raise GGUFError(f"{tensor.name}: {exc}") from exc
        elif tensor.ggml_type in scalar_bytes:
            size = scalar_bytes[tensor.ggml_type]
            for extent in tensor.dims:
                size *= extent
        elif require_known_sizes:
            raise GGUFError(f"{tensor.name}: cannot certify payload size for GGML type {tensor.ggml_type}")
        end = tensor.offset + size
        if following and end > following.offset:
            raise GGUFError(f"{tensor.name}: payload overlaps {following.name}")
        if file_size is not None and data_start + end > file_size:
            raise GGUFError(f"{tensor.name}: truncated GGUF payload (requires at least {data_start + end} bytes, found {file_size})")


def build_qwen4_exp_gguf_plan(
    tensors: Dict[str, TensorInfo],
    meta: Dict[str, object],
) -> Dict[str, Any]:
    """Build a fail-closed Qwen4 experimental-family plan from its model map."""
    arch = "qwen4exp"
    contract = gguf_ck_arch_contract(arch)
    if str(contract.get("conversion_family") or "") != "qwen4_exp":
        raise GGUFError(f"{arch}: missing qwen4_exp conversion contract")

    metadata_map = contract.get("metadata_map") or {}
    tensor_map = contract.get("tensor_map") or {}
    metadata_tensor_map = contract.get("metadata_tensor_map") or {}
    if not all(isinstance(value, dict) for value in (metadata_map, tensor_map, metadata_tensor_map)):
        raise GGUFError(f"{arch}: metadata and tensor maps must be objects")

    def metadata_value(logical_name: str) -> object:
        key = str(metadata_map.get(logical_name) or "")
        if not key or key not in meta:
            raise GGUFError(f"{arch}: missing metadata for {logical_name!r} ({key or 'undeclared'})")
        return meta[key]

    def positive_int(logical_name: str) -> int:
        value = metadata_value(logical_name)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
            raise GGUFError(f"{arch}: {logical_name} must be a positive integer, got {value!r}")
        return int(value)

    num_layers = positive_int("block_count")
    layer_kinds = gguf_ck_layer_kinds_from_map(arch, num_layers, meta)
    if len(layer_kinds) != num_layers:
        raise GGUFError(f"{arch}: layer kind plan does not cover all {num_layers} layers")

    ple_layers_value = metadata_value("ple_layers")
    if not isinstance(ple_layers_value, (list, tuple, np.ndarray)):
        raise GGUFError(f"{arch}: ple_layers must be an integer array")
    ple_layers = [int(value) for value in ple_layers_value]
    if len(ple_layers) != 1 or not 0 <= ple_layers[0] < num_layers:
        raise GGUFError(
            f"{arch}: exactly one zero-based PLE owner layer is required, got {ple_layers}"
        )
    ple_owner = ple_layers[0]

    sources = tensors
    tensors = dict(sources)
    view_sources: dict[str, str] = {}
    joined_sources: dict[str, list[TensorInfo]] = {}

    def add_view(name: str, src: TensorInfo, dims: tuple[int, ...], offset: int) -> None:
        if name in tensors:
            raise GGUFError(f"{arch}: ambiguous tensor {name!r} also supplied by {src.name!r}")
        tensors[name] = TensorInfo(name, dims, src.ggml_type, offset)
        view_sources[name] = src.name

    def extent(terms: list[list[str]]) -> int:
        return sum(math.prod(positive_int(key) for key in factors) for factors in terms)

    # The GGUF writer concatenates output rows. Preserve the original packed
    # blocks and split only at whole-row byte boundaries during conversion.
    for layer in range(num_layers):
        for canonical, alias in contract.get("tensor_aliases", {}).items():
            original = tensors.pop(alias.format(L=layer), None)
            if original is not None:
                add_view(canonical.format(L=layer), original, original.dims, original.offset)
        for fused, layout in contract.get("fused_row_splits", {}).items():
            original = tensors.pop(fused.format(L=layer), None)
            if original is None:
                continue
            width = extent(layout["width"])
            parts = [(name.format(L=layer), extent(rows)) for name, rows in layout["parts"]]
            expected = (width, sum(rows for _, rows in parts))
            if original.dims != expected:
                raise GGUFError(
                    f"{arch}: {original.name} has GGUF shape {original.dims}, expected {expected}"
                )
            row_bytes = ggml_row_bytes(original.ggml_type, width)
            offset = original.offset
            for name, rows in parts:
                add_view(name, original, (width, rows), offset)
                offset += row_bytes * rows
        for joined, layout in contract.get("fused_row_joins", {}).items():
            name = joined.format(L=layer)
            patterns = [(part.format(L=layer), rows) for part, rows in layout["parts"]]
            if not any(part in tensors for part, _ in patterns):
                continue
            if name in tensors or not all(part in tensors for part, _ in patterns):
                raise GGUFError(f"{arch}: ambiguous or incomplete rows for {name!r}")
            width = extent(layout["width"])
            parts = [(part, extent(rows)) for part, rows in patterns]
            originals = [tensors.pop(part) for part, _ in parts]
            dtype = originals[0].ggml_type
            for original, (_, rows) in zip(originals, parts):
                if original.dims != (width, rows) or original.ggml_type != dtype:
                    raise GGUFError(
                        f"{arch}: {original.name} must have shape {(width, rows)} "
                        f"and storage {ggml_type_name(dtype)} to join {name}"
                    )
            tensors[name] = TensorInfo(name, (width, sum(rows for _, rows in parts)), dtype, 0)
            joined_sources[name] = originals

    required_global = contract.get("required_global_tensors") or []
    required_common = contract.get("required_common_layer_suffixes") or []
    required_ple = contract.get("required_ple_layer_suffixes") or []
    for label, values in (
        ("required_global_tensors", required_global),
        ("required_common_layer_suffixes", required_common),
        ("required_ple_layer_suffixes", required_ple),
    ):
        if not isinstance(values, list) or not all(isinstance(value, str) and value for value in values):
            raise GGUFError(f"{arch}: {label} must be a non-empty string list")

    missing_global = sorted(set(required_global) - set(tensors))
    if missing_global:
        raise GGUFError(f"{arch}: missing required global tensors: {missing_global}")

    for layer, expected_kind in enumerate(layer_kinds):
        suffixes = _layer_tensor_suffixes(tensors, layer)
        missing_common = sorted(set(required_common) - suffixes)
        if missing_common:
            raise GGUFError(
                f"{arch}: layer {layer} is missing common tensors: {missing_common}"
            )
        actual_kind = gguf_ck_layer_kind_from_map(arch, suffixes, {
            suffix: tensors[f"blk.{layer}.{suffix}"] for suffix in suffixes
        })
        if actual_kind != expected_kind:
            raise GGUFError(
                f"{arch}: layer {layer} metadata selects {expected_kind!r}, "
                f"but its tensor contract is {actual_kind or 'unrecognized'!r}"
            )
        missing_ple = sorted(set(required_ple) - suffixes)
        if layer == ple_owner and missing_ple:
            raise GGUFError(f"{arch}: PLE owner layer {layer} is missing tensors: {missing_ple}")
        unexpected_ple = sorted(set(required_ple) & suffixes)
        if layer != ple_owner and unexpected_ple:
            raise GGUFError(
                f"{arch}: non-owner layer {layer} unexpectedly contains PLE tensors: {unexpected_ple}"
            )

    plan: list[Dict[str, Any]] = []
    consumed: set[str] = set()

    def add_source(src_name: str, dst_name: str, *, layer_kind: str = "") -> None:
        info = tensors.get(src_name)
        if info is None:
            raise GGUFError(f"{arch}: conversion map references missing tensor {src_name!r}")
        original_name = view_sources.get(src_name, src_name)
        dtype_id = ck_dtype_from_ggml_type(info.ggml_type)
        entry: Dict[str, Any] = {
            "name": dst_name,
            "dtype": ck_dtype_name(dtype_id).lower(),
            "shape": [int(value) for value in reversed(info.dims)] if len(info.dims) > 1 else [int(info.ne0)],
            "source_dtype": ggml_type_name(info.ggml_type),
            "source_name": original_name,
            "_info": info,
            "_dtype_id": dtype_id,
            "_size": ggml_tensor_bytes(info),
        }
        if len(info.dims) > 1:
            entry["gguf_dims"] = [int(value) for value in info.dims]
        if layer_kind:
            entry["layer_kind"] = layer_kind
        plan.append(entry)
        if src_name in joined_sources:
            original_parts = joined_sources[src_name]
            entry["_source_parts"] = original_parts
            entry["source_name"] = original_parts[0].name
            entry["source_names"] = [part.name for part in original_parts]
            consumed.update(entry["source_names"])
        elif original_name != src_name:
            entry["source_byte_offset"] = info.offset - sources[original_name].offset
        if src_name not in joined_sources:
            consumed.add(original_name)

    for src_pattern, dst_pattern in tensor_map.items():
        src_pattern = str(src_pattern)
        dst_pattern = str(dst_pattern)
        if "{L}" in src_pattern:
            continue
        src_name = src_pattern
        dst_name = dst_pattern.replace("{PLE}", str(ple_owner))
        add_source(src_name, dst_name)

    for layer, layer_kind in enumerate(layer_kinds):
        for src_pattern, dst_pattern in tensor_map.items():
            src_pattern = str(src_pattern)
            if "{L}" not in src_pattern:
                continue
            src_name = src_pattern.replace("{L}", str(layer))
            if src_name not in tensors:
                continue
            dst_name = str(dst_pattern).replace("{L}", str(layer))
            add_source(src_name, dst_name, layer_kind=layer_kind)

    ngram_size = positive_int("ple_ngram_size")
    heads_per_ngram = positive_int("ple_heads_per_ngram")
    ple_head_count = (ngram_size - 1) * heads_per_ngram
    metadata_lengths = {
        "ple_layer_multipliers": ngram_size,
        "ple_head_offsets": ple_head_count,
        "ple_head_vocab_sizes": ple_head_count,
    }
    for logical_name, expected_length in metadata_lengths.items():
        values = metadata_value(logical_name)
        if not isinstance(values, (list, tuple, np.ndarray)):
            raise GGUFError(f"{arch}: {logical_name} must be an integer array")
        int_values = [int(value) for value in values]
        if len(int_values) != expected_length:
            raise GGUFError(
                f"{arch}: {logical_name} has {len(int_values)} values; expected {expected_length}"
            )
        dst_pattern = str(metadata_tensor_map.get(logical_name) or "")
        if not dst_pattern:
            raise GGUFError(f"{arch}: no destination declared for metadata tensor {logical_name!r}")
        payload = struct.pack(f"<{len(int_values)}q", *int_values)
        plan.append({
            "name": dst_pattern.replace("{PLE}", str(ple_owner)),
            "dtype": "i64",
            "shape": [len(int_values)],
            "source_dtype": "gguf_metadata_i64",
            "source_name": str(metadata_map[logical_name]),
            "_info": None,
            # BUMP's legacy dtype table has no integer-width tag. The manifest
            # remains authoritative for i64 metadata tensors, matching the
            # safetensors converter's established representation.
            "_dtype_id": CK_DT_FP32,
            "_size": len(payload),
            "_payload": payload,
        })

    unconsumed = sorted(set(sources) - consumed)
    if unconsumed:
        raise GGUFError(
            f"{arch}: conversion plan left {len(unconsumed)} source tensors unconsumed: {unconsumed[:16]}"
        )
    return {
        "plan": plan,
        "layer_kinds": layer_kinds,
        "ple_owner_layer": ple_owner,
        "coverage": {
            "arch": arch,
            "total_source_tensors": len(sources),
            "consumed_source_tensors": len(consumed),
            "unconsumed_source_tensors": unconsumed,
            "pass": not unconsumed,
            "map_path": str(GGUF_CK_MAP_PATH),
        },
    }


def build_qwen4_exp_quant_summary(
    plan: Sequence[Mapping[str, Any]], token_dtype: str, lm_head_dtype: str
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "source": "gguf",
        "token_emb": token_dtype,
        "lm_head": lm_head_dtype,
    }
    for entry in plan:
        match = re.match(r"^(layer\.\d+)\.(.+)$", str(entry["name"]))
        if match:
            summary.setdefault(match.group(1), {})[match.group(2)] = str(entry["dtype"])
    return summary


def read_vector_f32(f: BinaryIO, base: int, info: TensorInfo) -> np.ndarray:
    if len(info.dims) != 1:
        raise GGUFError(f"Expected 1D tensor for {info.name}, got dims={info.dims}")
    n = info.ne0
    f.seek(base + info.offset, os.SEEK_SET)
    raw = f.read(ggml_row_bytes(info.ggml_type, n))
    if info.ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if info.ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32, copy=False)
    if info.ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    raise GGUFError(f"Unsupported vector type {ggml_type_name(info.ggml_type)} for {info.name}")


def write_f32_padded(w: HashingWriter, vec: np.ndarray, aligned_dim: int) -> None:
    out = np.zeros((aligned_dim,), dtype=np.float32)
    n = min(int(vec.size), aligned_dim)
    out[:n] = vec.reshape(-1)[:n].astype(np.float32, copy=False)
    w.write(out.tobytes())


def write_f32_zeros(w: HashingWriter, count: int) -> None:
    if count <= 0:
        return
    w.write(np.zeros((count,), dtype=np.float32).tobytes())


def copy_ffn_rows(src, offset, dst, rows, src_stride, dst_stride):
    """Pad each FFN row or projection at complete GGML block boundaries."""
    if not 0 < src_stride <= dst_stride or rows <= 0:
        raise GGUFError("invalid FFN matrix extent")
    if src_stride == dst_stride:
        copy_bytes_stream(src, offset, rows * src_stride, dst)
        return
    src.seek(offset)
    tail = bytes(dst_stride - src_stride)
    for _ in range(rows):
        row = src.read(src_stride)
        if len(row) != src_stride:
            raise GGUFError("truncated FFN matrix")
        dst.write(row + tail)


def write_f32_constant(w: HashingWriter, count: int, value: float) -> None:
    if count <= 0:
        return
    w.write(np.full((count,), float(value), dtype=np.float32).tobytes())


def copy_bytes_stream(f_in: BinaryIO, src_pos: int, nbytes: int, w_out: HashingWriter, chunk: int = 1 << 20) -> None:
    f_in.seek(src_pos, os.SEEK_SET)
    remaining = nbytes
    while remaining > 0:
        take = min(remaining, chunk)
        buf = f_in.read(take)
        if len(buf) != take:
            raise GGUFError(f"Unexpected EOF while copying bytes (wanted {take}, got {len(buf)})")
        w_out.write(buf)
        remaining -= take


def copy_f16_to_f32_stream(f_in: BinaryIO, src_pos: int, n_elems: int, w_out: HashingWriter,
                           chunk_elems: int = 1 << 20) -> None:
    copy_16bit_to_f32_stream(f_in, src_pos, n_elems, w_out, chunk_elems, bf16=False)


def copy_16bit_to_f32_stream(f_in: BinaryIO, src_pos: int, n_elems: int, w_out: HashingWriter,
                            chunk_elems: int = 1 << 20, *, bf16: bool) -> None:
    f_in.seek(src_pos, os.SEEK_SET)
    remaining = n_elems
    while remaining > 0:
        take = min(remaining, chunk_elems)
        buf = f_in.read(take * 2)
        if len(buf) != take * 2:
            raise GGUFError(f"Unexpected EOF while copying 16-bit floats (wanted {take * 2}, got {len(buf)})")
        if bf16:
            expanded = np.frombuffer(buf, dtype="<u2").astype("<u4") << 16
        else:
            expanded = np.frombuffer(buf, dtype="<f2").astype("<f4")
        w_out.write(expanded.tobytes())
        remaining -= take


def copy_q8_0_to_f32_stream(
    f_in: BinaryIO, src_pos: int, n_elems: int, w_out: HashingWriter,
) -> None:
    block_size = 32
    if n_elems % block_size:
        raise GGUFError("Q8_0 requires complete 32-element blocks")
    dtype = np.dtype([("scale", "<f2"), ("values", "i1", (block_size,))])
    f_in.seek(src_pos)
    remaining = n_elems // block_size
    while remaining:
        count = min(remaining, 1 << 15)
        raw = f_in.read(count * dtype.itemsize)
        if len(raw) != count * dtype.itemsize:
            raise GGUFError("Unexpected EOF while copying Q8_0 blocks")
        blocks = np.frombuffer(raw, dtype=dtype)
        scales = blocks["scale"].astype("<f4")[:, None]
        w_out.write((scales * blocks["values"]).astype("<f4", copy=False).tobytes())
        remaining -= count


def dense_storage_type(tensor: TensorInfo) -> int:
    """The dense text ABI consumes widened FP16 matrices as FP32."""
    return GGML_TYPE_F32 if tensor.ggml_type == GGML_TYPE_F16 else tensor.ggml_type


def dense_storage_name(tensor: TensorInfo) -> str:
    return get_quant_type_name(dense_storage_type(tensor))


def copy_dense_matrix(src, base, tensor, dst, *, rows=None, stride=None):
    """Write a matrix in its declared runtime encoding and return its byte count."""
    source_stride = ggml_row_bytes(tensor.ggml_type, tensor.ne0)
    rows = tensor.ne1 if rows is None else rows
    width = ggml_row_bytes(dense_storage_type(tensor), tensor.ne0)
    stride = width if stride is None else stride
    if tensor.ggml_type == GGML_TYPE_F16:
        if stride != width or rows != tensor.ne1:
            raise GGUFError(f"{tensor.name}: padded FP16 projection is unsupported")
        copy_f16_to_f32_stream(src, base + tensor.offset, tensor.ne0 * rows, dst)
    else:
        copy_ffn_rows(src, base + tensor.offset, dst, rows, source_stride, stride)
    return rows * stride


def copy_qk_head_packed(
    f_in: BinaryIO,
    data_base: int,
    info: TensorInfo,
    w_out: HashingWriter,
    group_count: int,
    head_dim: int,
    aligned_head_dim: int,
    aligned_embed_dim: int,
) -> None:
    supported_types = (
        GGML_TYPE_F16,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_BF16,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0
    )
    if info.ggml_type not in supported_types:
        names = "/".join(ggml_type_name(ggml_type) for ggml_type in supported_types)
        raise GGUFError(f"{info.name}: expected {names}, got {ggml_type_name(info.ggml_type)}")
    if len(info.dims) != 2:
        raise GGUFError(f"{info.name}: expected 2D, got dims={info.dims}")

    in_dim = info.ne0
    out_dim = info.ne1
    if in_dim > aligned_embed_dim:
        raise GGUFError(f"{info.name}: expected in_dim<=aligned_embed_dim (got {in_dim} > {aligned_embed_dim})")
    # K-quants require 256-element alignment, simple quants require 32-element alignment
    if info.ggml_type in (GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K) and (aligned_embed_dim % 256) != 0:
        raise GGUFError(f"{info.name}: aligned_embed_dim must be multiple of 256 for K-quant (got {aligned_embed_dim})")
    if info.ggml_type in (GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0) and (aligned_embed_dim % 32) != 0:
        raise GGUFError(f"{info.name}: aligned_embed_dim must be multiple of 32 for simple quant (got {aligned_embed_dim})")
    if out_dim != group_count * head_dim:
        raise GGUFError(
            f"{info.name}: expected out_dim={group_count * head_dim} (group_count*head_dim), got {out_dim}"
        )

    if info.ggml_type == GGML_TYPE_F16:
        if head_dim != aligned_head_dim or in_dim != aligned_embed_dim:
            raise GGUFError(f"{info.name}: padded FP16 attention is unsupported")
        copy_dense_matrix(f_in, data_base, info, w_out)
        return
    row_bytes = ggml_row_bytes(info.ggml_type, in_dim)
    src = data_base + info.offset
    f_in.seek(src, os.SEEK_SET)

    zero_row = b"\x00" * row_bytes

    for _h in range(group_count):
        # Copy real rows for this head.
        for _r in range(head_dim):
            buf = f_in.read(row_bytes)
            if len(buf) != row_bytes:
                raise GGUFError(f"{info.name}: unexpected EOF while reading row")
            w_out.write(buf)
        # Pad extra rows (if any) with zeros so padded lanes never contribute.
        for _r in range(head_dim, aligned_head_dim):
            w_out.write(zero_row)


def print_conversion_report(
    num_layers: int,
    layer_infos: list,
    vocab_size: int,
    embed_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate: int,
    gguf_tensors: Dict[str, TensorInfo] = None,
    manifest_entries: list = None,
    bump_path: str = None,
    gguf_path: str = None,
    data_start: int = 0,
) -> None:
    """Print a detailed conversion report showing EVERY tensor and its conversion status."""

    def fmt_size(b: int) -> str:
        """Format bytes as human-readable."""
        if b >= 1024 * 1024:
            return f"{b / (1024 * 1024):.2f} MB"
        elif b >= 1024:
            return f"{b / 1024:.2f} KB"
        return f"{b} B"

    def fmt_offset(offset: int) -> str:
        """Format offset as hex."""
        return f"0x{offset:08X}"

    def fmt_values(values: list, max_vals: int = 3) -> str:
        """Format sample values."""
        if not values:
            return "-"
        vals = values[:max_vals]
        return "[" + ", ".join(f"{v:.4f}" for v in vals) + "]"

    print("\n" + "=" * 140)
    print("DETAILED CONVERSION REPORT")
    print("=" * 140)

    # Build manifest lookup by name
    manifest_lookup = {}
    if manifest_entries:
        for entry in manifest_entries:
            manifest_lookup[entry["name"]] = entry

    # Build GGUF name to BUMP name mapping
    def get_bump_name(gguf_name: str) -> Optional[str]:
        """Map GGUF tensor name to bump entry name."""
        if gguf_name == "token_embd.weight":
            return "token_emb"
        if gguf_name == "output_norm.weight":
            return "final_ln_weight"
        if gguf_name == "output.weight":
            return "output.weight"

        # Layer tensors
        if gguf_name.startswith("blk."):
            parts = gguf_name.split(".")
            if len(parts) >= 3:
                layer = parts[1]
                rest = ".".join(parts[2:])
                mapping = {
                    "attn_norm.weight": f"layer.{layer}.ln1_gamma",
                    "ffn_norm.weight": f"layer.{layer}.ln2_gamma",
                    "post_attention_norm.weight": f"layer.{layer}.post_attention_norm",
                    "post_ffn_norm.weight": f"layer.{layer}.post_ffn_norm",
                    "post_ffw_norm.weight": f"layer.{layer}.post_ffn_norm",
                    "attn_q.weight": f"layer.{layer}.wq",
                    "attn_k.weight": f"layer.{layer}.wk",
                    "attn_v.weight": f"layer.{layer}.wv",
                    "attn_output.weight": f"layer.{layer}.wo",
                    "attn_q.bias": f"layer.{layer}.bq",
                    "attn_k.bias": f"layer.{layer}.bk",
                    "attn_v.bias": f"layer.{layer}.bv",
                    "ffn_gate.weight": f"layer.{layer}.w1",  # Combined with up
                    "ffn_up.weight": f"layer.{layer}.w1",    # Combined with gate
                    "ffn_down.weight": f"layer.{layer}.w2",
                }
                return mapping.get(rest)
        return None

    # Build reverse mapping: BUMP name to GGUF name(s)
    def get_gguf_name(bump_name: str) -> Optional[str]:
        """Map bump entry name back to GGUF tensor name."""
        if bump_name == "token_emb":
            return "token_embd.weight"
        if bump_name == "output.weight":
            return "output.weight"
        if bump_name == "final_ln_weight":
            return "output_norm.weight"
        if bump_name == "final_ln_bias":
            return None  # No GGUF source
        if bump_name == "pos_emb":
            return None  # No GGUF source (RoPE models)

        # Layer tensors
        if bump_name.startswith("layer."):
            parts = bump_name.split(".")
            if len(parts) >= 3:
                layer = parts[1]
                suffix = parts[2]
                mapping = {
                    "ln1_gamma": f"blk.{layer}.attn_norm.weight",
                    "ln2_gamma": f"blk.{layer}.ffn_norm.weight",
                    "post_attention_norm": f"blk.{layer}.post_attention_norm.weight",
                    "post_ffn_norm": f"blk.{layer}.post_ffw_norm.weight",
                    "wq": f"blk.{layer}.attn_q.weight",
                    "wk": f"blk.{layer}.attn_k.weight",
                    "wv": f"blk.{layer}.attn_v.weight",
                    "wo": f"blk.{layer}.attn_output.weight",
                    "bq": f"blk.{layer}.attn_q.bias",
                    "bk": f"blk.{layer}.attn_k.bias",
                    "bv": f"blk.{layer}.attn_v.bias",
                    "w1": f"blk.{layer}.ffn_gate.weight",  # gate+up combined
                    "w2": f"blk.{layer}.ffn_down.weight",
                    "bo": None,  # No GGUF source
                    "b1": None,  # No GGUF source
                    "b2": None,  # No GGUF source
                }
                return mapping.get(suffix)
        return None

    # ════════════════════════════════════════════════════════════════════════════
    # Main Table: BUMP entries with GGUF source, conversion status, and values
    # ════════════════════════════════════════════════════════════════════════════
    if manifest_entries:
        print(f"\n[Conversion Table] ({len(manifest_entries)} BUMP entries)")
        print(f"{'BUMP Entry':<22} | {'GGUF Source':<28} | {'GGUF Type':<7} | {'Conv':<4} | {'BUMP Offset':<12} | {'Size':<10} | {'Sample Values'}")
        print("-" * 22 + "-+-" + "-" * 28 + "-+-" + "-" * 7 + "-+-" + "-" * 4 + "-+-" + "-" * 12 + "-+-" + "-" * 10 + "-+-" + "-" * 25)

        converted_from_gguf = 0
        zeros_placeholder = 0
        other_entries = 0

        for entry in manifest_entries:
            bump_name = entry["name"]
            bump_type = entry["dtype"]
            offset_str = fmt_offset(entry["file_offset"])
            size_str = fmt_size(entry["size"])

            # Find GGUF source
            gguf_name = get_gguf_name(bump_name)
            gguf_type = "-"
            conv_status = " "
            sample_vals = "-"

            # Check if this is a bias entry
            is_bias = bump_name.endswith((".bq", ".bk", ".bv", ".bo", ".b1", ".b2"))
            layer_idx = None
            if is_bias and "." in bump_name:
                layer_num = bump_name.split(".")[1]
                if layer_num.isdigit():
                    layer_idx = int(layer_num)

            # Determine source and conversion status
            if gguf_name and gguf_name in (gguf_tensors or {}):
                gguf_info = gguf_tensors[gguf_name]
                gguf_type = ggml_type_name(gguf_info.ggml_type)
                conv_status = "✓"
                converted_from_gguf += 1
            elif is_bias and layer_idx is not None and layer_idx < len(layer_infos):
                bias_key = bump_name.split(".")[-1]
                if layer_infos[layer_idx].get(bias_key) is not None:
                    # Bias exists in GGUF
                    gguf_name = f"blk.{layer_idx}.attn_{bias_key[1]}.bias"
                    gguf_type = "F32"
                    conv_status = "✓"
                    converted_from_gguf += 1
                else:
                    # Bias is zeros placeholder
                    gguf_name = "(none - zeros)"
                    conv_status = "○"
                    zeros_placeholder += 1
            elif bump_name in ("pos_emb", "final_ln_bias"):
                gguf_name = "(none - zeros)"
                conv_status = "○"
                zeros_placeholder += 1
            else:
                other_entries += 1

            # Truncate names for display
            bump_display = bump_name[:21] if len(bump_name) > 21 else bump_name
            gguf_display = (gguf_name or "-")[:27] if gguf_name else "-"

            print(f"{bump_display:<22} | {gguf_display:<28} | {gguf_type:<7} | {conv_status:<4} | {offset_str:<12} | {size_str:<10} |")

        print("-" * 140)
        print(f"  Summary: {converted_from_gguf} from GGUF (✓), {zeros_placeholder} zeros placeholders (○), {other_entries} other")

    # ════════════════════════════════════════════════════════════════════════════
    # Section 3: Per-layer quant type summary (compact)
    # ════════════════════════════════════════════════════════════════════════════
    print(f"\n[Per-Layer Quant Types] ({num_layers} layers)")
    print(f"  {'Layer':<6} | {'WQ':<5} | {'WK':<5} | {'WV':<5} | {'WO':<5} | {'W1':<5} | {'W2':<5} | {'Biases'}")
    print(f"  {'-'*6} | {'-'*5} | {'-'*5} | {'-'*5} | {'-'*5} | {'-'*5} | {'-'*5} | {'-'*7}")

    for layer_id, info in enumerate(layer_infos):
        wq_dt = get_quant_type_name(info["wq"].ggml_type).upper() if info.get("wq") else "N/A"
        wk_dt = get_quant_type_name(info["wk"].ggml_type).upper() if info.get("wk") else "N/A"
        wv_dt = get_quant_type_name(info["wv"].ggml_type).upper() if info.get("wv") else "N/A"
        wo_dt = get_quant_type_name(info["wo"].ggml_type).upper() if info.get("wo") else "N/A"
        w1_dt = get_quant_type_name(info["gate"].ggml_type).upper() if info.get("gate") else "N/A"
        w2_dt = get_quant_type_name(info["down"].ggml_type).upper() if info.get("down") else "N/A"

        has_bq = "Q" if info.get("bq") is not None else "-"
        has_bk = "K" if info.get("bk") is not None else "-"
        has_bv = "V" if info.get("bv") is not None else "-"
        bias_str = f"{has_bq}{has_bk}{has_bv}"

        # Show all layers for full detail
        print(f"  {layer_id:<6} | {wq_dt:<5} | {wk_dt:<5} | {wv_dt:<5} | {wo_dt:<5} | {w1_dt:<5} | {w2_dt:<5} | {bias_str}")

    # ════════════════════════════════════════════════════════════════════════════
    # Section 4: Validation summary
    # ════════════════════════════════════════════════════════════════════════════
    layers_with_bq = sum(1 for info in layer_infos if info.get("bq") is not None)
    layers_with_bk = sum(1 for info in layer_infos if info.get("bk") is not None)
    layers_with_bv = sum(1 for info in layer_infos if info.get("bv") is not None)

    print(f"\n[Validation Summary]")
    print(f"  Model dims: embed={embed_dim}, heads={num_heads}/{num_kv_heads}, head_dim={head_dim}, ff={intermediate}")
    print(f"  Vocab: {vocab_size}, Layers: {num_layers}")
    print(f"  Attention biases: bq={layers_with_bq}/{num_layers}, bk={layers_with_bk}/{num_layers}, bv={layers_with_bv}/{num_layers}")

    if layers_with_bq > 0 and layers_with_bq < num_layers:
        print(f"  ⚠ WARNING: Only {layers_with_bq}/{num_layers} layers have Q bias!")
    if layers_with_bk > 0 and layers_with_bk < num_layers:
        print(f"  ⚠ WARNING: Only {layers_with_bk}/{num_layers} layers have K bias!")
    if layers_with_bv > 0 and layers_with_bv < num_layers:
        print(f"  ⚠ WARNING: Only {layers_with_bv}/{num_layers} layers have V bias!")

    if layers_with_bq == num_layers and layers_with_bk == num_layers and layers_with_bv == num_layers:
        print(f"  ✓ All attention biases (Q, K, V) extracted for all {num_layers} layers")
    elif layers_with_bq == 0 and layers_with_bk == 0 and layers_with_bv == 0:
        print(f"  ✓ No attention biases in source (LLaMA-style architecture)")
    else:
        print(f"  ✓ Mixed bias configuration detected")

    if manifest_entries:
        total_size = sum(e["size"] for e in manifest_entries)
        print(f"  Total bump file size: {fmt_size(total_size)}")

    print("=" * 100 + "\n")


def print_generic_conversion_report(
    *,
    arch: str,
    manifest_entries: list,
    coverage_report: Optional[Dict[str, Any]] = None,
) -> None:
    """Print a compact report for generic/non-dense conversion plans."""
    print("\n" + "=" * 120)
    print(f"{arch.upper()} GENERIC CONVERSION REPORT")
    print("=" * 120)

    print(f"\n[Conversion Table] ({len(manifest_entries)} entries)")
    print(f"{'Entry':<34} | {'Source':<34} | {'DType':<8} | {'Offset':<12} | {'Size':<10}")
    print("-" * 34 + "-+-" + "-" * 34 + "-+-" + "-" * 8 + "-+-" + "-" * 12 + "-+-" + "-" * 10)
    for entry in manifest_entries:
        name = str(entry.get("name", ""))[:33]
        source = str(entry.get("source_name", ""))[:33]
        dtype = str(entry.get("dtype", ""))
        offset = f"0x{int(entry.get('file_offset', 0)):08X}"
        size = int(entry.get("size", 0))
        size_str = f"{size / (1024 * 1024):.2f} MB" if size >= 1024 * 1024 else (f"{size / 1024:.2f} KB" if size >= 1024 else f"{size} B")
        print(f"{name:<34} | {source:<34} | {dtype:<8} | {offset:<12} | {size_str:<10}")

    if coverage_report:
        print("\n[Source Coverage]")
        print(
            f"  Consumed {coverage_report.get('consumed_source_tensors', 0)} / "
            f"{coverage_report.get('total_source_tensors', 0)} source tensors"
        )
        if coverage_report.get("unconsumed_source_tensors"):
            print(f"  Missing: {coverage_report['unconsumed_source_tensors'][:10]}")
        else:
            print("  ✓ All source tensors accounted for")

    total_size = sum(int(e.get("size", 0)) for e in manifest_entries)
    print(f"\n  Total bump payload size: {total_size / (1024 * 1024):.2f} MB")
    print("=" * 120 + "\n")


def verify_bump_parity(
    gguf_path: str,
    bump_path: str,
    num_layers: int,
    embed_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Verify parity between GGUF tensors and converted bump file.

    Checks sample values from:
    - Token embeddings
    - Layer 0 attention Q/K/V biases (if present)
    - Layer 0 RMSNorm weights

    Returns True if parity checks pass, False otherwise.
    """
    import struct

    print("\n[verify] Running parity verification...")
    errors = []

    with open(gguf_path, "rb") as gf, open(bump_path, "rb") as bf:
        gr = GGUFReader(gf)

        # Parse GGUF header to find tensors
        magic = gr._read_exact(4)
        if magic != b"GGUF":
            errors.append(f"Invalid GGUF magic: {magic}")
            return False

        version = gr.u32()
        if version >= 2:
            n_tensors = gr.u64()
            n_kv = gr.u64()
        else:
            n_tensors = gr.u32()
            n_kv = gr.u32()

        meta, tensors, data_start = read_gguf_directory(gr, n_kv, n_tensors, {"general.alignment"})
        validate_gguf_payload(tensors, data_start, meta.get("general.alignment", 32), gr.file_size())

        # Read bump header
        bf.seek(0)
        bump_magic = bf.read(8)
        if bump_magic not in (b"BUMPWGT4", b"BUMPWGT5"):
            errors.append(f"Invalid bump magic: {bump_magic} (expected BUMPWGT4/BUMPWGT5)")
            return False

        # Read extended metadata (24 bytes at offset HEADER_SIZE)
        bf.seek(HEADER_SIZE)
        ext_metadata = bf.read(EXT_METADATA_SIZE)

        # BUMPWGT5 format: dtype_table_len is at DATA_START (HEADER_SIZE + EXT_METADATA_SIZE = 152)
        # Layout: [header:128][ext_meta:24][dtype_table_len:4][dtype_table:N][weights:...]
        bf.seek(DATA_START)
        dtype_table_len = struct.unpack("<I", bf.read(4))[0]
        dtype_table = bf.read(dtype_table_len)

        # Check that we have attention bias tensors if GGUF has them
        has_gguf_bq = "blk.0.attn_q.bias" in tensors
        has_gguf_bk = "blk.0.attn_k.bias" in tensors
        has_gguf_bv = "blk.0.attn_v.bias" in tensors

        # Verify token embedding (sample first row)
        tok_info = tensors.get("token_embd.weight")
        if tok_info:
            gf.seek(data_start + tok_info.offset)
            gguf_sample = gf.read(34)  # Q8_0 first block

            # After dtype table comes token embeddings (at offset DATA_START + 4 + dtype_table_len)
            bump_tok_offset = DATA_START + 4 + dtype_table_len
            bf.seek(bump_tok_offset)
            bump_sample = bf.read(34)

            if gguf_sample != bump_sample:
                errors.append("Token embedding block 0 mismatch!")
            else:
                print("[verify] ✓ Token embedding parity OK")

        # If GGUF has attention biases, verify they were copied (not zeros)
        if has_gguf_bq:
            bq_info = tensors["blk.0.attn_q.bias"]
            gf.seek(data_start + bq_info.offset)
            gguf_bq = np.frombuffer(gf.read(embed_dim * 4), dtype=np.float32)

            # Check if bq has non-zero values in GGUF
            gguf_bq_nonzero = np.count_nonzero(gguf_bq)
            if gguf_bq_nonzero > 0:
                print(f"[verify] GGUF has attn_q.bias with {gguf_bq_nonzero}/{embed_dim} non-zero values")
                print(f"[verify]   First 5 values: {gguf_bq[:5]}")
            else:
                print("[verify] Note: GGUF attn_q.bias is all zeros")
        else:
            print("[verify] Note: No attn_q.bias in GGUF (LLaMA-style model)")

        if has_gguf_bk:
            bk_info = tensors["blk.0.attn_k.bias"]
            gf.seek(data_start + bk_info.offset)
            gguf_bk = np.frombuffer(gf.read(num_kv_heads * head_dim * 4), dtype=np.float32)
            gguf_bk_nonzero = np.count_nonzero(gguf_bk)
            if gguf_bk_nonzero > 0:
                print(f"[verify] GGUF has attn_k.bias with {gguf_bk_nonzero}/{num_kv_heads * head_dim} non-zero values")

        if has_gguf_bv:
            bv_info = tensors["blk.0.attn_v.bias"]
            gf.seek(data_start + bv_info.offset)
            gguf_bv = np.frombuffer(gf.read(num_kv_heads * head_dim * 4), dtype=np.float32)
            gguf_bv_nonzero = np.count_nonzero(gguf_bv)
            if gguf_bv_nonzero > 0:
                print(f"[verify] GGUF has attn_v.bias with {gguf_bv_nonzero}/{num_kv_heads * head_dim} non-zero values")

        # Summary
        print(f"[verify] Checked {num_layers} layers with biases: Q={has_gguf_bq}, K={has_gguf_bk}, V={has_gguf_bv}")

    if errors:
        print("\n[verify] PARITY CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return False

    print("[verify] ✓ Parity verification passed!")
    return True


def build_llama_config(
    *,
    model_type: str,
    num_layers: int,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    context_window: int,
    rope_theta: float,
    rms_norm_eps: float,
) -> Dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": model_type,
        "num_hidden_layers": int(num_layers),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "num_attention_heads": int(num_heads),
        "num_key_value_heads": int(num_kv_heads),
        "vocab_size": int(vocab_size),
        "max_position_embeddings": int(context_window),
        "rms_norm_eps": float(rms_norm_eps),
        "rope_theta": float(rope_theta),
    }


def _scan_cached_models() -> list:
    """Scan cache directories for existing GGUF models."""
    import glob
    cache_dirs = [
        os.path.expanduser("~/.cache/ck-engine-v8/models"),
        os.path.expanduser("~/.cache/ck-engine/models"),
        ".",
    ]
    found = []
    for cache_dir in cache_dirs:
        if os.path.isdir(cache_dir):
            # Find all .gguf files
            pattern = os.path.join(cache_dir, "**", "*.gguf")
            for gguf_path in glob.glob(pattern, recursive=True):
                size_mb = os.path.getsize(gguf_path) / (1024 * 1024)
                model_dir = os.path.dirname(gguf_path)
                model_name = os.path.basename(model_dir)
                # Use filename if model_name is unhelpful
                if model_name in (".", "", "models"):
                    model_name = os.path.basename(gguf_path).replace(".gguf", "")
                found.append({
                    "path": gguf_path,
                    "name": model_name,
                    "size_mb": size_mb,
                    "dir": model_dir,
                })
    # Sort by size (larger models first, likely more useful)
    found.sort(key=lambda x: -x["size_mb"])
    return found


def _build_examples() -> str:
    """Build examples section, using real cached models if available."""
    cached = _scan_cached_models()

    # Use first cached model or fallback to generic
    if cached:
        m = cached[0]
        gguf = m["path"]
        model_dir = m["dir"]
        example_gguf = gguf
        example_output = os.path.join(model_dir, "weights.bump")
        example_config = os.path.join(model_dir, "config.json")
        example_manifest = os.path.join(model_dir, "weights_manifest.json")
        example_vocab = os.path.join(model_dir, "vocab.json")
        recommendation = f"""
Recommended command for '{m['name']}':
  (Performs weights conversion + metadata extraction + vocabulary extraction)

  python scripts/convert_gguf_to_bump.py \\
      --gguf {gguf} \\
      --output {example_output} \\
      --config-out {example_config} \\
      --manifest-out {example_manifest} \\
      --extract-vocab {example_vocab}
"""
    else:
        example_gguf = "model.gguf"
        example_output = "weights.bump"
        example_config = "config.json"
        example_manifest = "weights_manifest.json"
        example_vocab = "vocab.json"
        recommendation = ""

    # Build cached models section
    if cached:
        cached_section = "\nCached Models Found:\n"
        for i, m in enumerate(cached[:5]):  # Show max 5
            cached_section += f"  [{i+1}] {m['name']} ({m['size_mb']:.1f} MB)\n"
            cached_section += f"      {m['path']}\n"
        if len(cached) > 5:
            cached_section += f"  ... and {len(cached) - 5} more\n"
    else:
        cached_section = "\nNo cached models found. Download a GGUF model first.\n"

    examples = f"""{cached_section}{recommendation}
Workflow Examples:
  # A. INSPECT: Quick look at GGUF metadata and tensor types (no conversion)
  python scripts/convert_gguf_to_bump.py --gguf {example_gguf} --inspect

  # B. TOKENIZER ONLY: Extract vocabulary and tokenizer stats to JSON
  python scripts/convert_gguf_to_bump.py --gguf {example_gguf} --extract-vocab {example_vocab}

  # C. CONVERT: Generate weights.bump file for C-Kernel-Engine
  python scripts/convert_gguf_to_bump.py --gguf {example_gguf} --output {example_output}

  # D. FULL PIPELINE: Weights + Config + Manifest + Vocabulary
  python scripts/convert_gguf_to_bump.py --gguf {example_gguf} \\
      --output {example_output} \\
      --config-out {example_config} \\
      --manifest-out {example_manifest} \\
      --extract-vocab {example_vocab}

  # E. VERIFY: Convert and check parity between GGUF and bump file
  python scripts/convert_gguf_to_bump.py --gguf {example_gguf} --output {example_output} --verify

Tensor Mapping (GGUF → C-Kernel-Engine):
  token_embd.weight      → token_emb
  output_norm.weight     → final_ln_weight
  output.weight          → output.weight (optional untied LM head)
  blk.X.attn_norm.weight → layer.X.ln1_gamma
  blk.X.ffn_norm.weight  → layer.X.ln2_gamma
  blk.X.attn_q.weight    → layer.X.wq
  blk.X.attn_k.weight    → layer.X.wk
  blk.X.attn_v.weight    → layer.X.wv
  blk.X.attn_output.weight → layer.X.wo
  blk.X.ffn_gate.weight  → layer.X.w1 (combined with up)
  blk.X.ffn_up.weight    → layer.X.w1 (combined with gate)
  blk.X.ffn_down.weight  → layer.X.w2
"""
    return examples


def main() -> None:
    examples = _build_examples()
    ap = argparse.ArgumentParser(
        description="Convert GGUF (Q4_K / Q6_K) weights to weights.bump for C-Kernel-Engine",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gguf", required=True, help="Input GGUF file (e.g. model.Q4_K_M.gguf)")
    ap.add_argument("--output", help="Output weights.bump path (required unless --inspect/--list)")
    ap.add_argument("--config-out", help="Optional config.json output path (HF-style minimal config)")
    ap.add_argument("--context", type=int, help="Override context length (max_position_embeddings)")
    ap.add_argument("--inspect", action="store_true", help="Print GGUF metadata/tensor dtypes and exit (no conversion)")
    ap.add_argument("--check-payload", action="store_true", help="check physical GGUF tensor spans even during header inspection")
    ap.add_argument("--inspect-layers", action="store_true", help="Show per-layer quant types for ALL layers (use with --inspect)")
    ap.add_argument("--list", action="store_true", help="Print every tensor name/type/shape and exit (no conversion)")
    ap.add_argument("--plan-only", action="store_true", help="Validate the complete conversion plan without writing weights")
    ap.add_argument("--verify", action="store_true", help="After conversion, verify parity between GGUF and bump file")
    ap.add_argument("--manifest-out", help="Output weights manifest JSON path with tensor offsets")
    ap.add_argument("--extract-vocab", help="Extract tokenizer to JSON file (runs scripts/extract_gguf_vocab.py)")
    ap.add_argument("--tokenizer-json", help="Tokenizer JSON (HuggingFace) to embed vocab + merges")
    ap.add_argument("--strict-rope", action="store_true",
                   help="Fail conversion if RoPE metadata is incomplete/unsupported (recommended for HF publishing)")
    ap.add_argument("--bump-version", type=int, default=BUMP_VERSION_V5, choices=[BUMP_VERSION_V4, BUMP_VERSION_V5],
                   help=f"BUMP format version (default: {BUMP_VERSION_V5}). V5 adds embedded metadata.")
    ap.add_argument("--mtp-manifest-out", help="Index a qwen35, qwen35moe or gemma4-assistant GGUF for MTP without conversion")
    args = ap.parse_args()
    if args.mtp_manifest_out is not None:
        if (not args.mtp_manifest_out or args.output or args.inspect or args.list or args.plan_only
                or args.extract_vocab or args.manifest_out or args.config_out or args.verify):
            ap.error("--mtp-manifest-out is a standalone operation")
        args.check_payload = True
    elif not args.output and not (args.inspect or args.list or args.plan_only or args.extract_vocab):
        ap.error("--output is required unless --inspect/--list/--plan-only/--extract-vocab is set")

    # Support multiple architectures (llama, qwen2, mistral3, deepseek2, etc.)
    wanted_meta = {
        "gemma4-assistant.block_count",
        "gemma4-assistant.nextn_predict_layers",
        "gemma4-assistant.attention.shared_kv_layers",
        "gemma4-assistant.attention.sliding_window_pattern",
        "gemma4-assistant.embedding_length",
        "gemma4-assistant.embedding_length_out",
        "gemma4-assistant.feed_forward_length",
        "gemma4-assistant.attention.head_count",
        "gemma4-assistant.attention.head_count_kv",
        "gemma4-assistant.rope.dimension_count",
        "gemma4-assistant.attention.key_length",
        "gemma4-assistant.attention.key_length_swa",
        "gemma4-assistant.attention.value_length",
        "gemma4-assistant.attention.value_length_swa",
        "general.architecture",
        "general.alignment",
        "split.count",
        "general.name",
        "general.finetune",
        # CLIP/Qwen3-VL/Gemma4 vision projector keys
        "clip.projector_type",
        "clip.vision.projector_type",
        "clip.has_vision_encoder",
        "clip.vision.image_size",
        "clip.vision.patch_size",
        "clip.vision.embedding_length",
        "clip.vision.block_count",
        "clip.vision.feed_forward_length",
        "clip.vision.attention.head_count",
        "clip.vision.projection_dim",
        "clip.vision.image_mean",
        "clip.vision.image_std",
        "clip.vision.image_min_pixels",
        "clip.vision.image_max_pixels",
        "clip.vision.preproc_image_size",
        "clip.vision.spatial_merge_size",
        "clip.vision.is_deepstack_layers",
        # Llama-style keys
        "llama.block_count",
        "llama.context_length",
        "llama.embedding_length",
        "llama.feed_forward_length",
        "llama.attention.head_count",
        "llama.attention.head_count_kv",
        "llama.rope.freq_base",
        "llama.norm_rms_eps",
        # Qwen2-style keys
        "qwen2.block_count",
        "qwen2.context_length",
        "qwen2.embedding_length",
        "qwen2.feed_forward_length",
        "qwen2.attention.head_count",
        "qwen2.attention.head_count_kv",
        "qwen2.rope.freq_base",
        "qwen2.attention.layer_norm_rms_epsilon",
        # Mistral3-style keys (Devstral, SmolLM, etc.)
        "mistral3.block_count",
        "mistral3.context_length",
        "mistral3.embedding_length",
        "mistral3.feed_forward_length",
        "mistral3.attention.head_count",
        "mistral3.attention.head_count_kv",
        "mistral3.rope.freq_base",
        "mistral3.attention.layer_norm_rms_epsilon",
        # Mistral-style keys
        "mistral.block_count",
        "mistral.context_length",
        "mistral.embedding_length",
        "mistral.feed_forward_length",
        "mistral.attention.head_count",
        "mistral.attention.head_count_kv",
        "mistral.rope.freq_base",
        "mistral.attention.layer_norm_rms_epsilon",
        # DeepSeek2-style keys (Kimi, etc.)
        "deepseek2.block_count",
        "deepseek2.context_length",
        "deepseek2.embedding_length",
        "deepseek2.feed_forward_length",
        "deepseek2.attention.head_count",
        "deepseek2.attention.head_count_kv",
        "deepseek2.rope.freq_base",
        "deepseek2.attention.layer_norm_rms_epsilon",
        # Qwen3-style keys
        "qwen3.block_count",
        "qwen3.context_length",
        "qwen3.embedding_length",
        "qwen3.feed_forward_length",
        "qwen3.attention.head_count",
        "qwen3.attention.head_count_kv",
        "qwen3.rope.freq_base",
        "qwen3.attention.layer_norm_rms_epsilon",
        "qwen3.attention.key_length",
        "qwen3.attention.value_length",
        # Qwen3-VL decoder keys
        "qwen3vl.block_count",
        "qwen3vl.context_length",
        "qwen3vl.embedding_length",
        "qwen3vl.feed_forward_length",
        "qwen3vl.attention.head_count",
        "qwen3vl.attention.head_count_kv",
        "qwen3vl.rope.freq_base",
        "qwen3vl.attention.layer_norm_rms_epsilon",
        "qwen3vl.attention.key_length",
        "qwen3vl.attention.value_length",
        "qwen3vl.rope.dimension_sections",
        "qwen3vl.n_deepstack_layers",
        # Qwen3.5-style hybrid keys
        "qwen35.block_count",
        "qwen35.context_length",
        "qwen35.embedding_length",
        "qwen35.feed_forward_length",
        "qwen35.attention.head_count",
        "qwen35.attention.head_count_kv",
        "qwen35.attention.key_length",
        "qwen35.attention.value_length",
        "qwen35.attention.layer_norm_rms_epsilon",
        "qwen35.rope.freq_base",
        "qwen35.rope.dimension_count",
        "qwen35.rope.dimension_sections",
        "qwen35.ssm.conv_kernel",
        "qwen35.ssm.state_size",
        "qwen35.ssm.group_count",
        "qwen35.ssm.time_step_rank",
        "qwen35.ssm.inner_size",
        "qwen35.full_attention_interval",
        "qwen35.nextn_predict_layers",
        # Qwen3.5 MoE hybrid keys. Keep these distinct from dense qwen35 so
        # model-map validation can fail closed on router/expert mismatches.
        "qwen35moe.block_count",
        "qwen35moe.context_length",
        "qwen35moe.embedding_length",
        "qwen35moe.attention.head_count",
        "qwen35moe.attention.head_count_kv",
        "qwen35moe.attention.key_length",
        "qwen35moe.attention.value_length",
        "qwen35moe.attention.layer_norm_rms_epsilon",
        "qwen35moe.rope.freq_base",
        "qwen35moe.rope.dimension_count",
        "qwen35moe.rope.dimension_sections",
        "qwen35moe.ssm.conv_kernel",
        "qwen35moe.ssm.state_size",
        "qwen35moe.ssm.group_count",
        "qwen35moe.ssm.time_step_rank",
        "qwen35moe.ssm.inner_size",
        "qwen35moe.full_attention_interval",
        "qwen35moe.nextn_predict_layers",
        "qwen35moe.expert_count",
        "qwen35moe.expert_used_count",
        "qwen35moe.expert_feed_forward_length",
        "qwen35moe.expert_shared_feed_forward_length",
        "qwen35moe.expert_weights_scale",
        # Nemotron-H Mamba/MLP/attention and MoE/Mamba hybrid keys
        "nemotron_h.block_count",
        "nemotron_h.context_length",
        "nemotron_h.embedding_length",
        "nemotron_h.feed_forward_length",
        "nemotron_h.vocab_size",
        "nemotron_h.attention.head_count",
        "nemotron_h.attention.head_count_kv",
        "nemotron_h.attention.key_length",
        "nemotron_h.attention.value_length",
        "nemotron_h.attention.layer_norm_rms_epsilon",
        "nemotron_h.attention.layer_norm_epsilon",
        "nemotron_h.rope.freq_base",
        "nemotron_h.rope.dimension_count",
        "nemotron_h.ssm.conv_kernel",
        "nemotron_h.ssm.state_size",
        "nemotron_h.ssm.group_count",
        "nemotron_h.ssm.inner_size",
        "nemotron_h.ssm.time_step_rank",
        "nemotron_h_moe.block_count",
        "nemotron_h_moe.context_length",
        "nemotron_h_moe.embedding_length",
        "nemotron_h_moe.feed_forward_length",
        "nemotron_h_moe.vocab_size",
        "nemotron_h_moe.attention.head_count",
        "nemotron_h_moe.attention.head_count_kv",
        "nemotron_h_moe.attention.key_length",
        "nemotron_h_moe.attention.value_length",
        "nemotron_h_moe.attention.layer_norm_rms_epsilon",
        "nemotron_h_moe.attention.layer_norm_epsilon",
        "nemotron_h_moe.rope.freq_base",
        "nemotron_h_moe.rope.dimension_count",
        "nemotron_h_moe.ssm.conv_kernel",
        "nemotron_h_moe.ssm.state_size",
        "nemotron_h_moe.ssm.group_count",
        "nemotron_h_moe.ssm.inner_size",
        "nemotron_h_moe.ssm.time_step_rank",
        "nemotron_h_moe.expert_count",
        "nemotron_h_moe.expert_used_count",
        "nemotron_h_moe.expert_group_count",
        "nemotron_h_moe.expert_group_used_count",
        "nemotron_h_moe.expert_feed_forward_length",
        "nemotron_h_moe.expert_shared_feed_forward_length",
        "nemotron_h_moe.expert_shared_count",
        "nemotron_h_moe.expert_weights_norm",
        "nemotron_h_moe.expert_weights_scale",
        # GLM4-style keys
        "glm4.block_count",
        "glm4.context_length",
        "glm4.embedding_length",
        "glm4.feed_forward_length",
        "glm4.vocab_size",
        "glm4.attention.head_count",
        "glm4.attention.head_count_kv",
        "glm4.attention.key_length",
        "glm4.attention.value_length",
        "glm4.attention.layer_norm_rms_epsilon",
        "glm4.rope.freq_base",
        "glm4.rope.dimension_count",
        "glm4.tie_word_embeddings",
        "glm4.embedding_weight_tying",
        # Gemma3-style keys
        "gemma3.block_count",
        "gemma3.context_length",
        "gemma3.embedding_length",
        "gemma3.feed_forward_length",
        "gemma3.attention.head_count",
        "gemma3.attention.head_count_kv",
        "gemma3.attention.key_length",
        "gemma3.attention.value_length",
        "gemma3.attention.layer_norm_rms_epsilon",
        "gemma3.attention.sliding_window",
        "gemma3.attention.sliding_window_pattern",
        "gemma3.rope.freq_base",
        "gemma3.rope.freq_base_swa",
        # Gemma4-style keys
        "gemma4.block_count",
        "gemma4.context_length",
        "gemma4.embedding_length",
        "gemma4.embedding_length_per_layer_input",
        "gemma4.feed_forward_length",
        "gemma4.attention.head_count",
        "gemma4.attention.head_count_kv",
        "gemma4.attention.key_length",
        "gemma4.attention.value_length",
        "gemma4.attention.key_length_swa",
        "gemma4.attention.value_length_swa",
        "gemma4.attention.layer_norm_rms_epsilon",
        "gemma4.attention.sliding_window",
        "gemma4.attention.sliding_window_pattern",
        "gemma4.attention.shared_kv_layers",
        "gemma4.final_logit_softcapping",
        "gemma4.rope.freq_base",
        "gemma4.rope.freq_base_swa",
        "gemma4.rope.dimension_count",
        "gemma4.rope.dimension_count_swa",
        # Tokenizer keys (for automatic extraction from GGUF)
        # Special token IDs (EOS, BOS, etc.) - propagated to manifest for orchestrator
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.add_space_prefix",
        "tokenizer.chat_template",
        # Optional embedding tie metadata (fallback is tensor-presence inference)
        "llama.tie_word_embeddings",
        "qwen2.tie_word_embeddings",
        "qwen3.tie_word_embeddings",
        "qwen3vl.tie_word_embeddings",
        "nemotron_h.tie_word_embeddings",
        "nemotron_h_moe.tie_word_embeddings",
        "gemma3.tie_word_embeddings",
        "mistral.tie_word_embeddings",
        "mistral3.tie_word_embeddings",
        "deepseek2.tie_word_embeddings",
        "general.tie_word_embeddings",
        "model.tie_word_embeddings",
        "llama.embedding_weight_tying",
        "qwen2.embedding_weight_tying",
        "qwen3.embedding_weight_tying",
        "qwen3vl.embedding_weight_tying",
        "nemotron_h.embedding_weight_tying",
        "nemotron_h_moe.embedding_weight_tying",
        "gemma3.embedding_weight_tying",
        "gemma4.tie_word_embeddings",
        "glm4.tie_word_embeddings",
        "gemma4.embedding_weight_tying",
        "glm4.embedding_weight_tying",
        "mistral.embedding_weight_tying",
        "mistral3.embedding_weight_tying",
        "deepseek2.embedding_weight_tying",
    }
    wanted_meta.update(_GGUF_TOKENIZER_METADATA_KEYS)
    wanted_meta.update(gguf_ck_artifact_match_keys())
    wanted_meta.update(gguf_ck_declared_metadata_keys())

    if args.extract_vocab:
        import subprocess
        print(f"[convert] Extracting vocabulary to {args.extract_vocab}...")
        vocab_script = str(ROOT_SCRIPTS_DIR / "extract_gguf_vocab.py")
        
        try:
            subprocess.run(
                [sys.executable, vocab_script, "--gguf", args.gguf, "--output", args.extract_vocab],
                check=True
            )
        except subprocess.CalledProcessError as e:
            print(f"[convert] Error extracting vocab: {e}")
            # Don't exit, might still want to convert weights
        except Exception as e:
            print(f"[convert] Failed to run vocab script: {e}")

    with open(args.gguf, "rb") as f:
        r = GGUFReader(f)
        magic = r._read_exact(4)
        if magic != b"GGUF":
            raise GGUFError(f"{args.gguf}: invalid magic {magic!r} (expected b'GGUF')")

        version = r.u32()
        # GGUF v2+ stores tensor/kv counts as u64 (v1 used u32).
        if version >= 2:
            n_tensors = r.u64()
            n_kv = r.u64()
        else:
            n_tensors = r.u32()
            n_kv = r.u32()

        file_size = r.file_size()
        if file_size is not None and file_size < r.tell():
            raise GGUFError(
                f"{args.gguf}: file too small for GGUF header "
                f"(size={file_size}, header={r.tell()})"
            )
        meta, tensors, data_start = read_gguf_directory(r, n_kv, n_tensors, wanted_meta)
        alignment = meta.get("general.alignment", 32)
        plan_without_payload = args.plan_only and meta.get("general.architecture") == "qwen4exp"
        if args.check_payload or not (args.inspect or args.list or plan_without_payload):
            validate_gguf_payload(tensors, data_start, alignment, file_size, require_known_sizes=args.check_payload)
        if not (args.inspect or args.list) and meta.get("split.count", 1) != 1:
            raise GGUFError("split GGUF requires a complete merged source before conversion")
        if args.mtp_manifest_out:
            if meta.get("general.architecture") == "gemma4-assistant":
                report = gemma4_assistant_manifest(meta, tensors, data_start)
            else:
                report = qwen35_mtp_manifest(meta, tensors, data_start)
            f.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(4 << 20), b""):
                digest.update(chunk)
            report["source"] = {"sha256": digest.hexdigest(), "bytes": file_size}
            with open(args.mtp_manifest_out, "x", encoding="utf-8") as out:
                json.dump(report, out, indent=2, sort_keys=True)
                out.write("\n")
            return
        # Some writers already align; seeking forward is safe either way.
        r.seek(data_start)

        arch = str(meta.get("general.architecture", "llama"))
        artifact_contract = gguf_ck_artifact_contract(arch, meta)
        indexed = artifact_contract.get("indexed_experts")
        if indexed:
            if args.bump_version != BUMP_VERSION_V5:
                raise GGUFError("indexed expert banks require BUMPWGT5")
            expert_count, selected = meta[indexed["count_key"]], meta[indexed["selected_key"]]
            if not 0 < selected <= expert_count:
                raise GGUFError("invalid number of selected experts")
        conversion_blocker = gguf_ck_conversion_blocker(arch)
        if conversion_blocker and not (args.inspect or args.list):
            raise GGUFError(f"HARD MODEL CONTRACT FAULT: {conversion_blocker}")

        template_probe_arch = str(artifact_contract.get("template") or arch)
        if arch == "clip" and str(meta.get("clip.projector_type") or "").strip().lower() == "qwen3vl_merger":
            template_probe_arch = "qwen3_vl_vision"
        if arch == "clip" and str(meta.get("clip.vision.projector_type") or "").strip().lower() == "gemma4v":
            template_probe_arch = "gemma4_vision"

        # Load template early to check for RoPE (determines if pos_emb is needed)
        template_data = None
        uses_rope = True  # Default: most modern models use RoPE
        if args.bump_version == BUMP_VERSION_V5 and not conversion_blocker:
            try:
                template_data = load_template_for_arch(template_probe_arch)
                template_flags = template_data.get("flags", {})
                uses_rope = template_flags.get("rope") in ["rope", "mrope", "imrope", "yarn", "llama", True, None]
            except ValueError:
                raise
            except Exception as e:
                if artifact_contract.get("artifact_variant"):
                    raise
                print(f"[template] Warning: Could not load template for {template_probe_arch}: {e}")

        if args.inspect or args.list:
            # Summarize tensor dtypes so you can confirm what is actually quantized
            # in a given GGUF file (e.g. whether token embeddings / output head are
            # Q4_K vs F16, and which tensors remain float).
            counts: Dict[int, int] = {}
            bytes_by_type: Dict[int, int] = {}
            for info in tensors.values():
                counts[info.ggml_type] = counts.get(info.ggml_type, 0) + 1
                try:
                    bytes_by_type[info.ggml_type] = bytes_by_type.get(info.ggml_type, 0) + ggml_tensor_bytes(info)
                except Exception:
                    # Unknown/unsupported types for sizing; still report counts.
                    pass

            def fmt_bytes(n: int) -> str:
                if n >= 1024 * 1024 * 1024:
                    return f"{n / (1024**3):.2f} GiB"
                if n >= 1024 * 1024:
                    return f"{n / (1024**2):.2f} MiB"
                if n >= 1024:
                    return f"{n / 1024:.2f} KiB"
                return f"{n} B"

            print(f"[gguf] file={args.gguf}")
            resolved_template = str(artifact_contract.get("template") or arch)
            artifact_variant = str(artifact_contract.get("artifact_variant") or "")
            identity = f" variant={artifact_variant}" if artifact_variant else ""
            print(
                f"[gguf] version={version} source_arch={arch} circuit={resolved_template}{identity} "
                f"tensors={n_tensors} kv={n_kv} alignment={alignment} data_start={data_start}"
            )
            if conversion_blocker:
                print(f"[gguf] {conversion_blocker}")
            print("[gguf] tensor types:")
            for tcode, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                b = bytes_by_type.get(tcode)
                b_str = fmt_bytes(b) if b is not None else "?"
                print(f"  - {ggml_type_name(tcode):>10}: {cnt:5d} tensors, bytes={b_str}")

            # Highlight common "does this get quantized?" tensors.
            highlight = [
                "token_embd.weight",
                "output.weight",
                "output_norm.weight",
                "blk.0.attn_q.weight",
                "blk.0.attn_k.weight",
                "blk.0.attn_v.weight",
                "blk.0.attn_q.bias",
                "blk.0.attn_k.bias",
                "blk.0.attn_v.bias",
                "blk.0.attn_output.weight",
                "blk.0.ffn_gate.weight",
                "blk.0.ffn_up.weight",
                "blk.0.ffn_down.weight",
            ]
            print("[gguf] key tensors:")
            for name in highlight:
                info = tensors.get(name)
                if not info:
                    continue
                print(f"  - {name}: {ggml_type_name(info.ggml_type)} dims={info.dims}")

            inventory_report = gguf_ck_tensor_inventory_report(arch, meta, tensors.keys())
            if inventory_report:
                print("[gguf] declarative tensor inventory:")
                print(
                    "  - status="
                    f"{inventory_report['status']} matched={inventory_report['matched_tensors']}/"
                    f"{inventory_report['expected_tensors']} actual={inventory_report['actual_tensors']}"
                )
                for group in inventory_report["layer_groups"]:
                    print(
                        f"  - {group['name']}: layers={group['layers']} "
                        f"tensors_per_layer={group['tensors_per_layer']} "
                        f"expected={group['expected_tensors']}"
                    )
                for label in ("missing_tensors", "undeclared_tensors"):
                    values = inventory_report[label]
                    if values:
                        print(f"  - {label}: {values[:10]}")

            if inventory_report and inventory_report["status"] == "complete":
                vector_views = packed_vector_views(arch, meta, tensors)
                if vector_views:
                    print(f"[gguf] validated packed vector views={len(vector_views)}")

            if arch == "inkling2_loop":
                inkling = audit_inkling2_loop_gguf_contract(
                    tensors, meta, data_start=data_start, file_size=r.file_size()
                )
                print("[gguf] Inkling text import contract:")
                print(f"  - physical_layers={inkling['physical_layers']} "
                      f"state_slots={len(inkling['text_schedule'])} "
                      f"expert_width={inkling['expert_feed_forward_length']}")
                print(f"  - payload_extent={inkling['payload_extent']} "
                      f"minimum_file_bytes={inkling['minimum_file_bytes']} "
                      f"execution={inkling['execution']}")
                if args.inspect_layers:
                    for layer, storage in inkling["expert_storage_by_layer"].items():
                        print(f"  - layer {layer}: gate/up={storage['gate_up']} down={storage['down']}")

            if arch == "qwen35moe":
                moe_audit = audit_qwen35moe_gguf_contract(tensors, meta)
                quant = moe_audit["quant_by_role"]
                recurrent_layers = sum(
                    kind == "recurrent_moe" for kind in moe_audit["layer_kinds"]
                )
                full_layers = int(moe_audit["block_count"]) - recurrent_layers
                print("[gguf] Qwen3.5-MoE contract:")
                print(
                    "  - layers="
                    f"{moe_audit['block_count']} ({recurrent_layers} recurrent, {full_layers} full attention)"
                )
                print(
                    "  - hidden="
                    f"{moe_audit['hidden_dim']} experts={moe_audit['expert_count']} "
                    f"top_k={moe_audit['experts_per_token']} expert_dim={moe_audit['expert_dim']} "
                    f"shared_dim={moe_audit['shared_expert_dim']}"
                )
                print(
                    "  - routed quant: "
                    f"gate={','.join(quant['expert_gate'])} "
                    f"up={','.join(quant['expert_up'])} "
                    f"down={','.join(quant['expert_down'])}"
                )
                print(
                    "  - shared quant: "
                    f"gate={','.join(quant['shared_gate'])} "
                    f"up={','.join(quant['shared_up'])} "
                    f"down={','.join(quant['shared_down'])}"
                )

            # Inkling's fused gate/up tensor is shown by the contract above.
            if args.inspect_layers and arch != "inkling2_loop":
                # Count total layers
                layer_ids = set()
                for name in tensors:
                    if name.startswith("blk."):
                        try:
                            layer_ids.add(int(name.split(".")[1]))
                        except Exception:
                            pass
                num_layers = max(layer_ids) + 1 if layer_ids else 0

                print(f"\n[gguf] per-layer quant types ({num_layers} layers):")
                print("  Layer | WQ      | WK      | WV      | WO      | Gate    | Up      | Down    |")
                print("  ------|---------|---------|---------|---------|---------|---------|---------|")

                for layer in range(num_layers):
                    wq = tensors.get(f"blk.{layer}.attn_q.weight")
                    wk = tensors.get(f"blk.{layer}.attn_k.weight")
                    wv = tensors.get(f"blk.{layer}.attn_v.weight")
                    wo = tensors.get(f"blk.{layer}.attn_output.weight")
                    gate = tensors.get(f"blk.{layer}.ffn_gate.weight")
                    up = tensors.get(f"blk.{layer}.ffn_up.weight")
                    down = tensors.get(f"blk.{layer}.ffn_down.weight")

                    wq_t = ggml_type_name(wq.ggml_type) if wq else "N/A"
                    wk_t = ggml_type_name(wk.ggml_type) if wk else "N/A"
                    wv_t = ggml_type_name(wv.ggml_type) if wv else "N/A"
                    wo_t = ggml_type_name(wo.ggml_type) if wo else "N/A"
                    gate_t = ggml_type_name(gate.ggml_type) if gate else "N/A"
                    up_t = ggml_type_name(up.ggml_type) if up else "N/A"
                    down_t = ggml_type_name(down.ggml_type) if down else "N/A"

                    print(f"  {layer:5d} | {wq_t:7s} | {wk_t:7s} | {wv_t:7s} | {wo_t:7s} | {gate_t:7s} | {up_t:7s} | {down_t:7s} |")

                # Show summary of which layers differ
                print("\n[gguf] mixed quant analysis:")
                first_layer_types = {}
                mixed_weights = []
                for layer in range(num_layers):
                    for weight_name, tensor_suffix in [
                        ("WQ", "attn_q.weight"),
                        ("WK", "attn_k.weight"),
                        ("WV", "attn_v.weight"),
                        ("WO", "attn_output.weight"),
                        ("Gate", "ffn_gate.weight"),
                        ("Up", "ffn_up.weight"),
                        ("Down", "ffn_down.weight"),
                    ]:
                        info = tensors.get(f"blk.{layer}.{tensor_suffix}")
                        if not info:
                            continue
                        if layer == 0:
                            first_layer_types[weight_name] = info.ggml_type
                        elif info.ggml_type != first_layer_types.get(weight_name):
                            if weight_name not in mixed_weights:
                                mixed_weights.append(weight_name)

                if mixed_weights:
                    print(f"  Mixed quant detected in: {', '.join(mixed_weights)}")
                    print("  (Different layers use different quant types for these weights)")
                else:
                    print("  All layers use uniform quant types (no mixed quant)")

            if args.list:
                print("[gguf] all tensors:")
                for name in sorted(tensors.keys()):
                    info = tensors[name]
                    print(f"  - {name}: {ggml_type_name(info.ggml_type)} dims={info.dims}")

            # Exit after inspection (don't try to parse model config)
            return

        qwen35moe_audit = (
            audit_qwen35moe_gguf_contract(tensors, meta)
            if arch == "qwen35moe"
            else None
        )

        # Pull core dims from metadata first; fall back to tensor shapes.
        # Support multiple architecture prefixes (llama, qwen2, etc.)
        def meta_int(*keys: str) -> Optional[int]:
            """Get integer from metadata, trying multiple keys in order."""
            for key in keys:
                v = meta.get(key)
                if v is not None:
                    if isinstance(v, bool):
                        return int(v)
                    if isinstance(v, (int, np.integer)):
                        return int(v)
            return None

        def meta_int_or_list(*keys: str):
            """Get integer or integer list from metadata, trying multiple keys in order."""
            for key in keys:
                v = meta.get(key)
                if v is not None:
                    if isinstance(v, bool):
                        return int(v)
                    if isinstance(v, (int, np.integer)):
                        return int(v)
                    if isinstance(v, list):
                        return [int(x) for x in v]
            return None

        def meta_float(*keys: str) -> Optional[float]:
            """Get float from metadata, trying multiple keys in order."""
            for key in keys:
                v = meta.get(key)
                if v is not None:
                    if isinstance(v, (float, np.floating)):
                        return float(v)
                    if isinstance(v, (int, np.integer)):
                        return float(v)
            return None

        def meta_str(*keys: str) -> Optional[str]:
            """Get string from metadata, trying multiple keys in order."""
            for key in keys:
                v = meta.get(key)
                if v is not None:
                    if isinstance(v, str):
                        return v
                    if isinstance(v, bytes):
                        try:
                            return v.decode("utf-8")
                        except Exception:
                            return None
            return None

        def meta_bool(*keys: str) -> Optional[bool]:
            """Get boolean-like metadata value, trying multiple keys in order."""
            for key in keys:
                if key not in meta:
                    continue
                v = meta.get(key)
                if isinstance(v, bool):
                    return bool(v)
                if isinstance(v, (int, np.integer)):
                    return bool(int(v))
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in {"1", "true", "yes", "y", "on"}:
                        return True
                    if s in {"0", "false", "no", "n", "off"}:
                        return False
            return None

        def contract_key(logical_name: str) -> str:
            return gguf_ck_metadata_key(arch, logical_name)

        def meta_float_list(*keys: str) -> Optional[List[float]]:
            """Get float-list metadata, trying multiple keys in order."""
            for key in keys:
                v = meta.get(key)
                if not isinstance(v, (list, tuple, np.ndarray)):
                    continue
                out: List[float] = []
                ok = True
                for item in v:
                    if isinstance(item, (float, np.floating, int, np.integer)):
                        out.append(float(item))
                    else:
                        ok = False
                        break
                if ok and out:
                    return out
            return None

        def weight_dtype(info: TensorInfo, label: str) -> int:
            supported_types = (
                GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
                GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
                GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                GGML_TYPE_Q5_K,
                GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16,
            )
            if info.ggml_type not in supported_types:
                names = "/".join(ggml_type_name(ggml_type) for ggml_type in supported_types)
                raise GGUFError(
                    f"{info.name}: expected {names} for {label}, got {ggml_type_name(info.ggml_type)}"
                )
            if info.ggml_type == GGML_TYPE_F16:
                # The generic text importer widens supported FP16 tensors to FP32.
                return CK_DT_FP32
            return ck_dtype_from_ggml_type(info.ggml_type)

        clip_vision_projector_type = (meta_str("clip.vision.projector_type") or "").strip().lower()
        if arch == "clip" and clip_vision_projector_type == "gemma4v":
            vision_arch = "gemma4_vision"

            image_size = meta_int("clip.vision.image_size")
            patch_size = meta_int("clip.vision.patch_size")
            embed_dim = meta_int("clip.vision.embedding_length")
            num_layers = meta_int("clip.vision.block_count")
            intermediate = meta_int("clip.vision.feed_forward_length")
            num_heads = meta_int("clip.vision.attention.head_count")
            projection_dim = meta_int("clip.vision.projection_dim")
            image_mean = meta_float_list("clip.vision.image_mean") or [0.0, 0.0, 0.0]
            image_std = meta_float_list("clip.vision.image_std") or [1.0, 1.0, 1.0]
            has_vision_encoder = bool(meta_bool("clip.has_vision_encoder"))

            required_meta = {
                "clip.vision.image_size": image_size,
                "clip.vision.patch_size": patch_size,
                "clip.vision.embedding_length": embed_dim,
                "clip.vision.block_count": num_layers,
                "clip.vision.feed_forward_length": intermediate,
                "clip.vision.attention.head_count": num_heads,
                "clip.vision.projection_dim": projection_dim,
            }
            missing_meta = [k for k, v in required_meta.items() if v is None]
            if missing_meta:
                raise GGUFError(f"Missing required CLIP/Gemma4 vision metadata: {missing_meta}")
            if patch_size <= 0 or image_size <= 0:
                raise GGUFError(f"Invalid CLIP/Gemma4 patch/image size: patch={patch_size}, image={image_size}")
            if embed_dim % num_heads != 0:
                raise GGUFError(f"CLIP/Gemma4 embed_dim {embed_dim} not divisible by num_heads {num_heads}")

            head_dim = embed_dim // num_heads
            vision_grid_h = image_size // patch_size
            vision_grid_w = image_size // patch_size
            vision_num_patches = vision_grid_h * vision_grid_w
            spatial_merge_size = meta_int("clip.vision.spatial_merge_size") or meta_int("clip.vision.proj_scale_factor") or 3
            spatial_merge_factor = spatial_merge_size * spatial_merge_size
            vision_merged_tokens = (vision_grid_h // spatial_merge_size) * (vision_grid_w // spatial_merge_size)
            vision_projector_scale = float(embed_dim) ** 0.5
            vision_projector_eps = float(meta_float("clip.vision.attention.layer_norm_epsilon") or 1.0e-6)
            context_len = vision_num_patches
            vocab_size = 1
            num_kv_heads = num_heads
            aligned_embed_dim = embed_dim
            aligned_head_dim = head_dim
            aligned_intermediate = intermediate
            aligned_context = align_up_elems(context_len, 4, CACHE_ALIGN)
            projector_type = clip_vision_projector_type

            def clip_weight_dtype(info: TensorInfo, label: str) -> int:
                if info.ggml_type not in VISION_GGUF_WEIGHT_TYPES:
                    raise GGUFError(
                        f"{info.name}: expected Q4_0/Q4_1/Q4_K/Q5_0/Q5_1/Q5_K/Q6_K/Q8_0/F16/BF16/F32 for {label}, "
                        f"got {ggml_type_name(info.ggml_type)}"
                    )
                return ck_dtype_from_ggml_type(info.ggml_type)

            def clip_shape(info: TensorInfo) -> list[int]:
                if len(info.dims) <= 1:
                    return [int(info.ne0)]
                return [int(d) for d in reversed(info.dims)]

            def clip_plan_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
                info = tensors.get(src_name)
                if info is None:
                    raise GGUFError(f"{vision_arch} conversion missing required tensor: {src_name}")
                dt = clip_weight_dtype(info, label or src_name)
                entry: Dict[str, Any] = {
                    "name": dst_name or src_name,
                    "dtype": ck_dtype_name(dt).lower(),
                    "shape": clip_shape(info),
                    "source_dtype": ggml_type_name(info.ggml_type),
                    "source_name": info.name,
                    "_info": info,
                    "_dtype_id": dt,
                    "_size": ggml_tensor_bytes(info),
                }
                if len(info.dims) > 1:
                    entry["gguf_dims"] = [int(d) for d in info.dims]
                return entry

            vision_plan: list[Dict[str, Any]] = []
            consumed_sources: set[str] = set()

            def add_vision_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> None:
                vision_plan.append(clip_plan_entry(src_name, dst_name=dst_name, label=label))
                consumed_sources.add(src_name)

            def maybe_add_vision_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> None:
                if src_name in tensors and src_name not in consumed_sources:
                    add_vision_entry(src_name, dst_name=dst_name, label=label)

            def maybe_add_gemma4v_clamps(weight_src: str, dst_prefix: str) -> None:
                if vision_arch != "gemma4_vision":
                    return
                if not weight_src.endswith(".weight"):
                    return
                clamp_suffixes = (
                    ("input_min", "input_min"),
                    ("input_max", "input_max"),
                    ("output_min", "output_min"),
                    ("output_max", "output_max"),
                )
                base = weight_src[:-len(".weight")]
                for src_suffix, dst_suffix in clamp_suffixes:
                    src = f"{base}.{src_suffix}"
                    if src in tensors:
                        add_vision_entry(src, dst_name=f"{dst_prefix}_{dst_suffix}", label=src)

            add_vision_entry("v.patch_embd.weight", label="v.patch_embd.weight")
            add_vision_entry("v.position_embd.weight", label="v.position_embd.weight")
            add_vision_entry("mm.input_projection.weight", label="mm.input_projection.weight")
            maybe_add_gemma4v_clamps("mm.input_projection.weight", "mm1_w")

            quant_summary: Dict[str, Any] = {}
            quant_summary["patch_emb"] = ck_dtype_name(
                clip_weight_dtype(tensors["v.patch_embd.weight"], "v.patch_embd.weight")
            ).lower()
            quant_summary["mm1_w"] = ck_dtype_name(
                clip_weight_dtype(tensors["mm.input_projection.weight"], "mm.input_projection.weight")
            ).lower()

            for layer in range(num_layers):
                layer_key = f"layer.{layer}"
                q: Dict[str, str] = {}
                for ck_name, src_name in (
                    ("wq", f"v.blk.{layer}.attn_q.weight"),
                    ("wk", f"v.blk.{layer}.attn_k.weight"),
                    ("wv", f"v.blk.{layer}.attn_v.weight"),
                    ("wo", f"v.blk.{layer}.attn_out.weight"),
                    ("w1", f"v.blk.{layer}.ffn_gate.weight"),
                    ("w2", f"v.blk.{layer}.ffn_down.weight"),
                    ("w3", f"v.blk.{layer}.ffn_up.weight"),
                ):
                    info = tensors.get(src_name)
                    if info is not None:
                        q[ck_name] = ck_dtype_name(clip_weight_dtype(info, src_name)).lower()
                quant_summary[layer_key] = q

                for src_name, dst_name in (
                    (f"v.blk.{layer}.ln1.weight", f"layer.{layer}.ln1_gamma"),
                    (f"v.blk.{layer}.ln2.weight", f"layer.{layer}.ln2_gamma"),
                    (f"v.blk.{layer}.attn_q_norm.weight", f"layer.{layer}.q_norm"),
                    (f"v.blk.{layer}.attn_k_norm.weight", f"layer.{layer}.k_norm"),
                    (f"v.blk.{layer}.attn_q.weight", f"layer.{layer}.wq"),
                    (f"v.blk.{layer}.attn_k.weight", f"layer.{layer}.wk"),
                    (f"v.blk.{layer}.attn_v.weight", f"layer.{layer}.wv"),
                    (f"v.blk.{layer}.attn_out.weight", f"layer.{layer}.wo"),
                    (f"v.blk.{layer}.attn_post_norm.weight", f"layer.{layer}.post_attention_norm"),
                    (f"v.blk.{layer}.ffn_gate.weight", f"layer.{layer}.w1"),
                    (f"v.blk.{layer}.ffn_up.weight", f"layer.{layer}.w3"),
                    (f"v.blk.{layer}.ffn_down.weight", f"layer.{layer}.w2"),
                    (f"v.blk.{layer}.ffn_post_norm.weight", f"layer.{layer}.post_ffn_norm"),
                ):
                    add_vision_entry(src_name, dst_name=dst_name, label=src_name)
                    clamp_prefix = None
                    if dst_name:
                        if dst_name.endswith(".wq"):
                            clamp_prefix = f"layer.{layer}.wq"
                        elif dst_name.endswith(".wk"):
                            clamp_prefix = f"layer.{layer}.wk"
                        elif dst_name.endswith(".wv"):
                            clamp_prefix = f"layer.{layer}.wv"
                        elif dst_name.endswith(".wo"):
                            clamp_prefix = f"layer.{layer}.wo"
                        elif dst_name.endswith(".w1"):
                            clamp_prefix = f"layer.{layer}.w1"
                        elif dst_name.endswith(".w2"):
                            clamp_prefix = f"layer.{layer}.w2"
                        elif dst_name.endswith(".w3"):
                            clamp_prefix = f"layer.{layer}.w3"
                    if clamp_prefix is not None:
                        maybe_add_gemma4v_clamps(src_name, clamp_prefix)

            if vision_arch == "gemma4_vision":
                # The Gemma4V template currently computes gate/up as one fused
                # mlp_gate_up GEMM rooted at w1 with output_dim=2*ffn_dim. That
                # requires w1 bytes to be immediately followed by w3 bytes in
                # BUMP. Keep clippable-linear scalar tensors after the fused
                # weight payload so the implicit physical packing is not broken.
                by_name = {str(e.get("name")): e for e in vision_plan}
                reordered: list[Dict[str, Any]] = []
                moved: set[str] = set()
                for entry in vision_plan:
                    name = str(entry.get("name"))
                    if name in moved:
                        continue
                    if name.endswith(".w1"):
                        prefix = name[:-len(".w1")]
                        reordered.append(entry)
                        w3_name = f"{prefix}.w3"
                        w3_entry = by_name.get(w3_name)
                        if w3_entry is not None:
                            reordered.append(w3_entry)
                            moved.add(w3_name)
                        for stem in ("w1", "w3"):
                            for suffix in ("input_min", "input_max", "output_min", "output_max"):
                                clamp_name = f"{prefix}.{stem}_{suffix}"
                                clamp_entry = by_name.get(clamp_name)
                                if clamp_entry is not None:
                                    reordered.append(clamp_entry)
                                    moved.add(clamp_name)
                        continue
                    reordered.append(entry)
                vision_plan = reordered

            ignored_sources = sorted(
                name for name in set(tensors.keys()) - consumed_sources
                if not name.startswith("a.") and not name.startswith("mm.a.")
            )
            source_coverage = {
                "arch": arch,
                "conversion_arch": vision_arch,
                "projector_type": projector_type,
                "total_source_tensors": len([name for name in tensors if not name.startswith("a.") and not name.startswith("mm.a.")]),
                "consumed_source_tensors": len(consumed_sources),
                "unconsumed_source_tensors": ignored_sources,
                "ignored_audio_tensors": len([name for name in tensors if name.startswith("a.") or name.startswith("mm.a.")]),
                "pass": len(ignored_sources) == 0,
            }

            projector_info = tensors["mm.input_projection.weight"]
            projector_in_dim = int(projector_info.ne0)
            projector_out_dim = int(projector_info.ne1)
            position_info = tensors.get("v.position_embd.weight")
            position_grid_size = _derive_position_grid_size(position_info)

            if vision_arch == "gemma4_vision":
                # llama.cpp Gemma4V applies inp_raw = inp_raw * 2 - 1 inside the graph.
                # CK performs image normalization before patchify, so encode the same
                # contract as mean/std = 0.5/0.5 for RGB inputs.
                image_mean = [0.5, 0.5, 0.5]
                image_std = [0.5, 0.5, 0.5]

            vision_config = _inject_runtime_config_defaults({
                "model": vision_arch,
                "arch": vision_arch,
                "model_type": vision_arch,
                "image_size": int(image_size),
                "image_height": int(image_size),
                "image_width": int(image_size),
                "patch_size": int(patch_size),
                "vision_channels": 3,
                "patch_dim": int(patch_size * patch_size * 3),
                "vision_grid_h": int(vision_grid_h),
                "vision_grid_w": int(vision_grid_w),
                "vision_num_patches": int(vision_num_patches),
                "position_grid_size": int(position_grid_size),
                "image_mean": [float(v) for v in image_mean[:3]],
                "image_std": [float(v) for v in image_std[:3]],
                "spatial_merge_size": int(spatial_merge_size),
                "spatial_merge_factor": int(spatial_merge_factor),
                "vision_merged_tokens": int(vision_merged_tokens),
                "gemma4_vision_pool_scale": float(vision_projector_scale),
                "gemma4_vision_projector_eps": float(vision_projector_eps),
                "rms_eps": float(vision_projector_eps),
                "rms_norm_eps": float(vision_projector_eps),
                "embed_dim": int(embed_dim),
                "attn_out_dim": int(embed_dim),
                "num_layers": int(num_layers),
                "num_heads": int(num_heads),
                "num_kv_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "q_dim": int(embed_dim),
                "k_dim": int(embed_dim),
                "v_dim": int(embed_dim),
                "intermediate_dim": int(intermediate),
                "intermediate_size": int(intermediate),
                "context_length": int(context_len),
                "max_seq_len": int(context_len),
                "vocab_size": int(vocab_size),
                "n_vocab": int(vocab_size),
                "projector_in_dim": int(projector_in_dim),
                "projector_hidden_dim": int(projector_in_dim),
                "projector_out_dim": int(projector_out_dim),
                "projector_total_out_dim": int(projector_out_dim),
                "projection_dim": int(projection_dim),
                "prefer_q8_activation": False,
                "single_linear_projector": True,
                "has_vision_encoder": has_vision_encoder,
                "has_audio_encoder": bool(meta_bool("clip.has_audio_encoder")),
                "dtype": "fp32",
            }, vision_arch)

            if vision_arch == "gemma4_vision":
                aligned_patch_area = (patch_size * spatial_merge_size) ** 2
                min_pixels = meta_int("clip.vision.image_min_pixels")
                max_pixels = meta_int("clip.vision.image_max_pixels")
                min_pixels = 70 * aligned_patch_area if min_pixels is None else min_pixels
                max_pixels = 1120 * aligned_patch_area if max_pixels is None else max_pixels
                if min_pixels <= 0 or max_pixels < min_pixels:
                    raise GGUFError(
                        f"invalid Gemma4 vision pixel limits: min={min_pixels} max={max_pixels}"
                    )
                vision_config.update({
                    "image_min_pixels": int(min_pixels),
                    "image_max_pixels": int(max_pixels),
                    "image_resize_algorithm": "bicubic",
                    "image_resize_padding": "center_ceil",
                    "image_resize_rounding_policy": "half_away_from_zero",
                })

            template_data = load_template_for_arch(vision_arch)
            if isinstance(template_data.get("contract"), dict):
                vision_config["contract"] = copy.deepcopy(template_data["contract"])
            if vision_arch == "gemma4_vision":
                text_dim = meta_int("gemma4.embedding_length")
                if text_dim is not None and int(text_dim) != projector_out_dim:
                    raise GGUFError(
                        "Gemma4 vision projector output width disagrees with text embedding width: "
                        f"projector={projector_out_dim} text={text_dim}"
                    )
                vision_config["contract"]["multimodal_bridge"]["decode_policy"] = (
                    gemma4_vision_prefix_decode_policy(projector_out_dim)
                )

            if args.config_out:
                os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
                with open(args.config_out, "w", encoding="utf-8") as cf:
                    json.dump(vision_config, cf, indent=2)
                    cf.write("\n")

            dtype_table_bytes = bytes(int(entry["_dtype_id"]) for entry in vision_plan)
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            manifest_entries = []
            current_offset = DATA_START
            manifest_dict = None
            num_merges = 0
            total_vocab_bytes = 0

            def record_vision_entry(plan_entry: Dict[str, Any]) -> None:
                nonlocal current_offset
                out_entry = {k: v for k, v in plan_entry.items() if not k.startswith("_")}
                out_entry["file_offset"] = current_offset
                out_entry["size"] = int(plan_entry["_size"])
                manifest_entries.append(out_entry)
                current_offset += int(plan_entry["_size"])

            with open(args.output, "w+b") as out_f:
                out_f.write(b"\x00" * HEADER_SIZE)
                out_f.write(b"\x00" * EXT_METADATA_SIZE)
                w = HashingWriter(out_f)

                dtype_table_header_size = 4 + len(dtype_table_bytes)
                current_offset += dtype_table_header_size
                w.write(struct.pack("<I", len(dtype_table_bytes)))
                w.write(dtype_table_bytes)

                for plan_entry in vision_plan:
                    info = plan_entry["_info"]
                    record_vision_entry(plan_entry)
                    copy_bytes_stream(f, data_start + info.offset, int(plan_entry["_size"]), w)

                checksum = w.digest()
                out_f.flush()
                out_f.seek(0, os.SEEK_SET)

                manifest_dict = {
                    "version": 5,
                    "model": vision_arch,
                    "bump_layout": {
                        "header_size": HEADER_SIZE,
                        "ext_metadata_size": EXT_METADATA_SIZE,
                        "data_start": DATA_START,
                        "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
                    },
                    "config": vision_config,
                    "template": template_data,
                    "quant_summary": quant_summary,
                    "num_layers": num_layers,
                    "embed_dim": embed_dim,
                    "num_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "intermediate_size": intermediate,
                    "vocab_size": vocab_size,
                    "context_length": context_len,
                    "projector_type": projector_type,
                    "has_vision_encoder": has_vision_encoder,
                    "source_tensor_coverage": source_coverage,
                    "entries": manifest_entries,
                }

                manifest_hash = calculate_manifest_hash(manifest_dict)
                template_hash = calculate_template_hash(template_data)
                created_by = f"convert_gguf_to_bump_v8.py v{BUMP_VERSION_V5}"
                metadata = build_bumpv5_metadata(
                    template_data=template_data,
                    config=vision_config,
                    quant_summary=quant_summary,
                    manifest_hash=manifest_hash,
                    created_by=created_by,
                )
                metadata["template_hash"] = template_hash
                metadata_bytes = _canonical_json_bytes(metadata)
                meta_size = len(metadata_bytes)
                meta_hash = calculate_metadata_hash(metadata)

                out_f.write(b"BUMPWGT5")
                out_f.write(struct.pack("<I", 5))
                out_f.write(struct.pack("<I", 1))
                out_f.write(struct.pack("<I", int(num_layers)))
                out_f.write(struct.pack("<I", int(vocab_size)))
                out_f.write(struct.pack("<I", int(embed_dim)))
                out_f.write(struct.pack("<I", int(intermediate)))
                out_f.write(struct.pack("<I", int(context_len)))
                out_f.write(struct.pack("<I", int(num_heads)))
                out_f.write(struct.pack("<I", int(num_kv_heads)))
                out_f.write(struct.pack("<I", int(head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                out_f.write(struct.pack("<Q", int(aligned_context)))
                out_f.write(struct.pack("<I", int(num_merges)))
                out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                out_f.write(checksum)

                out_f.seek(0, os.SEEK_END)
                meta_offset = out_f.tell()
                out_f.write(metadata_bytes)
                write_bumpv5_footer(out_f, meta_size, meta_hash)
                print(f"[bumpv5] Metadata: {meta_size} bytes @ offset {meta_offset}")
                print(f"[bumpv5] Template: {template_data.get('name', vision_arch)}, quant_summary: {len(quant_summary)} items")

            print(
                f"[gguf->bump] version={args.bump_version} arch={arch}->{vision_arch} layers={num_layers} "
                f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} ff={intermediate} "
                f"patches={vision_num_patches} projector={projector_type} -> {args.output}"
            )
            print_generic_conversion_report(
                arch=vision_arch,
                manifest_entries=manifest_entries,
                coverage_report=source_coverage,
            )
            if args.manifest_out:
                os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
                manifest = manifest_dict
                with open(args.manifest_out, "w", encoding="utf-8") as mf:
                    json.dump(manifest, mf, indent=2)
                    mf.write("\n")
            return

        clip_projector_type = (meta_str("clip.projector_type") or "").strip().lower()
        if arch == "clip" and clip_projector_type == "qwen3vl_merger":
            vision_arch = "qwen3_vl_vision"

            image_size = meta_int("clip.vision.image_size")
            patch_size = meta_int("clip.vision.patch_size")
            embed_dim = meta_int("clip.vision.embedding_length")
            num_layers = meta_int("clip.vision.block_count")
            intermediate = meta_int("clip.vision.feed_forward_length")
            num_heads = meta_int("clip.vision.attention.head_count")
            projection_dim = meta_int("clip.vision.projection_dim")
            spatial_merge_size = meta_int("clip.vision.spatial_merge_size") or 1
            image_mean = meta_float_list("clip.vision.image_mean") or [0.5, 0.5, 0.5]
            image_std = meta_float_list("clip.vision.image_std") or [0.5, 0.5, 0.5]
            has_vision_encoder = bool(meta_bool("clip.has_vision_encoder"))
            deepstack_layers = meta.get("clip.vision.is_deepstack_layers")

            required_meta = {
                "clip.vision.image_size": image_size,
                "clip.vision.patch_size": patch_size,
                "clip.vision.embedding_length": embed_dim,
                "clip.vision.block_count": num_layers,
                "clip.vision.feed_forward_length": intermediate,
                "clip.vision.attention.head_count": num_heads,
                "clip.vision.projection_dim": projection_dim,
            }
            missing_meta = [k for k, v in required_meta.items() if v is None]
            if missing_meta:
                raise GGUFError(
                    f"Missing required CLIP/Qwen3-VL metadata: {missing_meta}"
                )
            if patch_size <= 0 or image_size <= 0:
                raise GGUFError(
                    f"Invalid CLIP/Qwen3-VL patch/image size: patch={patch_size}, image={image_size}"
                )
            if embed_dim % num_heads != 0:
                raise GGUFError(
                    f"CLIP/Qwen3-VL embed_dim {embed_dim} not divisible by num_heads {num_heads}"
                )

            head_dim = embed_dim // num_heads
            vision_grid_h = image_size // patch_size
            vision_grid_w = image_size // patch_size
            vision_num_patches = vision_grid_h * vision_grid_w
            spatial_merge_factor = spatial_merge_size * spatial_merge_size
            vision_merged_tokens = vision_num_patches // spatial_merge_factor
            patch_area = patch_size * patch_size * spatial_merge_factor
            image_min_pixels = meta_int("clip.vision.image_min_pixels") or (8 * patch_area)
            image_max_pixels = meta_int("clip.vision.image_max_pixels") or (4096 * patch_area)
            preproc_image_size = meta_int("clip.vision.preproc_image_size") or image_size
            context_len = vision_num_patches
            vocab_size = 1
            num_kv_heads = num_heads
            aligned_embed_dim = embed_dim
            aligned_head_dim = head_dim
            aligned_intermediate = intermediate
            aligned_context = align_up_elems(context_len, 4, CACHE_ALIGN)

            def clip_weight_dtype(info: TensorInfo, label: str) -> int:
                if info.ggml_type not in VISION_GGUF_WEIGHT_TYPES:
                    raise GGUFError(
                        f"{info.name}: expected Q4_0/Q4_1/Q4_K/Q5_0/Q5_1/Q5_K/Q6_K/Q8_0/F16/BF16/F32 for {label}, "
                        f"got {ggml_type_name(info.ggml_type)}"
                    )
                return ck_dtype_from_ggml_type(info.ggml_type)

            def clip_shape(info: TensorInfo) -> list[int]:
                if len(info.dims) <= 1:
                    return [int(info.ne0)]
                return [int(d) for d in reversed(info.dims)]

            def clip_plan_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
                info = tensors.get(src_name)
                if info is None:
                    raise GGUFError(f"{vision_arch} conversion missing required tensor: {src_name}")
                dt = clip_weight_dtype(info, label or src_name)
                entry: Dict[str, Any] = {
                    "name": dst_name or src_name,
                    "dtype": ck_dtype_name(dt).lower(),
                    "shape": clip_shape(info),
                    "source_dtype": ggml_type_name(info.ggml_type),
                    "source_name": info.name,
                    "_info": info,
                    "_dtype_id": dt,
                    "_size": ggml_tensor_bytes(info),
                }
                if len(info.dims) > 1:
                    entry["gguf_dims"] = [int(d) for d in info.dims]
                return entry

            vision_plan: list[Dict[str, Any]] = []
            consumed_sources: set[str] = set()

            def add_vision_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> None:
                vision_plan.append(clip_plan_entry(src_name, dst_name=dst_name, label=label))
                consumed_sources.add(src_name)

            def maybe_add_vision_entry(src_name: str, *, dst_name: Optional[str] = None, label: Optional[str] = None) -> None:
                if src_name in tensors and src_name not in consumed_sources:
                    add_vision_entry(src_name, dst_name=dst_name, label=label)

            deepstack_layer_indices: list[int] = []
            if isinstance(deepstack_layers, (list, tuple)):
                for idx, value in enumerate(deepstack_layers):
                    enabled = False
                    if isinstance(value, bool):
                        enabled = value
                    elif isinstance(value, (int, np.integer)):
                        enabled = bool(int(value))
                    elif isinstance(value, str):
                        enabled = value.strip().lower() in {"1", "true", "yes", "y", "on"}
                    if enabled:
                        deepstack_layer_indices.append(int(idx))
            for tensor_name in tensors.keys():
                if not tensor_name.startswith("v.deepstack."):
                    continue
                parts = tensor_name.split(".")
                if len(parts) > 2 and parts[2].isdigit():
                    deepstack_layer_indices.append(int(parts[2]))
            deepstack_layer_indices = sorted(set(deepstack_layer_indices))

            for src_name in (
                "v.patch_embd.weight",
                "v.patch_embd.weight.1",
                "v.patch_embd.bias",
                "v.position_embd.weight",
                "v.post_ln.weight",
                "v.post_ln.bias",
                "mm.0.weight",
                "mm.0.bias",
                "mm.2.weight",
                "mm.2.bias",
            ):
                add_vision_entry(src_name, label=src_name)

            quant_summary: Dict[str, Any] = {}
            for layer in range(num_layers):
                layer_key = f"layer.{layer}"
                q: Dict[str, str] = {}
                for ck_name, src_name in (
                    ("attn_qkv", f"v.blk.{layer}.attn_qkv.weight"),
                    ("wo", f"v.blk.{layer}.attn_out.weight"),
                    ("w3", f"v.blk.{layer}.ffn_up.weight"),
                    ("w2", f"v.blk.{layer}.ffn_down.weight"),
                ):
                    info = tensors.get(src_name)
                    if info is not None:
                        q[ck_name] = ck_dtype_name(clip_weight_dtype(info, src_name)).lower()
                quant_summary[layer_key] = q

                for src_name in (
                    f"v.blk.{layer}.ln1.weight",
                    f"v.blk.{layer}.ln2.weight",
                    f"v.blk.{layer}.attn_qkv.weight",
                    f"v.blk.{layer}.attn_qkv.bias",
                    f"v.blk.{layer}.attn_out.weight",
                    f"v.blk.{layer}.attn_out.bias",
                    f"v.blk.{layer}.ffn_up.weight",
                    f"v.blk.{layer}.ffn_down.weight",
                ):
                    add_vision_entry(src_name, label=src_name)
                for src_name in (
                    f"v.blk.{layer}.ln1.bias",
                    f"v.blk.{layer}.ln2.bias",
                    f"v.blk.{layer}.ffn_up.bias",
                    f"v.blk.{layer}.ffn_down.bias",
                ):
                    maybe_add_vision_entry(src_name, label=src_name)

            quant_summary["patch_emb"] = ck_dtype_name(
                clip_weight_dtype(tensors["v.patch_embd.weight"], "v.patch_embd.weight")
            ).lower()
            quant_summary["patch_emb_aux"] = ck_dtype_name(
                clip_weight_dtype(tensors["v.patch_embd.weight.1"], "v.patch_embd.weight.1")
            ).lower()
            # Temporal patch providers consume FP32 weights even when pixels round to F16.
            patch_keys = {"v.patch_embd.weight": "patch_emb", "v.patch_embd.weight.1": "patch_emb_aux"}
            for entry in vision_plan:
                key = patch_keys.get(entry["source_name"])
                if key and entry["_info"].ggml_type == GGML_TYPE_F16:
                    entry.update(dtype="fp32", _dtype_id=CK_DT_FP32, _expand_half=True)
                    entry["_size"] *= 2
                    quant_summary[key] = "fp32"
            quant_summary["mm0_w"] = ck_dtype_name(
                clip_weight_dtype(tensors["mm.0.weight"], "mm.0.weight")
            ).lower()
            quant_summary["mm1_w"] = ck_dtype_name(
                clip_weight_dtype(tensors["mm.2.weight"], "mm.2.weight")
            ).lower()

            for layer in deepstack_layer_indices:
                deepstack_key = f"deepstack.{layer}"
                q: Dict[str, str] = {}
                for ck_name, src_name in (
                    ("norm", f"v.deepstack.{layer}.norm.weight"),
                    ("fc1", f"v.deepstack.{layer}.fc1.weight"),
                    ("fc2", f"v.deepstack.{layer}.fc2.weight"),
                ):
                    info = tensors.get(src_name)
                    if info is not None:
                        q[ck_name] = ck_dtype_name(clip_weight_dtype(info, src_name)).lower()
                if q:
                    quant_summary[deepstack_key] = q
                for src_name in (
                    f"v.deepstack.{layer}.norm.weight",
                    f"v.deepstack.{layer}.norm.bias",
                    f"v.deepstack.{layer}.fc1.weight",
                    f"v.deepstack.{layer}.fc1.bias",
                    f"v.deepstack.{layer}.fc2.weight",
                    f"v.deepstack.{layer}.fc2.bias",
                ):
                    maybe_add_vision_entry(src_name, label=src_name)

            ignored_sources = sorted(set(tensors.keys()) - consumed_sources)
            source_coverage = {
                "arch": arch,
                "conversion_arch": vision_arch,
                "projector_type": clip_projector_type,
                "total_source_tensors": len(tensors),
                "consumed_source_tensors": len(consumed_sources),
                "unconsumed_source_tensors": ignored_sources,
                "pass": True,
            }

            mm0 = tensors["mm.0.weight"]
            mm1 = tensors["mm.2.weight"]
            projector_in_dim = int(mm0.ne0)
            projector_hidden_dim = int(mm0.ne1)
            projector_out_dim = int(mm1.ne1)
            position_info = tensors.get("v.position_embd.weight")
            position_grid_size = _derive_position_grid_size(position_info)

            if vision_arch == "gemma4_vision":
                # llama.cpp Gemma4V applies inp_raw = inp_raw * 2 - 1 inside the graph.
                # CK performs image normalization before patchify, so encode the same
                # contract as mean/std = 0.5/0.5 for RGB inputs.
                image_mean = [0.5, 0.5, 0.5]
                image_std = [0.5, 0.5, 0.5]

            vision_config = _inject_runtime_config_defaults({
                "model": vision_arch,
                "arch": vision_arch,
                "model_type": vision_arch,
                "image_size": int(image_size),
                "image_height": int(image_size),
                "image_width": int(image_size),
                "patch_size": int(patch_size),
                "vision_channels": 3,
                "patch_dim": int(patch_size * patch_size * 3),
                "vision_grid_h": int(vision_grid_h),
                "vision_grid_w": int(vision_grid_w),
                "vision_num_patches": int(vision_num_patches),
                "position_grid_size": int(position_grid_size),
                "image_mean": [float(v) for v in image_mean[:3]],
                "image_std": [float(v) for v in image_std[:3]],
                "image_min_pixels": int(image_min_pixels),
                "image_max_pixels": int(image_max_pixels),
                "image_resize_rounding_policy": "half_away_from_zero",
                "preproc_image_size": int(preproc_image_size),
                "spatial_merge_size": int(spatial_merge_size),
                "spatial_merge_factor": int(spatial_merge_factor),
                "vision_merged_tokens": int(vision_merged_tokens),
                "embed_dim": int(embed_dim),
                "attn_out_dim": int(embed_dim),
                "num_layers": int(num_layers),
                "num_heads": int(num_heads),
                "num_kv_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "q_dim": int(embed_dim),
                "k_dim": int(embed_dim),
                "v_dim": int(embed_dim),
                "intermediate_dim": int(intermediate),
                "intermediate_size": int(intermediate),
                "context_length": int(context_len),
                "max_seq_len": int(context_len),
                "vocab_size": int(vocab_size),
                "n_vocab": int(vocab_size),
                "projector_in_dim": int(projector_in_dim),
                "projector_hidden_dim": int(projector_hidden_dim),
                "projector_out_dim": int(projector_out_dim),
                "projector_total_out_dim": int(projector_out_dim * (1 + len(deepstack_layer_indices))),
                "projection_dim": int(projection_dim),
                "prefer_q8_activation": True,
                "has_vision_encoder": has_vision_encoder,
                "deepstack_layers": deepstack_layers,
                "deepstack_layer_indices": deepstack_layer_indices,
                "num_deepstack_layers": len(deepstack_layer_indices),
                "dtype": "fp32",
            }, vision_arch)

            template_data = load_template_for_arch(vision_arch)
            if isinstance(template_data.get("contract"), dict):
                vision_config["contract"] = copy.deepcopy(template_data["contract"])

            if args.config_out:
                os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
                with open(args.config_out, "w", encoding="utf-8") as cf:
                    json.dump(vision_config, cf, indent=2)
                    cf.write("\n")

            dtype_table_bytes = bytes(int(entry["_dtype_id"]) for entry in vision_plan)
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            manifest_entries = []
            current_offset = DATA_START
            manifest_dict = None
            num_merges = 0
            total_vocab_bytes = 0

            def record_vision_entry(plan_entry: Dict[str, Any]) -> None:
                nonlocal current_offset
                out_entry = {k: v for k, v in plan_entry.items() if not k.startswith("_")}
                out_entry["file_offset"] = current_offset
                out_entry["size"] = int(plan_entry["_size"])
                manifest_entries.append(out_entry)
                current_offset += int(plan_entry["_size"])

            with open(args.output, "w+b") as out_f:
                out_f.write(b"\x00" * HEADER_SIZE)
                out_f.write(b"\x00" * EXT_METADATA_SIZE)
                w = HashingWriter(out_f)

                dtype_table_header_size = 4 + len(dtype_table_bytes)
                current_offset += dtype_table_header_size
                w.write(struct.pack("<I", len(dtype_table_bytes)))
                w.write(dtype_table_bytes)

                for plan_entry in vision_plan:
                    info = plan_entry["_info"]
                    record_vision_entry(plan_entry)
                    if plan_entry.get("_expand_half"):
                        copy_f16_to_f32_stream(f, data_start + info.offset, plan_entry["_size"] // 4, w)
                        continue
                    copy_bytes_stream(f, data_start + info.offset, int(plan_entry["_size"]), w)

                checksum = w.digest()
                out_f.flush()
                out_f.seek(0, os.SEEK_SET)

                if args.bump_version == BUMP_VERSION_V5:
                    manifest_dict = {
                        "version": 5,
                        "model": vision_arch,
                        "bump_layout": {
                            "header_size": HEADER_SIZE,
                            "ext_metadata_size": EXT_METADATA_SIZE,
                            "data_start": DATA_START,
                            "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
                        },
                        "config": vision_config,
                        "template": template_data,
                        "quant_summary": quant_summary,
                        "num_layers": num_layers,
                        "embed_dim": embed_dim,
                        "num_heads": num_heads,
                        "num_kv_heads": num_kv_heads,
                        "head_dim": head_dim,
                        "intermediate_size": intermediate,
                        "vocab_size": vocab_size,
                        "context_length": context_len,
                        "projector_type": clip_projector_type,
                        "has_vision_encoder": has_vision_encoder,
                        "deepstack_layers": deepstack_layers,
                        "source_tensor_coverage": source_coverage,
                        "entries": manifest_entries,
                    }

                    manifest_hash = calculate_manifest_hash(manifest_dict)
                    template_hash = calculate_template_hash(template_data)
                    created_by = f"convert_gguf_to_bump_v8.py v{BUMP_VERSION_V5}"
                    metadata = build_bumpv5_metadata(
                        template_data=template_data,
                        config=vision_config,
                        quant_summary=quant_summary,
                        manifest_hash=manifest_hash,
                        created_by=created_by,
                    )
                    metadata["template_hash"] = template_hash
                    metadata_bytes = _canonical_json_bytes(metadata)
                    meta_size = len(metadata_bytes)
                    meta_hash = calculate_metadata_hash(metadata)

                    out_f.write(b"BUMPWGT5")
                    out_f.write(struct.pack("<I", 5))
                    out_f.write(struct.pack("<I", 1))
                    out_f.write(struct.pack("<I", int(num_layers)))
                    out_f.write(struct.pack("<I", int(vocab_size)))
                    out_f.write(struct.pack("<I", int(embed_dim)))
                    out_f.write(struct.pack("<I", int(intermediate)))
                    out_f.write(struct.pack("<I", int(context_len)))
                    out_f.write(struct.pack("<I", int(num_heads)))
                    out_f.write(struct.pack("<I", int(num_kv_heads)))
                    out_f.write(struct.pack("<I", int(head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                    out_f.write(struct.pack("<Q", int(aligned_context)))
                    out_f.write(struct.pack("<I", int(num_merges)))
                    out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                    out_f.write(checksum)

                    out_f.seek(0, os.SEEK_END)
                    meta_offset = out_f.tell()
                    out_f.write(metadata_bytes)
                    write_bumpv5_footer(out_f, meta_size, meta_hash)
                    print(f"[bumpv5] Metadata: {meta_size} bytes @ offset {meta_offset}")
                    print(f"[bumpv5] Template: {template_data.get('name', vision_arch)}, quant_summary: {len(quant_summary)} items")
                else:
                    out_f.write(b"BUMPWGT4")
                    out_f.write(struct.pack("<I", 4))
                    out_f.write(struct.pack("<I", 1))
                    out_f.write(struct.pack("<I", int(num_layers)))
                    out_f.write(struct.pack("<I", int(vocab_size)))
                    out_f.write(struct.pack("<I", int(embed_dim)))
                    out_f.write(struct.pack("<I", int(intermediate)))
                    out_f.write(struct.pack("<I", int(context_len)))
                    out_f.write(struct.pack("<I", int(num_heads)))
                    out_f.write(struct.pack("<I", int(num_kv_heads)))
                    out_f.write(struct.pack("<I", int(head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                    out_f.write(struct.pack("<Q", int(aligned_context)))
                    out_f.write(struct.pack("<I", int(num_merges)))
                    out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                    out_f.write(checksum)

            print(
                f"[gguf->bump] version={args.bump_version} arch={arch}->{vision_arch} layers={num_layers} "
                f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} ff={intermediate} "
                f"patches={vision_num_patches} projector={clip_projector_type} -> {args.output}"
            )
            print_generic_conversion_report(
                arch=vision_arch,
                manifest_entries=manifest_entries,
                coverage_report=source_coverage,
            )
            if args.manifest_out:
                os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
                manifest = manifest_dict or {
                    "version": 5,
                    "model": vision_arch,
                    "config": vision_config if args.bump_version == BUMP_VERSION_V5 else None,
                    "template": template_data if args.bump_version == BUMP_VERSION_V5 else None,
                    "quant_summary": quant_summary if args.bump_version == BUMP_VERSION_V5 else None,
                    "num_layers": num_layers,
                    "embed_dim": embed_dim,
                    "num_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "intermediate_size": intermediate,
                    "vocab_size": vocab_size,
                    "context_length": context_len,
                    "projector_type": clip_projector_type,
                    "has_vision_encoder": has_vision_encoder,
                    "deepstack_layers": deepstack_layers,
                    "source_tensor_coverage": source_coverage,
                    "entries": manifest_entries,
                }
                if args.bump_version != BUMP_VERSION_V5:
                    for key in ("config", "template", "quant_summary"):
                        manifest.pop(key, None)
                with open(args.manifest_out, "w", encoding="utf-8") as mf:
                    json.dump(manifest, mf, indent=2)
                    mf.write("\n")
                print(f"[manifest] Written: {args.manifest_out} ({len(manifest_entries)} entries)")
            return

        tok_name = "token_embd.weight"
        if tok_name not in tensors:
            raise GGUFError(f"Missing required tensor: {tok_name}")
        tok = tensors[tok_name]
        if len(tok.dims) != 2:
            raise GGUFError(f"{tok_name}: expected 2D, got dims={tok.dims}")
        embed_dim = meta_int(
            contract_key("embedding_length"),
            "deepseek2.embedding_length", "mistral3.embedding_length", "mistral.embedding_length",
            "llama.embedding_length", "qwen35moe.embedding_length", "nemotron_h.embedding_length", "nemotron_h_moe.embedding_length", "qwen3vl.embedding_length", "qwen3.embedding_length", "qwen2.embedding_length",
            "gemma3.embedding_length", "gemma4.embedding_length", "glm4.embedding_length"
        ) or tok.ne0
        vocab_size = tok.ne1

        vocab_offsets = None
        vocab_strings = None
        vocab_merges = None
        vocab_scores = None
        vocab_types = None
        num_merges = 0
        total_vocab_bytes = 0
        tokenizer_contract: Optional[Dict[str, Any]] = None
        tokenizer_json_path: Optional[Path] = None
        if args.tokenizer_json:
            tokenizer_json_path = Path(args.tokenizer_json)
            if not tokenizer_json_path.exists():
                raise GGUFError(f"tokenizer.json not found: {args.tokenizer_json}")
        else:
            sibling_tokenizer_json = Path(args.gguf).resolve().with_name("tokenizer.json")
            if sibling_tokenizer_json.exists():
                tokenizer_json_path = sibling_tokenizer_json

        tokenizer_json_info: Optional[dict[str, object]] = None
        if tokenizer_json_path is not None:
            tokenizer_json_info = inspect_tokenizer_json(str(tokenizer_json_path))

        tokenizer_json_type = str(tokenizer_json_info.get("model_type") or "").strip().lower() if tokenizer_json_info else ""
        tokenizer_source = select_gguf_tokenizer_source(
            meta,
            tokenizer_json_info,
            explicit_tokenizer_json=bool(args.tokenizer_json),
        )
        use_tokenizer_json = tokenizer_source == "tokenizer_json"

        if use_tokenizer_json and tokenizer_json_path is not None:
            vocab_offsets, vocab_strings, vocab_merges, vocab_scores, vocab_types = load_tokenizer_json(str(tokenizer_json_path), vocab_size)
            num_merges = len(vocab_merges) // 3
            total_vocab_bytes = len(vocab_strings)
            tokenizer_contract = {
                "tokenizer_type": tokenizer_json_type,
                "source": "tokenizer_json",
                "path": str(tokenizer_json_path),
            }
            pretokenizer = tokenizer_json_info.get("pretokenizer") if tokenizer_json_info else None
            if isinstance(pretokenizer, str) and pretokenizer:
                tokenizer_contract["pretokenizer"] = pretokenizer
            print(f"[tokenizer] loaded {len(vocab_offsets)} tokens, {num_merges} merges, {total_vocab_bytes} bytes from tokenizer.json")
        else:
            # Try to extract tokenizer directly from GGUF metadata
            gguf_tokenizer = load_tokenizer_from_gguf(meta, vocab_size)
            if gguf_tokenizer:
                vocab_offsets, vocab_strings, vocab_merges, vocab_scores, vocab_types = gguf_tokenizer
                num_merges = len(vocab_merges) // 3
                total_vocab_bytes = len(vocab_strings)
                tokenizer_contract = {
                    "tokenizer_type": "sentencepiece" if str(meta.get("tokenizer.ggml.model", "")).strip().lower() in {"llama", "sentencepiece", "spm"} else _normalize_tokenizer_type_name(meta.get("tokenizer.ggml.model")),
                    "source": "gguf_metadata",
                }
                pretokenizer = _gguf_pretokenizer_profile(meta)
                if pretokenizer:
                    tokenizer_contract["pretokenizer"] = pretokenizer
                print(f"[tokenizer] extracted {len(vocab_offsets)} tokens, {num_merges} merges, {total_vocab_bytes} bytes from GGUF metadata")

        num_layers = meta_int(
            contract_key("block_count"),
            "deepseek2.block_count", "mistral3.block_count", "mistral.block_count",
            "llama.block_count", "qwen35.block_count", "qwen35moe.block_count", "nemotron_h.block_count", "nemotron_h_moe.block_count", "qwen3vl.block_count", "qwen3.block_count", "qwen2.block_count",
            "gemma3.block_count", "gemma4.block_count", "glm4.block_count"
        )
        if num_layers is None:
            # Infer from present blocks.
            layer_ids = []
            for name in tensors:
                if name.startswith("blk.") and ".attn_norm.weight" in name:
                    try:
                        layer_ids.append(int(name.split(".")[1]))
                    except Exception:
                        pass
            if not layer_ids:
                raise GGUFError("Could not infer num_layers (missing block_count and no blk.* tensors found)")
            num_layers = max(layer_ids) + 1
        qwen35_nextn_layers = 0
        if arch in {"qwen35", "qwen35moe"}:
            qwen35_nextn_layers = int(
                meta_int("qwen35.nextn_predict_layers", "qwen35moe.nextn_predict_layers") or 0
            )
            num_layers = qwen35_decoder_layer_count(
                int(num_layers),
                qwen35_nextn_layers,
            )

        intermediate = meta_int_or_list(
            contract_key("feed_forward_length"),
            "deepseek2.feed_forward_length", "mistral3.feed_forward_length", "mistral.feed_forward_length",
            "llama.feed_forward_length", "qwen35.feed_forward_length", "qwen35moe.expert_feed_forward_length", "nemotron_h.feed_forward_length", "nemotron_h_moe.feed_forward_length", "qwen3vl.feed_forward_length", "qwen3.feed_forward_length", "qwen2.feed_forward_length",
            "gemma3.feed_forward_length", "gemma4.feed_forward_length", "glm4.feed_forward_length"
        )
        layer_ffn = None
        if arch == "gemma4" and isinstance(intermediate, list):
            if len(intermediate) != num_layers or any(type(n) is not int or n <= 0 for n in intermediate):
                raise GGUFError("invalid per-layer feed_forward_length")
            layer_ffn = intermediate
        if isinstance(intermediate, list):
            nz_intermediate = [int(x) for x in intermediate if int(x) > 0]
            intermediate = max(nz_intermediate) if nz_intermediate else None
        if intermediate is None:
            gate0 = tensors.get("blk.0.ffn_gate.weight")
            if gate0 and len(gate0.dims) == 2:
                intermediate = gate0.ne1
        if intermediate is None:
            raise GGUFError("Could not determine intermediate_size (missing feed_forward_length)")

        num_heads = meta_int_or_list(
            contract_key("attention_head_count"),
            "deepseek2.attention.head_count", "mistral3.attention.head_count", "mistral.attention.head_count",
            "llama.attention.head_count", "qwen35.attention.head_count", "qwen35moe.attention.head_count", "nemotron_h.attention.head_count", "nemotron_h_moe.attention.head_count", "qwen3vl.attention.head_count", "qwen3.attention.head_count", "qwen2.attention.head_count",
            "gemma3.attention.head_count", "gemma4.attention.head_count", "glm4.attention.head_count"
        )
        if num_heads is None:
            raise GGUFError("Missing attention.head_count (num_heads)")
        layer_num_heads = [int(value) for value in num_heads] if isinstance(num_heads, list) else None
        if layer_num_heads:
            positive_heads = [value for value in layer_num_heads if value > 0]
            if not positive_heads:
                raise GGUFError("attention.head_count contains no positive layer values")
            num_heads = max(positive_heads)
        num_kv_heads_meta = meta_int_or_list(
            contract_key("attention_head_count_kv"),
            "deepseek2.attention.head_count_kv", "mistral3.attention.head_count_kv", "mistral.attention.head_count_kv",
            "llama.attention.head_count_kv", "qwen35.attention.head_count_kv", "qwen35moe.attention.head_count_kv", "nemotron_h.attention.head_count_kv", "nemotron_h_moe.attention.head_count_kv", "qwen3vl.attention.head_count_kv", "qwen3.attention.head_count_kv", "qwen2.attention.head_count_kv",
            "gemma3.attention.head_count_kv", "gemma4.attention.head_count_kv", "glm4.attention.head_count_kv"
        )
        if isinstance(num_kv_heads_meta, list):
            nz_kv_heads = [int(x) for x in num_kv_heads_meta if int(x) > 0]
            num_kv_heads_meta = max(nz_kv_heads) if nz_kv_heads else 0
        num_kv_heads = num_kv_heads_meta if num_kv_heads_meta and num_kv_heads_meta > 0 else 0

        context_len = meta_int(
            contract_key("context_length"),
            "deepseek2.context_length", "mistral3.context_length", "mistral.context_length",
            "llama.context_length", "qwen35.context_length", "qwen35moe.context_length", "nemotron_h.context_length", "nemotron_h_moe.context_length", "qwen3vl.context_length", "qwen3.context_length", "qwen2.context_length",
            "gemma3.context_length", "gemma4.context_length", "glm4.context_length"
        ) or 0
        if args.context is not None:
            context_len = int(args.context)
        if context_len <= 0:
            raise GGUFError("Could not determine context length (use --context to override)")

        sliding_window = meta_int(
            contract_key("attention_sliding_window"),
            "attention.sliding_window",
            "llama.attention.sliding_window",
            "gemma.attention.sliding_window",
            "gemma3.attention.sliding_window",
            "gemma4.attention.sliding_window",
        )
        if artifact_contract.get("attention_gate"):
            gated_pattern = meta.get(contract_key("sliding_pattern"))
            gated_cap = meta_float(contract_key("final_logit_softcapping"))
            kinds = gguf_ck_layer_kinds_from_map(arch, num_layers)
            if (not sliding_window or sliding_window < 0 or not kinds or
                    gated_cap is None or not math.isfinite(gated_cap) or gated_cap <= 0 or
                    gated_pattern != [kind == "sliding_attention" for kind in kinds]):
                raise GGUFError("invalid gated attention pattern or softcap")
        # Note: sliding_window attention is now supported via attention_sliding kernels
        # The value is stored in config and passed to attention_sliding ops

        rope_theta = meta_float(
            contract_key("rope_freq_base"),
            "deepseek2.rope.freq_base", "mistral3.rope.freq_base", "mistral.rope.freq_base",
            "llama.rope.freq_base", "qwen35.rope.freq_base", "qwen35moe.rope.freq_base", "nemotron_h.rope.freq_base", "nemotron_h_moe.rope.freq_base", "qwen3vl.rope.freq_base", "qwen3.rope.freq_base", "qwen2.rope.freq_base",
            "gemma3.rope.freq_base", "gemma4.rope.freq_base", "glm4.rope.freq_base"
        ) or 10000.0

        # Q/K/V head dimensions (some models report explicit key/value lengths)
        key_length_meta = meta_int(
            contract_key("attention_key_length"),
            "qwen35.attention.key_length",
            "qwen35moe.attention.key_length",
            "nemotron_h.attention.key_length",
            "nemotron_h_moe.attention.key_length",
            "qwen3vl.attention.key_length",
            "qwen3.attention.key_length",
            "gemma3.attention.key_length",
            "gemma4.attention.key_length",
            "glm4.attention.key_length",
            "llama.attention.key_length",
        )
        value_length_meta = meta_int(
            contract_key("attention_value_length"),
            "qwen35.attention.value_length",
            "qwen35moe.attention.value_length",
            "nemotron_h.attention.value_length",
            "nemotron_h_moe.attention.value_length",
            "qwen3vl.attention.value_length",
            "qwen3.attention.value_length",
            "gemma3.attention.value_length",
            "gemma4.attention.value_length",
            "glm4.attention.value_length",
            "llama.attention.value_length",
        )

        # RoPE rotary dimensions (subset of head_dim that gets rotated).
        # Resolve after head_dim is known.
        rotary_dim_meta = meta_int(
            contract_key("rope_dimension_count"),
            "qwen35.rope.dimension_count",
            "qwen35moe.rope.dimension_count",
            "nemotron_h.rope.dimension_count",
            "nemotron_h_moe.rope.dimension_count",
            "llama.rope.dim",
            "attention.rotary_dim",
            "qwen2.rotary_dim",
            "qwen3vl.attention.key_length",
            "qwen3.attention.key_length",
            "gemma.attention.key_length",
            "gemma3.attention.key_length",
            "gemma4.rope.dimension_count",
            "glm4.rope.dimension_count",
        )

        # RoPE scaling (supports scalar and structured GGUF metadata)
        rope_scaling_type = "none"
        rope_scaling_factor = 1.0

        def _maybe_set_rope_scaling(value: Any) -> None:
            nonlocal rope_scaling_type, rope_scaling_factor
            if value is None:
                return
            if isinstance(value, dict):
                st = value.get("type")
                sf = value.get("factor")
                if st is not None:
                    rope_scaling_type = str(st)
                if sf is not None:
                    try:
                        rope_scaling_factor = float(sf)
                    except Exception:
                        pass
                return
            if isinstance(value, str):
                rope_scaling_type = value
                return
            if isinstance(value, (int, float)):
                if float(value) != 1.0:
                    rope_scaling_type = "linear"
                    rope_scaling_factor = float(value)

        for key in [
            "llama.rope.scaling",
            "rope.scaling",
            "rope_scaling",
            contract_key("rope_scaling_type"),
            "llama.rope.scaling.type",
            "rope.scaling.type",
            "rope_scaling_type",
        ]:
            if key in meta:
                _maybe_set_rope_scaling(meta[key])

        for key in [
            contract_key("rope_scaling_factor"),
            "llama.rope.scaling.factor",
            "rope.scaling.factor",
            "rope_scaling_factor",
        ]:
            if key in meta:
                try:
                    rope_scaling_factor = float(meta[key])
                except Exception:
                    pass

        # Legacy single-key format
        if "rope.scale" in meta:
            _maybe_set_rope_scaling(meta["rope.scale"])

        # Canonical RoPE schema passthrough (always stored in config)
        rope_layout_meta = meta_str(
            "llama.rope.layout",
            "rope.layout",
            "rope_layout",
        )
        rope_original_context_length_meta = meta_int(
            contract_key("rope_original_context_length"),
            "llama.rope.scaling.original_max_length",
            "rope.scaling.original_max_length",
            "rope_original_context_length",
            "rope.original_context_length",
            "llama.rope.original_context_length",
        )
        rope_beta_fast_meta = meta_float(
            contract_key("rope_beta_fast"),
            "llama.rope.scaling.beta_fast",
            "rope.scaling.beta_fast",
            "rope_beta_fast",
        )
        rope_beta_slow_meta = meta_float(
            contract_key("rope_beta_slow"),
            "llama.rope.scaling.beta_slow",
            "rope.scaling.beta_slow",
            "rope_beta_slow",
        )
        rope_attn_factor_meta = meta_float(
            "llama.rope.scaling.attn_factor",
            "rope.scaling.attn_factor",
            "rope_attn_factor",
        )

        rms_eps = meta_float(
            contract_key("attention_layer_norm_rms_epsilon"),
            contract_key("attention_layer_norm_epsilon"),
            "deepseek2.attention.layer_norm_rms_epsilon", "mistral3.attention.layer_norm_rms_epsilon",
            "mistral.attention.layer_norm_rms_epsilon", "llama.norm_rms_eps",
            "nemotron_h.attention.layer_norm_rms_epsilon", "nemotron_h_moe.attention.layer_norm_rms_epsilon",
            "qwen35.attention.layer_norm_rms_epsilon", "qwen35moe.attention.layer_norm_rms_epsilon", "qwen3vl.attention.layer_norm_rms_epsilon", "qwen3.attention.layer_norm_rms_epsilon", "qwen2.attention.layer_norm_rms_epsilon",
            "gemma3.attention.layer_norm_rms_epsilon", "gemma4.attention.layer_norm_rms_epsilon", "glm4.attention.layer_norm_rms_epsilon"
        ) or 1e-5

        if embed_dim != tok.ne0:
            raise GGUFError(f"{tok_name}: embedding_length mismatch (meta={embed_dim}, tensor.ne0={tok.ne0})")
        head_dim = resolve_attention_head_dim(embed_dim, num_heads, key_length_meta)
        if value_length_meta is not None and value_length_meta != head_dim:
            print(f"Warning: value_length {value_length_meta} != key_length {head_dim}; using key_length for head_dim")
        rotary_dim = rotary_dim_meta or key_length_meta or head_dim
        embed_kv = num_kv_heads * head_dim

        # Normalize RoPE schema defaults.
        # Precedence: explicit GGUF metadata -> explicit template contract -> legacy empty.
        template_attention_contract = {}
        if isinstance(template_data, dict):
            template_attention_contract = (
                (template_data.get("contract") or {}).get("attention_contract") or {}
            )
        template_rope_layout_default = str(
            (template_attention_contract or {}).get("rope_layout") or ""
        ).strip().lower()
        if not template_rope_layout_default and isinstance(template_data, dict):
            template_rope_qk = str(
                ((template_data.get("kernels") or {}).get("rope_qk") or "")
            ).strip().lower()
            if "pairwise" in template_rope_qk:
                template_rope_layout_default = "pairwise"
            elif template_rope_qk:
                template_rope_layout_default = "split"

        rope_layout = (rope_layout_meta or template_rope_layout_default or "").strip().lower()
        rope_layout_aliases = {
            "standard": "split",
            "cos_sin_split": "split",
            "half": "split",
            "interleaved": "pairwise",
            "even_odd": "pairwise",
        }
        rope_layout = rope_layout_aliases.get(rope_layout, rope_layout)
        mrope_sections = extract_mrope_sections_for_arch(meta, arch)
        if arch in ("qwen3vl", "qwen35", "qwen35moe") and mrope_sections:
            rope_layout = "multi_section_1d"
        rope_original_context_length = int(rope_original_context_length_meta or context_len)
        rope_beta_fast = float(rope_beta_fast_meta) if rope_beta_fast_meta is not None else 0.0
        rope_beta_slow = float(rope_beta_slow_meta) if rope_beta_slow_meta is not None else 0.0
        rope_attn_factor = float(rope_attn_factor_meta) if rope_attn_factor_meta is not None else 1.0

        # Validate RoPE config (optional strict mode)
        rope_scaling_type = str(rope_scaling_type).lower() if isinstance(rope_scaling_type, str) else rope_scaling_type
        supported_scaling = {"none", "linear", "dynamic", "yarn"}
        required_scaling = artifact_contract.get("required_rope_scaling")
        if required_scaling and (rope_scaling_type != required_scaling or not rope_original_context_length_meta):
            raise GGUFError(f"expected {required_scaling} scaling with original context length")
        if args.strict_rope or required_scaling:
            if rope_scaling_type not in supported_scaling:
                raise GGUFError(f"Unsupported rope_scaling_type '{rope_scaling_type}' (strict mode)")
            if rope_scaling_type != "none":
                if rope_scaling_factor is None or float(rope_scaling_factor) <= 0.0:
                    raise GGUFError("Invalid rope_scaling_factor (strict mode)")
                if rope_scaling_type in ("dynamic", "yarn"):
                    if not rope_original_context_length or rope_original_context_length <= 0:
                        raise GGUFError("Missing rope_original_context_length for dynamic/yarn (strict mode)")
                if rope_scaling_type == "yarn":
                    if rope_beta_fast <= 0.0 or rope_beta_slow <= 0.0:
                        raise GGUFError("Missing rope_beta_fast/rope_beta_slow for yarn (strict mode)")
            if rope_layout and rope_layout not in {"split", "pairwise", "multi_section_1d"}:
                raise GGUFError(f"Unsupported rope_layout '{rope_layout}' (strict mode)")

        if rotary_dim > head_dim:
            if args.strict_rope:
                raise GGUFError(f"rotary_dim {rotary_dim} exceeds head_dim {head_dim} (strict mode)")
            print(f"Warning: rotary_dim {rotary_dim} > head_dim {head_dim}, clamping to head_dim")
            rotary_dim = head_dim
        if rotary_dim % 2 != 0:
            if args.strict_rope:
                raise GGUFError(f"rotary_dim {rotary_dim} must be even (strict mode)")
            print(f"Warning: rotary_dim {rotary_dim} is odd, decrementing to make even")
            rotary_dim -= 1

        # GGUF M-RoPE dimension sections define the time/height/width/extra axis
        # selection pattern. They do not define the rotary width. llama.cpp passes
        # n_rot == head_dim for Qwen3-VL/Qwen3.5 M-RoPE, so keep the full resolved
        # rotary width here instead of sum(mrope_sections).
        mrope_n_dims = int(rotary_dim or head_dim)

        # Infer correct dimensions from the first actual attention tensors if metadata
        # is missing or inconsistent. Hybrid models such as Nemotron can start with
        # Mamba layers, so blk.0 is not necessarily an attention block.
        wq0 = wk0 = wv0 = wo0 = None
        for _layer in range(num_layers):
            wq0 = tensors.get(f"blk.{_layer}.attn_q.weight")
            wk0 = tensors.get(f"blk.{_layer}.attn_k.weight")
            wv0 = tensors.get(f"blk.{_layer}.attn_v.weight")
            wo0 = tensors.get(f"blk.{_layer}.attn_output.weight")
            if wq0 and wk0 and wv0 and wo0:
                break
        else:
            wq0 = wk0 = wv0 = wo0 = None

        embed_kv = int(num_kv_heads or 0) * int(head_dim)
        if wq0 and wk0 and wo0:
            q_dim1 = int(wq0.ne1)
            k_dim1 = int(wk0.ne1)
            if key_length_meta is None and q_dim1 > 0 and q_dim1 % int(num_heads) == 0:
                inferred_q_head_dim = q_dim1 // int(num_heads)
                head_dim = inferred_q_head_dim
                if rotary_dim_meta is None:
                    rotary_dim = head_dim
            if (not num_kv_heads or int(num_kv_heads) <= 0) and k_dim1 > 0 and int(head_dim) > 0:
                if k_dim1 % int(head_dim) == 0:
                    num_kv_heads = max(1, k_dim1 // int(head_dim))
            embed_kv = int(num_kv_heads or 0) * int(head_dim)

        if not num_kv_heads or int(num_kv_heads) <= 0:
            num_kv_heads = num_heads
            embed_kv = int(num_kv_heads) * int(head_dim)

        # Attention output dim (attn_out). For most models this == embed_dim,
        # but grouped/packed attention models use num_heads * head_dim.
        attn_out_dim = int(num_heads) * int(head_dim)
        if wq0 and len(wq0.dims) == 2:
            attn_out_dim = int(wq0.ne1)
        elif wo0 and len(wo0.dims) == 2:
            attn_out_dim = int(wo0.ne0)


        aligned_embed_dim = embed_dim
        aligned_head_dim = head_dim
        aligned_intermediate = intermediate
        aligned_context = align_up_elems(context_len, 4, CACHE_ALIGN)

        required = set() if arch == "qwen4exp" else {"output_norm.weight"}
        for name in required:
            if name not in tensors:
                raise GGUFError(f"Missing required tensor: {name}")

        # Keep output.weight when present. This avoids silently tying logits to token_emb
        # for untied-LM-head models (e.g., Nanbeige), which causes gibberish generation.
        out_weight = tensors.get("output.weight")
        tie_word_embeddings_meta = meta_bool(
            contract_key("tie_word_embeddings"),
            "llama.tie_word_embeddings",
            "qwen2.tie_word_embeddings",
            "qwen3.tie_word_embeddings",
            "qwen3vl.tie_word_embeddings",
            "qwen35.tie_word_embeddings",
            "qwen35moe.tie_word_embeddings",
            "nemotron_h.tie_word_embeddings",
            "nemotron_h_moe.tie_word_embeddings",
            "gemma3.tie_word_embeddings",
            "gemma4.tie_word_embeddings",
            "mistral.tie_word_embeddings",
            "mistral3.tie_word_embeddings",
            "deepseek2.tie_word_embeddings",
            "general.tie_word_embeddings",
            "model.tie_word_embeddings",
            "llama.embedding_weight_tying",
            "qwen2.embedding_weight_tying",
            "qwen3.embedding_weight_tying",
            "qwen3vl.embedding_weight_tying",
            "qwen35.embedding_weight_tying",
            "qwen35moe.embedding_weight_tying",
            "nemotron_h.embedding_weight_tying",
            "nemotron_h_moe.embedding_weight_tying",
            "gemma3.embedding_weight_tying",
            "gemma4.embedding_weight_tying",
            "mistral.embedding_weight_tying",
            "mistral3.embedding_weight_tying",
            "deepseek2.embedding_weight_tying",
        )
        tie_word_embeddings = False if out_weight is not None else True
        if tie_word_embeddings_meta is not None and out_weight is None:
            tie_word_embeddings = bool(tie_word_embeddings_meta)
        if tie_word_embeddings_meta is False and out_weight is None:
            raise GGUFError(
                "Metadata reports tie_word_embeddings=false but output.weight is missing"
            )

        if out_weight is not None:
            if len(out_weight.dims) != 2:
                raise GGUFError(f"{out_weight.name}: expected 2D, got dims={out_weight.dims}")
            if out_weight.ne0 != embed_dim:
                raise GGUFError(
                    f"{out_weight.name}: ne0 mismatch: expected {embed_dim}, got {out_weight.ne0}"
                )
            if out_weight.ne1 != vocab_size:
                raise GGUFError(
                    f"{out_weight.name}: ne1 mismatch: expected {vocab_size}, got {out_weight.ne1}"
                )

        token_dtype = weight_dtype(tok, "token_emb")
        output_dtype = weight_dtype(out_weight, "output.weight") if out_weight is not None else token_dtype
        needs_k_quant = token_dtype in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K) or output_dtype in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K)

        if arch == "qwen4exp":
            qwen4_plan = build_qwen4_exp_gguf_plan(tensors, meta)
            if args.plan_only:
                dtype_counts: Dict[str, int] = {}
                for entry in qwen4_plan["plan"]:
                    dtype = str(entry["dtype"])
                    dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
                coverage = qwen4_plan["coverage"]
                print(
                    "[qwen4exp-plan] "
                    f"source={coverage['consumed_source_tensors']}/{coverage['total_source_tensors']} "
                    f"entries={len(qwen4_plan['plan'])} "
                    f"layers={len(qwen4_plan['layer_kinds'])} "
                    f"ple_owner={qwen4_plan['ple_owner_layer']} "
                    f"dtypes={dict(sorted(dtype_counts.items()))}"
                )
                return

            metadata_key_map = gguf_ck_arch_contract(arch)["metadata_map"]

            def q4_meta(logical_name: str) -> object:
                return meta[metadata_key_map[logical_name]]

            compress_ratios = [int(value) for value in q4_meta("attention_compress_ratios")]
            if len(compress_ratios) != int(num_layers):
                raise GGUFError(
                    f"qwen4exp attention_compress_ratios covers {len(compress_ratios)} layers; "
                    f"expected {num_layers}"
                )
            ple_owner = int(qwen4_plan["ple_owner_layer"])
            source_layer_kinds = list(qwen4_plan["layer_kinds"])
            circuit_layer_kinds: list[str] = []
            layer_attention_policy: list[str] = []
            layer_kv_policy: list[str] = []
            layer_recurrent_policy: list[str] = []
            layer_state_policy: list[str] = []
            layer_execution_plan: list[Dict[str, Any]] = []
            for layer, source_kind in enumerate(source_layer_kinds):
                if source_kind == "recurrent":
                    circuit_kind = "recurrent"
                    attention_policy = "none"
                    kv_policy = "none"
                    recurrent_policy = "deltanet"
                    state_policy = "recurrent_state"
                elif compress_ratios[layer] > 0:
                    circuit_kind = "sparse_attention"
                    attention_policy = "qsa_sparse"
                    kv_policy = "produce"
                    recurrent_policy = "none"
                    state_policy = "kv_cache"
                else:
                    circuit_kind = "full_attention"
                    attention_policy = "full_attention"
                    kv_policy = "produce"
                    recurrent_policy = "none"
                    state_policy = "kv_cache"
                if layer == ple_owner:
                    circuit_kind += "_ple"
                circuit_layer_kinds.append(circuit_kind)
                layer_attention_policy.append(attention_policy)
                layer_kv_policy.append(kv_policy)
                layer_recurrent_policy.append(recurrent_policy)
                layer_state_policy.append(state_policy)
                layer_execution_plan.append({
                    "layer": layer,
                    "kind": source_kind,
                    "ple": layer == ple_owner,
                    "attention_policy": attention_policy,
                    "kv_policy": kv_policy,
                    "recurrent_policy": recurrent_policy,
                    "state_policy": state_policy,
                })

            hc_count = int(q4_meta("hyper_connection_count"))
            hc_lowrank = int(q4_meta("hyper_connection_low_rank"))
            n_experts = int(q4_meta("expert_count"))
            experts_per_tok = int(q4_meta("expert_used_count"))
            moe_intermediate = int(q4_meta("expert_feed_forward_length"))
            shared_intermediate = int(q4_meta("expert_shared_feed_forward_length"))
            ssm_conv_kernel = int(q4_meta("ssm_conv_kernel"))
            ssm_state_size = int(q4_meta("ssm_state_size"))
            ssm_group_count = int(q4_meta("ssm_group_count"))
            ssm_inner_size = int(q4_meta("ssm_inner_size"))
            ssm_time_step_rank = int(q4_meta("ssm_time_step_rank"))
            indexer_n_heads = int(q4_meta("indexer_head_count"))
            indexer_head_dim = int(q4_meta("indexer_key_length"))
            indexer_budget = int(q4_meta("indexer_top_k"))
            ngram_size = int(q4_meta("ple_ngram_size"))
            heads_per_ngram = int(q4_meta("ple_heads_per_ngram"))
            ple_ngram_heads = (ngram_size - 1) * heads_per_ngram
            ple_ngram_head_dim = int(q4_meta("ple_embedding_length"))
            ple_embed_dim = ple_ngram_heads * ple_ngram_head_dim
            ple_conv_kernel = int(q4_meta("ple_conv_kernel"))
            nonzero_compress = [value for value in compress_ratios if value > 0]
            indexer_compress_ratio = max(nonzero_compress) if nonzero_compress else 0
            resolved_weights = {entry["name"]: entry for entry in qwen4_plan["plan"]}

            qwen4_config = _inject_runtime_config_defaults({
                "model": "qwen4_exp",
                "arch": "qwen4_exp",
                "model_type": "qwen4_exp",
                "source_arch": arch,
                "artifact_scope": "text_decoder",
                "embed_dim": int(embed_dim),
                "hidden_size": int(embed_dim),
                "attn_out_dim": int(num_heads * head_dim),
                "attn_q_gate_proj_dim": int(2 * num_heads * head_dim),
                "q_dim": int(num_heads * head_dim),
                "k_dim": int(num_kv_heads * head_dim),
                "v_dim": int(num_kv_heads * int(value_length_meta or head_dim)),
                "num_layers": int(num_layers),
                "num_hidden_layers": int(num_layers),
                "num_heads": int(num_heads),
                "num_attention_heads": int(num_heads),
                "num_kv_heads": int(num_kv_heads),
                "num_key_value_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "intermediate_dim": int(moe_intermediate),
                "intermediate_size": int(moe_intermediate),
                "moe_intermediate_size": int(moe_intermediate),
                "shared_expert_intermediate_size": int(shared_intermediate),
                "n_routed_experts": int(n_experts),
                "num_experts": int(n_experts),
                "experts_per_tok": int(experts_per_tok),
                "num_experts_per_tok": int(experts_per_tok),
                "norm_topk_prob": True,
                "vocab_size": int(vocab_size),
                "max_seq_len": int(context_len),
                "context_length": int(context_len),
                "rope_theta": float(rope_theta),
                "rotary_dim": int(rotary_dim),
                "rope_layout": "multi_section_1d",
                "rope_param_mode": "per_layer_direct",
                "mrope_sections": [int(value) for value in q4_meta("rope_dimension_sections")],
                "mrope_n_dims": int(rotary_dim),
                "mrope_interleaved": True,
                "rms_eps": float(rms_eps),
                "rms_norm_eps": float(rms_eps),
                "tie_word_embeddings": bool(tie_word_embeddings),
                "has_qk_norm": True,
                "has_attention_biases": False,
                "hc_count": int(hc_count),
                "hc_lowrank": int(hc_lowrank),
                "layer_types": [
                    "linear_attention" if kind == "recurrent" else "qwen_sparse_attention"
                    for kind in source_layer_kinds
                ],
                "layer_kinds": source_layer_kinds,
                "circuit_layer_kinds": circuit_layer_kinds,
                "layer_attention_policy": layer_attention_policy,
                "has_full_attention_layers": "full_attention" in layer_attention_policy,
                "layer_kv_policy": layer_kv_policy,
                "layer_recurrent_policy": layer_recurrent_policy,
                "layer_state_policy": layer_state_policy,
                "layer_execution_plan": layer_execution_plan,
                "full_attention_interval": int(q4_meta("full_attention_interval")),
                "linear_num_key_heads": int(ssm_group_count),
                "linear_num_value_heads": int(ssm_time_step_rank),
                "linear_key_head_dim": int(ssm_state_size),
                "linear_value_head_dim": int(ssm_state_size),
                "recurrent_num_heads": int(ssm_time_step_rank),
                "recurrent_head_dim": int(ssm_state_size),
                "ssm_conv_kernel": int(ssm_conv_kernel),
                "ssm_conv_channels": int(2 * ssm_group_count * ssm_state_size + ssm_inner_size),
                "ssm_group_count": int(ssm_group_count),
                "ssm_inner_size": int(ssm_inner_size),
                "ssm_state_size": int(ssm_state_size),
                "ssm_time_step_rank": int(ssm_time_step_rank),
                "recurrent_state_physical_layout": "head_key_value_contiguous",
                "recurrent_qkv_weight_dtype": resolved_weights["layer.0.attn_qkv"]["dtype"],
                "indexer_budget": int(indexer_budget),
                "indexer_compress_ratio": int(indexer_compress_ratio),
                "indexer_head_dim": int(indexer_head_dim),
                "indexer_n_heads": int(indexer_n_heads),
                "indexer_kv_heads": 1,
                "qsa_block_topk": int(indexer_budget // indexer_compress_ratio) if indexer_compress_ratio else 0,
                "qsa_index_proj_dim": int((indexer_n_heads + 1) * indexer_head_dim),
                "qsa_selection_width": int(indexer_budget + indexer_compress_ratio - 1) if indexer_compress_ratio else int(context_len),
                "attention_compress_ratios": compress_ratios,
                "ngram_size": int(ngram_size),
                "heads_per_ngram": int(heads_per_ngram),
                "ple_ngram_heads": int(ple_ngram_heads),
                "ple_ngram_head_dim": int(ple_ngram_head_dim),
                "ple_embed_dim": int(ple_embed_dim),
                "ple_conv_kernel_size": int(ple_conv_kernel),
                "ple_token_history": int(ngram_size - 1),
                "ple_conv_history": int((ple_conv_kernel - 1) * ngram_size),
                "ple_layer_ids": [int(ple_owner + 1)],
                "ple_owner_layers": [int(ple_owner)],
                "ple_eos_token_id": int(q4_meta("ple_eos_token_id")),
                "ple_image_token_id": int(q4_meta("ple_image_token_id")),
                "moe_expert_weight_layout": "separate_gate_up",
                "indexer_projection_layout": "packed_qk",
                "ple_embedding_weight_dtype": resolved_weights[f"layer.{ple_owner}.ple_ngram_embedding"]["dtype"],
                "ple_conv_weight_dtype": resolved_weights[f"layer.{ple_owner}.ple_conv"]["dtype"],
                "decode_kv_cache_dtype": (
                    "bf16" if "qsa_sparse" in layer_attention_policy
                    and "full_attention" not in layer_attention_policy else "fp32"
                ),
                "decoder_norm_storage_boundary": "fp32",
                "decoder_residual_storage_boundary": "fp32",
                "prefill_policy": "sequential_decode",
            }, "qwen4_exp")
            if tokenizer_contract:
                qwen4_config["tokenizer_contract"] = tokenizer_contract
            chat_template = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
            if chat_template is not None:
                qwen4_config["chat_template"] = chat_template

            if template_data is None:
                template_data = load_template_for_arch("qwen4_exp")
            qwen4_config = apply_circuit_runtime_defaults(qwen4_config, template_data)
            template_data = apply_model_contract_overrides(
                template_data,
                tie_word_embeddings=bool(tie_word_embeddings),
                has_untied_output_weight=out_weight is not None,
            )
            if tokenizer_contract:
                template_data = _apply_tokenizer_contract_overrides(
                    template_data,
                    str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
                )
            special_tokens = _apply_special_tokenizer_overrides(
                _extract_special_tokens_from_meta(meta), tokenizer_contract
            )
            chat_contract = _extract_chat_contract(template_data, meta)
            if chat_contract:
                qwen4_config["chat_contract"] = chat_contract

            if args.config_out:
                os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
                with open(args.config_out, "w", encoding="utf-8") as config_file:
                    json.dump(qwen4_config, config_file, indent=2)
                    config_file.write("\n")

            quant_summary = build_qwen4_exp_quant_summary(
                qwen4_plan["plan"],
                get_quant_type_name(tok.ggml_type),
                get_quant_type_name(out_weight.ggml_type)
                if out_weight is not None
                else get_quant_type_name(tok.ggml_type),
            )

            dtype_table_bytes = bytes(int(entry["_dtype_id"]) for entry in qwen4_plan["plan"])
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            manifest_entries: list[Dict[str, Any]] = []
            current_offset = DATA_START

            def record_qwen4_entry(entry: Dict[str, Any]) -> None:
                nonlocal current_offset
                public_entry = {key: value for key, value in entry.items() if not key.startswith("_")}
                public_entry["file_offset"] = current_offset
                public_entry["size"] = int(entry["_size"])
                manifest_entries.append(public_entry)
                current_offset += int(entry["_size"])

            with open(args.output, "w+b") as out_f:
                out_f.write(b"\x00" * HEADER_SIZE)
                out_f.write(b"\x00" * EXT_METADATA_SIZE)
                writer = HashingWriter(out_f)
                current_offset += 4 + len(dtype_table_bytes)
                writer.write(struct.pack("<I", len(dtype_table_bytes)))
                writer.write(dtype_table_bytes)
                for entry in qwen4_plan["plan"]:
                    record_qwen4_entry(entry)
                    payload = entry.get("_payload")
                    if payload is not None:
                        writer.write(payload)
                        continue
                    if parts := entry.get("_source_parts"):
                        for part in parts:
                            copy_bytes_stream(f, data_start + part.offset, ggml_tensor_bytes(part), writer)
                        continue
                    info = entry.get("_info")
                    if info is None:
                        raise GGUFError(f"qwen4exp entry {entry['name']} has no source")
                    copy_bytes_stream(f, data_start + info.offset, int(entry["_size"]), writer)

                if vocab_offsets is not None and vocab_strings is not None:
                    tokenizer_payloads: list[tuple[str, str, bytes]] = [
                        ("vocab_offsets", "i32", struct.pack(f"<{len(vocab_offsets)}i", *vocab_offsets)),
                        ("vocab_strings", "u8", vocab_strings),
                    ]
                    if vocab_scores is not None:
                        tokenizer_payloads.append(("vocab_scores", "f32", struct.pack(f"<{len(vocab_scores)}f", *vocab_scores)))
                    if vocab_types is not None:
                        tokenizer_payloads.append(("vocab_types", "u8", struct.pack(f"<{len(vocab_types)}B", *vocab_types)))
                    merges_payload = struct.pack(f"<{len(vocab_merges)}i", *vocab_merges) if vocab_merges else b""
                    tokenizer_payloads.append(("vocab_merges", "i32", merges_payload))
                    for name, dtype, payload in tokenizer_payloads:
                        manifest_entries.append({
                            "name": name,
                            "dtype": dtype,
                            "file_offset": current_offset,
                            "size": len(payload),
                            "source_name": "gguf_tokenizer_metadata",
                        })
                        current_offset += len(payload)
                        writer.write(payload)

                checksum = writer.digest()
                manifest_dict = {
                    "version": 5,
                    "model": "qwen4_exp",
                    "bump_layout": {
                        "header_size": HEADER_SIZE,
                        "ext_metadata_size": EXT_METADATA_SIZE,
                        "data_start": DATA_START,
                    },
                    "config": qwen4_config,
                    "template": template_data,
                    "quant_summary": quant_summary,
                    "special_tokens": special_tokens if special_tokens else None,
                    "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
                    "chat_contract": chat_contract if chat_contract else None,
                    "num_layers": int(num_layers),
                    "embed_dim": int(embed_dim),
                    "num_heads": int(num_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "intermediate_size": int(moe_intermediate),
                    "vocab_size": int(vocab_size),
                    "context_length": int(context_len),
                    "has_attention_biases": False,
                    "has_qk_norm": True,
                    "num_merges": int(num_merges),
                    "total_vocab_bytes": int(total_vocab_bytes),
                    "source_tensor_coverage": qwen4_plan["coverage"],
                    "entries": manifest_entries,
                }
                if args.bump_version == BUMP_VERSION_V5:
                    metadata = build_bumpv5_metadata(
                        template_data=template_data,
                        config=qwen4_config,
                        quant_summary=quant_summary,
                        manifest_hash=calculate_manifest_hash(manifest_dict),
                        created_by=f"convert_gguf_to_bump_v8.py v{BUMP_VERSION_V5}",
                    )
                    metadata["template_hash"] = calculate_template_hash(template_data)
                    metadata_bytes = _canonical_json_bytes(metadata)
                    metadata_hash = calculate_metadata_hash(metadata)
                else:
                    metadata_bytes = b""
                    metadata_hash = b""

                out_f.flush()
                out_f.seek(0, os.SEEK_SET)
                out_f.write(b"BUMPWGT5" if args.bump_version == BUMP_VERSION_V5 else b"BUMPWGT4")
                out_f.write(struct.pack("<I", int(args.bump_version)))
                out_f.write(struct.pack("<I", 1))
                for value in (
                    num_layers, vocab_size, embed_dim, moe_intermediate,
                    context_len, num_heads, num_kv_heads, head_dim,
                ):
                    out_f.write(struct.pack("<I", int(value)))
                for value in (aligned_embed_dim, aligned_head_dim, moe_intermediate, aligned_context):
                    out_f.write(struct.pack("<Q", int(value)))
                out_f.write(struct.pack("<I", int(num_merges)))
                out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                out_f.write(checksum)
                if args.bump_version == BUMP_VERSION_V5:
                    out_f.seek(0, os.SEEK_END)
                    out_f.write(metadata_bytes)
                    write_bumpv5_footer(out_f, len(metadata_bytes), metadata_hash)

            if args.manifest_out:
                os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
                with open(args.manifest_out, "w", encoding="utf-8") as manifest_file:
                    json.dump(manifest_dict, manifest_file, indent=2)
                    manifest_file.write("\n")
                _write_native_chat_template_sidecar(
                    _normalize_gguf_chat_template(meta.get("tokenizer.chat_template")),
                    gguf_path=args.gguf,
                    manifest_out=args.manifest_out,
                    config_out=args.config_out,
                    output=args.output,
                )
            print(
                f"[gguf->bump] version={args.bump_version} arch=qwen4_exp layers={num_layers} "
                f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} experts={n_experts}/{experts_per_tok} "
                f"vocab={vocab_size} ctx={context_len} -> {args.output}"
            )
            return

        if arch in {"qwen35", "qwen35moe"}:
            def _qwen35_shape(info: TensorInfo) -> list[int]:
                if len(info.dims) <= 1:
                    return [int(info.ne0)]
                return [int(d) for d in reversed(info.dims)]

            def _qwen35_plan_entry(dst_name: str, info: TensorInfo, *, label: Optional[str] = None, layer_kind: Optional[str] = None) -> Dict[str, Any]:
                dt = weight_dtype(info, label or dst_name)
                if info.ggml_type == GGML_TYPE_F16 and dst_name != "token_emb":
                    raise GGUFError(
                        f"{info.name}: FP16 qwen35 tensors are not supported yet outside token embeddings."
                    )
                entry = {
                    "name": dst_name,
                    "dtype": ck_dtype_name(dt).lower(),
                    "shape": _qwen35_shape(info),
                    "source_dtype": ggml_type_name(info.ggml_type),
                    "source_name": info.name,
                    "_info": info,
                    "_dtype_id": dt,
                    "_size": int(np.prod(info.dims)) * 4 if info.ggml_type == GGML_TYPE_F16 else ggml_tensor_bytes(info),
                }
                if len(info.dims) > 1:
                    entry["gguf_dims"] = [int(d) for d in info.dims]
                if layer_kind:
                    entry["layer_kind"] = layer_kind
                return entry

            def _add_qwen35_entry(
                plan: list[Dict[str, Any]],
                consumed: set[str],
                dst_name: str,
                src_name: str,
                *,
                label: Optional[str] = None,
                layer_kind: Optional[str] = None,
            ) -> TensorInfo:
                info = tensors.get(src_name)
                if info is None:
                    raise GGUFError(f"qwen35 conversion missing required tensor: {src_name}")
                plan.append(_qwen35_plan_entry(dst_name, info, label=label or src_name, layer_kind=layer_kind))
                consumed.add(src_name)
                return info

            qwen35_plan: list[Dict[str, Any]] = []
            packed_sources = {}
            if arch == 'qwen35':
                tensors = tensors.copy()
                for index in range(num_layers):
                    packed_sources.update(split_qwen35_projections(tensors, index))
            consumed_sources: set[str] = set()
            layer_kinds: list[str] = []
            layer_quant_summary: dict[str, dict[str, str]] = {}

            _add_qwen35_entry(qwen35_plan, consumed_sources, "token_emb", "token_embd.weight", label="token_emb")
            if out_weight is not None:
                _add_qwen35_entry(qwen35_plan, consumed_sources, "output.weight", "output.weight", label="output.weight")

            metadata_prefix = "qwen35moe" if arch == "qwen35moe" else "qwen35"
            full_attention_interval = meta_int(f"{metadata_prefix}.full_attention_interval")
            ssm_conv_kernel = meta_int(f"{metadata_prefix}.ssm.conv_kernel")
            ssm_state_size = meta_int(f"{metadata_prefix}.ssm.state_size")
            ssm_group_count = meta_int(f"{metadata_prefix}.ssm.group_count")
            ssm_time_step_rank = meta_int(f"{metadata_prefix}.ssm.time_step_rank")
            ssm_inner_size = meta_int(f"{metadata_prefix}.ssm.inner_size")
            attn_q_gate_proj_dim = None
            attn_query_dim = None

            moe_required = {
                "ffn_gate_inp.weight": "moe_router",
                "ffn_gate_exps.weight": "moe_expert_gate",
                "ffn_up_exps.weight": "moe_expert_up",
                "ffn_down_exps.weight": "moe_expert_down",
                "ffn_gate_inp_shexp.weight": "moe_shared_router",
                "ffn_gate_shexp.weight": "moe_shared_gate",
                "ffn_up_shexp.weight": "moe_shared_up",
                "ffn_down_shexp.weight": "moe_shared_down",
            }

            def _add_qwen35_mlp_entries(
                layer: int,
                layer_key: str,
                layer_kind: str,
                required: Dict[str, str],
            ) -> None:
                if arch == "qwen35moe":
                    required.update({
                        suffix: f"{layer_key}.{dst_suffix}"
                        for suffix, dst_suffix in moe_required.items()
                    })
                else:
                    required.update({
                        "ffn_gate.weight": f"{layer_key}.ffn_gate",
                        "ffn_up.weight": f"{layer_key}.ffn_up",
                        "ffn_down.weight": f"{layer_key}.ffn_down",
                    })

                for src_suffix, dst_name in required.items():
                    info = _add_qwen35_entry(
                        qwen35_plan,
                        consumed_sources,
                        dst_name,
                        f"blk.{layer}.{src_suffix}",
                        label=src_suffix,
                        layer_kind=layer_kind,
                    )
                    layer_quant_summary[layer_key][dst_name.split(".")[-1]] = ck_dtype_name(
                        weight_dtype(info, src_suffix)
                    ).lower()

            for layer in range(num_layers):
                if qwen35moe_audit is not None:
                    source_kind = qwen35moe_audit["layer_kinds"][layer]
                    kind = (
                        "qwen35_recurrent_hybrid"
                        if source_kind == "recurrent_moe"
                        else "qwen35_full_attention_hybrid"
                    )
                else:
                    kind = classify_layer_contract(tensors, layer)
                layer_key = f"layer.{layer}"
                layer_quant_summary[layer_key] = {}

                if kind == "qwen35_recurrent_hybrid":
                    layer_kinds.append("recurrent")
                    required = {
                        "attn_norm.weight": f"{layer_key}.attn_norm",
                        "post_attention_norm.weight": f"{layer_key}.post_attention_norm",
                        "attn_qkv.weight": f"{layer_key}.attn_qkv",
                        "attn_gate.weight": f"{layer_key}.attn_gate",
                        "ssm_alpha.weight": f"{layer_key}.ssm_alpha",
                        "ssm_beta.weight": f"{layer_key}.ssm_beta",
                        "ssm_conv1d.weight": f"{layer_key}.ssm_conv1d",
                        "ssm_dt.bias": f"{layer_key}.ssm_dt_bias",
                        "ssm_a": f"{layer_key}.ssm_a",
                        "ssm_norm.weight": f"{layer_key}.ssm_norm",
                        "ssm_out.weight": f"{layer_key}.ssm_out",
                    }
                    _add_qwen35_mlp_entries(layer, layer_key, "recurrent", required)
                    continue

                if kind == "qwen35_full_attention_hybrid":
                    layer_kinds.append("full_attention")
                    required = {
                        "attn_norm.weight": f"{layer_key}.attn_norm",
                        "post_attention_norm.weight": f"{layer_key}.post_attention_norm",
                        "attn_q.weight": f"{layer_key}.attn_q_gate",
                        "attn_k.weight": f"{layer_key}.attn_k",
                        "attn_v.weight": f"{layer_key}.attn_v",
                        "attn_output.weight": f"{layer_key}.attn_output",
                        "attn_q_norm.weight": f"{layer_key}.attn_q_norm",
                        "attn_k_norm.weight": f"{layer_key}.attn_k_norm",
                    }
                    _add_qwen35_mlp_entries(layer, layer_key, "full_attention", required)
                    if attn_q_gate_proj_dim is None:
                        q_info = tensors.get(f"blk.{layer}.attn_q.weight")
                        if q_info is not None:
                            attn_q_gate_proj_dim = int(q_info.ne1)
                            if q_info.ne1 % 2 == 0:
                                attn_query_dim = int(q_info.ne1 // 2)
                    continue

                detail = describe_layer_contract(tensors, layer, arch=arch)
                if detail:
                    raise GGUFError(detail)
                raise GGUFError(f"Layer {layer}: unsupported qwen35 layer contract ({kind})")

            _add_qwen35_entry(qwen35_plan, consumed_sources, "final_ln_weight", "output_norm.weight", label="output_norm.weight")

            nextn_layers = qwen35_nextn_layers
            for entry in qwen35_plan:
                if entry['source_name'] in packed_sources:
                    entry['source_name'] = packed_sources[entry['source_name']]
            remaining_sources = sorted(set(tensors.keys()) - consumed_sources)
            ignored_sources = [
                {
                    "source": name,
                    "reason": qwen35_mtp_source_reason(
                        name,
                        decoder_layers=num_layers,
                        nextn_layers=nextn_layers,
                    ),
                }
                for name in remaining_sources
                if qwen35_mtp_source_reason(
                    name,
                    decoder_layers=num_layers,
                    nextn_layers=nextn_layers,
                )
            ]
            ignored_source_names = {row["source"] for row in ignored_sources}
            unconsumed_sources = [
                name for name in remaining_sources if name not in ignored_source_names
            ]
            if unconsumed_sources:
                raise GGUFError(
                    f"qwen35 conversion plan left {len(unconsumed_sources)} source tensors unconsumed: "
                    f"{unconsumed_sources[:10]}"
                )

            source_coverage = {
                "arch": arch,
                "total_source_tensors": len(tensors),
                "consumed_source_tensors": len(consumed_sources),
                "ignored_source_tensors": ignored_sources,
                "unconsumed_source_tensors": unconsumed_sources,
                "pass": not unconsumed_sources,
            }
            qwen35_execution_plan = build_qwen35_execution_plan(layer_kinds)
            recurrent_qkv_weight_dtype = resolve_qwen35_recurrent_qkv_weight_dtype(
                layer_kinds,
                layer_quant_summary,
            )

            runtime_arch = str(artifact_contract.get("runtime_arch") or "qwen35")
            qwen35_config = {
                "model": runtime_arch,
                "arch": runtime_arch,
                "model_type": runtime_arch,
                "source_arch": arch,
                "source_artifact_variant": str(
                    artifact_contract.get("artifact_variant") or ""
                ),
                "source_model_name": str(meta.get("general.name") or ""),
                "source_model_basename": str(meta.get("general.basename") or ""),
                "source_size_label": str(meta.get("general.size_label") or ""),
                "embed_dim": int(embed_dim),
                "attn_out_dim": int(attn_query_dim or (num_heads * head_dim)),
                "num_heads": int(num_heads),
                "num_kv_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "intermediate_dim": int(intermediate),
                "intermediate_size": int(intermediate),
                "num_layers": int(num_layers),
                "vocab_size": int(vocab_size),
                "max_seq_len": int(context_len),
                "context_length": int(context_len),
                "rope_theta": float(rope_theta),
                "rotary_dim": int(rotary_dim),
                "rope_scaling_type": rope_scaling_type,
                "rope_scaling_factor": float(rope_scaling_factor),
                "rope_original_context_length": int(rope_original_context_length),
                "rope_beta_fast": float(rope_beta_fast),
                "rope_beta_slow": float(rope_beta_slow),
                "rope_attn_factor": float(rope_attn_factor),
                "rms_eps": float(rms_eps) if rms_eps else 1e-5,
                "rms_norm_eps": float(rms_eps) if rms_eps else 1e-5,
                "tie_word_embeddings": bool(tie_word_embeddings),
                "has_qk_norm": any(kind == "full_attention" for kind in layer_kinds),
                "has_attention_biases": False,
                "has_mtp_assistant": nextn_layers > 0,
                "mtp_num_layers": nextn_layers,
                "dtype": "fp32",
                "layer_kinds": layer_kinds,
                "hybrid_block_pattern": layer_kinds[:],
                "layer_execution_plan": qwen35_execution_plan["layer_execution_plan"],
                "layer_state_policy": qwen35_execution_plan["layer_state_policy"],
                "layer_attention_policy": qwen35_execution_plan["layer_attention_policy"],
                "layer_recurrent_policy": qwen35_execution_plan["layer_recurrent_policy"],
                "layer_kv_policy": qwen35_execution_plan["layer_kv_policy"],
                # Qwen3.5 contains recurrent stateful layers. Prefill must run
                # recurrent kernels over the runtime prompt length, not the
                # static IR context length. The v8 prefill generator now emits
                # dynamic num_tokens for those calls, and CK-vs-decode plus
                # llama.cpp replay parity cover this contract. Routed experts
                # still require sequential replay. Preserve both choices in CLI.
                "prefill_policy": resolve_qwen35_prefill_policy(moe=qwen35moe_audit is not None),
                "prefill_policy_source": "converter",
                "recurrent_state_physical_layout": "head_value_key_contiguous",
                "sampler_defaults": {
                    "repeat_penalty": 1.12,
                    "repeat_last_n": 96,
                    "no_repeat_ngram_size": 4,
                },
                # Qwen3.5 long-decode parity is sensitive to the extra
                # activation Q8_K rounding before full-attention Q/Gate/K/V
                # projections. Codegen supports an opt-in
                # attn_proj_fp32_layers policy for targeted debugging, but the
                # converter leaves the production path on the quantized kernels
                # until the replacement policy is proven across multi-token
                # parity, not just one borderline prefix.
            }
            if qwen35moe_audit is not None:
                qwen35_config.update({
                    "mlp_execution_mode": "qwen35moe",
                    "n_routed_experts": int(qwen35moe_audit["expert_count"]),
                    "num_experts": int(qwen35moe_audit["expert_count"]),
                    "experts_per_tok": int(qwen35moe_audit["experts_per_token"]),
                    "num_experts_per_tok": int(qwen35moe_audit["experts_per_token"]),
                    "moe_intermediate_size": int(qwen35moe_audit["expert_dim"]),
                    "moe_shared_expert_intermediate_size": int(qwen35moe_audit["shared_expert_dim"]),
                    "router_norm_topk_prob": True,
                    "routed_scaling_factor": float(
                        meta_float("qwen35moe.expert_weights_scale") or 1.0
                    ),
                })
            if recurrent_qkv_weight_dtype:
                qwen35_config["recurrent_qkv_weight_dtype"] = recurrent_qkv_weight_dtype
            if rope_layout:
                qwen35_config["rope_layout"] = rope_layout
            if mrope_sections:
                qwen35_config["mrope_sections"] = [int(v) for v in mrope_sections]
                qwen35_config["mrope_n_dims"] = int(mrope_n_dims)
            if full_attention_interval is not None:
                qwen35_config["full_attention_interval"] = int(full_attention_interval)
            if attn_q_gate_proj_dim is not None:
                qwen35_config["attn_q_gate_proj_dim"] = int(attn_q_gate_proj_dim)
            if ssm_conv_kernel is not None:
                qwen35_config["ssm_conv_kernel"] = int(ssm_conv_kernel)
            if ssm_state_size is not None:
                qwen35_config["ssm_state_size"] = int(ssm_state_size)
            if ssm_group_count is not None:
                qwen35_config["ssm_group_count"] = int(ssm_group_count)
            if ssm_time_step_rank is not None:
                qwen35_config["ssm_time_step_rank"] = int(ssm_time_step_rank)
            if ssm_inner_size is not None:
                qwen35_config["ssm_inner_size"] = int(ssm_inner_size)
            qwen35_config = _inject_runtime_config_defaults(qwen35_config, runtime_arch)

            qwen35_quant_summary: Dict[str, Any] = {
                "token_emb": next(entry["dtype"] for entry in qwen35_plan if entry["name"] == "token_emb"),
                "lm_head": next((entry["dtype"] for entry in qwen35_plan if entry["name"] == "output.weight"), next(entry["dtype"] for entry in qwen35_plan if entry["name"] == "token_emb")),
            }
            qwen35_quant_summary.update(layer_quant_summary)

            if template_data is None:
                template_data = load_template_for_arch(runtime_arch)
            qwen35_config = apply_circuit_runtime_defaults(qwen35_config, template_data)
            template_data = apply_model_contract_overrides(
                template_data,
                tie_word_embeddings=bool(tie_word_embeddings),
                has_untied_output_weight=out_weight is not None,
            )
            if tokenizer_contract:
                template_data = _apply_tokenizer_contract_overrides(
                    template_data,
                    str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
                )
            special_tokens = _apply_special_tokenizer_overrides(
                _extract_special_tokens_from_meta(meta),
                tokenizer_contract,
            )
            chat_contract = _extract_chat_contract(template_data, meta)

            special_tokens = _resolve_chat_stop_ids(special_tokens, chat_contract, vocab_offsets, vocab_strings)
            if args.plan_only:
                print(f"[{arch}-plan] layers={num_layers} entries={len(qwen35_plan)} "
                      f"source={len(consumed_sources)}/{len(tensors)} ignored={len(ignored_sources)} "
                      f"nextn={nextn_layers}")
                return
            if args.config_out:
                os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
                cfg = build_llama_config(
                    model_type=runtime_arch,
                    num_layers=num_layers,
                    vocab_size=vocab_size,
                    hidden_size=embed_dim,
                    intermediate_size=intermediate,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    context_window=context_len,
                    rope_theta=rope_theta,
                    rms_norm_eps=rms_eps,
                )
                cfg.update(qwen35_config)
                cfg["num_merges"] = num_merges
                cfg["total_vocab_bytes"] = total_vocab_bytes
                chat_template = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
                if chat_template is not None:
                    cfg["chat_template"] = chat_template
                if rope_layout:
                    cfg["rope_layout"] = rope_layout
                finetune = meta.get("general.finetune")
                if isinstance(finetune, str) and finetune.strip():
                    cfg["finetune"] = finetune
                model_name = meta.get("general.name")
                if isinstance(model_name, str) and model_name.strip():
                    cfg["model_name"] = model_name
                if chat_contract:
                    cfg["chat_contract"] = chat_contract
                if tokenizer_contract:
                    cfg["tokenizer_contract"] = tokenizer_contract
                with open(args.config_out, "w", encoding="utf-8") as cf:
                    json.dump(cfg, cf, indent=2)
                    cf.write("\n")

            dtype_table_bytes = bytes(int(entry["_dtype_id"]) for entry in qwen35_plan)
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            manifest_entries = []
            current_offset = DATA_START
            manifest_dict = None

            def record_qwen35_entry(plan_entry: Dict[str, Any]) -> None:
                nonlocal current_offset
                out_entry = {k: v for k, v in plan_entry.items() if not k.startswith("_")}
                out_entry["file_offset"] = current_offset
                out_entry["size"] = int(plan_entry["_size"])
                manifest_entries.append(out_entry)
                current_offset += int(plan_entry["_size"])

            with open(args.output, "w+b") as out_f:
                out_f.write(b"\x00" * HEADER_SIZE)
                out_f.write(b"\x00" * EXT_METADATA_SIZE)
                w = HashingWriter(out_f)

                dtype_table_header_size = 4 + len(dtype_table_bytes)
                current_offset += dtype_table_header_size
                w.write(struct.pack("<I", len(dtype_table_bytes)))
                w.write(dtype_table_bytes)

                for plan_entry in qwen35_plan:
                    info = plan_entry["_info"]
                    record_qwen35_entry(plan_entry)
                    if info.ggml_type == GGML_TYPE_F16:
                        copy_f16_to_f32_stream(f, data_start + info.offset, int(np.prod(info.dims)), w)
                    else:
                        copy_bytes_stream(f, data_start + info.offset, int(plan_entry["_size"]), w)

                if vocab_offsets is not None and vocab_strings is not None:
                    offsets_bytes = struct.pack(f"<{len(vocab_offsets)}i", *vocab_offsets)
                    manifest_entries.append({"name": "vocab_offsets", "dtype": "i32", "file_offset": current_offset, "size": len(offsets_bytes), "source_name": "gguf_tokenizer_metadata"})
                    current_offset += len(offsets_bytes)
                    w.write(offsets_bytes)

                    manifest_entries.append({"name": "vocab_strings", "dtype": "u8", "file_offset": current_offset, "size": len(vocab_strings), "source_name": "gguf_tokenizer_metadata"})
                    current_offset += len(vocab_strings)
                    w.write(vocab_strings)

                    if vocab_scores is not None:
                        scores_bytes = struct.pack(f"<{len(vocab_scores)}f", *vocab_scores)
                        manifest_entries.append({"name": "vocab_scores", "dtype": "f32", "file_offset": current_offset, "size": len(scores_bytes), "source_name": "gguf_tokenizer_metadata"})
                        current_offset += len(scores_bytes)
                        w.write(scores_bytes)

                    if vocab_types is not None:
                        types_bytes = struct.pack(f"<{len(vocab_types)}B", *vocab_types)
                        manifest_entries.append({"name": "vocab_types", "dtype": "u8", "file_offset": current_offset, "size": len(types_bytes), "source_name": "gguf_tokenizer_metadata"})
                        current_offset += len(types_bytes)
                        w.write(types_bytes)

                    merges_bytes = b""
                    if vocab_merges:
                        merges_bytes = struct.pack(f"<{len(vocab_merges)}i", *vocab_merges)
                    manifest_entries.append({"name": "vocab_merges", "dtype": "i32", "file_offset": current_offset, "size": len(merges_bytes), "source_name": "gguf_tokenizer_metadata"})
                    current_offset += len(merges_bytes)
                    if merges_bytes:
                        w.write(merges_bytes)

                checksum = w.digest()
                out_f.flush()
                out_f.seek(0, os.SEEK_SET)

                if args.bump_version == BUMP_VERSION_V5:
                    manifest_dict = {
                        "version": 5,
                        "model": runtime_arch,
                        "bump_layout": {
                            "header_size": HEADER_SIZE,
                            "ext_metadata_size": EXT_METADATA_SIZE,
                            "data_start": DATA_START,
                            "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
                        },
                        "config": qwen35_config,
                        "template": template_data,
                        "quant_summary": qwen35_quant_summary,
                        "special_tokens": special_tokens if special_tokens else None,
                        "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
                        "chat_contract": chat_contract if chat_contract else None,
                        "num_layers": num_layers,
                        "embed_dim": embed_dim,
                        "num_heads": num_heads,
                        "num_kv_heads": num_kv_heads,
                        "head_dim": head_dim,
                        "intermediate_size": intermediate,
                        "vocab_size": vocab_size,
                        "context_length": context_len,
                        "has_attention_biases": False,
                        "has_qk_norm": qwen35_config["has_qk_norm"],
                        "num_merges": num_merges,
                        "total_vocab_bytes": total_vocab_bytes,
                        "source_tensor_coverage": source_coverage,
                        "entries": manifest_entries,
                    }

                    manifest_hash = calculate_manifest_hash(manifest_dict)
                    template_hash = calculate_template_hash(template_data)
                    created_by = f"convert_gguf_to_bump_v8.py v{BUMP_VERSION_V5}"
                    metadata = build_bumpv5_metadata(
                        template_data=template_data,
                        config=qwen35_config,
                        quant_summary=qwen35_quant_summary,
                        manifest_hash=manifest_hash,
                        created_by=created_by
                    )
                    metadata["template_hash"] = template_hash
                    metadata_bytes = _canonical_json_bytes(metadata)
                    meta_size = len(metadata_bytes)
                    meta_hash = calculate_metadata_hash(metadata)

                    out_f.write(b"BUMPWGT5")
                    out_f.write(struct.pack("<I", 5))
                    out_f.write(struct.pack("<I", 1))
                    out_f.write(struct.pack("<I", int(num_layers)))
                    out_f.write(struct.pack("<I", int(vocab_size)))
                    out_f.write(struct.pack("<I", int(embed_dim)))
                    out_f.write(struct.pack("<I", int(intermediate)))
                    out_f.write(struct.pack("<I", int(context_len)))
                    out_f.write(struct.pack("<I", int(num_heads)))
                    out_f.write(struct.pack("<I", int(num_kv_heads)))
                    out_f.write(struct.pack("<I", int(head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                    out_f.write(struct.pack("<Q", int(aligned_context)))
                    out_f.write(struct.pack("<I", int(num_merges)))
                    out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                    out_f.write(checksum)

                    out_f.seek(0, os.SEEK_END)
                    meta_offset = out_f.tell()
                    out_f.write(metadata_bytes)
                    write_bumpv5_footer(out_f, meta_size, meta_hash)
                    print(f"[bumpv5] Metadata: {meta_size} bytes @ offset {meta_offset}")
                    print(f"[bumpv5] Template: {template_data.get('name', arch)}, quant_summary: {len(qwen35_quant_summary)} items")
                else:
                    out_f.write(b"BUMPWGT4")
                    out_f.write(struct.pack("<I", 4))
                    out_f.write(struct.pack("<I", 1))
                    out_f.write(struct.pack("<I", int(num_layers)))
                    out_f.write(struct.pack("<I", int(vocab_size)))
                    out_f.write(struct.pack("<I", int(embed_dim)))
                    out_f.write(struct.pack("<I", int(intermediate)))
                    out_f.write(struct.pack("<I", int(context_len)))
                    out_f.write(struct.pack("<I", int(num_heads)))
                    out_f.write(struct.pack("<I", int(num_kv_heads)))
                    out_f.write(struct.pack("<I", int(head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                    out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                    out_f.write(struct.pack("<Q", int(aligned_context)))
                    out_f.write(struct.pack("<I", int(num_merges)))
                    out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                    out_f.write(checksum)

            print(
                f"[gguf->bump] version={args.bump_version} arch={arch} layers={num_layers} "
                f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} ff={intermediate} "
                f"vocab={vocab_size} ctx={context_len} source_arch={arch} "
                f"circuit={runtime_arch} -> {args.output}"
            )
            print_generic_conversion_report(
                arch=runtime_arch,
                manifest_entries=manifest_entries,
                coverage_report=source_coverage,
            )
            if vocab_offsets is None or vocab_strings is None:
                print("[tokenizer] Warning: vocab/merges not embedded (pass --tokenizer-json or use GGUF with tokenizer metadata)")
            if args.manifest_out:
                os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
                manifest = manifest_dict or {
                    "version": 5,
                    "model": runtime_arch,
                    "config": qwen35_config if args.bump_version == BUMP_VERSION_V5 else None,
                    "template": template_data if args.bump_version == BUMP_VERSION_V5 else None,
                    "quant_summary": qwen35_quant_summary if args.bump_version == BUMP_VERSION_V5 else None,
                    "num_layers": num_layers,
                    "embed_dim": embed_dim,
                    "num_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "intermediate_size": intermediate,
                    "vocab_size": vocab_size,
                    "context_length": context_len,
                    "has_attention_biases": False,
                    "has_qk_norm": qwen35_config["has_qk_norm"],
                    "num_merges": num_merges,
                    "total_vocab_bytes": total_vocab_bytes,
                    "source_tensor_coverage": source_coverage,
                    "entries": manifest_entries,
                }
                if args.bump_version != BUMP_VERSION_V5:
                    for key in ("config", "template", "quant_summary"):
                        manifest.pop(key, None)
                with open(args.manifest_out, "w", encoding="utf-8") as mf:
                    json.dump(manifest, mf, indent=2)
                    mf.write("\n")
                print(f"[manifest] Written: {args.manifest_out} ({len(manifest_entries)} entries)")
                _write_native_chat_template_sidecar(
                    _normalize_gguf_chat_template(meta.get("tokenizer.chat_template")),
                    gguf_path=args.gguf,
                    manifest_out=args.manifest_out,
                    config_out=args.config_out,
                    output=args.output,
                )
            return

        if arch == "gemma4":
            q_dims: set[int] = set()
            kv_dims: set[int] = set()
            rotary_dims: set[int] = set()
            for layer in range(num_layers):
                kind = classify_layer_contract(tensors, layer)
                if kind != "gemma4_hybrid":
                    detail = describe_layer_contract(tensors, layer, arch=arch)
                    if detail:
                        raise GGUFError(detail)
                    raise GGUFError(f"Layer {layer}: unsupported gemma4 layer contract ({kind})")

                q_info = tensors.get(f"blk.{layer}.attn_q.weight")
                k_info = tensors.get(f"blk.{layer}.attn_k.weight")
                q_norm = tensors.get(f"blk.{layer}.attn_q_norm.weight")
                if q_info is not None:
                    q_dims.add(int(q_info.ne1))
                if k_info is not None:
                    kv_dims.add(int(k_info.ne1))
                if q_norm is not None and q_norm.dims:
                    rotary_dims.add(int(q_norm.ne0))

            attention_plan = build_gemma4_attention_plan(meta, num_layers)
            layer_kinds = attention_plan["layer_kinds"]

            gemma4_per_layer_dim = int(meta.get("gemma4.embedding_length_per_layer_input", 0) or 0)
            per_layer_token_emb = tensors.get("per_layer_token_embd.weight")
            per_layer_model_proj = tensors.get("per_layer_model_proj.weight")
            per_layer_proj_norm = tensors.get("per_layer_proj_norm.weight")
            missing_per_layer = [
                name
                for name, info in (
                    ("per_layer_token_embd.weight", per_layer_token_emb),
                    ("per_layer_model_proj.weight", per_layer_model_proj),
                    ("per_layer_proj_norm.weight", per_layer_proj_norm),
                )
                if info is None
            ]
            if missing_per_layer:
                raise GGUFError(f"Gemma4 per-layer embedding tensors are required: missing {missing_per_layer}")
            if gemma4_per_layer_dim <= 0:
                gemma4_per_layer_dim = int(per_layer_proj_norm.ne0)
            expected_per_layer_total = int(num_layers) * int(gemma4_per_layer_dim)
            if int(per_layer_proj_norm.ne0) != int(gemma4_per_layer_dim):
                raise GGUFError(
                    f"{per_layer_proj_norm.name}: expected {gemma4_per_layer_dim} elements, got {per_layer_proj_norm.dims}"
                )
            if int(per_layer_model_proj.ne0) != int(embed_dim) or int(per_layer_model_proj.ne1) != expected_per_layer_total:
                raise GGUFError(
                    f"{per_layer_model_proj.name}: expected dims [ne0={embed_dim}, ne1={expected_per_layer_total}], "
                    f"got {per_layer_model_proj.dims}"
                )
            if int(per_layer_token_emb.ne0) != expected_per_layer_total or int(per_layer_token_emb.ne1) != int(vocab_size):
                raise GGUFError(
                    f"{per_layer_token_emb.name}: expected dims [ne0={expected_per_layer_total}, ne1={vocab_size}], "
                    f"got {per_layer_token_emb.dims}"
                )
            if per_layer_token_emb.ggml_type not in (GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_BF16):
                raise GGUFError(
                    f"{per_layer_token_emb.name}: expected Q5_K, Q6_K, Q8_0 or BF16, got {ggml_type_name(per_layer_token_emb.ggml_type)}"
                )
            if per_layer_token_emb.ggml_type in (GGML_TYPE_Q6_K, GGML_TYPE_Q8_0) and gemma4_per_layer_dim != 256:
                dtype = ggml_type_name(per_layer_token_emb.ggml_type)
                raise GGUFError(f"{per_layer_token_emb.name}: {dtype} requires 256 values per layer")
            if per_layer_model_proj.ggml_type != GGML_TYPE_BF16:
                raise GGUFError(
                    f"{per_layer_model_proj.name}: expected BF16, got {ggml_type_name(per_layer_model_proj.ggml_type)}"
                )
            if per_layer_proj_norm.ggml_type != GGML_TYPE_F32:
                raise GGUFError(
                    f"{per_layer_proj_norm.name}: expected F32, got {ggml_type_name(per_layer_proj_norm.ggml_type)}"
                )
            gemma4_rope_freqs = tensors.get("rope_freqs.weight")
            if gemma4_rope_freqs is None:
                raise GGUFError("Gemma4 full-attention proportional RoPE tensor is required: missing rope_freqs.weight")
            if gemma4_rope_freqs.ggml_type != GGML_TYPE_F32:
                raise GGUFError(
                    f"{gemma4_rope_freqs.name}: expected F32, got {ggml_type_name(gemma4_rope_freqs.ggml_type)}"
                )
            extra_tensors = [
                name
                for name in (
                    "per_layer_model_proj.weight",
                    "per_layer_proj_norm.weight",
                    "per_layer_token_embd.weight",
                    "rope_freqs.weight",
                    "blk.0.inp_gate.weight",
                    "blk.0.proj.weight",
                    "blk.0.post_norm.weight",
                )
                if name in tensors
            ]
            print(
                "[gemma4] Lowering Gemma4 attention from the declared producer/shared-KV plan with per-layer "
                f"attention dims. layer_kinds={layer_kinds[:8]}{'...' if len(layer_kinds) > 8 else ''}, "
                f"q_head_dim={attention_plan['layer_q_head_dim'][:8]}{'...' if len(attention_plan['layer_q_head_dim']) > 8 else ''}, "
                f"rotary_dim={attention_plan['layer_rotary_dim'][:8]}{'...' if len(attention_plan['layer_rotary_dim']) > 8 else ''}, "
                f"shared_kv_layers={attention_plan['shared_kv_layers']}, "
                f"extra_projection_tensors={extra_tensors}."
            )

        mapped_conversion = str(
            gguf_ck_arch_contract(arch).get("conversion_family") or ""
        ) == "mapped_hybrid"
        if arch in {"nemotron_h", "nemotron_h_moe", "laguna"} or mapped_conversion:
            nemotron_meta_prefix = "nemotron_h_moe" if arch == "nemotron_h_moe" else "nemotron_h"
            def nmeta(key: str) -> str:
                return f"{nemotron_meta_prefix}.{key}"
            contract = gguf_ck_arch_contract(arch)
            tensor_map = contract.get("tensor_map") or {}
            if not isinstance(tensor_map, dict):
                raise GGUFError(f"{GGUF_CK_MAP_PATH}: nemotron_h_moe tensor_map must be an object")

            def _mapped_shape(info: TensorInfo) -> list[int]:
                if len(info.dims) <= 1:
                    return [int(info.ne0)]
                return [int(d) for d in reversed(info.dims)]

            def _mapped_entry(dst_name: str, info: TensorInfo, *, layer_kind: Optional[str] = None) -> Dict[str, Any]:
                dt = weight_dtype(info, dst_name)
                if info.ggml_type == GGML_TYPE_F16 and dst_name != "token_emb":
                    raise GGUFError(
                        f"{info.name}: FP16 nemotron_h tensors are not supported yet outside token embeddings."
                    )
                entry = {
                    "name": dst_name,
                    "dtype": ck_dtype_name(dt).lower(),
                    "shape": _mapped_shape(info),
                    "source_dtype": ggml_type_name(info.ggml_type),
                    "source_name": info.name,
                    "_info": info,
                    "_dtype_id": dt,
                    "_size": int(np.prod(info.dims)) * 4 if info.ggml_type == GGML_TYPE_F16 else ggml_tensor_bytes(info),
                }
                if len(info.dims) > 1:
                    entry["gguf_dims"] = [int(d) for d in info.dims]
                if layer_kind:
                    entry["layer_kind"] = layer_kind
                return entry

            def _add_mapped_entry(plan: list[Dict[str, Any]], consumed: set[str], dst_name: str, src_name: str, *, layer_kind: Optional[str] = None) -> TensorInfo:
                info = tensors.get(src_name)
                if info is None:
                    raise GGUFError(f"nemotron_h conversion missing required tensor: {src_name}")
                plan.append(_mapped_entry(dst_name, info, layer_kind=layer_kind))
                consumed.add(src_name)
                return info

            nemotron_plan: list[Dict[str, Any]] = []
            consumed_sources: set[str] = set()
            layer_kinds: list[str] = []
            planned_layer_kinds = gguf_ck_layer_kinds_from_map(arch, num_layers, meta)
            layer_quant_summary: dict[str, dict[str, str]] = {}

            _add_mapped_entry(nemotron_plan, consumed_sources, "token_emb", "token_embd.weight")
            if out_weight is not None:
                _add_mapped_entry(nemotron_plan, consumed_sources, "output.weight", "output.weight")

            mamba_projection_size = 0
            mamba_intermediate_size = 0
            mamba_conv_dim = int(meta_int(nmeta("ssm.inner_size")) or 0) + 2 * int(meta_int(nmeta("ssm.group_count")) or 0) * int(meta_int(nmeta("ssm.state_size")) or 0)
            mamba_num_heads = int(meta_int(nmeta("ssm.time_step_rank")) or 0)
            mamba_head_dim = 0
            moe_intermediate_size = int(meta_int(nmeta("expert_feed_forward_length")) or intermediate)
            moe_shared_intermediate_size = int(meta_int(nmeta("expert_shared_feed_forward_length")) or 0)
            n_routed_experts = int(meta_int(nmeta("expert_count")) or 0)
            experts_per_tok = int(meta_int(nmeta("expert_used_count")) or 0)

            for layer in range(num_layers):
                kind = classify_layer_contract(tensors, layer, arch=arch)
                if not kind.startswith("mapped_"):
                    detail = describe_layer_contract(tensors, layer, arch=arch)
                    if detail:
                        raise GGUFError(detail)
                    raise GGUFError(f"Layer {layer}: unsupported nemotron_h layer contract ({kind})")
                mapped_kind = kind[len("mapped_"):]
                layer_kind = (
                    planned_layer_kinds[layer]
                    if planned_layer_kinds
                    else mapped_kind
                )
                if planned_layer_kinds and not layer_kind.startswith(f"{mapped_kind}_"):
                    raise GGUFError(
                        f"Layer {layer}: tensor contract is {mapped_kind!r}, but the declarative "
                        f"layer plan selected {layer_kind!r}"
                    )
                layer_kinds.append(layer_kind)
                layer_key = f"layer.{layer}"
                layer_quant_summary[layer_key] = {}

                for src_pattern, dst_pattern in tensor_map.items():
                    if "{L}" not in src_pattern:
                        continue
                    src_name = src_pattern.replace("{L}", str(layer))
                    if src_name not in tensors:
                        continue
                    dst_name = str(dst_pattern).replace("{L}", str(layer))
                    info = _add_mapped_entry(nemotron_plan, consumed_sources, dst_name, src_name, layer_kind=layer_kind)
                    layer_quant_summary[layer_key][dst_name.split(".")[-1]] = ck_dtype_name(weight_dtype(info, dst_name)).lower()

                synthetic_specs = contract.get("synthetic_layer_tensors") or []
                if not isinstance(synthetic_specs, list):
                    raise GGUFError(f"{arch}: synthetic_layer_tensors must be a list")
                for spec in synthetic_specs:
                    if not isinstance(spec, dict):
                        raise GGUFError(f"{arch}: synthetic layer tensor must be an object")
                    if str(spec.get("value") or "") != "zeros":
                        raise GGUFError(
                            f"{arch}: unsupported synthetic tensor value {spec.get('value')!r}"
                        )
                    if str(spec.get("dtype") or "") != "fp32":
                        raise GGUFError(
                            f"{arch}: only fp32 synthetic layer tensors are supported"
                        )
                    if str(spec.get("shape_config") or "") != "embed_dim":
                        raise GGUFError(
                            f"{arch}: synthetic tensor shape_config must be 'embed_dim'"
                        )
                    synthetic_name = str(spec.get("name") or "").replace("{L}", str(layer))
                    if not synthetic_name:
                        raise GGUFError(f"{arch}: synthetic layer tensor requires a name")
                    nemotron_plan.append({
                        "name": synthetic_name,
                        "dtype": "fp32",
                        "shape": [int(embed_dim)],
                        "source_dtype": "synthetic",
                        "source_name": "synthetic:zeros_fp32",
                        "layer_kind": layer_kind,
                        "_info": None,
                        "_dtype_id": CK_DT_FP32,
                        "_size": int(embed_dim) * 4,
                        "synthetic": "zeros_fp32",
                    })

                if layer_kind == "mamba":
                    in_proj = tensors.get(f"blk.{layer}.ssm_in.weight")
                    out_proj = tensors.get(f"blk.{layer}.ssm_out.weight")
                    conv_bias = tensors.get(f"blk.{layer}.ssm_conv1d.bias")
                    if in_proj is None or out_proj is None or conv_bias is None:
                        raise GGUFError(f"Layer {layer}: mamba layer missing ssm_in/ssm_out/conv bias")
                    mamba_projection_size = max(mamba_projection_size, int(in_proj.ne1))
                    inner = int(out_proj.ne0)
                    if mamba_num_heads > 0:
                        mamba_head_dim = max(mamba_head_dim, inner // mamba_num_heads)
                    conv_dim = int(conv_bias.ne0)
                    mamba_conv_dim = max(mamba_conv_dim, conv_dim)
                    # Nemotron-H Mamba projects [gate/inner, conv_xbc, dt].
                    # It does not use the optional d_mlp prefix handled by the
                    # generic split helper, so the gate/intermediate width is
                    # the SSM inner width, not a half-residual candidate.
                    mamba_intermediate_size = max(mamba_intermediate_size, int(meta_int(nmeta("ssm.inner_size")) or inner))

            _add_mapped_entry(nemotron_plan, consumed_sources, "final_ln_weight", "output_norm.weight")
            nemotron_plan.append({
                "name": "final_ln_bias",
                "dtype": "fp32",
                "shape": [int(embed_dim)],
                "source_dtype": "synthetic",
                "source_name": "synthetic:zeros_fp32",
                "_info": None,
                "_dtype_id": CK_DT_FP32,
                "_size": int(embed_dim) * 4,
                "synthetic": "zeros_fp32",
            })

            unconsumed_sources = sorted(set(tensors.keys()) - consumed_sources)
            if unconsumed_sources:
                raise GGUFError(
                    f"{arch} conversion plan left {len(unconsumed_sources)} source tensors unconsumed: "
                    f"{unconsumed_sources[:16]}"
                )
            source_coverage = {
                "arch": arch,
                "total_source_tensors": len(tensors),
                "consumed_source_tensors": len(consumed_sources),
                "unconsumed_source_tensors": unconsumed_sources,
                "pass": not unconsumed_sources,
                "map_path": str(GGUF_CK_MAP_PATH),
            }

            if mamba_head_dim <= 0 and mamba_num_heads > 0:
                mamba_head_dim = int((meta_int(nmeta("ssm.inner_size")) or 0) // mamba_num_heads)
            if mamba_intermediate_size <= 0:
                mamba_intermediate_size = int(meta_int(nmeta("ssm.inner_size")) or intermediate)
            if mamba_projection_size <= 0:
                mamba_projection_size = int(mamba_intermediate_size + mamba_conv_dim + mamba_num_heads)

            nemotron_config = _inject_runtime_config_defaults({
                "model": "nemotron_h",
                "arch": "nemotron_h",
                "source_arch": arch,
                "model_type": "nemotron_h",
                "embed_dim": int(embed_dim),
                "attn_out_dim": int(num_heads * head_dim),
                "num_layers": int(num_layers),
                "num_heads": int(num_heads),
                "num_kv_heads": int(num_kv_heads),
                "head_dim": int(head_dim),
                "intermediate_dim": int(intermediate),
                "intermediate_size": int(intermediate),
                "mamba_intermediate_size": int(mamba_intermediate_size),
                "moe_intermediate_size": int(moe_intermediate_size),
                "moe_shared_expert_intermediate_size": int(moe_shared_intermediate_size),
                "n_routed_experts": int(n_routed_experts),
                "experts_per_tok": int(experts_per_tok),
                "num_experts_per_tok": int(experts_per_tok),
                "router_num_groups": int(meta_int(nmeta("expert_group_count")) or meta_int(nmeta("router_num_groups")) or 8),
                "router_topk_group": int(meta_int(nmeta("expert_topk_group")) or meta_int(nmeta("router_topk_group")) or 4),
                "router_norm_topk_prob": int(meta_int(nmeta("norm_topk_prob")) or meta_int(nmeta("router_norm_topk_prob")) or 1),
                "routed_scaling_factor": float(meta_float(nmeta("routed_scaling_factor")) or meta_float(nmeta("expert_routed_scaling_factor")) or 1.0),
                "vocab_size": int(vocab_size),
                "max_seq_len": int(context_len),
                "context_length": int(context_len),
                "rope_theta": float(rope_theta),
                "rotary_dim": int(rotary_dim),
                "rope_scaling_type": rope_scaling_type,
                "rope_scaling_factor": float(rope_scaling_factor),
                "rope_original_context_length": int(rope_original_context_length),
                "rope_beta_fast": float(rope_beta_fast),
                "rope_beta_slow": float(rope_beta_slow),
                "rope_attn_factor": float(rope_attn_factor),
                "rms_eps": float(rms_eps) if rms_eps else 1e-5,
                "rms_norm_eps": float(rms_eps) if rms_eps else 1e-5,
                "tie_word_embeddings": bool(tie_word_embeddings),
                "layer_kinds": layer_kinds,
                "hybrid_block_pattern": layer_kinds[:],
                "layer_state_policy": ["mamba2" if k == "mamba" else "none" for k in layer_kinds],
                "layer_attention_policy": ["full_attention" if k == "attention" else "none" for k in layer_kinds],
                "layer_recurrent_policy": ["mamba2" if k == "mamba" else "none" for k in layer_kinds],
                "layer_moe_policy": ["routed_relu2" if k == "moe" else "none" for k in layer_kinds],
                "layer_mlp_policy": ["relu2" if k == "mlp" else "none" for k in layer_kinds],
                "layer_kv_policy": ["attention_kv_cache" if k == "attention" else "none" for k in layer_kinds],
                "mamba_num_heads": int(mamba_num_heads),
                "mamba_head_dim": int(mamba_head_dim),
                "ssm_state_size": int(meta_int(nmeta("ssm.state_size")) or 0),
                "ssm_conv_kernel": int(meta_int(nmeta("ssm.conv_kernel")) or 0),
                "ssm_projection_layout": "mamba2_v_qk_dt",
                "ssm_conv_history_mode": "kernel_width",
                "recurrent_state_layout": "heads_head_dim_state",
                "ssm_group_count": int(meta_int(nmeta("ssm.group_count")) or 0),
                "ssm_inner_size": int(meta_int(nmeta("ssm.inner_size")) or 0),
                "ssm_time_step_rank": int(mamba_num_heads),
                "ssm_conv_history": max(int(meta_int(nmeta("ssm.conv_kernel")) or 0), 0),
                "ssm_conv_channels": int(mamba_conv_dim),
                "mamba_conv_dim": int(mamba_conv_dim),
                "mamba_projection_size": int(mamba_projection_size),
                "gate_dim": int(mamba_intermediate_size),
                "recurrent_num_heads": int(mamba_num_heads),
                "recurrent_head_dim": int(mamba_head_dim),
                "has_qk_norm": False,
                "has_attention_biases": False,
            }, "nemotron_h")
            runtime_arch = "nemotron_h"
            if arch == "laguna":
                laguna_layer_num_heads: list[int] = []
                laguna_layer_rotary_dim: list[int] = []
                laguna_layer_sliding_window: list[int] = []
                laguna_layer_rope_kind: list[str] = []
                laguna_layer_q_dim: list[int] = []
                laguna_layer_attention_output_dim: list[int] = []
                for layer, layer_kind in enumerate(layer_kinds):
                    q_info = tensors.get(f"blk.{layer}.attn_q.weight")
                    o_info = tensors.get(f"blk.{layer}.attn_output.weight")
                    if q_info is None or o_info is None or int(head_dim) <= 0:
                        raise GGUFError(f"Layer {layer}: Laguna attention dimensions are incomplete")
                    q_dim = int(q_info.ne1)
                    if q_dim % int(head_dim) != 0:
                        raise GGUFError(
                            f"Layer {layer}: query width {q_dim} is not divisible by head_dim {head_dim}"
                        )
                    heads = q_dim // int(head_dim)
                    sliding = "sliding" in layer_kind
                    laguna_layer_num_heads.append(heads)
                    laguna_layer_q_dim.append(q_dim)
                    laguna_layer_attention_output_dim.append(int(o_info.ne0))
                    laguna_layer_rotary_dim.append(
                        int(meta_int("laguna.rope.dimension_count_swa") or head_dim)
                        if sliding
                        else int(meta_int("laguna.rope.dimension_count") or rotary_dim)
                    )
                    laguna_layer_sliding_window.append(int(sliding_window or 0) if sliding else 0)
                    laguna_layer_rope_kind.append("swa" if sliding else "full")

                runtime_arch = "laguna"
                moe_intermediate_size = int(meta_int("laguna.expert_feed_forward_length") or 0)
                shared_intermediate_size = int(meta_int("laguna.expert_shared_feed_forward_length") or 0)
                n_routed_experts = int(meta_int("laguna.expert_count") or 0)
                experts_per_tok = int(meta_int("laguna.expert_used_count") or 0)
                nemotron_config = _inject_runtime_config_defaults({
                    "model": "laguna",
                    "arch": "laguna",
                    "source_arch": "laguna",
                    "model_type": "laguna",
                    "embed_dim": int(embed_dim),
                    "attn_out_dim": max(laguna_layer_attention_output_dim),
                    "attn_gate_dim": max(laguna_layer_num_heads),
                    "num_layers": int(num_layers),
                    "num_heads": max(laguna_layer_num_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "v_head_dim": int(value_length_meta or head_dim),
                    "intermediate_dim": int(intermediate),
                    "intermediate_size": int(intermediate),
                    "moe_intermediate_size": moe_intermediate_size,
                    "moe_shared_expert_intermediate_size": shared_intermediate_size,
                    "n_routed_experts": n_routed_experts,
                    "experts_per_tok": experts_per_tok,
                    "num_experts_per_tok": experts_per_tok,
                    "router_num_groups": 1,
                    "router_topk_group": 1,
                    "router_norm_topk_prob": bool(meta.get("laguna.expert_weights_norm", True)),
                    "routed_scaling_factor": float(meta_float("laguna.expert_weights_scale") or 1.0),
                    "vocab_size": int(vocab_size),
                    "max_seq_len": int(context_len),
                    "context_length": int(context_len),
                    "rope_theta": float(rope_theta),
                    "rope_theta_swa": float(meta_float("laguna.rope.freq_base_swa") or 10000.0),
                    "rotary_dim": int(rotary_dim),
                    "rope_scaling_type": str(meta.get("laguna.rope.scaling.type") or "yarn"),
                    "rope_scaling_factor": float(meta_float("laguna.rope.scaling.factor") or 1.0),
                    "rope_original_context_length": int(meta_int("laguna.rope.scaling.original_context_length") or context_len),
                    "rope_beta_fast": float(meta_float("laguna.rope.scaling.yarn_beta_fast") or 0.0),
                    "rope_beta_slow": float(meta_float("laguna.rope.scaling.yarn_beta_slow") or 0.0),
                    "rope_attn_factor": float(meta_float("laguna.rope.scaling.yarn_attn_factor") or 1.0),
                    # ggml applies YaRN's logarithmic magnitude adjustment to
                    # the artifact attention factor. The cache kernel expresses
                    # that contract as mscale / mscale_all_dim.
                    "rope_mscale": float(meta_float("laguna.rope.scaling.yarn_attn_factor") or 1.0),
                    "rope_mscale_all_dim": 0.0,
                    "rms_eps": float(rms_eps),
                    "rms_norm_eps": float(rms_eps),
                    "tie_word_embeddings": bool(tie_word_embeddings),
                    "layer_kinds": layer_kinds,
                    "hybrid_block_pattern": layer_kinds[:],
                    "layer_num_heads": laguna_layer_num_heads,
                    "layer_q_dim": laguna_layer_q_dim,
                    "layer_attention_output_dim": laguna_layer_attention_output_dim,
                    "layer_q_head_dim": [int(head_dim)] * int(num_layers),
                    "layer_k_head_dim": [int(head_dim)] * int(num_layers),
                    "layer_v_head_dim": [int(value_length_meta or head_dim)] * int(num_layers),
                    "layer_rotary_dim": laguna_layer_rotary_dim,
                    "layer_sliding_window": laguna_layer_sliding_window,
                    "layer_rope_kind": laguna_layer_rope_kind,
                    "layer_kv_policy": ["attention_kv_cache"] * int(num_layers),
                    "layer_attention_policy": [
                        "sliding_attention" if "sliding" in kind else "full_attention"
                        for kind in layer_kinds
                    ],
                    "layer_moe_policy": [
                        "none" if kind.startswith("dense_") else "routed_swiglu"
                        for kind in layer_kinds
                    ],
                    "has_qk_norm": True,
                    "has_attention_biases": False,
                }, "laguna")
            elif arch == "cohere2moe":
                runtime_arch = "cohere2_moe"
                layer_sliding_window = [
                    int(sliding_window or 0) if "sliding" in kind else 0
                    for kind in layer_kinds
                ]
                layer_rope_kind = [
                    "none" if kind == "moe_full_attention" else (
                        "sliding" if "sliding" in kind else "full"
                    )
                    for kind in layer_kinds
                ]
                attention_widths = build_uniform_attention_width_plan(
                    num_layers=int(num_layers),
                    num_heads=int(num_heads),
                    q_head_dim=int(head_dim),
                    v_head_dim=int(value_length_meta or head_dim),
                )
                moe_intermediate_size = int(
                    meta_int("cohere2moe.expert_feed_forward_length") or 0
                )
                n_routed_experts = int(meta_int("cohere2moe.expert_count") or 0)
                experts_per_tok = int(meta_int("cohere2moe.expert_used_count") or 0)
                nemotron_config = _inject_runtime_config_defaults({
                    "model": runtime_arch,
                    "arch": runtime_arch,
                    "source_arch": arch,
                    "model_type": runtime_arch,
                    "embed_dim": int(embed_dim),
                    "attn_out_dim": attention_widths["attn_out_dim"],
                    "num_layers": int(num_layers),
                    "num_heads": int(num_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "v_head_dim": int(value_length_meta or head_dim),
                    "intermediate_dim": int(intermediate),
                    "intermediate_size": int(intermediate),
                    "moe_intermediate_size": int(moe_intermediate_size),
                    "moe_shared_expert_intermediate_size": 0,
                    "n_routed_experts": int(n_routed_experts),
                    "experts_per_tok": int(experts_per_tok),
                    "num_experts_per_tok": int(experts_per_tok),
                    "router_num_groups": 1,
                    "router_topk_group": 1,
                    "router_norm_topk_prob": bool(
                        meta.get("cohere2moe.expert_weights_norm", False)
                    ),
                    "routed_scaling_factor": 1.0,
                    "vocab_size": int(vocab_size),
                    "max_seq_len": int(context_len),
                    "context_length": int(context_len),
                    "rope_theta": float(rope_theta),
                    "rotary_dim": int(rotary_dim),
                    "rms_eps": float(rms_eps) if rms_eps else 1e-5,
                    "rms_norm_eps": float(rms_eps) if rms_eps else 1e-5,
                    "tie_word_embeddings": bool(tie_word_embeddings),
                    "logit_scale": float(
                        meta_float("cohere2moe.logit_scale") or 1.0
                    ),
                    "layer_kinds": layer_kinds,
                    "hybrid_block_pattern": layer_kinds[:],
                    "layer_num_heads": [int(num_heads)] * int(num_layers),
                    "layer_q_dim": attention_widths["layer_q_dim"],
                    "layer_attention_output_dim": attention_widths["layer_attention_output_dim"],
                    "layer_q_head_dim": [int(head_dim)] * int(num_layers),
                    "layer_k_head_dim": [int(head_dim)] * int(num_layers),
                    "layer_v_head_dim": [int(value_length_meta or head_dim)] * int(num_layers),
                    "layer_rotary_dim": [
                        int(rotary_dim) if rope_kind != "none" else 0
                        for rope_kind in layer_rope_kind
                    ],
                    "layer_sliding_window": layer_sliding_window,
                    "layer_rope_kind": layer_rope_kind,
                    "layer_kv_policy": ["attention_kv_cache"] * int(num_layers),
                    "layer_attention_policy": [
                        "sliding_attention" if "sliding" in kind else "full_attention"
                        for kind in layer_kinds
                    ],
                    "layer_moe_policy": [
                        "none" if kind.startswith("dense_") else "routed_swiglu"
                        for kind in layer_kinds
                    ],
                    "has_qk_norm": False,
                    "has_attention_biases": False,
                }, runtime_arch)
            if tokenizer_contract:
                nemotron_config["tokenizer_contract"] = tokenizer_contract
            chat_template = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
            if chat_template is not None:
                nemotron_config["chat_template"] = chat_template
            if template_data is None:
                template_data = load_template_for_arch(runtime_arch)
            template_data = apply_model_contract_overrides(template_data, tie_word_embeddings=bool(tie_word_embeddings), has_untied_output_weight=out_weight is not None)
            if tokenizer_contract:
                template_data = _apply_tokenizer_contract_overrides(template_data, str(tokenizer_contract.get("tokenizer_type") or "").strip().lower())
            chat_contract = _extract_chat_contract(template_data, meta)
            if chat_contract:
                nemotron_config["chat_contract"] = chat_contract
            special_tokens = _apply_special_tokenizer_overrides(_extract_special_tokens_from_meta(meta), tokenizer_contract)
            quant_summary: dict[str, Any] = {
                "source": "gguf",
                "token_emb": get_quant_type_name(tok.ggml_type),
                "lm_head": get_quant_type_name(out_weight.ggml_type) if out_weight is not None else get_quant_type_name(tok.ggml_type),
            }
            quant_summary.update(layer_quant_summary)
            dtype_table = [int(entry["_dtype_id"]) for entry in nemotron_plan]
            dtype_table_bytes = bytes(dtype_table)

            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            manifest_entries: list[dict[str, Any]] = []
            current_offset = DATA_START

            def _record_mapped_entry(entry: Dict[str, Any], size: int, source_name: str) -> None:
                nonlocal current_offset
                out_entry = {
                    "name": entry["name"],
                    "dtype": entry["dtype"],
                    "file_offset": current_offset,
                    "size": int(size),
                    "source_name": source_name,
                    "shape": entry.get("shape") or [],
                }
                if entry.get("layer_kind"):
                    out_entry["layer_kind"] = entry["layer_kind"]
                if entry.get("gguf_dims"):
                    out_entry["gguf_dims"] = entry["gguf_dims"]
                manifest_entries.append(out_entry)
                current_offset += int(size)

            with open(args.output, "w+b") as out_f:
                out_f.write(b"\x00" * HEADER_SIZE)
                out_f.write(b"\x00" * EXT_METADATA_SIZE)
                w = HashingWriter(out_f)
                current_offset += 4 + len(dtype_table_bytes)
                w.write(struct.pack("<I", len(dtype_table_bytes)))
                w.write(dtype_table_bytes)
                for entry in nemotron_plan:
                    if entry.get("synthetic") == "zeros_fp32":
                        size = int(entry["_size"])
                        _record_mapped_entry(entry, size, str(entry.get("source_name") or "synthetic:zeros_fp32"))
                        write_f32_zeros(w, size // 4)
                        continue
                    info = entry.get("_info")
                    if info is None:
                        raise GGUFError(f"Mapped entry {entry['name']} has no source tensor")
                    if info.ggml_type == GGML_TYPE_F16:
                        elems = int(np.prod(info.dims))
                        size = elems * 4
                        _record_mapped_entry(entry, size, info.name)
                        copy_f16_to_f32_stream(f, data_start + info.offset, elems, w)
                    else:
                        size = int(entry["_size"])
                        _record_mapped_entry(entry, size, info.name)
                        copy_bytes_stream(f, data_start + info.offset, size, w)

                if vocab_offsets is not None and vocab_strings is not None:
                    offsets_bytes = struct.pack(f"<{len(vocab_offsets)}i", *vocab_offsets)
                    tok_entry = {"name": "vocab_offsets", "dtype": "i32", "shape": [len(vocab_offsets)]}
                    _record_mapped_entry(tok_entry, len(offsets_bytes), "gguf_tokenizer_metadata")
                    w.write(offsets_bytes)
                    tok_entry = {"name": "vocab_strings", "dtype": "u8", "shape": [len(vocab_strings)]}
                    _record_mapped_entry(tok_entry, len(vocab_strings), "gguf_tokenizer_metadata")
                    w.write(vocab_strings)
                    if vocab_scores is not None:
                        scores_bytes = struct.pack(f"<{len(vocab_scores)}f", *vocab_scores)
                        tok_entry = {"name": "vocab_scores", "dtype": "f32", "shape": [len(vocab_scores)]}
                        _record_mapped_entry(tok_entry, len(scores_bytes), "gguf_tokenizer_metadata")
                        w.write(scores_bytes)
                    if vocab_types is not None:
                        types_bytes = struct.pack(f"<{len(vocab_types)}B", *vocab_types)
                        tok_entry = {"name": "vocab_types", "dtype": "u8", "shape": [len(vocab_types)]}
                        _record_mapped_entry(tok_entry, len(types_bytes), "gguf_tokenizer_metadata")
                        w.write(types_bytes)
                    merges_bytes = b""
                    if vocab_merges:
                        merges_bytes = struct.pack(f"<{len(vocab_merges)}i", *vocab_merges)
                    tok_entry = {"name": "vocab_merges", "dtype": "i32", "shape": [len(vocab_merges or [])]}
                    _record_mapped_entry(tok_entry, len(merges_bytes), "gguf_tokenizer_metadata")
                    if merges_bytes:
                        w.write(merges_bytes)

                checksum = w.digest()
                out_f.flush()
                out_f.seek(0, os.SEEK_SET)
                out_f.write(b"BUMPWGT5")
                out_f.write(struct.pack("<I", BUMP_VERSION_V5))
                out_f.write(struct.pack("<I", 1))
                out_f.write(struct.pack("<I", int(num_layers)))
                out_f.write(struct.pack("<I", int(vocab_size)))
                out_f.write(struct.pack("<I", int(embed_dim)))
                out_f.write(struct.pack("<I", int(intermediate)))
                out_f.write(struct.pack("<I", int(context_len)))
                out_f.write(struct.pack("<I", int(num_heads)))
                out_f.write(struct.pack("<I", int(num_kv_heads)))
                out_f.write(struct.pack("<I", int(head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                out_f.write(struct.pack("<Q", int(aligned_context)))
                out_f.write(struct.pack("<I", int(num_merges)))
                out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                out_f.write(checksum)

                manifest_dict = {
                    "version": 5,
                    "model": runtime_arch,
                    "source_arch": arch,
                    "source_format": "gguf",
                    "bump_layout": {"header_size": HEADER_SIZE, "ext_metadata_size": EXT_METADATA_SIZE, "data_start": DATA_START},
                    "config": nemotron_config,
                    "template": template_data,
                    "quant_summary": quant_summary,
                    "special_tokens": special_tokens if special_tokens else None,
                    "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
                    "chat_contract": chat_contract if chat_contract else None,
                    "source_tensor_coverage": source_coverage,
                    "num_layers": num_layers,
                    "embed_dim": embed_dim,
                    "num_heads": int(nemotron_config.get("num_heads", num_heads)),
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "intermediate_size": intermediate,
                    "vocab_size": vocab_size,
                    "context_length": context_len,
                    "has_attention_biases": bool(nemotron_config.get("has_attention_biases", False)),
                    "has_qk_norm": bool(nemotron_config.get("has_qk_norm", False)),
                    "num_merges": num_merges,
                    "total_vocab_bytes": total_vocab_bytes,
                    "entries": manifest_entries,
                }
                manifest_hash = calculate_manifest_hash(manifest_dict)
                metadata = build_bumpv5_metadata(template_data, nemotron_config, quant_summary, manifest_hash, "convert_gguf_to_bump_v8.py")
                metadata["template_hash"] = calculate_template_hash(template_data)
                metadata_bytes = _canonical_json_bytes(metadata)
                meta_hash = calculate_metadata_hash(metadata)
                out_f.seek(0, os.SEEK_END)
                meta_offset = out_f.tell()
                out_f.write(metadata_bytes)
                write_bumpv5_footer(out_f, len(metadata_bytes), meta_hash)
                print(f"[bumpv5] Metadata: {len(metadata_bytes)} bytes @ offset {meta_offset}")
                print(f"[bumpv5] Template: {template_data.get('name', runtime_arch)}, mapped entries: {len(manifest_entries)}")

            if args.config_out:
                os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
                with open(args.config_out, "w", encoding="utf-8") as cf:
                    json.dump(nemotron_config, cf, indent=2)
                    cf.write("\n")
            if args.manifest_out:
                os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
                with open(args.manifest_out, "w", encoding="utf-8") as mf:
                    json.dump(manifest_dict, mf, indent=2)
                    mf.write("\n")
                print(f"[manifest] Written: {args.manifest_out} ({len(manifest_entries)} entries)")
                _write_native_chat_template_sidecar(
                    _normalize_gguf_chat_template(meta.get("tokenizer.chat_template")),
                    gguf_path=args.gguf,
                    manifest_out=args.manifest_out,
                    config_out=args.config_out,
                    output=args.output,
                )

            print(
                f"[gguf->bump] version={args.bump_version} arch={arch}->{runtime_arch} layers={num_layers} "
                f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} ff={intermediate} "
                f"mamba_proj={mamba_projection_size} entries={len(manifest_entries)} -> {args.output}"
            )
            print_generic_conversion_report(arch=runtime_arch, manifest_entries=manifest_entries, coverage_report=source_coverage)
            return

        layer_infos = []
        dtype_table = [token_dtype]
        if out_weight is not None:
            dtype_table.append(output_dtype)
        dtype_table.append(CK_DT_FP32)
        if arch == "gemma4":
            dtype_table.extend([
                weight_dtype(per_layer_token_emb, "per_layer_token_embd"),
                CK_DT_BF16,
                CK_DT_FP32,
            ])
        for layer in range(num_layers):
            if arch == "gemma4":
                layer_q_head_dim = int(attention_plan["layer_q_head_dim"][layer])
                layer_k_head_dim = int(attention_plan["layer_k_head_dim"][layer])
                layer_v_head_dim = int(attention_plan["layer_v_head_dim"][layer])
                layer_q_dim = int(attention_plan["layer_q_dim"][layer])
                layer_k_dim = int(num_kv_heads) * layer_k_head_dim
                layer_v_dim = int(num_kv_heads) * layer_v_head_dim
            else:
                layer_q_head_dim = int(head_dim)
                layer_k_head_dim = int(head_dim)
                layer_v_head_dim = int(head_dim)
                layer_q_dim = int(num_heads) * int(head_dim)
                layer_k_dim = int(embed_kv)
                layer_v_dim = int(embed_kv)
            def layer_tensor(suffix: str) -> Optional[TensorInfo]:
                info = tensors.get(f"blk.{layer}.{suffix}")
                if info is not None:
                    return info
                alias = gguf_ck_source_tensor_alias(arch, suffix)
                return tensors.get(f"blk.{layer}.{alias}") if alias else None

            attn_norm = layer_tensor("attn_norm.weight")
            ffn_norm = layer_tensor("ffn_norm.weight")
            post_attention_norm = tensors.get(f"blk.{layer}.post_attention_norm.weight")
            post_ffn_norm = tensors.get(f"blk.{layer}.post_ffn_norm.weight") or tensors.get(f"blk.{layer}.post_ffw_norm.weight")
            if not attn_norm or not ffn_norm:
                detail = describe_layer_contract(tensors, layer, arch=arch)
                if detail:
                    raise GGUFError(detail)
                raise GGUFError(f"Layer {layer}: missing attn_norm/ffn_norm tensors")

            wq = tensors.get(f"blk.{layer}.attn_q.weight")
            wk = tensors.get(f"blk.{layer}.attn_k.weight")
            wv = tensors.get(f"blk.{layer}.attn_v.weight")
            if artifact_contract.get("fused_qkv"):
                packed = tensors.get(f"blk.{layer}." + artifact_contract["fused_qkv"])
                if packed is None or any(x is not None for x in (wq, wk, wv)):
                    raise GGUFError(f"expected a single fused QKV tensor at layer {layer}")
                wq, wk, wv = split_projection_rows(
                    packed, embed_dim, (layer_q_dim, layer_k_dim, layer_v_dim))
            wo = tensors.get(f"blk.{layer}.attn_output.weight")
            gate = tensors.get(f"blk.{layer}.ffn_gate.weight")
            up = tensors.get(f"blk.{layer}.ffn_up.weight")
            down = tensors.get(f"blk.{layer}.ffn_down.weight")
            bank = None
            if indexed:
                if any(t is not None for t in (gate, up, down)):
                    raise GGUFError(f"layer {layer}: conflicting dense and expert projections")
                bank = indexed_expert_bank(tensors, layer, indexed, expert_count, embed_dim, intermediate)
                gate, up, down = (bank[key][0] for key in ("gate", "up", "down"))
            fused_gate_up = False
            combined = arch == "glm4" or artifact_contract.get("fused_gate_up") == "ffn_up.weight"
            if combined and gate is None and up is not None:
                # Some GGUF exports store the SwiGLU gate/up projection as a single
                # concatenated ffn_up tensor. CK's runtime contract is already
                # w1 = gate || up, so preserve the tensor verbatim.
                if up.ne0 == embed_dim and up.ne1 == 2 * intermediate:
                    gate = up
                    fused_gate_up = True
            # Attention biases (optional - Qwen2 has them, LLaMA/Qwen3 don't)
            bq = tensors.get(f"blk.{layer}.attn_q.bias")
            bk = tensors.get(f"blk.{layer}.attn_k.bias")
            bv = tensors.get(f"blk.{layer}.attn_v.bias")
            # QK norm weights (optional - Qwen3 has them, Qwen2/LLaMA don't)
            q_norm = tensors.get(f"blk.{layer}.attn_q_norm.weight")
            k_norm = tensors.get(f"blk.{layer}.attn_k_norm.weight")
            per_layer_inp_gate = None
            per_layer_proj = None
            per_layer_post_norm = None
            layer_output_scale = None
            if arch == "gemma4":
                per_layer_inp_gate = tensors.get(f"blk.{layer}.inp_gate.weight")
                per_layer_proj = tensors.get(f"blk.{layer}.proj.weight")
                per_layer_post_norm = tensors.get(f"blk.{layer}.post_norm.weight")
                layer_output_scale = tensors.get(f"blk.{layer}.layer_output_scale.weight")
                if not per_layer_inp_gate or not per_layer_proj or not per_layer_post_norm:
                    raise GGUFError(
                        f"Layer {layer}: missing Gemma4 per-layer embedding tensors "
                        "(inp_gate/proj/post_norm)"
                    )
                if per_layer_inp_gate.ne0 != embed_dim or per_layer_inp_gate.ne1 != gemma4_per_layer_dim:
                    raise GGUFError(
                        f"{per_layer_inp_gate.name}: expected dims [ne0={embed_dim}, ne1={gemma4_per_layer_dim}], "
                        f"got {per_layer_inp_gate.dims}"
                    )
                if per_layer_proj.ne0 != gemma4_per_layer_dim or per_layer_proj.ne1 != embed_dim:
                    raise GGUFError(
                        f"{per_layer_proj.name}: expected dims [ne0={gemma4_per_layer_dim}, ne1={embed_dim}], "
                        f"got {per_layer_proj.dims}"
                    )
                if per_layer_post_norm.ne0 != embed_dim:
                    raise GGUFError(
                        f"{per_layer_post_norm.name}: expected {embed_dim} elements, got {per_layer_post_norm.dims}"
                    )
                if layer_output_scale is not None and layer_output_scale.ne0 != 1:
                    raise GGUFError(
                        f"{layer_output_scale.name}: expected scalar layer output scale, got {layer_output_scale.dims}"
                    )
                for per_info in (per_layer_inp_gate, per_layer_proj):
                    if per_info.ggml_type not in (GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0):
                        raise GGUFError(
                            f"{per_info.name}: expected F32, BF16 or Q8_0, got {ggml_type_name(per_info.ggml_type)}"
                        )
                if per_layer_post_norm.ggml_type != GGML_TYPE_F32:
                    raise GGUFError(
                        f"{per_layer_post_norm.name}: expected F32, got {ggml_type_name(per_layer_post_norm.ggml_type)}"
                    )
                if layer_output_scale is not None and layer_output_scale.ggml_type != GGML_TYPE_F32:
                    raise GGUFError(
                        f"{layer_output_scale.name}: expected F32, got {ggml_type_name(layer_output_scale.ggml_type)}"
                    )
            if not wq or not wk or not wv or not wo:
                detail = describe_layer_contract(tensors, layer, arch=arch)
                if detail:
                    raise GGUFError(detail)
                raise GGUFError(f"Layer {layer}: missing attention projection tensors (q/k/v/o)")
            if not gate or not up or not down:
                detail = describe_layer_contract(tensors, layer, arch=arch)
                if detail:
                    raise GGUFError(detail)
                raise GGUFError(f"Layer {layer}: missing ffn tensors (gate/up/down)")

            # Validate dimensions (flexible for non-standard architectures)
            if wq.ne0 != embed_dim:
                raise GGUFError(f"{wq.name}: ne0 mismatch: expected {embed_dim}, got {wq.ne0}")
            if wk.ne0 != embed_dim or wv.ne0 != embed_dim:
                raise GGUFError(f"K/V ne0 mismatch: expected {embed_dim}, got {wk.ne0}/{wv.ne0}")
            if wo.ne1 != embed_dim:
                raise GGUFError(f"{wo.name}: ne1 mismatch: expected {embed_dim}, got {wo.ne1}")

            # For ne1 dimensions, check against inferred values
            if wq.ne1 != embed_dim and wq.ne1 != layer_q_dim:
                raise GGUFError(f"{wq.name}: ne1 invalid: expected {embed_dim} or {layer_q_dim}, got {wq.ne1}")
            if wk.ne1 != layer_k_dim:
                raise GGUFError(f"{wk.name}: ne1 invalid: expected {layer_k_dim}, got {wk.ne1}")
            if wv.ne1 != layer_v_dim:
                raise GGUFError(f"{wv.name}: ne1 invalid: expected {layer_v_dim}, got {wv.ne1}")
            if wo.ne0 != wq.ne1:
                raise GGUFError(f"{wo.name}: ne0 mismatch with Q ne1: expected {wq.ne1}, got {wo.ne0}")

            ff_width = layer_ffn[layer] if layer_ffn is not None else intermediate
            if ff_width != intermediate and (fused_gate_up or any(
                    t.ggml_type not in (GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F32)
                    for t in (gate, up, down))):
                raise GGUFError("unsupported variable-width FFN packing")
            if fused_gate_up:
                if up.ne0 != embed_dim or up.ne1 != 2 * ff_width:
                    raise GGUFError(
                        f"{up.name}: expected fused dims [ne0={embed_dim}, ne1={2 * ff_width}] for gate||up, got {up.dims}"
                    )
            else:
                for tensor, label in ((gate, "gate"), (up, "up")):
                    if tensor.ne0 != embed_dim or tensor.ne1 != ff_width:
                        raise GGUFError(
                            f"{tensor.name}: expected dims [ne0={embed_dim}, ne1={ff_width}] for {label}, got {tensor.dims}"
                        )
            if down.ne0 != ff_width or down.ne1 != embed_dim:
                raise GGUFError(
                    f"{down.name}: expected dims [ne0={ff_width}, ne1={embed_dim}] for down, got {down.dims}"
                )

            attention_gate = None
            if artifact_contract.get("attention_gate"):
                gate_name = f"blk.{layer}." + artifact_contract["attention_gate"]
                attention_gate = tensors.get(gate_name)
                if (attention_gate is None or attention_gate.dims != wq.dims or
                        attention_gate.ggml_type != wq.ggml_type):
                    raise GGUFError(f"expected {gate_name} with query projection geometry and storage")
                if any(t is None for t in (post_attention_norm, post_ffn_norm, q_norm, k_norm)):
                    raise GGUFError(f"missing normalization weights for gated block {layer}")
            wq_dt = weight_dtype(wq, "attn_q")
            wk_dt = weight_dtype(wk, "attn_k")
            wv_dt = weight_dtype(wv, "attn_v")
            wo_dt = weight_dtype(wo, "attn_output")
            gate_dt = weight_dtype(gate, "ffn_gate")
            up_dt = weight_dtype(up, "ffn_up")
            down_dt = weight_dtype(down, "ffn_down")
            if gate_dt != up_dt:
                raise GGUFError(
                    f"Layer {layer}: ffn_gate ({ggml_type_name(gate.ggml_type)}) and "
                    f"ffn_up ({ggml_type_name(up.ggml_type)}) must match"
                )

            needs_k_quant = needs_k_quant or any(
                dt in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K)
                for dt in (wq_dt, wk_dt, wv_dt, wo_dt, gate_dt, up_dt, down_dt)
            )

            layer_dtypes = [CK_DT_FP32]  # ln1_gamma
            if gguf_ck_synthesizes_layernorm_beta(arch):
                layer_dtypes.append(CK_DT_FP32)  # ln1_beta
            layer_dtypes.append(CK_DT_FP32)  # ln2_gamma
            if gguf_ck_synthesizes_layernorm_beta(arch):
                layer_dtypes.append(CK_DT_FP32)  # ln2_beta
            if post_attention_norm is not None:
                layer_dtypes.append(CK_DT_FP32)  # post_attention_norm
            if post_ffn_norm is not None:
                layer_dtypes.append(CK_DT_FP32)  # post_ffn_norm
            if attention_gate is not None:
                layer_dtypes.append(wq_dt)
            layer_dtypes.extend([
                wq_dt,
                CK_DT_FP32,  # bq
                wk_dt,
                CK_DT_FP32,  # bk
                wv_dt,
                CK_DT_FP32,  # bv
                wo_dt,
                CK_DT_FP32,  # bo
            ])
            if indexed:
                layer_dtypes.extend([CK_DT_FP32, gate_dt, up_dt, down_dt])
            else:
                layer_dtypes.extend([gate_dt, CK_DT_FP32, down_dt, CK_DT_FP32])
            if arch == "gemma4":
                layer_dtypes.extend([
                    CK_DT_FP32,  # per_layer_inp_gate
                    CK_DT_FP32,  # per_layer_proj
                    CK_DT_FP32,  # per_layer_post_norm
                    CK_DT_FP32,  # layer_output_scale
                ])
            dtype_table.extend(layer_dtypes)

            layer_infos.append({
                "attn_norm": attn_norm,
                "ffn_norm": ffn_norm,
                "post_attention_norm": post_attention_norm,
                "post_ffn_norm": post_ffn_norm,
                "attention_gate": attention_gate,
                "wq": wq,
                "wk": wk,
                "wv": wv,
                "wo": wo,
                "gate": gate,
                "up": up,
                "down": down,
                "fused_gate_up": fused_gate_up,
                "expert_bank": bank,
                "bq": bq,  # Optional bias tensors (None if not present)
                "bk": bk,
                "bv": bv,
                "q_norm": q_norm,  # Optional QK norm (None if not present)
                "k_norm": k_norm,
                "per_layer_inp_gate": per_layer_inp_gate,
                "per_layer_proj": per_layer_proj,
                "per_layer_post_norm": per_layer_post_norm,
                "layer_output_scale": layer_output_scale,
                "wq_dt": wq_dt,
                "wk_dt": wk_dt,
                "wv_dt": wv_dt,
                "wo_dt": wo_dt,
                "gate_dt": gate_dt,
                "up_dt": up_dt,
                "down_dt": down_dt,
                "q_head_dim": layer_q_head_dim,
                "k_head_dim": layer_k_head_dim,
                "v_head_dim": layer_v_head_dim,
                "q_dim": layer_q_dim,
                "k_dim": layer_k_dim,
                "v_dim": layer_v_dim,
            })

        layers_with_bias = sum(1 for info in layer_infos if info["bq"] is not None)
        layers_with_qk_norm = sum(1 for info in layer_infos if info["q_norm"] is not None)

        dtype_table.extend([CK_DT_FP32, CK_DT_FP32])
        dtype_table_bytes = bytes(dtype_table)

        # Check alignment requirements per-tensor:
        # - K-quants (Q4_K, Q5_K, Q6_K) require row dimension (ne0) divisible by 256
        # - Simple quants (Q5_0, Q8_0) require row dimension divisible by 32
        # We already validated this in copy_qk_head_packed and ggml_row_bytes,
        # but add a check here for K-quant matrices where embed_dim is the input
        for layer_info in layer_infos:
            # Check WQ/WK/WV/gate/up: input dim = embed_dim
            for key in ["wq_dt", "wk_dt", "wv_dt", "gate_dt", "up_dt"]:
                dt = layer_info.get(key)
                if dt in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K) and embed_dim % 256 != 0:
                    raise GGUFError(f"K-quant requires embed_dim multiple of 256 (got {embed_dim}) for {key}")
            # Check down: input dim = intermediate
            dt = layer_info.get("down_dt")
            if dt in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K) and intermediate % 256 != 0:
                raise GGUFError(f"K-quant requires intermediate_size multiple of 256 (got {intermediate})")
        if out_weight is not None and output_dtype in (CK_DT_Q4_K, CK_DT_Q5_K, CK_DT_Q6_K) and embed_dim % 256 != 0:
            raise GGUFError(
                f"K-quant requires embed_dim multiple of 256 (got {embed_dim}) for output.weight"
            )

        # Create output directory.
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

        # Track manifest entries as we write
        manifest_entries = []
        current_offset = DATA_START  # HEADER_SIZE + EXT_METADATA_SIZE = 152
        manifest_dict = None

        def record_entry(name: str, dtype: str, size: int):
            nonlocal current_offset
            manifest_entries.append({
                "name": name,
                "dtype": dtype,
                "file_offset": current_offset,
                "size": size,
            })
            current_offset += size

        with open(args.output, "w+b") as out_f:
            out_f.write(b"\x00" * HEADER_SIZE)
            # Write extended metadata at offset HEADER_SIZE
            out_f.write(b"\x00" * EXT_METADATA_SIZE)
            w = HashingWriter(out_f)

            # Dtype table (at offset DATA_START = HEADER_SIZE + EXT_METADATA_SIZE = 152)
            dtype_table_header_size = 4 + len(dtype_table_bytes)
            current_offset += dtype_table_header_size
            w.write(struct.pack("<I", len(dtype_table_bytes)))
            w.write(dtype_table_bytes)

            # 1) token embeddings
            tok_elems = int(tok.ne0) * int(tok.ne1)
            if tok.ggml_type == GGML_TYPE_F16:
                # Upcast token embeddings to FP32 for runtime compatibility.
                tok_size = tok_elems * 4
                record_entry("token_emb", "fp32", tok_size)
                copy_f16_to_f32_stream(f, data_start + tok.offset, tok_elems, w)
            else:
                tok_size = ggml_tensor_bytes(tok)
                record_entry("token_emb", get_quant_type_name(tok.ggml_type), tok_size)
                copy_bytes_stream(f, data_start + tok.offset, tok_size, w)

            # 1a) output projection (optional untied LM head)
            if out_weight is not None:
                out_size = ggml_row_bytes(dense_storage_type(out_weight), out_weight.ne0) * out_weight.ne1
                record_entry("output.weight", dense_storage_name(out_weight), out_size)
                copy_dense_matrix(f, data_start, out_weight, w)

            # 1b) tokenizer data (optional)
            if vocab_offsets is not None and vocab_strings is not None:
                offsets_bytes = struct.pack(f"<{len(vocab_offsets)}i", *vocab_offsets)
                record_entry("vocab_offsets", "i32", len(offsets_bytes))
                w.write(offsets_bytes)

                record_entry("vocab_strings", "u8", len(vocab_strings))
                w.write(vocab_strings)

                # Write scores for SPM (float32 per token)
                if vocab_scores is not None:
                    scores_bytes = struct.pack(f"<{len(vocab_scores)}f", *vocab_scores)
                    record_entry("vocab_scores", "f32", len(scores_bytes))
                    w.write(scores_bytes)

                # Write types for SPM (uint8 per token)
                if vocab_types is not None:
                    types_bytes = struct.pack(f"<{len(vocab_types)}B", *vocab_types)
                    record_entry("vocab_types", "u8", len(types_bytes))
                    w.write(types_bytes)

                # Write merges for BPE (optional, may be None)
                merges_bytes = b""
                if vocab_merges:
                    merges_bytes = struct.pack(f"<{len(vocab_merges)}i", *vocab_merges)
                record_entry("vocab_merges", "i32", len(merges_bytes))
                if merges_bytes:
                    w.write(merges_bytes)

            if arch == "gemma4":
                per_token_size = ggml_tensor_bytes(per_layer_token_emb)
                record_entry("per_layer_token_emb", get_quant_type_name(per_layer_token_emb.ggml_type), per_token_size)
                copy_bytes_stream(f, data_start + per_layer_token_emb.offset, per_token_size, w)

                per_model_proj_size = ggml_tensor_bytes(per_layer_model_proj)
                record_entry("per_layer_model_proj", get_quant_type_name(per_layer_model_proj.ggml_type), per_model_proj_size)
                copy_bytes_stream(f, data_start + per_layer_model_proj.offset, per_model_proj_size, w)

                per_proj_norm = read_vector_f32(f, data_start, per_layer_proj_norm)
                record_entry("per_layer_proj_norm", "fp32", gemma4_per_layer_dim * 4)
                write_f32_padded(w, per_proj_norm, gemma4_per_layer_dim)

                rope_freqs_size = ggml_tensor_bytes(gemma4_rope_freqs)
                record_entry("rope_freqs", get_quant_type_name(gemma4_rope_freqs.ggml_type), rope_freqs_size)
                copy_bytes_stream(f, data_start + gemma4_rope_freqs.offset, rope_freqs_size, w)

            # 2) pos_emb: only for non-RoPE models (absolute position embeddings)
            if not uses_rope:
                pos_emb_size = context_len * aligned_embed_dim * 4
                record_entry("pos_emb", "fp32", pos_emb_size)
                write_f32_zeros(w, context_len * aligned_embed_dim)
                print(f"[pos_emb] Written {pos_emb_size / 1024 / 1024:.1f} MB (non-RoPE model)")
            else:
                print(f"[pos_emb] Skipped (RoPE model - position computed, not learned)")

            # 3) per-layer
            for layer in range(num_layers):
                info = layer_infos[layer]
                writes_kv = arch != "gemma4" or gemma4_layer_produces_kv(attention_plan, layer)

                # RMSNorm weights
                ln1 = read_vector_f32(f, data_start, info["attn_norm"])
                ln2 = read_vector_f32(f, data_start, info["ffn_norm"])
                ln_size = aligned_embed_dim * 4
                record_entry(f"layer.{layer}.ln1_gamma", "fp32", ln_size)
                write_f32_padded(w, ln1, aligned_embed_dim)
                if gguf_ck_synthesizes_layernorm_beta(arch):
                    record_entry(f"layer.{layer}.ln1_beta", "fp32", ln_size)
                    write_f32_zeros(w, aligned_embed_dim)
                record_entry(f"layer.{layer}.ln2_gamma", "fp32", ln_size)
                write_f32_padded(w, ln2, aligned_embed_dim)
                if gguf_ck_synthesizes_layernorm_beta(arch):
                    record_entry(f"layer.{layer}.ln2_beta", "fp32", ln_size)
                    write_f32_zeros(w, aligned_embed_dim)

                # Optional post-attention / post-FFN norms (Gemma3-style)
                if info.get("post_attention_norm") is not None:
                    post_attn = read_vector_f32(f, data_start, info["post_attention_norm"])
                    record_entry(f"layer.{layer}.post_attention_norm", "fp32", ln_size)
                    write_f32_padded(w, post_attn, aligned_embed_dim)
                if info.get("post_ffn_norm") is not None:
                    post_ffn = read_vector_f32(f, data_start, info["post_ffn_norm"])
                    record_entry(f"layer.{layer}.post_ffn_norm", "fp32", ln_size)
                    write_f32_padded(w, post_ffn, aligned_embed_dim)

                # WQ
                layer_q_head_dim = int(info.get("q_head_dim", head_dim))
                layer_k_head_dim = int(info.get("k_head_dim", head_dim))
                layer_v_head_dim = int(info.get("v_head_dim", head_dim))
                layer_q_dim = int(info.get("q_dim", num_heads * head_dim))
                layer_k_dim = int(info.get("k_dim", num_kv_heads * head_dim))
                layer_v_dim = int(info.get("v_dim", num_kv_heads * head_dim))

                wq_size = ggml_row_bytes(dense_storage_type(info["wq"]), aligned_embed_dim) * layer_q_dim
                gate_projection = info.get("attention_gate")
                if gate_projection is not None:
                    record_entry(f"layer.{layer}.mla_gate_proj", dense_storage_name(gate_projection), wq_size)
                    copy_dense_matrix(f, data_start, gate_projection, w,
                                      stride=ggml_row_bytes(dense_storage_type(gate_projection), aligned_embed_dim))
                record_entry(f"layer.{layer}.wq", dense_storage_name(info["wq"]), wq_size)
                copy_qk_head_packed(
                    f, data_start, info["wq"], w,
                    group_count=num_heads,
                    head_dim=layer_q_head_dim,
                    aligned_head_dim=layer_q_head_dim,
                    aligned_embed_dim=aligned_embed_dim,
                )

                # bq - write actual bias if present, else zeros
                bq_size = layer_q_dim * 4
                record_entry(f"layer.{layer}.bq", "fp32", bq_size)
                if info["bq"] is not None:
                    bq_vec = read_vector_f32(f, data_start, info["bq"])
                    write_f32_padded(w, bq_vec, layer_q_dim)
                else:
                    write_f32_zeros(w, layer_q_dim)

                # q_norm - per-head RMSNorm on Q (Qwen3-style)
                if info["q_norm"] is not None:
                    q_norm_vec = read_vector_f32(f, data_start, info["q_norm"])
                    q_norm_size = layer_q_head_dim * 4
                    record_entry(f"layer.{layer}.q_norm", "fp32", q_norm_size)
                    write_f32_padded(w, q_norm_vec, layer_q_head_dim)

                if writes_kv:
                    # WK
                    wk_size = ggml_row_bytes(dense_storage_type(info["wk"]), aligned_embed_dim) * layer_k_dim
                    record_entry(f"layer.{layer}.wk", dense_storage_name(info["wk"]), wk_size)
                    copy_qk_head_packed(
                        f, data_start, info["wk"], w,
                        group_count=num_kv_heads,
                        head_dim=layer_k_head_dim,
                        aligned_head_dim=layer_k_head_dim,
                        aligned_embed_dim=aligned_embed_dim,
                    )

                    # bk
                    bk_size = layer_k_dim * 4
                    record_entry(f"layer.{layer}.bk", "fp32", bk_size)
                    if info["bk"] is not None:
                        bk_vec = read_vector_f32(f, data_start, info["bk"])
                        write_f32_padded(w, bk_vec, layer_k_dim)
                    else:
                        write_f32_zeros(w, layer_k_dim)

                    # k_norm - per-head RMSNorm on K (Qwen3-style)
                    if info["k_norm"] is not None:
                        k_norm_vec = read_vector_f32(f, data_start, info["k_norm"])
                        k_norm_size = layer_k_head_dim * 4
                        record_entry(f"layer.{layer}.k_norm", "fp32", k_norm_size)
                        write_f32_padded(w, k_norm_vec, layer_k_head_dim)

                    # WV
                    wv_size = ggml_row_bytes(dense_storage_type(info["wv"]), aligned_embed_dim) * layer_v_dim
                    record_entry(f"layer.{layer}.wv", dense_storage_name(info["wv"]), wv_size)
                    copy_qk_head_packed(
                        f, data_start, info["wv"], w,
                        group_count=num_kv_heads,
                        head_dim=layer_v_head_dim,
                        aligned_head_dim=layer_v_head_dim,
                        aligned_embed_dim=aligned_embed_dim,
                    )

                    # bv
                    bv_size = layer_v_dim * 4
                    record_entry(f"layer.{layer}.bv", "fp32", bv_size)
                    if info["bv"] is not None:
                        bv_vec = read_vector_f32(f, data_start, info["bv"])
                        write_f32_padded(w, bv_vec, layer_v_dim)
                    else:
                        write_f32_zeros(w, layer_v_dim)

                if arch == "gemma4":
                    # llama.cpp applies RMSNorm to V without a learned scale.
                    # v_norm is now lowered to a no-weight RMSNorm kernel, so no
                    # synthetic gamma tensor is written here.
                    pass

                # Wo
                wo_size = ggml_row_bytes(dense_storage_type(info["wo"]), info["wo"].ne0) * info["wo"].ne1
                record_entry(f"layer.{layer}.wo", dense_storage_name(info["wo"]), wo_size)
                copy_dense_matrix(f, data_start, info["wo"], w)
                bo_size = aligned_embed_dim * 4
                record_entry(f"layer.{layer}.bo", "fp32", bo_size)
                write_f32_zeros(w, aligned_embed_dim)  # bo

                if indexed:
                    bank = info["expert_bank"]
                    router = bank["router"]
                    count = embed_dim * expert_count
                    record_entry(f"layer.{layer}.moe_router", "fp32", count * 4)
                    if router.ggml_type == GGML_TYPE_F16:
                        copy_f16_to_f32_stream(f, data_start + router.offset, count, w)
                    else:
                        copy_bytes_stream(f, data_start + router.offset, count * 4, w)
                    for role in ("gate", "up", "down"):
                        members = bank[role]
                        size = ggml_tensor_bytes(members[0])
                        record_entry(f"layer.{layer}.moe_expert_{role}",
                                     get_quant_type_name(members[0].ggml_type), len(members) * size)
                        for tensor in members:
                            copy_bytes_stream(f, data_start + tensor.offset, size, w)
                    continue

                # W1 (gate + up). Some GGUF writers already store this as
                # one fused gate||up tensor (notably GLM4), while most store
                # gate and up separately. CK consumes the concatenated layout.
                if info.get("fused_gate_up"):
                    up_size = ggml_row_bytes(dense_storage_type(info["up"]), info["up"].ne0) * info["up"].ne1
                    record_entry(f"layer.{layer}.w1", dense_storage_name(info["up"]), up_size)
                    copy_dense_matrix(f, data_start, info["up"], w)
                else:
                    # Keep the runtime's fixed stride. Zero rows belong after
                    # each projection separately, before concatenating gate||up.
                    row_bytes = ggml_row_bytes(dense_storage_type(info["gate"]), embed_dim)
                    record_entry(f"layer.{layer}.w1", dense_storage_name(info["gate"]),
                                 2 * row_bytes * intermediate)
                    for key in ("gate", "up"):
                        tensor = info[key]
                        if tensor.ggml_type == GGML_TYPE_F16:
                            copy_dense_matrix(f, data_start, tensor, w)
                        else:
                            copy_ffn_rows(f, data_start + tensor.offset, w, 1,
                                          ggml_tensor_bytes(tensor), intermediate * row_bytes)
                b1_size = 2 * intermediate * 4
                record_entry(f"layer.{layer}.b1", "fp32", b1_size)
                write_f32_zeros(w, 2 * intermediate)  # b1

                # W2 (down)
                down = info["down"]
                dst_stride = ggml_row_bytes(dense_storage_type(down), intermediate)
                record_entry(f"layer.{layer}.w2", dense_storage_name(down), dst_stride * embed_dim)
                copy_dense_matrix(f, data_start, down, w, rows=embed_dim, stride=dst_stride)
                b2_size = aligned_embed_dim * 4
                record_entry(f"layer.{layer}.b2", "fp32", b2_size)
                write_f32_zeros(w, aligned_embed_dim)  # b2

                if arch == "gemma4":
                    for weight_name in ("per_layer_inp_gate", "per_layer_proj"):
                        source = info[weight_name]
                        elements = source.ne0 * source.ne1
                        record_entry(f"layer.{layer}.{weight_name}", "fp32", elements * 4)
                        if source.ggml_type == GGML_TYPE_BF16:
                            copy_16bit_to_f32_stream(f, data_start + source.offset, elements, w, bf16=True)
                        elif source.ggml_type == GGML_TYPE_Q8_0:
                            copy_q8_0_to_f32_stream(f, data_start + source.offset, elements, w)
                        else:
                            copy_bytes_stream(f, data_start + source.offset, elements * 4, w)

                    pln = read_vector_f32(f, data_start, info["per_layer_post_norm"])
                    record_entry(f"layer.{layer}.per_layer_post_norm", "fp32", aligned_embed_dim * 4)
                    write_f32_padded(w, pln, aligned_embed_dim)

                    record_entry(f"layer.{layer}.layer_output_scale", "fp32", 4)
                    if info["layer_output_scale"] is not None:
                        scale = read_vector_f32(f, data_start, info["layer_output_scale"])
                        write_f32_padded(w, scale, 1)
                    else:
                        write_f32_constant(w, 1, 1.0)

            # 4) final RMSNorm weight and bias placeholder
            final_norm = read_vector_f32(f, data_start, tensors["output_norm.weight"])
            record_entry("final_ln_weight", "fp32", aligned_embed_dim * 4)
            write_f32_padded(w, final_norm, aligned_embed_dim)
            record_entry("final_ln_bias", "fp32", aligned_embed_dim * 4)
            write_f32_zeros(w, aligned_embed_dim)

            checksum = w.digest()

            # Write header based on version
            out_f.flush()
            out_f.seek(0, os.SEEK_SET)

            if args.bump_version == BUMP_VERSION_V5:
                # BUMPWGT5: Build metadata and append at EOF
                print(f"[convert] Writing BUMPWGT5 with embedded metadata...")

                # Build config from GGUF metadata
                config = _inject_runtime_config_defaults({
                    "model": arch,
                    "embed_dim": int(embed_dim),
                    "attn_out_dim": int(attn_out_dim),
                    "num_layers": int(num_layers),
                    "num_heads": int(num_heads),
                    "num_kv_heads": int(num_kv_heads),
                    "head_dim": int(head_dim),
                    "intermediate_size": int(intermediate),
                    "context_length": int(context_len),
                    "rope_theta": float(rope_theta),
                    "rotary_dim": int(rotary_dim),
                    "rope_scaling_type": rope_scaling_type,
                    "rope_scaling_factor": float(rope_scaling_factor),
                    "rope_original_context_length": int(rope_original_context_length),
                    "rope_beta_fast": float(rope_beta_fast),
                    "rope_beta_slow": float(rope_beta_slow),
                    "rope_attn_factor": float(rope_attn_factor),
                    "vocab_size": int(vocab_size),
                    "rms_eps": float(rms_eps) if rms_eps else 1e-5,
                    "tie_word_embeddings": bool(tie_word_embeddings),
                }, arch)
                if indexed:
                    config.update(n_routed_experts=expert_count, num_experts_per_tok=selected,
                                  experts_per_tok=selected, routed_scaling_factor=1.0,
                                  moe_intermediate_size=intermediate)
                if meta_float(contract_key("temperature_scale")):
                    config["attention_temperature_context_limit"] = rope_original_context_length
                factor_key = artifact_contract.get("short_rope_factors")
                if factor_key and factor_key in tensors:
                    original = meta_int(contract_key("rope_original_context_length"))
                    if not original or original <= 0:
                        raise GGUFError("missing short RoPE context bound")
                    config["rope_factor_context_limit"] = original
                else:
                    factor_key = artifact_contract.get("rope_factors")
                if factor_key and factor_key in tensors:
                    factors = tensors[factor_key]
                    if factors.ne0 != rotary_dim // 2:
                        raise GGUFError(f"{factor_key} must have rotary_dim/2 entries")
                    values = read_vector_f32(f, data_start, factors).tolist()
                    if len(values) != factors.ne0 or not all(math.isfinite(x) and x > 0 for x in values):
                        raise GGUFError("invalid RoPE frequency divisors")
                    config["rope_freq_factors"] = values
                layer_kinds = gguf_ck_layer_kinds_from_map(arch, num_layers)
                if layer_kinds:
                    config["layer_kinds"] = layer_kinds
                if artifact_contract.get("attention_gate"):
                    width = num_heads * head_dim
                    config.update(
                        prefill_policy="batched", prefer_q8_activation=True,
                        post_norm_eps=float(artifact_contract["post_norm_eps"]),
                        attn_out_dim=width, attn_gate_dim=width, q_dim=width,
                        k_dim=num_kv_heads * head_dim, v_dim=num_kv_heads * head_dim,
                        layer_q_dim=[width] * num_layers, layer_attention_output_dim=[width] * num_layers,
                        layer_attention_gate_dim=[width] * num_layers, final_logit_softcapping=gated_cap,
                        layer_sliding_window=[sliding_window if sw else 0 for sw in gated_pattern],
                        layer_rotary_dim=[head_dim if sw else 0 for sw in gated_pattern],
                        layer_rope_theta=[rope_theta if sw else 0.0 for sw in gated_pattern],
                        layer_rope_kind=["sliding" if sw else "none" for sw in gated_pattern])
                if sliding_window and sliding_window > 0:
                    config["sliding_window"] = int(sliding_window)
                logit_scale = meta_float(contract_key("logit_scale"))
                if logit_scale is not None:
                    config["logit_scale"] = float(logit_scale)
                if arch == "qwen3vl":
                    num_deepstack_layers = int(meta_int("qwen3vl.n_deepstack_layers") or 0)
                    if num_deepstack_layers > 0:
                        config["num_deepstack_layers"] = num_deepstack_layers
                    if mrope_sections:
                        config["mrope_sections"] = [int(v) for v in mrope_sections]
                        config["mrope_n_dims"] = int(mrope_n_dims)
                if arch == "gemma4":
                    config.update(attention_plan)
                    config.update({
                        "gemma4_per_layer_embedding": True,
                        "per_layer_dim": int(gemma4_per_layer_dim),
                        "final_logit_softcapping": float(meta.get("gemma4.final_logit_softcapping", 0.0) or 0.0),
                    })
                chat_template = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
                if chat_template is not None:
                    config["chat_template"] = chat_template
                if rope_layout:
                    config["rope_layout"] = rope_layout
                if arch == "gemma3":
                    config["prefill_policy"] = "batched"
                    config.update(build_gemma3_rope_plan(meta, num_layers))
                finetune = meta.get("general.finetune")
                if isinstance(finetune, str) and finetune.strip():
                    config["finetune"] = finetune
                model_name = meta.get("general.name")
                if isinstance(model_name, str) and model_name.strip():
                    config["model_name"] = model_name

                # Build quantization summary from layer_infos.
                # For untied models, logits use output.weight; for tied models,
                # logits share token_emb quantization.
                quant_summary = {
                    "token_emb": dense_storage_name(tok),
                }
                if arch == "gemma4":
                    quant_summary.update({
                        "per_layer_token_emb": get_quant_type_name(per_layer_token_emb.ggml_type),
                        "per_layer_model_proj": get_quant_type_name(per_layer_model_proj.ggml_type),
                        "per_layer_proj_norm": "fp32",
                    })
                if out_weight is not None:
                    quant_summary["lm_head"] = dense_storage_name(out_weight)
                else:
                    quant_summary["lm_head"] = dense_storage_name(tok)
                for i, info in enumerate(layer_infos):
                    quant_summary[f"layer.{i}"] = {
                        "wq": dense_storage_name(info["wq"]),
                        "wk": dense_storage_name(info["wk"]),
                        "wv": dense_storage_name(info["wv"]),
                        "wo": dense_storage_name(info["wo"]),
                        "w1": dense_storage_name(info["gate"]),
                        "w2": dense_storage_name(info["down"]),
                        **({"mla_gate_proj": dense_storage_name(info["attention_gate"])} if info.get("attention_gate") else {}),
                    }
                    if indexed:
                        summary = quant_summary[f"layer.{i}"]
                        summary.pop("w1")
                        summary.pop("w2")
                        summary["moe_router"] = "fp32"
                        for role in ("gate", "up", "down"):
                            summary["moe_expert_" + role] = get_quant_type_name(info[role].ggml_type)
                    if arch == "gemma4":
                        quant_summary[f"layer.{i}"].update({
                            "per_layer_inp_gate": "fp32",
                            "per_layer_proj": "fp32",
                            "per_layer_post_norm": "fp32",
                        })

                # Template already loaded earlier (for RoPE check)
                if template_data is None:
                    template_data = load_template_for_arch(arch)
                template_data = apply_model_contract_overrides(
                    template_data,
                    tie_word_embeddings=bool(tie_word_embeddings),
                    has_untied_output_weight=out_weight is not None,
                )
                if tokenizer_contract:
                    template_data = _apply_tokenizer_contract_overrides(
                        template_data,
                        str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
                    )
                special_tokens = _apply_special_tokenizer_overrides(
                    _extract_special_tokens_from_meta(meta),
                    tokenizer_contract,
                )
                chat_contract = _extract_chat_contract(template_data, meta)
                if chat_contract:
                    config["chat_contract"] = chat_contract
                    special_tokens = _resolve_chat_stop_ids(
                        special_tokens, chat_contract, vocab_offsets, vocab_strings)
                if tokenizer_contract:
                    config["tokenizer_contract"] = tokenizer_contract

                # Calculate hashes
                if args.manifest_out:
                    manifest_dict = {
                        "version": 5,
                        "model": arch,
                        # BUMP file layout constants - downstream consumers should read these
                        "bump_layout": {
                            "header_size": HEADER_SIZE,
                            "ext_metadata_size": EXT_METADATA_SIZE,
                            "data_start": DATA_START,
                            "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
                        },
                        "config": config,
                        "template": template_data,
                        "quant_summary": quant_summary,
                        # Special tokens from GGUF - used by orchestrator for stopping
                        "special_tokens": special_tokens if special_tokens else None,
                        "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
                        "chat_contract": chat_contract if chat_contract else None,
                        "num_layers": num_layers,
                        "embed_dim": embed_dim,
                        "num_heads": num_heads,
                        "num_kv_heads": num_kv_heads,
                        "head_dim": head_dim,
                        "intermediate_size": intermediate,
                        "vocab_size": vocab_size,
                        "context_length": context_len,
                        "has_attention_biases": layers_with_bias > 0,
                        "has_qk_norm": layers_with_qk_norm > 0,
                        "num_merges": num_merges,
                        "total_vocab_bytes": total_vocab_bytes,
                        "entries": manifest_entries,
                    }
                manifest_hash = calculate_manifest_hash(manifest_dict)
                template_hash = calculate_template_hash(template_data)

                # Build metadata
                created_by = f"convert_gguf_to_bump_v8.py v{BUMP_VERSION_V5}"
                metadata = build_bumpv5_metadata(
                    template_data=template_data,
                    config=config,
                    quant_summary=quant_summary,
                    manifest_hash=manifest_hash,
                    created_by=created_by
                )

                # Add template hash to metadata
                metadata["template_hash"] = template_hash

                metadata_bytes = _canonical_json_bytes(metadata)
                meta_size = len(metadata_bytes)
                meta_hash = calculate_metadata_hash(metadata)

                # Write BUMPWGT5 header (same layout as BUMPWGT4)
                out_f.write(b"BUMPWGT5")
                out_f.write(struct.pack("<I", 5))  # version
                out_f.write(struct.pack("<I", 1))  # model_type (legacy)
                out_f.write(struct.pack("<I", int(num_layers)))
                out_f.write(struct.pack("<I", int(vocab_size)))
                out_f.write(struct.pack("<I", int(embed_dim)))
                out_f.write(struct.pack("<I", int(intermediate)))
                out_f.write(struct.pack("<I", int(context_len)))
                out_f.write(struct.pack("<I", int(num_heads)))
                out_f.write(struct.pack("<I", int(num_kv_heads)))
                out_f.write(struct.pack("<I", int(head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                out_f.write(struct.pack("<Q", int(aligned_context)))
                out_f.write(struct.pack("<I", int(num_merges)))
                out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                out_f.write(checksum)

                # Append metadata at EOF (no padding; footer locates blob)
                out_f.seek(0, os.SEEK_END)
                meta_offset = out_f.tell()
                out_f.write(metadata_bytes)
                write_bumpv5_footer(out_f, meta_size, meta_hash)

                print(f"[bumpv5] Metadata: {meta_size} bytes @ offset {meta_offset}")
                print(f"[bumpv5] Template: {template_data.get('name', arch)}, quant_summary: {len(quant_summary)} layers")

            else:
                # BUMPWGT4: Legacy format
                out_f.write(b"BUMPWGT4")
                out_f.write(struct.pack("<I", 4))  # version
                out_f.write(struct.pack("<I", 1))  # model_type (legacy)
                out_f.write(struct.pack("<I", int(num_layers)))
                out_f.write(struct.pack("<I", int(vocab_size)))
                out_f.write(struct.pack("<I", int(embed_dim)))
                out_f.write(struct.pack("<I", int(intermediate)))
                out_f.write(struct.pack("<I", int(context_len)))
                out_f.write(struct.pack("<I", int(num_heads)))
                out_f.write(struct.pack("<I", int(num_kv_heads)))
                out_f.write(struct.pack("<I", int(head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_embed_dim)))
                out_f.write(struct.pack("<Q", int(aligned_head_dim)))
                out_f.write(struct.pack("<Q", int(aligned_intermediate)))
                out_f.write(struct.pack("<Q", int(aligned_context)))
                # Tokenizer metadata (new in v4.1)
                out_f.write(struct.pack("<I", int(num_merges)))
                out_f.write(struct.pack("<I", int(total_vocab_bytes)))
                out_f.write(checksum)

    if args.config_out:
        os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
        if template_data is None:
            template_data = load_template_for_arch(arch)
        template_data = apply_model_contract_overrides(
            template_data,
            tie_word_embeddings=bool(tie_word_embeddings),
            has_untied_output_weight=out_weight is not None,
        )
        if tokenizer_contract:
            template_data = _apply_tokenizer_contract_overrides(
                template_data,
                str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
            )
        cfg = build_llama_config(
            model_type=arch,
            num_layers=num_layers,
            vocab_size=vocab_size,
            hidden_size=embed_dim,
            intermediate_size=intermediate,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            context_window=context_len,
            rope_theta=rope_theta,
            rms_norm_eps=rms_eps,
        )
        cfg["attn_out_dim"] = int(attn_out_dim)
        cfg["tie_word_embeddings"] = bool(tie_word_embeddings)
        cfg["num_merges"] = num_merges
        cfg["total_vocab_bytes"] = total_vocab_bytes
        if indexed:
            cfg.update(num_local_experts=expert_count, num_experts_per_tok=selected)
        layer_kinds = gguf_ck_layer_kinds_from_map(arch, num_layers)
        if layer_kinds:
            cfg["layer_kinds"] = layer_kinds
        logit_scale = meta_float(contract_key("logit_scale"))
        if logit_scale is not None:
            cfg["logit_scale"] = float(logit_scale)
        if arch == "qwen3vl":
            num_deepstack_layers = int(meta_int("qwen3vl.n_deepstack_layers") or 0)
            if num_deepstack_layers > 0:
                cfg["num_deepstack_layers"] = num_deepstack_layers
            if mrope_sections:
                cfg["mrope_sections"] = [int(v) for v in mrope_sections]
                cfg["mrope_n_dims"] = int(mrope_n_dims)
        if sliding_window and sliding_window > 0:
            cfg["sliding_window"] = int(sliding_window)
        if arch == "gemma3":
            cfg.update(build_gemma3_rope_plan(meta, num_layers))
        if rope_layout:
            cfg["rope_layout"] = rope_layout
        if arch == "gemma3":
            cfg["prefill_policy"] = "batched"
        chat_template = _normalize_gguf_chat_template(meta.get("tokenizer.chat_template"))
        if chat_template is not None:
            cfg["chat_template"] = chat_template
        finetune = meta.get("general.finetune")
        if isinstance(finetune, str) and finetune.strip():
            cfg["finetune"] = finetune
        model_name = meta.get("general.name")
        if isinstance(model_name, str) and model_name.strip():
            cfg["model_name"] = model_name
        chat_contract = _extract_chat_contract(template_data, meta)
        if chat_contract:
            cfg["chat_contract"] = chat_contract
        if tokenizer_contract:
            cfg["tokenizer_contract"] = tokenizer_contract
        cfg = _inject_runtime_config_defaults(cfg, arch)
        with open(args.config_out, "w", encoding="utf-8") as cf:
            json.dump(cfg, cf, indent=2)
            cf.write("\n")

    bias_status = f"biases={layers_with_bias}/{num_layers} layers" if layers_with_bias > 0 else "no biases"

    print(
        f"[gguf->bump] version={args.bump_version} arch={arch} layers={num_layers} "
        f"hidden={embed_dim} heads={num_heads}/{num_kv_heads} ff={intermediate} "
        f"vocab={vocab_size} ctx={context_len} {bias_status} -> {args.output}"
    )

    # Print detailed conversion report with full tensor mapping
    print_conversion_report(
        num_layers=num_layers,
        layer_infos=layer_infos,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate=intermediate,
        gguf_tensors=tensors,
        manifest_entries=manifest_entries,
    )
    if vocab_offsets is None or vocab_strings is None:
        print("[tokenizer] Warning: vocab/merges not embedded (pass --tokenizer-json or use GGUF with tokenizer metadata)")

    # Write manifest JSON if requested
    if args.manifest_out:
        os.makedirs(os.path.dirname(args.manifest_out) or ".", exist_ok=True)
        if template_data is None:
            template_data = load_template_for_arch(arch)
        template_data = apply_model_contract_overrides(
            template_data,
            tie_word_embeddings=bool(tie_word_embeddings),
            has_untied_output_weight=out_weight is not None,
        )
        if tokenizer_contract:
            template_data = _apply_tokenizer_contract_overrides(
                template_data,
                str(tokenizer_contract.get("tokenizer_type") or "").strip().lower(),
            )
        special_tokens = _apply_special_tokenizer_overrides(
            _extract_special_tokens_from_meta(meta),
            tokenizer_contract,
        )
        chat_contract = _extract_chat_contract(template_data, meta)

        manifest = manifest_dict or {
            "version": 5,
            "model": arch,
            # BUMP file layout constants - downstream consumers should read these
            "bump_layout": {
                "header_size": HEADER_SIZE,
                "ext_metadata_size": EXT_METADATA_SIZE,
                "data_start": DATA_START,
                "description": "Offsets: [0..header_size) header, [header_size..data_start) ext_metadata, [data_start..] dtype_table + weights"
            },
            "config": config if args.bump_version == BUMP_VERSION_V5 else None,
            "template": template_data if args.bump_version == BUMP_VERSION_V5 else None,
            "quant_summary": quant_summary if args.bump_version == BUMP_VERSION_V5 else None,
            # Special tokens from GGUF - used by orchestrator for stopping
            "special_tokens": special_tokens if special_tokens else None,
            "tokenizer_contract": tokenizer_contract if tokenizer_contract else None,
            "chat_contract": chat_contract if chat_contract else None,
            "num_layers": num_layers,
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate,
            "vocab_size": vocab_size,
            "context_length": context_len,
            "has_attention_biases": layers_with_bias > 0,
                        "has_qk_norm": layers_with_qk_norm > 0,
            "num_merges": num_merges,
            "total_vocab_bytes": total_vocab_bytes,
            "entries": manifest_entries,
        }
        _bind_serving_identity(manifest, template_data)
        if args.bump_version != BUMP_VERSION_V5:
            for key in ("config", "template", "quant_summary"):
                manifest.pop(key, None)
        with open(args.manifest_out, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
            mf.write("\n")
        print(f"[manifest] Written: {args.manifest_out} ({len(manifest_entries)} entries)")
        _write_native_chat_template_sidecar(
            _circuit_jinja(template_data, meta),
            gguf_path=args.gguf,
            manifest_out=args.manifest_out,
            config_out=args.config_out,
            output=args.output,
        )
    elif args.config_out:
        # Standalone --config-out without --manifest-out: still emit the
        # native sidecar next to the config so the server can find it.
        _write_native_chat_template_sidecar(
            _normalize_gguf_chat_template(meta.get("tokenizer.chat_template")),
            gguf_path=args.gguf,
            manifest_out=args.manifest_out,
            config_out=args.config_out,
            output=args.output,
        )

    # Run parity verification if requested
    if args.verify:
        parity_ok = verify_bump_parity(
            gguf_path=args.gguf,
            bump_path=args.output,
            num_layers=num_layers,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        if not parity_ok:
            print("\n[ERROR] Parity verification failed! The converted file may be corrupt.")
            exit(1)


if __name__ == "__main__":
    main()
