"""Shape, template and RoPE conventions for generated training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple


def _load_builtin_template_doc(template_name: Optional[str]) -> Optional[Dict[str, Any]]:
    name = str(template_name or "").strip().lower()
    if not name:
        return None
    path = V8_ROOT / "templates" / f"{name}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # version/v8
REPO_ROOT = PROJECT_ROOT.parent.parent  # repo root

V8_ROOT = REPO_ROOT / "version" / "v8"


def _resolve_config_layer_kind(
    config: Dict[str, Any],
    layer_idx: int,
    *,
    kind_key: str = "layer_kinds",
    interval_key: Optional[str] = None,
    periodic_kind: Optional[str] = None,
    default_kind: str = "",
) -> str:
    kinds = config.get(kind_key)
    if isinstance(kinds, list) and 0 <= layer_idx < len(kinds):
        kind = str(kinds[layer_idx] or "").strip().lower()
        if kind:
            return kind

    if not interval_key or not periodic_kind:
        return default_kind

    interval_value = config.get(interval_key)
    try:
        interval = int(interval_value)
    except Exception:
        interval = 0
    if interval > 0 and layer_idx >= 0:
        return periodic_kind if ((layer_idx + 1) % interval == 0) else default_kind
    return default_kind


def _template_item_is_active(item: Dict[str, Any], config: Optional[Dict[str, Any]] = None) -> bool:
    condition = item.get("when")
    if condition is None or config is None:
        return True
    if not isinstance(condition, dict) or not isinstance(condition.get("config_key"), str):
        raise RuntimeError(
            "HARD TEMPLATE CONDITION FAULT: template op 'when' requires config_key "
            "and exactly one of equals/not_equals."
        )
    predicates = [name for name in ("equals", "not_equals") if name in condition]
    if len(predicates) != 1:
        raise RuntimeError(
            "HARD TEMPLATE CONDITION FAULT: template op 'when' requires exactly one "
            "of equals/not_equals."
        )
    current: Any = config
    for part in condition["config_key"].split("."):
        if not isinstance(current, dict) or part not in current:
            current = None
            break
        current = current[part]
    predicate = predicates[0]
    return current == condition[predicate] if predicate == "equals" else current != condition[predicate]


def _extract_template_ops(section: Any, config: Optional[Dict[str, Any]] = None) -> List[str]:
    out: List[str] = []
    if isinstance(section, list):
        for item in section:
            if isinstance(item, dict):
                op = item.get("op")
                if isinstance(op, str) and op and _template_item_is_active(item, config):
                    out.append(op)
            elif isinstance(item, str):
                out.append(item)
    return out


def _resolve_body_ops_for_layer(body_def: Dict[str, Any], config: Dict[str, Any], layer_idx: int) -> List[str]:
    ops_by_kind = body_def.get("ops_by_kind")
    if not isinstance(ops_by_kind, dict):
        return _extract_template_ops(body_def.get("ops", []), config)

    # Contract note:
    #   Do not hard-code family-specific graph stitching here.
    #   The template must declare the per-kind body graph explicitly.
    #   The lowerer is only allowed to select the declared variant and then
    #   lower those explicit ops one by one.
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
    return _extract_template_ops(ops, config)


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

    # RoPE config (fallbacks remain model-agnostic and are overridden by converter when present)
    out["rope_theta"] = float(_pick("rope_theta", "rope_base", "theta", default=10000.0))
    out["rms_eps"] = float(_pick("rms_eps", "rms_norm_eps", default=1e-6))
    out["rotary_dim"] = int(_pick("rotary_dim", default=out.get("head_dim", 64)))
    out["rope_scaling_type"] = str(_pick("rope_scaling_type", default="none"))
    out["rope_scaling_factor"] = float(_pick("rope_scaling_factor", default=1.0))
    rope_layout_value = _pick("rope_layout")
    if rope_layout_value is not None and str(rope_layout_value).strip():
        out["rope_layout"] = str(rope_layout_value)
    out["rope_original_context_length"] = int(
        _pick("rope_original_context_length", default=out.get("context_length", 0))
    )
    out["rope_beta_fast"] = float(_pick("rope_beta_fast", default=0.0))
    out["rope_beta_slow"] = float(_pick("rope_beta_slow", default=0.0))
    out["rope_attn_factor"] = float(_pick("rope_attn_factor", default=1.0))

    # Clamp rotary_dim to head_dim for safety
    if out.get("head_dim") is not None:
        head_dim = int(out["head_dim"])
        if out.get("rotary_dim", head_dim) > head_dim:
            out["rotary_dim"] = head_dim
    q_gate_proj_dim = _pick("q_gate_proj_dim", "attn_q_gate_proj_dim")
    if q_gate_proj_dim is not None:
        out["q_gate_proj_dim"] = int(q_gate_proj_dim)
    ssm_state = _pick("ssm_state_size")
    ssm_groups = _pick("ssm_group_count")
    ssm_heads = _pick("ssm_time_step_rank")
    ssm_inner = _pick("ssm_inner_size")
    ssm_conv_kernel = _pick("ssm_conv_kernel")
    if ssm_state is not None:
        out["ssm_state_size"] = int(ssm_state)
    if ssm_groups is not None:
        out["ssm_group_count"] = int(ssm_groups)
    if ssm_heads is not None:
        out["ssm_time_step_rank"] = int(ssm_heads)
    if ssm_inner is not None:
        out["ssm_inner_size"] = int(ssm_inner)
    if ssm_conv_kernel is not None:
        out["ssm_conv_kernel"] = int(ssm_conv_kernel)
        out["ssm_conv_history"] = max(int(ssm_conv_kernel) - 1, 0)
    if None not in (ssm_state, ssm_groups, ssm_heads, ssm_inner):
        q_dim = int(ssm_state) * int(ssm_groups)
        v_dim = int(ssm_inner)
        out["q_dim"] = q_dim
        out["k_dim"] = q_dim
        out["v_dim"] = v_dim
        out["gate_dim"] = int(ssm_heads)
        out["ssm_conv_channels"] = q_dim + q_dim + v_dim
        out["recurrent_num_heads"] = int(ssm_heads)
        out["recurrent_head_dim"] = int(v_dim // int(ssm_heads)) if int(ssm_heads) else int(ssm_state)
    attn_out = _pick("attn_out_dim", default=(out.get("num_heads", 0) * out.get("head_dim", 0)))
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


def _normalize_rope_layout_value(value: Any) -> str:
    rope_layout = str(value or "").strip().lower()
    aliases = {
        "standard": "split",
        "cos_sin_split": "split",
        "half": "split",
        "pairwise": "pairwise",
        "interleaved": "pairwise",
        "even_odd": "pairwise",
    }
    return aliases.get(rope_layout, rope_layout)


def _resolve_rope_qk_kernel(config: Dict, template_kernels: Dict[str, Any]) -> str:
    rope_layout = _normalize_rope_layout_value(config.get("rope_layout"))
    override = str(template_kernels.get("rope_qk", "") or "").strip()

    if rope_layout == "pairwise":
        if override:
            return override
        return "rope_forward_qk_pairwise"

    if rope_layout == "split":
        if override and "pairwise" not in override.lower():
            return override
        return "rope_forward_qk"

    if override:
        return override
    return "rope_forward_qk"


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


def _recurrent_state_shape(config: Dict[str, Any]) -> Tuple[int, int, int]:
    """
    Derive the per-layer recurrent core state shape from config, not model-family
    branches.

    The recurrent_core op contract owns this shape. Templates or inspectors may
    declare explicit recurrent_state_{heads,rows,cols} keys; otherwise we fall
    back to the common DeltaNet/KDA layout [num_heads, head_dim, head_dim].
    """
    heads = int(
        config.get(
            "recurrent_state_heads",
            config.get("recurrent_num_heads", config.get("gate_dim", 0)),
        ) or 0
    )
    rows = int(
        config.get(
            "recurrent_state_rows",
            config.get("recurrent_head_dim", config.get("ssm_state_size", 0)),
        ) or 0
    )
    cols = int(config.get("recurrent_state_cols", rows) or 0)
    return heads, rows, cols

WEIGHT_PATTERNS = {
    # QKV projection weights and biases
    "wq": ["layer.{L}.wq", "layers.{L}.attention.wq", "layer.{L}.attn_q_gate"],
    "wk": ["layer.{L}.wk", "layers.{L}.attention.wk", "layer.{L}.attn_k"],
    "wv": ["layer.{L}.wv", "layers.{L}.attention.wv", "layer.{L}.attn_v"],
    "bq": ["layer.{L}.bq", "layers.{L}.attention.bq"],
    "bk": ["layer.{L}.bk", "layers.{L}.attention.bk"],
    "bv": ["layer.{L}.bv", "layers.{L}.attention.bv"],

    # QK norm weights (per-head RMSNorm gamma for Q and K)
    "q_norm": ["layer.{L}.q_norm", "layers.{L}.attention.q_norm", "layer.{L}.attn_q_norm"],
    "k_norm": ["layer.{L}.k_norm", "layers.{L}.attention.k_norm", "layer.{L}.attn_k_norm"],

    # Recurrent hybrid block weights
    "attn_qkv": ["layer.{L}.attn_qkv"],
    "attn_gate": ["layer.{L}.attn_gate"],
    "ssm_alpha": ["layer.{L}.ssm_alpha"],
    "ssm_beta": ["layer.{L}.ssm_beta"],
    "ssm_conv1d": ["layer.{L}.ssm_conv1d"],
    "ssm_dt_bias": ["layer.{L}.ssm_dt_bias"],
    "ssm_a": ["layer.{L}.ssm_a"],
    "ssm_norm": ["layer.{L}.ssm_norm"],
    "ssm_out": ["layer.{L}.ssm_out"],

    # Output projection
    "wo": ["layer.{L}.wo", "layers.{L}.attention.wo", "layer.{L}.attn_output"],
    "bo": ["layer.{L}.bo", "layers.{L}.attention.bo"],

    # MLP weights and biases
    "w1": ["layer.{L}.w1", "layers.{L}.feed_forward.w1", "layer.{L}.ffn_gate"],
    "w2": ["layer.{L}.w2", "layers.{L}.feed_forward.w2", "layer.{L}.ffn_down"],
    "w3": ["layer.{L}.w3", "layers.{L}.feed_forward.w3", "layer.{L}.ffn_up"],
    "b1": ["layer.{L}.b1", "layers.{L}.feed_forward.b1"],
    "b2": ["layer.{L}.b2", "layers.{L}.feed_forward.b2"],

    # Layer norms
    "ln1_gamma": ["layer.{L}.ln1_gamma", "layers.{L}.attention_norm.weight", "layer.{L}.attn_norm"],
    "ln2_gamma": ["layer.{L}.ln2_gamma", "layers.{L}.ffn_norm.weight", "layer.{L}.post_attention_norm"],
    "post_attention_norm": ["layer.{L}.post_attention_norm", "layers.{L}.post_attention_norm.weight"],
    "post_ffn_norm": ["layer.{L}.post_ffn_norm", "layer.{L}.post_ffw_norm", "layers.{L}.post_ffn_norm.weight"],

    # Header weights
    "token_emb": ["token_emb", "token_embd.weight", "embed_tokens.weight"],
    "pos_emb": ["pos_emb", "pos_embd.weight", "position_embedding"],

    # Vocab/tokenizer data (not model weights, but need to track)
    "vocab_offsets": ["vocab_offsets"],
    "vocab_strings": ["vocab_strings"],
    "vocab_merges": ["vocab_merges"],

    # Footer weights
    "lm_head": ["lm_head.weight", "output.weight"],
    "final_ln_weight": ["final_ln_weight", "norm.weight"],
    "final_ln_bias": ["final_ln_bias", "norm.bias"],
    "output_weight": ["output.weight", "lm_head.weight"],
}
