#!/usr/bin/env python3
"""
codegen_train_runtime_v8.py

Generate a compile-ready C training runtime skeleton from v7 IR2 train artifacts.

Goal:
- Emit explicit C functions:
  - ck_train_forward_step(...)
  - ck_train_backward_step(...)
  - ck_train_optimizer_step(...)
  - ck_train_step(...)
- Keep generation deterministic and data-driven from IR2 + kernel registry.
- Prefer compile-readiness and operator visibility over aggressive optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REGISTRY_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
try:
    from generate_train_exec_plan_v8 import validate_plan
    from generated_composition_contract_v8 import training_digest
    from lower_ir2_backward_v8 import validate_circuit_stitch
finally:
    sys.path.pop(0)
DEFAULT_REGISTRY = REGISTRY_ROOT / "kernel_maps" / "KERNEL_REGISTRY.json"
DEFAULT_BINDINGS = REGISTRY_ROOT / "training" / "kernel_bindings.json"


FALLBACK_DECLS: Dict[str, str] = {
    "gradient_accumulate_multi_f32": (
        "void gradient_accumulate_multi_f32(float *const *dsts, const float *const *srcs, "
        "const size_t *numels, int tensor_count);"
    ),
    "gradient_global_norm_multi_f32": (
        "float gradient_global_norm_multi_f32(const float *const *grads, const size_t *numels, int tensor_count);"
    ),
    "gradient_clip_norm_f32": (
        "float gradient_clip_norm_f32(float *grad, size_t numel, float max_norm);"
    ),
    "adamw_clip_update_multi_f32": (
        "void adamw_clip_update_multi_f32(float *const *grads, float *const *weights, "
        "float *const *m_states, float *const *v_states, const size_t *numels, int tensor_count, "
        "float lr, float beta1, float beta2, float eps, float weight_decay, float max_grad_norm, int step);"
    ),
    # Registry currently omits this declaration for some builds.
    "gemm_blocked_serial": (
        "void gemm_blocked_serial(const float *A, const float *B, const float *bias, "
        "float *C, int M, int N, int K);"
    ),
    # IR2 uses dense_embedding_lookup as logical kernel id.
    "dense_embedding_lookup": (
        "void embedding_forward(const int32_t *token_ids, int token_count, int vocab_size, "
        "const float *token_embeddings, const float *pos_embeddings, float *output, "
        "int embed_dim, int aligned_embed_dim, int context_window, int add_pos);"
    ),
}

FALLBACK_FN_BY_KERNEL_ID: Dict[str, str] = {
    "dense_embedding_lookup": "embedding_forward",
}


# Training codegen is intentionally strict: layout must provide concrete offsets
# for every IR2 tensor before we emit any runtime pointer math.
def _load_train_layout_offsets(
    layout: Optional[Dict[str, Any]],
    tensor_numel: Dict[str, int],
    tensor_dtypes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Read layout_train.json and return:
      - total_floats
      - tensor_offsets_floats[tid] -> offset
      - optimizer_m_offsets[name]  -> offset
      - optimizer_v_offsets[name]  -> offset
      - region_offsets_floats[name] -> (offset, size)
    """
    if not isinstance(layout, dict):
        raise RuntimeError("Missing --layout payload for train runtime codegen")

    total_bytes = layout.get("total_bytes")
    if not isinstance(total_bytes, int) or total_bytes <= 0:
        raise RuntimeError("layout_train.json missing positive total_bytes")
    if (total_bytes % 4) != 0:
        raise RuntimeError("layout_train.json total_bytes is not float-aligned")

    tensor_offsets: Dict[str, int] = {}
    opt_m_offsets: Dict[str, int] = {}
    opt_v_offsets: Dict[str, int] = {}

    tensors = layout.get("tensors")
    if not isinstance(tensors, list):
        raise RuntimeError("layout_train.json missing tensors[]")

    for row in tensors:
        if not isinstance(row, dict):
            continue
        tid = row.get("id")
        off_b = row.get("offset")
        nbytes = row.get("bytes")
        if not isinstance(tid, str) or not isinstance(off_b, int) or not isinstance(nbytes, int):
            continue
        itemsize = 2 if (tensor_dtypes or {}).get(tid) == "bf16" else 4
        if (off_b % 4) != 0 or nbytes <= 0 or (nbytes % itemsize) != 0:
            raise RuntimeError(f"layout tensor `{tid}` has invalid typed offset/size")
        if tid in (tensor_dtypes or {}) and row.get("dtype") != tensor_dtypes[tid]:
            raise RuntimeError("layout dtype disagrees with IR: " + tid)

        if tid.startswith(("optimizer.m.", "optimizer.v.")):
            grad = "grad.weight." + tid.split(".", 2)[2]
            if grad not in tensor_numel or nbytes != 4 * tensor_numel[grad] or row.get("dtype") != "fp32":
                raise RuntimeError(f"invalid optimizer capacity for {tid}")
        off_f = int(off_b // 4)

        if tid.startswith("optimizer.m."):
            name = tid[len("optimizer.m.") :]
            opt_m_offsets[name] = off_f
            continue
        if tid.startswith("optimizer.v."):
            name = tid[len("optimizer.v.") :]
            opt_v_offsets[name] = off_f
            continue

        if tid in tensor_numel:
            expected = int(tensor_numel[tid]) * itemsize
            if nbytes < expected:
                raise RuntimeError(
                    f"layout tensor `{tid}` too small: bytes={nbytes} expected={expected}"
                )
            tensor_offsets[tid] = off_f

    missing_tensors = [tid for tid in sorted(tensor_numel.keys()) if tid not in tensor_offsets]
    if missing_tensors:
        raise RuntimeError(
            "layout_train.json missing offsets for %d IR tensors: %s"
            % (len(missing_tensors), ", ".join(missing_tensors[:24]))
        )

    region_offsets: Dict[str, Tuple[int, int]] = {}
    regions = layout.get("regions")
    if isinstance(regions, list):
        for r in regions:
            if not isinstance(r, dict):
                continue
            name = r.get("name")
            off_b = r.get("offset")
            size_b = r.get("bytes")
            if not isinstance(name, str) or not isinstance(off_b, int) or not isinstance(size_b, int):
                continue
            typed_tail = any((tensor_dtypes or {}).get(t.get("id")) == "bf16"
                             and t.get("offset", -1) + t.get("bytes", 0) == off_b + size_b
                             for t in tensors if isinstance(t, dict))
            if (off_b % 4) != 0 or size_b < 0 or (size_b % 4 and not typed_tail):
                raise RuntimeError(f"layout region `{name}` has non-float-aligned offset/size")
            region_offsets[name] = (int(off_b // 4), int((size_b + 3) // 4))

    return {
        "total_floats": int(total_bytes // 4),
        "tensor_offsets_floats": tensor_offsets,
        "optimizer_m_offsets": opt_m_offsets,
        "optimizer_v_offsets": opt_v_offsets,
        "region_offsets_floats": region_offsets,
    }


def _load_train_exec_plan(exec_plan: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    # validate_plan has already matched every row against the live IR.
    by_op = {row["op_id"]: row for row in exec_plan["ops"]} if exec_plan else {}
    return {
        "by_op_id": by_op,
        "runtime": (exec_plan.get("runtime") if isinstance(exec_plan, dict) else {}),
        "schema": (exec_plan.get("schema") if isinstance(exec_plan, dict) else None),
    }


def _exec_plan_shape_mnk(op_plan: Optional[Dict[str, Any]]) -> Optional[Tuple[int, int, int]]:
    if not isinstance(op_plan, dict):
        return None
    shape = op_plan.get("shape")
    if not isinstance(shape, dict):
        return None
    try:
        m = int(shape.get("m", 0) or 0)
        n = int(shape.get("n", 0) or 0)
        k = int(shape.get("k", 0) or 0)
    except Exception:
        return None
    if m <= 0 or n <= 0 or k <= 0:
        return None
    return (m, n, k)


def _exec_plan_gemm_backward_dims(op_plan: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    if not isinstance(op_plan, dict):
        return None
    shape = op_plan.get("shape")
    if not isinstance(shape, dict):
        return None
    try:
        aligned_in = int(shape.get("aligned_in", 0) or 0)
        aligned_out = int(shape.get("aligned_out", 0) or 0)
    except Exception:
        return None
    if aligned_in <= 0 or aligned_out <= 0:
        return None
    return {"aligned_in": aligned_in, "aligned_out": aligned_out}


def _exec_plan_dispatch_comment(op_plan: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(op_plan, dict):
        return None
    disp = op_plan.get("dispatch")
    if not isinstance(disp, dict):
        return None
    strategy = str(disp.get("strategy", "none") or "none")
    split_axis = str(disp.get("split_axis", "none") or "none")
    threads = disp.get("threads", 1)
    schedule = str(disp.get("schedule", "static") or "static")
    tile_m = disp.get("tile_m")
    tile_n = disp.get("tile_n")
    return f"strategy={strategy} split_axis={split_axis} threads={threads} schedule={schedule} tile_m={tile_m} tile_n={tile_n}"


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def _classify_slot_section(tid: str) -> str:
    t = str(tid)
    if t.startswith("weight."):
        return "weights"
    if t.startswith("grad.weight."):
        return "grad_weights"
    if t.startswith("grad.act."):
        return "grad_activations"
    if t.startswith("act."):
        return "activations"
    if t.startswith("saved."):
        return "saved"
    if t.startswith("tmp."):
        return "temporaries"
    if t.startswith("aux."):
        return "aux"
    if t.startswith("optimizer.m."):
        return "optimizer_m"
    if t.startswith("optimizer.v."):
        return "optimizer_v"
    return "other"


def _slot_writable_flags(tid: str) -> Tuple[int, int]:
    t = str(tid)
    if t.startswith("weight."):
        return (0, 0)
    if t.startswith("grad.weight.") or t.startswith("grad.act."):
        return (0, 1)
    if t.startswith("optimizer.m.") or t.startswith("optimizer.v."):
        return (0, 0)
    if t.startswith("tmp."):
        return (0, 1)
    return (1, 1)



def _c_ident(name: str, prefix: str = "t_") -> str:
    out = re.sub(r"[^0-9A-Za-z_]", "_", str(name))
    if not out:
        out = "unnamed"
    if out[0].isdigit():
        out = prefix + out
    return out


def _parse_decl(decl: str) -> Optional[Tuple[str, List[Tuple[str, str]]]]:
    """
    Parse declarations like:
      void fn(const float *x, int n, float eps);
    Returns:
      ("fn", [("const float *", "x"), ("int", "n"), ("float", "eps")])
    """
    if not isinstance(decl, str) or "(" not in decl or ")" not in decl:
        return None
    one = " ".join(decl.strip().split())
    m = re.match(r"^(?:void|float|int|size_t)\s+([A-Za-z_]\w*)\s*\((.*)\)\s*;?$", one)
    if not m:
        return None
    fn = m.group(1)
    raw_args = m.group(2).strip()
    if raw_args == "" or raw_args == "void":
        return (fn, [])

    parts = [p.strip() for p in raw_args.split(",")]
    args: List[Tuple[str, str]] = []
    for part in parts:
        mm = re.match(r"^(.*?)([A-Za-z_]\w*)$", part)
        if not mm:
            return None
        arg_type = mm.group(1).strip()
        arg_name = mm.group(2).strip()
        args.append((arg_type, arg_name))
    return (fn, args)


def _kernel_registry_map(registry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for k in registry.get("kernels", []):
        kid = k.get("id")
        if isinstance(kid, str) and kid:
            out[kid] = k
    return out


def _dtype_is_i32(dtype: str) -> bool:
    d = str(dtype or "").lower()
    return d in ("i32", "int32", "int32_t")


def _resolve_ref_tensor(ref: Dict[str, Any], op_by_id: Dict[int, Dict[str, Any]]) -> Optional[str]:
    if not isinstance(ref, dict):
        return None
    t = ref.get("tensor")
    if isinstance(t, str) and t:
        return t
    from_op = ref.get("from_op")
    from_out = ref.get("from_output")
    if isinstance(from_op, int) and isinstance(from_out, str):
        src = op_by_id.get(from_op)
        if isinstance(src, dict):
            outs = src.get("dataflow", {}).get("outputs", {})
            sref = outs.get(from_out)
            if isinstance(sref, dict):
                st = sref.get("tensor")
                if isinstance(st, str) and st:
                    return st
    return None


def _collect_tensors(ir2: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    tensors: Dict[str, Dict[str, Any]] = {}
    for tid, meta in (ir2.get("tensors") or {}).items():
        if isinstance(tid, str):
            m = dict(meta) if isinstance(meta, dict) else {}
            tensors[tid] = m

    ops = (ir2.get("forward") or []) + (ir2.get("backward") or [])
    op_by_id = {int(op["op_id"]): op for op in ops if isinstance(op, dict) and "op_id" in op}
    for op in ops:
        if not isinstance(op, dict):
            continue
        df = op.get("dataflow", {})
        for r in (df.get("inputs") or {}).values():
            t = _resolve_ref_tensor(r, op_by_id)
            if t and t not in tensors:
                dtype = "int32" if str(t).startswith("input.target") else "fp32"
                tensors[t] = {"dtype": dtype, "kind": "activation"}
        for r in (df.get("outputs") or {}).values():
            if isinstance(r, dict):
                t = r.get("tensor")
                if isinstance(t, str) and t:
                    if t not in tensors:
                        tensors[t] = {"dtype": "fp32", "kind": r.get("kind", "activation")}
        for wk, wref in (op.get("weights") or {}).items():
            if not isinstance(wref, dict):
                continue
            wname = wref.get("name")
            if not isinstance(wname, str) or not wname:
                continue
            tid = "weight.%s" % wname
            if tid not in tensors:
                tensors[tid] = {
                    "dtype": wref.get("dtype", "fp32"),
                    "kind": "weight",
                    "from_weight_key": wk,
                }
    return tensors


def _shape_numel(shape: Any) -> Optional[int]:
    if not isinstance(shape, list) or not shape:
        return None
    n = 1
    for d in shape:
        if not isinstance(d, int) or d <= 0:
            return None
        n *= d
    return n


def _tensor_numel_map(tensors: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, int], List[str]]:
    out: Dict[str, int] = {}
    missing: List[str] = []
    for tid, meta in sorted(tensors.items(), key=lambda x: x[0]):
        if not isinstance(tid, str):
            continue
        m = meta if isinstance(meta, dict) else {}
        n = m.get("numel")
        if isinstance(n, int) and n > 0:
            out[tid] = int(n)
            continue
        shape_n = _shape_numel(m.get("shape"))
        if isinstance(shape_n, int) and shape_n > 0:
            out[tid] = int(shape_n)
            continue
        missing.append(tid)
    return out, missing


def _cfg_int(cfg: Dict[str, Any], *keys: str, default: int = 0) -> int:
    for key in keys:
        raw = cfg.get(key)
        try:
            value = int(raw)
        except Exception:
            continue
        if value > 0:
            return int(value)
    return int(default)


def _cfg_float(cfg: Dict[str, Any], *keys: str, default: float = 0.0) -> float:
    for key in keys:
        raw = cfg.get(key)
        try:
            return float(raw)
        except Exception:
            continue
    return float(default)


def _derived_recurrent_num_heads(cfg: Dict[str, Any]) -> int:
    return max(
        1,
        _cfg_int(
            cfg,
            "recurrent_num_heads",
            "gate_dim",
            "ssm_time_step_rank",
            "num_heads",
            default=1,
        ),
    )


def _derived_recurrent_head_dim(cfg: Dict[str, Any]) -> int:
    explicit = _cfg_int(cfg, "recurrent_head_dim", default=0)
    if explicit > 0:
        return int(explicit)
    v_dim = _cfg_int(cfg, "v_dim", default=0)
    rec_heads = _derived_recurrent_num_heads(cfg)
    if v_dim > 0 and rec_heads > 0 and (v_dim % rec_heads) == 0:
        return int(v_dim // rec_heads)
    return max(1, _cfg_int(cfg, "ssm_state_size", "head_dim", default=1))


def _scalar_expr_from_binding_source(arg_type: str, source: Optional[str], cfg: Dict[str, Any]) -> Optional[str]:
    if not isinstance(source, str) or not source:
        return None
    is_float = "float" in arg_type and "*" not in arg_type
    is_size_t = "size_t" in arg_type
    is_int = (("int" in arg_type) or is_size_t) and ("*" not in arg_type)

    if source.startswith("const:"):
        value = source.split(":", 1)[1].strip()
        if is_float and not value.endswith("f") and "." in value:
            return f"{value}f"
        return value

    if source.startswith("runtime:"):
        key = source.split(":", 1)[1].strip().lower()
        if key in ("seq_len", "num_tokens", "token_count", "rows", "tokens", "context_window"):
            return "g_active_tokens"
        return None

    if not source.startswith("dim:"):
        return None

    key = source.split(":", 1)[1].strip().lower()

    if key in ("seq_len", "num_tokens", "token_count", "rows", "tokens", "context_window"):
        return "g_active_tokens"

    if is_float:
        if key == "rms_eps":
            raw = cfg.get("rms_eps", 1e-5)
            if type(raw) not in (int, float) or not math.isfinite(raw) or raw <= 0:
                raise ValueError("rms_eps must be positive finite FP32")
            try:
                value = struct.unpack("f", struct.pack("f", raw))[0]
            except (OverflowError, struct.error):
                raise ValueError("rms_eps must be positive finite FP32") from None
            if not math.isfinite(value) or value <= 0:
                raise ValueError("rms_eps must be positive finite FP32")
            return "%.9ef" % value
        if key == "rope_theta":
            return "%.6ff" % _cfg_float(cfg, "rope_theta", default=10000.0)
        return None

    if not (is_int or is_size_t):
        return None

    dim_map: Dict[str, int] = {
        "attn_out_dim": _cfg_int(cfg, "attn_out_dim", "embed_dim", default=1),
        "attn_gate_dim": _cfg_int(cfg, "attn_gate_dim", "attn_out_dim", "embed_dim", default=1),
        "num_heads": _cfg_int(cfg, "num_heads", default=1),
        "num_kv_heads": _cfg_int(cfg, "num_kv_heads", "num_heads", default=1),
        "head_dim": _cfg_int(cfg, "head_dim", default=64),
        "embed_dim": _cfg_int(cfg, "embed_dim", "hidden_size", default=128),
        "aligned_embed_dim": _cfg_int(cfg, "embed_dim", "hidden_size", default=128),
        "d_model": _cfg_int(cfg, "embed_dim", "hidden_size", default=128),
        "hidden_dim": _cfg_int(cfg, "hidden_size", "embed_dim", default=128),
        "intermediate_dim": _cfg_int(cfg, "hidden_size", "embed_dim", default=128),
        "vocab_size": _cfg_int(cfg, "vocab_size", default=256),
        "rotary_dim": _cfg_int(cfg, "rotary_dim", "head_dim", default=_cfg_int(cfg, "head_dim", default=64)),
        "sliding_window": max(0, _cfg_int(cfg, "sliding_window", default=0)),
        "q_dim": _cfg_int(cfg, "q_dim", default=max(1, _cfg_int(cfg, "num_heads", default=1) * _cfg_int(cfg, "head_dim", default=64))),
        "k_dim": _cfg_int(cfg, "k_dim", "q_dim", default=max(1, _cfg_int(cfg, "num_heads", default=1) * _cfg_int(cfg, "head_dim", default=64))),
        "v_dim": _cfg_int(cfg, "v_dim", "hidden_size", default=_cfg_int(cfg, "hidden_size", "embed_dim", default=128)),
        "gate_dim": _cfg_int(cfg, "gate_dim", "ssm_time_step_rank", "num_heads", default=1),
        "ssm_time_step_rank": _cfg_int(cfg, "ssm_time_step_rank", "gate_dim", "num_heads", default=1),
        "recurrent_num_heads": _derived_recurrent_num_heads(cfg),
        "recurrent_head_dim": _derived_recurrent_head_dim(cfg),
        "ssm_state_size": _cfg_int(cfg, "ssm_state_size", default=max(1, _cfg_int(cfg, "head_dim", default=1))),
        "ssm_conv_kernel": _cfg_int(cfg, "ssm_conv_kernel", default=4),
        "ssm_conv_history": _cfg_int(cfg, "ssm_conv_history", default=max(0, _cfg_int(cfg, "ssm_conv_kernel", default=4) - 1)),
        "ssm_conv_channels": _cfg_int(cfg, "ssm_conv_channels", default=max(1, _cfg_int(cfg, "q_dim", default=1) + _cfg_int(cfg, "k_dim", default=1) + _cfg_int(cfg, "v_dim", default=1))),
        "num_seqs": max(1, _cfg_int(cfg, "num_seqs", default=1)),
        "attn_out_dim": _cfg_int(cfg, "attn_out_dim", "embed_dim", default=_cfg_int(cfg, "embed_dim", "hidden_size", default=128)),
    }
    value = dim_map.get(key)
    if value is None:
        return None
    return str(int(value))


def _arg_scalar_expr(arg_type: str, arg_name: str, cfg: Dict[str, Any], param_source: Optional[str] = None) -> str:
    name = str(arg_name).lower()
    is_float = "float" in arg_type and "*" not in arg_type
    is_size_t = "size_t" in arg_type
    is_int = (("int" in arg_type) or is_size_t) and ("*" not in arg_type)

    mapped = _scalar_expr_from_binding_source(arg_type, param_source, cfg)
    if mapped is not None:
        return mapped

    if is_float:
        if "eps" in name:
            return "1e-5f"
        if "beta1" in name:
            return "0.9f"
        if "beta2" in name:
            return "0.999f"
        if "weight_decay" in name:
            return "0.01f"
        if "learning_rate" in name or name == "lr":
            return "lr"
        if "base" in name:
            return "%.6ff" % float(cfg.get("rope_theta", 10000.0))
        return "1.0f"

    if is_size_t:
        return "1"

    if is_int:
        if "num_heads" in name and "kv" not in name:
            return str(int(cfg.get("num_heads", 1)))
        if "num_kv_heads" in name:
            return str(int(cfg.get("num_kv_heads", cfg.get("num_heads", 1))))
        if name in ("t", "tokens", "num_tokens", "token_count"):
            return "g_active_tokens"
        if "vocab" in name:
            return str(int(cfg.get("vocab_size", 256)))
        if "aligned_context_window" in name or "context_window" in name:
            # Training runtime currently executes 1-token micro-steps.
            # Use runtime token count to avoid kernels assuming full-context buffers.
            return "g_active_tokens"
        if "head_dim" in name:
            return str(int(cfg.get("head_dim", 64)))
        if "aligned_embed_dim" in name or "embed_dim" in name or "d_model" in name:
            return str(int(cfg.get("embed_dim", cfg.get("hidden_size", 128))))
        if "aligned_in" in name:
            return str(int(cfg.get("embed_dim", cfg.get("hidden_size", 128))))
        if "aligned_out" in name:
            return str(int(cfg.get("hidden_size", cfg.get("embed_dim", 128))))
        if "kv_stride_tokens" in name:
            return "g_active_tokens"
        if "sliding_window" in name:
            raw = cfg.get("sliding_window", 0)
            try:
                val = int(raw or 0)
            except Exception:
                val = 0
            return str(max(0, val))
        if "rotary_dim" in name:
            hd = int(cfg.get("head_dim", 64))
            return str(int(cfg.get("rotary_dim", hd)))
        if "numel" in name:
            return "1"
        if "num_threads" in name:
            return "ck_get_num_threads()"
        if "add_pos" in name or "pos_offset" in name:
            return "0"
        return "1"

    if "char *" in arg_type:
        return "\"none\""
    return "0"



def _infer_gemm_backward_dims(
    io_inputs: Dict[str, str],
    io_outputs: Dict[str, str],
    tensors: Dict[str, Dict[str, Any]],
    tensor_numel: Dict[str, int],
    cfg: Dict[str, Any],
) -> Dict[str, int]:
    # NOTE:
    # gemm_backward_f32 is one of the easiest places to create silent OOB writes if
    # aligned_in/aligned_out are wrong. Prefer IR-derived tensor shapes first;
    # use cfg defaults only as a last resort when metadata is missing.
    d_input_n: Optional[int] = None
    d_weight_n: Optional[int] = None
    d_bias_n: Optional[int] = None
    d_output_n: Optional[int] = None

    d_input_w: Optional[int] = None
    d_weight_in_w: Optional[int] = None
    d_weight_out_w: Optional[int] = None
    d_output_w: Optional[int] = None
    d_bias_w: Optional[int] = None

    def _shape2(tid: Optional[str]) -> Optional[Tuple[int, int]]:
        if not isinstance(tid, str):
            return None
        meta = tensors.get(tid) or {}
        sh = meta.get("shape")
        if not isinstance(sh, list) or len(sh) < 2:
            return None
        try:
            a = int(sh[-2])
            b = int(sh[-1])
        except Exception:
            return None
        if a <= 0 or b <= 0:
            return None
        return (a, b)

    for tid in io_inputs.values():
        n = tensor_numel.get(tid)
        if not isinstance(n, int) or n <= 0:
            continue
        lt = str(tid).lower()
        if d_output_n is None and (
            "d_output" in lt
            or "grad_output" in lt
            or lt.startswith("grad.act.")
        ):
            d_output_n = int(n)
            sh = _shape2(tid)
            if sh is not None:
                d_output_w = int(sh[1])

    for tid in io_outputs.values():
        n = tensor_numel.get(tid)
        if not isinstance(n, int) or n <= 0:
            continue
        lt = str(tid).lower()
        if d_input_n is None and (
            "d_input" in lt
            or lt.endswith(".input")
            or (lt.startswith("tmp.grad.act.") and ".input" in lt)
        ):
            d_input_n = int(n)
            sh = _shape2(tid)
            if sh is not None:
                d_input_w = int(sh[1])
        if d_weight_n is None and lt.startswith("tmp.grad.weight.") and lt.endswith(".w"):
            d_weight_n = int(n)
            sh = _shape2(tid)
            if sh is not None:
                d_weight_out_w = int(sh[0])
                d_weight_in_w = int(sh[1])
        if d_bias_n is None and lt.startswith("tmp.grad.weight.") and lt.endswith(".bias"):
            d_bias_n = int(n)
            d_bias_w = int(n)
        if d_bias_n is None and ("d_bias" in lt or lt.endswith(".bias")):
            d_bias_n = int(n)
            d_bias_w = int(n)

    aligned_in = 0
    aligned_out = 0

    # Prefer explicit shape-derived widths first; this avoids token-flattened
    # numel mismatches when CK_NUM_TOKENS > 1.
    if isinstance(d_input_w, int) and d_input_w > 0:
        aligned_in = int(d_input_w)
    elif isinstance(d_weight_in_w, int) and d_weight_in_w > 0:
        aligned_in = int(d_weight_in_w)
    elif isinstance(d_input_n, int) and d_input_n > 0:
        tok = max(1, int(cfg.get("train_tokens", cfg.get("tokens", 1)) or 1))
        if d_input_n % tok == 0:
            aligned_in = int(d_input_n // tok)
        else:
            aligned_in = int(d_input_n)

    if isinstance(d_weight_out_w, int) and d_weight_out_w > 0:
        aligned_out = int(d_weight_out_w)
    elif isinstance(d_output_w, int) and d_output_w > 0:
        aligned_out = int(d_output_w)
    elif isinstance(d_bias_w, int) and d_bias_w > 0:
        aligned_out = int(d_bias_w)
    elif isinstance(d_weight_n, int) and d_weight_n > 0 and aligned_in > 0 and (d_weight_n % aligned_in == 0):
        aligned_out = int(d_weight_n // aligned_in)
    elif isinstance(d_bias_n, int) and d_bias_n > 0:
        aligned_out = int(d_bias_n)

    if aligned_in <= 0 and isinstance(d_weight_n, int) and d_weight_n > 0 and aligned_out > 0 and (d_weight_n % aligned_out == 0):
        aligned_in = int(d_weight_n // aligned_out)

    if aligned_in <= 0:
        aligned_in = int(cfg.get("embed_dim", cfg.get("hidden_size", 128)))
    if aligned_out <= 0:
        aligned_out = int(cfg.get("hidden_size", cfg.get("embed_dim", 128)))

    return {
        "aligned_in": int(aligned_in),
        "aligned_out": int(aligned_out),
    }

def _infer_gemm_forward_mnk(op: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[int, int, int]:
    """Infer GEMM forward M/N/K directly from IR op shapes."""
    df = op.get("dataflow", {}) if isinstance(op, dict) else {}
    in_ref = (df.get("inputs") or {}).get("input")
    out_ref = (df.get("outputs") or {}).get("y")
    w_ref = (op.get("weights") or {}).get("W") if isinstance(op, dict) else None

    def _shape2(ref: Any) -> Optional[Tuple[int, int]]:
        if not isinstance(ref, dict):
            return None
        sh = ref.get("shape")
        if not isinstance(sh, list) or len(sh) < 2:
            return None
        try:
            a = int(sh[-2])
            b = int(sh[-1])
            if a > 0 and b > 0:
                return (a, b)
        except Exception:
            return None
        return None

    m = 1
    n = int(cfg.get("embed_dim", cfg.get("hidden_size", 128)) or 128)
    k = int(cfg.get("embed_dim", cfg.get("hidden_size", 128)) or 128)

    out_shape = _shape2(out_ref)
    if out_shape is not None:
        m = int(out_shape[0])
        n = int(out_shape[1])

    in_shape = _shape2(in_ref)
    if in_shape is not None:
        k = int(in_shape[1])
        if out_shape is None:
            m = int(in_shape[0])

    w_shape = _shape2(w_ref)
    if w_shape is not None:
        # Use weight shape only as fallback when input/output dims are unavailable.
        if in_shape is None:
            k = int(w_shape[0])
        if out_shape is None:
            n = int(w_shape[1])

    return (max(1, int(m)), max(1, int(n)), max(1, int(k)))


def _sorted_pool_items(pool: Dict[str, str]) -> List[Tuple[str, str]]:
    def key_fn(item: Tuple[str, str]) -> Tuple[int, int, str]:
        k = str(item[0])
        m = re.match(r"^(?:in|out)_(\d+)$", k)
        if m:
            return (0, int(m.group(1)), k)
        return (1, 0, k)
    return sorted([(k, v) for k, v in pool.items() if isinstance(v, str)], key=key_fn)


def _choose_tensor_for_ptr(
    arg_type: str,
    arg_name: str,
    io_inputs: Dict[str, str],
    io_outputs: Dict[str, str],
    io_weights: Dict[str, str],
    tensors: Dict[str, Dict[str, Any]],
    tvars_f32: Dict[str, str],
    tvars_i32: Dict[str, str],
    param_source: Optional[str] = None,
    fallback_state: Optional[Dict[str, int]] = None,
) -> str:
    want_i32 = "int32_t" in arg_type or "int32" in arg_type
    const_ptr = "const" in arg_type
    aname = str(arg_name)
    lname = aname.lower()

    if (not want_i32) and (not const_ptr) and ("loss" in lname):
        return "g_loss_scalar"

    def tid_dtype_is_i32(tid: str) -> bool:
        dtype = str((tensors.get(tid) or {}).get("dtype", "fp32")).lower()
        return _dtype_is_i32(dtype)

    def tid_to_var(tid: Optional[str]) -> Optional[str]:
        if not isinstance(tid, str):
            return None
        if want_i32:
            if tid_dtype_is_i32(tid) and tid in tvars_i32:
                return tvars_i32[tid]
            return None
        if (not tid_dtype_is_i32(tid)) and tid in tvars_f32:
            return tvars_f32[tid]
        return None

    def find_pool_var_by_source_token(pool: Dict[str, str], token: str) -> Optional[str]:
        if not isinstance(token, str) or not token:
            return None

        direct = tid_to_var(pool.get(token))
        if direct:
            return direct

        token_l = token.lower()
        for key, tid in _sorted_pool_items(pool):
            key_l = str(key).lower()
            tid_l = str(tid).lower()
            if key_l == token_l or tid_l.endswith("." + token_l) or tid_l.endswith("_" + token_l) or token_l in tid_l:
                var = tid_to_var(tid)
                if var:
                    return var
        return None

    if isinstance(param_source, str) and param_source:
        source = param_source.strip()
        if source == "null":
            return "NULL"
        if ":" in source:
            prefix, value = source.split(":", 1)
            prefix = prefix.strip().lower()
            value = value.strip()
            if prefix == "activation":
                var = find_pool_var_by_source_token(io_inputs, value)
                if var:
                    return var
            elif prefix == "output":
                var = find_pool_var_by_source_token(io_outputs, value)
                if var:
                    return var
            elif prefix in ("weight", "weight_f"):
                var = find_pool_var_by_source_token(io_weights, value)
                if var:
                    return var

    def find_semantic(pool: Dict[str, str], token: str) -> Optional[str]:
        for k, tid in _sorted_pool_items(pool):
            lk = str(k).lower()
            if lk == token or token == lk:
                return tid
            if token and (token in lk or lk in token):
                return tid
        return None

    # Exact mapping first by key name.
    for pool in (io_inputs, io_outputs, io_weights):
        var = tid_to_var(pool.get(aname))
        if var:
            return var

    # Common backward-core semantic aliases.
    # IR2 often uses generic keys (in_0/in_1/in_2, d_input/d_weight/d_bias)
    # while declarations use kernel-specific argument names.
    if const_ptr:
        if lname in ("d_output", "grad_output", "dy"):
            var = tid_to_var(io_inputs.get("in_0"))
            if var:
                return var
        if ("input" in lname) and (not lname.startswith("d_")):
            var = tid_to_var(io_inputs.get("in_1"))
            if var:
                return var
        if ("weight" in lname) or lname.startswith("w") or ("w_" in lname):
            var = tid_to_var(io_inputs.get("in_2"))
            if var:
                return var

    if not const_ptr:
        if ("input" in lname) or lname.startswith("dx") or lname.startswith("d_x"):
            var = tid_to_var(io_outputs.get("d_input"))
            if var:
                return var
        if ("weight" in lname) or lname.startswith("dw") or lname.startswith("d_w") or ("w_" in lname):
            var = tid_to_var(io_outputs.get("d_weight"))
            if var:
                return var
        if ("bias" in lname) or lname.startswith("db") or lname.startswith("d_b"):
            var = tid_to_var(io_outputs.get("d_bias"))
            if var:
                return var

    if aname.startswith("d_"):
        base = aname[2:]
        for pool in (io_outputs, io_inputs, io_weights):
            var = tid_to_var(pool.get(base))
            if var:
                return var

    # Explicit accumulator semantics.
    if lname == "dst" or lname.endswith("_dst"):
        for cand in (io_outputs.get("dst"), io_inputs.get("dst")):
            var = tid_to_var(cand)
            if var:
                return var
    if lname == "src" or lname.endswith("_src"):
        for cand in (io_inputs.get("src"), io_outputs.get("src")):
            var = tid_to_var(cand)
            if var:
                return var

    # Input token/target hints.
    if "target" in lname:
        for k, tid in _sorted_pool_items(io_inputs):
            if "target" in str(k).lower():
                var = tid_to_var(tid)
                if var:
                    return var
    if "token" in lname or "input_id" in lname:
        for k, tid in _sorted_pool_items(io_inputs):
            lk = str(k).lower()
            if "token" in lk or "input" in lk:
                var = tid_to_var(tid)
                if var:
                    return var

    # Semantic fuzzy mapping.
    if lname.startswith("d_"):
        token = lname[2:]
        for pool in (io_outputs, io_inputs, io_weights):
            tid = find_semantic(pool, token)
            var = tid_to_var(tid)
            if var:
                return var
    for token in (lname, lname.split("_")[-1] if "_" in lname else ""):
        if not token:
            continue
        for pool in (io_inputs, io_outputs, io_weights):
            tid = find_semantic(pool, token)
            var = tid_to_var(tid)
            if var:
                return var

    # Ordered fallback with per-op state, so multiple pointer args map to different buffers.
    const_tids: List[str] = []
    for _k, tid in _sorted_pool_items(io_inputs):
        const_tids.append(tid)
    for _k, tid in _sorted_pool_items(io_weights):
        const_tids.append(tid)
    for _k, tid in _sorted_pool_items(io_outputs):
        const_tids.append(tid)

    mut_tids: List[str] = []
    for _k, tid in _sorted_pool_items(io_outputs):
        mut_tids.append(tid)
    for _k, tid in _sorted_pool_items(io_inputs):
        mut_tids.append(tid)

    # Dedup preserve order.
    def dedup(vals: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for v in vals:
            if v in seen:
                continue
            seen.add(v)
            out.append(v)
        return out

    const_tids = dedup(const_tids)
    mut_tids = dedup(mut_tids)

    def filtered(tids: List[str]) -> List[str]:
        out: List[str] = []
        for tid in tids:
            if want_i32 and tid_dtype_is_i32(tid):
                out.append(tid)
            if (not want_i32) and (not tid_dtype_is_i32(tid)):
                out.append(tid)
        return out

    pool = filtered(const_tids if const_ptr else mut_tids)
    if pool:
        st = fallback_state if isinstance(fallback_state, dict) else {}
        skey = ("c_" if const_ptr else "m_") + ("i32" if want_i32 else "f32")
        idx = int(st.get(skey, 0) or 0)
        pick = pool[idx] if idx < len(pool) else pool[-1]
        st[skey] = idx + 1
        var = tid_to_var(pick)
        if var:
            return var

    if want_i32:
        return "g_dummy_i32"
    return "g_dummy_f32"


def _op_io(
    op: Dict[str, Any],
    op_by_id: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    io_inputs: Dict[str, str] = {}
    io_outputs: Dict[str, str] = {}
    io_weights: Dict[str, str] = {}
    df = op.get("dataflow", {})
    for key, ref in (df.get("inputs") or {}).items():
        if not isinstance(key, str):
            continue
        t = _resolve_ref_tensor(ref, op_by_id)
        if isinstance(t, str):
            io_inputs[key] = t
            if (op.get("map_call") and isinstance(ref, dict)
                    and ref.get("kind") == "weight" and ref.get("from_saved_weight") == key):
                io_weights[key] = t
    for key, ref in (df.get("outputs") or {}).items():
        if not isinstance(key, str) or not isinstance(ref, dict):
            continue
        t = ref.get("tensor")
        if isinstance(t, str) and t:
            io_outputs[key] = t
    for key, wref in (op.get("weights") or {}).items():
        if not isinstance(key, str) or not isinstance(wref, dict):
            continue
        wname = wref.get("name")
        if isinstance(wname, str) and wname:
            io_weights[key] = "weight.%s" % wname
    return io_inputs, io_outputs, io_weights


def _choose_numel_expr(
    arg_name: str,
    io_inputs: Dict[str, str],
    io_outputs: Dict[str, str],
    io_weights: Dict[str, str],
    tensor_numel: Dict[str, int],
) -> str:
    lname = str(arg_name).lower()
    candidates: List[str] = []

    def add_tid(tid: Optional[str]) -> None:
        if not isinstance(tid, str):
            return
        if tid in tensor_numel and tid not in candidates:
            candidates.append(tid)

    # Direct key matches first.
    for pool in (io_outputs, io_inputs, io_weights):
        add_tid(pool.get(arg_name))

    # Heuristic key matches.
    for pool in (io_outputs, io_inputs, io_weights):
        for k, tid in pool.items():
            lk = str(k).lower()
            if lk and (lk in lname or lname in lk):
                add_tid(tid)

    if "dst" in lname:
        add_tid(io_outputs.get("dst"))
        add_tid(io_inputs.get("dst"))
    if "src" in lname:
        add_tid(io_inputs.get("src"))
        add_tid(io_outputs.get("src"))
    if "weight" in lname:
        for tid in io_weights.values():
            add_tid(tid)

    # Fall back to first output/input/weight tensor.
    for pool in (io_outputs, io_inputs, io_weights):
        for tid in pool.values():
            add_tid(tid)

    if candidates:
        return str(int(tensor_numel[candidates[0]]))
    return "1"


def _is_rope_forward_qk_kernel(kernel_id: Any) -> bool:
    kid = str(kernel_id or "").strip()
    return kid in ("rope_forward_qk", "rope_forward_qk_pairwise")


def _rope_forward_qk_bridge_function(kernel_id: Any) -> str:
    kid = str(kernel_id or "").strip()
    if kid == "rope_forward_qk_pairwise":
        return "rope_forward_qk_pairwise_with_rotary_dim"
    return "rope_forward_qk_with_rotary_dim"


def _is_rope_backward_qk_kernel(kernel_id: Any) -> bool:
    kid = str(kernel_id or "").strip()
    return kid in ("rope_backward_qk_f32", "rope_backward_qk_pairwise_f32")


def _is_pairwise_rope_backward_qk_kernel(kernel_id: Any) -> bool:
    return str(kernel_id or "").strip() == "rope_backward_qk_pairwise_f32"


def _bridge_plan_entry(bridge_plan: Dict[str, Any], phase: str, role: str) -> Optional[Dict[str, Any]]:
    if not isinstance(bridge_plan, dict):
        return None
    rows = bridge_plan.get(phase)
    if not isinstance(rows, list):
        return None
    want = str(role or "").strip().lower()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("role", "")).strip().lower() == want:
            return row
    return None


def _attention_runtime_contract(op: Dict[str, Any], default_kernel_id: str) -> Dict[str, Any]:
    contract = op.get("runtime_contract")
    if isinstance(contract, dict):
        return contract
    bridge_plan = op.get("bridge_plan")
    if isinstance(bridge_plan, dict):
        plan_contract = bridge_plan.get("runtime_contract")
        if isinstance(plan_contract, dict):
            return plan_contract
    return {"kernel_id": str(default_kernel_id or "")}


def _bridge_head_group_macro(head_group: Any) -> str:
    group = str(head_group or "num_heads").strip().lower()
    if group in ("num_kv_heads", "kv", "k", "v"):
        return "CK_ROPE_NUM_KV_HEADS"
    return "CK_ROPE_NUM_HEADS"


def _training_native_contexts(config):
    contexts = config.get("training_native_contexts", [])
    if not isinstance(contexts, list) or len(contexts) > 16:
        raise ValueError("bounded native context list required")
    if contexts and config.get("train_batch_policy") != "fixed":
        raise ValueError("native contexts require a fixed training batch")
    bindings = {}
    for index, context in enumerate(contexts):
        if not isinstance(context, dict) or set(context) != {"pointer", "bytes"}:
            raise ValueError("invalid borrowed native context contract")
        for field, ctype, expression in (
            ("pointer", "constvoid*", f"g_native_contexts[{index}]"),
            ("bytes", "size_t", f"g_native_context_sizes[{index}]"),
        ):
            name = context[field]
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                    or name in bindings):
                raise ValueError("native context names must be unique identifiers")
            bindings[name] = (ctype, expression)
    return contexts, bindings


def _training_native_context_source(count):
    """Borrowed runtime bindings, never parameters or checkpoint state."""
    return f'''
static const void *g_native_contexts[{count}];
static size_t g_native_context_sizes[{count}];
static int g_native_contexts_ready = 0;
static int g_native_forward_ready = 0;
static int g_native_backward_ready = 0;
void ck_train_clear_native_contexts(void) {{
    memset(g_native_contexts, 0, sizeof(g_native_contexts));
    memset(g_native_context_sizes, 0, sizeof(g_native_context_sizes));
    g_native_contexts_ready = g_native_forward_ready = g_native_backward_ready = 0;
}}
int ck_train_set_native_context_ex(int index, const void *context, size_t bytes) {{
    g_native_contexts_ready = g_native_forward_ready = g_native_backward_ready = 0;
    if (index < 0 || index >= {count}) return -1;
    g_native_contexts[index] = NULL;
    g_native_context_sizes[index] = 0;
    uintptr_t lo = (uintptr_t)context, base = (uintptr_t)g_memory;
    if (!g_memory || !context || !bytes || bytes > 1048576 || bytes > UINTPTR_MAX - lo ||
        (lo < base + g_memory_floats * sizeof(float) && base < lo + bytes)) return -1;
    g_native_contexts[index] = context;
    g_native_context_sizes[index] = bytes;
    for (int i = 0; i < {count}; ++i) if (!g_native_contexts[i]) return 0;
    g_native_contexts_ready = 1;
    return {count};
}}
'''.strip().splitlines()


def _declared_training_call(op, kernel, args, pools, tensors, tensor_numel, variables, *, fixed_batch=False, native_contexts=None):
    """Resolve a bounded map ABI without legacy pointer/scalar guessing.

    Opt-in for fixed-capacity training graphs. FP32 buffers, typed BF16 saved
    auxiliaries, INT32 metadata and literal scalar bindings are supported here. Checked providers must explicitly declare
    zero-success status; the generated step stops before optimizer execution.
    """
    phase = "backward" if str(op.get("phase", "")).startswith("backward") else "training"
    if kernel.get("modes", {}).get(phase) is not True:
        raise ValueError("map call does not support phase " + phase)
    declaration = kernel.get("impl", {}).get("c_declaration", "")
    return_status = kernel.get("training_contract", {}).get("return_status")
    if declaration.strip().startswith("int "):
        if return_status != "zero_success":
            raise ValueError("training int ABI requires zero_success status")
    elif not declaration.strip().startswith("void ") or return_status is not None:
        raise ValueError("unsupported training map return contract")
    abi = kernel.get("call_abi", {})
    params = abi.get("params", [])
    if abi.get("version") != 1 or [p.get("name") for p in params] != [n for _, n in args]:
        raise ValueError("training map ABI does not match declaration")
    if kernel.get("training_contract", {}).get("batch_policy") == "fixed" and not fixed_batch:
        raise ValueError("provider requires a declared fixed training batch")
    constants = op.get("params", {}).get("call_constants", {})
    scalars, pointers, expressions = {}, {}, []
    for (ctype, name), binding in zip(args, params):
        source = binding.get("source", "")
        category, _, key = source.partition(":")
        if category == "dim":
            # Use the circuit's bounded dimensions for a shared inference ABI.
            key = kernel.get("training_contract", {}).get("dimension_bindings", {}).get(key)
            if key != name:
                raise ValueError("missing training dimension binding: " + source)
            category = "runtime"
        if category == "weight" and binding.get("ports") == ["weight:" + name]:
            # Inference may use a model-wide weight name. Training owns the local port.
            key = name
        if category == "entry":
            binding_type = (native_contexts or {}).get(key)
            if (binding.get("cast") or binding_type is None
                    or ctype.replace(" ", "") != binding_type[0]):
                raise ValueError("undeclared or incompatible borrowed training context")
            expressions.append(binding_type[1])
            continue
        if source == "null":
            if ctype.replace(" ", "") != "constfloat*":
                raise ValueError("training null binding must be a read-only float pointer")
            expressions.append("NULL")
            continue
        if "*" in ctype:
            compact_type = ctype.replace(" ", "")
            expected_dtype = {"float*": "fp32", "constfloat*": "fp32", "constint32_t*": "i32", "int32_t*": "i32", "constuint16_t*": "bf16", "uint16_t*": "bf16"}.get(compact_type)
            if expected_dtype is None:
                raise ValueError("training map supports FP32, declared BF16 auxiliaries and nondifferentiable INT32 pointers")
            tid = pools.get(category, {}).get(key)
            if expected_dtype == "i32" and tensors.get(tid, {}).get("requires_grad") is not False:
                raise ValueError("integer training metadata must explicitly disable gradients")
            if not tid or tid not in variables or tensors.get(tid, {}).get("dtype") != expected_dtype:
                raise ValueError("missing or incompatible training map buffer: " + source)
            if ("const" not in ctype) != (category in ("output", "scratch")):
                raise ValueError("training map buffer access mismatch: " + source)
            pointers[name] = tid
            expressions.append(variables[tid])
        else:
            value = (constants.get(key) if category == "runtime" else
                     op.get("params", {}).get(key) if category == "param" else
                     int(key) if category == "const" and key.isdigit() else None)
            if ctype in ("int", "size_t"):
                bound = 2147483647 if ctype == "int" else (2**64 - 1) // 4
                if type(value) is not int or not (0 if category == "const" else 1) <= value <= bound:
                    raise ValueError("invalid bounded integer for " + name)
                expressions.append(str(value))
            elif ctype == "float":
                if type(value) not in (int, float) or not math.isfinite(value) or not 1.40129846e-45 <= value <= 3.4028234e38:
                    raise ValueError("invalid positive FP32 scalar for " + name)
                expressions.append("%.9ef" % value)
            else:
                raise ValueError("unsupported training map scalar: " + ctype)
            scalars[name] = value
    contract = kernel.get("training_contract", {})
    if contract.get("version") != 1 or contract.get("layout") != "contiguous":
        raise ValueError("unsupported training map buffer contract")
    for name, limits in contract.get("scalar_bounds", {}).items():
        value = scalars.get(name)
        if value is None or not limits["min"] <= value <= limits["max"]:
            raise ValueError("training map scalar outside provider bounds: " + name)
    for pair in contract.get("scalar_equalities", []):
        if (not isinstance(pair, list) or len(pair) != 2
                or any(not isinstance(k, str) or k not in scalars for k in pair)
                or scalars[pair[0]] != scalars[pair[1]]):
            raise ValueError("training map scalar equality violated")
    spans = contract.get("buffer_spans", [])
    if {span.get("pointer") for span in spans} != set(pointers) or len(spans) != len(pointers):
        raise ValueError("training map must bound every pointer exactly once")
    def extent(value):
        if isinstance(value, list) and value:
            result = math.prod(extent(term) for term in value)
        else:
            result = scalars.get(value) if isinstance(value, str) else value
        if type(result) is not int or result <= 0:
            raise ValueError("invalid map span extent")
        return result
    for span in spans:
        tid = pointers[span["pointer"]]
        rows, width = extent(span["rows"]), extent(span["width"])
        if "stride" in span and extent(span["stride"]) != width:
            raise ValueError("training map stride must match contiguous row width: " + tid)
        if rows * width > min(tensor_numel[tid], 2147483647):
            raise ValueError("training map buffer capacity exceeded: " + tid)
        if "elements" in span:
            capacity = extent(span["elements"])
            if not rows * width <= capacity <= tensor_numel[tid]:
                raise ValueError("training map advertised capacity invalid: " + tid)
        shape = tensors[tid].get("shape")
        if "exact_shape" in span:
            required = [extent(dim) for dim in span["exact_shape"]]
            if shape != required or math.prod(required) != rows * width:
                raise ValueError("training map requires exact tensor shape: " + tid)
        flatten = span.get("flatten", False)
        if type(flatten) is not bool:
            raise ValueError("training map flatten must be boolean")
        flat_shape = (isinstance(shape, list) and bool(shape)
                      and all(type(x) is int and x > 0 for x in shape)
                      and math.prod(shape) == rows * width)
        if shape not in ([rows, width], [rows * width]) and not (flatten and flat_shape):
            raise ValueError("training map requires contiguous declared shape: " + tid)
    writable = [pointers[n] for (t, n) in args if "*" in t and "const" not in t]
    readable = {pointers[name] for ctype, name in args if "const" in ctype and "*" in ctype and name in pointers}
    if len(writable) != len(set(writable)) or set(writable) & readable:
        raise ValueError("training map writable buffers must not alias")
    return expressions


def _validate_training_storage(ir2, tensors, manifest=None):
    """Reject storage the generated trainer cannot represent before emitting C.

    Master weights, snapshots, gradients and optimizer state remain FP32.
    BF16 is admitted only for explicitly produced, nonpersistent map-owned
    auxiliaries. It is never hydrated as a weight or silently optimized.
    """
    def canonical(dtype, where):
        if not isinstance(dtype, str):
            raise ValueError("invalid generated-training storage dtype at " + where)
        value = dtype.lower()
        if value in ("fp32", "f32"):
            return "fp32"
        if value == "bf16":
            return "bf16"
        if _dtype_is_i32(value):
            return "i32"
        raise ValueError("unsupported generated-training storage dtype %r at %s; "
                         "runtime supports FP32 tensors, typed BF16 auxiliaries and INT32 metadata only" % (dtype, where))

    for label, config in (("IR config", ir2.get("config") or {}), ("manifest config", (manifest or {}).get("config") or {})):
        if "dtype" in config and config["dtype"] not in ("fp32", "f32", "float32"):
            raise ValueError("unsupported generated-training storage dtype in " + label)
    for tid, meta in tensors.items():
        dtype = canonical(meta.get("dtype", "fp32"), tid)
        if dtype == "bf16" and (not tid.startswith("aux.") or meta.get("kind") != "aux"
                                or meta.get("requires_grad") is not False
                                or meta.get("persistent") is not False):
            raise ValueError("unsupported generated-training storage dtype: BF16 requires nonpersistent nondifferentiable aux storage")
        if dtype == "i32" and (tid.startswith(("weight.", "grad.", "tmp.grad."))
                               or meta.get("kind") == "weight"
                               or "grad" in str(meta.get("kind", ""))
                               or meta.get("requires_grad") is True):
            raise ValueError("integer training metadata cannot be a weight or gradient: " + tid)
    ops = list(ir2.get("forward", [])) + list(ir2.get("backward", []))
    op_by_id = {int(op["op_id"]): op for op in ops if "op_id" in op}
    bf16_ids = {tid for tid, m in tensors.items() if m.get("dtype") == "bf16"}
    produced = set()
    for op in ops:
        df = op.get("dataflow", {})
        for direction in ("inputs", "outputs"):
            for ref in df.get(direction, {}).values():
                tid = _resolve_ref_tensor(ref, op_by_id) if isinstance(ref, dict) else None
                if tid in bf16_ids:
                    if op.get("map_call") is not True:
                        raise ValueError("BF16 auxiliary requires a typed map call: " + tid)
                    if direction == "outputs":
                        if tid in produced or str(op.get("phase", "")).startswith("backward"):
                            raise ValueError("BF16 auxiliary requires one forward producer: " + tid)
                        produced.add(tid)
                    elif tid not in produced:
                        raise ValueError("BF16 auxiliary read before forward production: " + tid)
        pools = (df.get("inputs", {}), df.get("outputs", {}),
                 op.get("weights", {}), op.get("save_for_backward", {}))
        for pool in pools:
            if not isinstance(pool, dict):
                continue
            for ref in pool.values():
                if not isinstance(ref, dict) or "dtype" not in ref:
                    continue
                tid = _resolve_ref_tensor(ref, op_by_id) or ("weight." + ref["name"] if isinstance(ref.get("name"), str) else "unresolved")
                dtype = canonical(ref["dtype"], "op %s reference %s" % (op.get("op_id"), tid))
                if dtype == "bf16" and tid not in bf16_ids:
                    raise ValueError("unsupported generated-training storage dtype in reference: " + tid)
                if tid in tensors and dtype != canonical(tensors[tid].get("dtype", "fp32"), tid):
                    raise ValueError("conflicting generated-training storage dtype: " + tid)

    if bf16_ids - produced:
        raise ValueError("BF16 auxiliary has no forward producer")

def generate_c(ir2: Dict[str, Any], registry: Dict[str, Any], manifest: Optional[Dict[str, Any]] = None, layout: Optional[Dict[str, Any]] = None, exec_plan: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
    identity = {"evaluation_contract": "forward_and_single_declared_loss_seed_v1", "ir2": ir2, "manifest": manifest or {}, "layout": layout or {}, "exec_plan": exec_plan or {}}
    muon_names = (ir2.get("config") or {}).get("muon_parameters", [])
    if (not isinstance(muon_names, list) or any(not isinstance(n, str) or not n for n in muon_names)
            or len(set(muon_names)) != len(muon_names)):
        raise ValueError("muon_parameters must be a unique list of parameter names")
    declared_ids = {"muon_prepare_f32"} if muon_names else set()
    for op in list(ir2.get("forward", [])) + list(ir2.get("backward", [])):
        if "map_call" in op and type(op["map_call"]) is not bool:
            raise ValueError("map_call must be boolean")
        if op.get("map_call"):
            declared_ids.add(op.get("kernel_id"))
    if declared_ids:
        maps = _kernel_registry_map(registry)
        if any(kid not in maps for kid in declared_ids):
            raise ValueError("training map call has no registered provider")
        identity["training_map_contracts"] = {kid: maps[kid] for kid in sorted(declared_ids)}
    runtime_contract_sha256 = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cfg = dict(ir2.get("config") or {})
    native_context_specs, native_context_bindings = _training_native_contexts(cfg)
    if cfg.get("train_batch_policy") not in (None, "fixed"):
        raise ValueError("unsupported training batch policy")
    bridge_lowering = str(ir2.get("bridge_lowering", "legacy") or "legacy").strip().lower()
    bindings_doc = _load_json(DEFAULT_BINDINGS) if DEFAULT_BINDINGS.exists() else {}
    kernel_bindings = dict(bindings_doc.get("bindings") or {})
    qk_eps = {}
    for kid in ("qk_norm_forward", "qk_norm_backward_f32"):
        if any(op.get("kernel_id") == kid for op in list(ir2.get("forward", [])) + list(ir2.get("backward", []))):
            params = kernel_bindings.get(kid, {}).get("params", [])
            sources = [p.get("source") for p in params if p.get("name") == "eps"]
            if len(sources) != 1:
                raise ValueError("Q/K normalization requires one declared epsilon binding")
            expression = _scalar_expr_from_binding_source("float", sources[0], cfg)
            if expression is None:
                raise ValueError("unsupported Q/K normalization epsilon binding")
            qk_eps[kid] = expression
    tensors = _collect_tensors(ir2)
    _validate_training_storage(ir2, tensors, manifest)
    tensor_numel, missing_numel = _tensor_numel_map(tensors)
    if missing_numel:
        raise RuntimeError(
            "IR2 tensor layout missing numel metadata for %d tensor(s): %s" % (
                len(missing_numel), ", ".join(missing_numel[:16])
            )
        )

    kernel_map = _kernel_registry_map(registry)
    forward_ops = sorted(list(ir2.get("forward") or []), key=lambda o: int(o.get("op_id", 0)))
    backward_ops = sorted(list(ir2.get("backward") or []), key=lambda o: int(o.get("op_id", 0)))
    all_ops = forward_ops + backward_ops
    used_native_contexts = set()
    for operation in all_ops:
        provider = kernel_map.get(operation.get("kernel_id"), {})
        for binding in provider.get("call_abi", {}).get("params", []):
            source = binding.get("source", "")
            if operation.get("map_call") and source.startswith("entry:"):
                if str(operation.get("phase", "")).startswith("backward"):
                    raise ValueError("borrowed native context is forward-only")
                used_native_contexts.add(source.partition(":")[2])
    if used_native_contexts != set(native_context_bindings):
        raise ValueError("native context declarations must match consumed entry arguments")
    op_by_id = {int(op["op_id"]): op for op in all_ops if isinstance(op, dict) and "op_id" in op}
    if exec_plan is not None:
        validate_plan(ir2, exec_plan)
    gradient_edges = []
    # Pooling can supply integer spans alongside the decoder's implicit CE.
    # Only recognize that exact seed and its non-map logits producer.
    seeds = [op for op in backward_ops if op.get("role") == "loss_seed"]
    seed = seeds[0] if len(seeds) == 1 else {}
    decoder_seed = (
        seed.get("op") == "loss_backward"
        and seed.get("kernel_id") == "softmax_cross_entropy_loss"
        and not seed.get("map_call") and seed is backward_ops[0]
        and any(op.get("op") == "logits" and not op.get("map_call")
                and op.get("op_id") == seed.get("forward_ref") for op in forward_ops)
    )
    if (("training_integer_inputs" in cfg and not decoder_seed)
            or any(op.get("map_call") for op in seeds)):
        gradient_edges = validate_circuit_stitch(
            forward_ops, backward_ops, ir2["tensors"], _kernel_registry_map(registry))
    exec_plan_info = _load_train_exec_plan(exec_plan)
    exec_plan_by_op = exec_plan_info["by_op_id"]
    # RoPE forward kernels expect precomputed cos/sin caches. If present in IR,
    # ck_train_init must seed deterministic caches before the first forward call.
    has_rope_forward_qk = any(_is_rope_forward_qk_kernel(op.get("kernel_id", "")) for op in forward_ops)

    tvars_f32: Dict[str, str] = {}
    tvars_i32: Dict[str, str] = {}
    tvars_bf16: Dict[str, str] = {}
    for tid, meta in sorted(tensors.items(), key=lambda x: x[0]):
        ident = _c_ident(tid, prefix="t_")
        dtype = str((meta or {}).get("dtype", "fp32"))
        if _dtype_is_i32(dtype):
            tvars_i32[tid] = ident
        elif dtype == "bf16":
            tvars_bf16[tid] = ident
        else:
            tvars_f32[tid] = ident

    integer_input_order = cfg.get("training_integer_inputs", [])
    if (not isinstance(integer_input_order, list)
            or any(not isinstance(tid, str) for tid in integer_input_order)
            or len(set(integer_input_order)) != len(integer_input_order)):
        raise ValueError("training_integer_inputs must be a unique ordered tensor list")
    if integer_input_order and cfg.get("train_batch_policy") != "fixed":
        raise ValueError("integer training inputs require a fixed batch")
    integer_inputs = []
    integer_offset = 0
    for tid in integer_input_order:
        meta = tensors.get(tid, {})
        if (tid not in tvars_i32 or meta.get("kind") != "input"
                or meta.get("requires_grad") is not False or meta.get("persistent", False)
                or tid in ("input.token_ids", "input.targets")):
            raise ValueError("invalid nondifferentiable integer training input: " + tid)
        n = tensor_numel[tid]
        if type(n) is not int or n <= 0 or integer_offset + n > 2147483647:
            raise ValueError("integer training input capacity exceeded")
        integer_inputs.append(dict(tensor=tid, offset=integer_offset, count=n, dtype="i32"))
        integer_offset += n
    integer_constants = cfg.get("training_integer_constants", {})
    if not isinstance(integer_constants, dict):
        raise ValueError("training_integer_constants must be an explicit tensor/value mapping")
    for tid, values in integer_constants.items():
        meta = tensors.get(tid, {})
        if (tid not in tvars_i32 or meta.get("kind") != "aux"
                or meta.get("requires_grad") is not False or meta.get("persistent") is not True
                or tid in integer_input_order or not isinstance(values, list)
                or len(values) != tensor_numel[tid] or not values
                or any(type(v) is not int or not -2147483648 <= v <= 2147483647 for v in values)):
            raise ValueError("invalid compiler-owned integer training constant: " + str(tid))
    for operation in all_ops:
        for ref in operation.get("dataflow", {}).get("outputs", {}).values():
            if ref.get("tensor") in integer_constants:
                raise ValueError("training operation attempts to write an immutable integer constant")

    # Integer operands used by declared map calls must be explicitly bound. They
    # must never silently read an uninitialized static buffer or token-ID alias.
    initialized_i32 = set(integer_input_order) | set(integer_constants)
    for op in all_ops:
        if op.get("map_call"):
            for ref in op.get("dataflow", {}).get("inputs", {}).values():
                tid = ref.get("tensor")
                if tid in tvars_i32 and tid not in initialized_i32:
                    raise ValueError("unbound integer training map input: " + tid)
            for ref in op.get("dataflow", {}).get("outputs", {}).values():
                tid = ref.get("tensor")
                if tid in tvars_i32:
                    meta = tensors[tid]
                    if (tid in initialized_i32 or meta.get("requires_grad") is not False
                            or meta.get("kind") != "activation" or meta.get("persistent", False)):
                        raise ValueError("invalid generated integer training output: " + tid)
                    initialized_i32.add(tid)


    float_input_order = cfg.get("training_float_inputs", [])
    if (not isinstance(float_input_order, list)
            or any(not isinstance(tid, str) for tid in float_input_order)
            or len(set(float_input_order)) != len(float_input_order)):
        raise ValueError("training_float_inputs must be a unique ordered tensor list")
    if float_input_order and cfg.get("train_batch_policy") != "fixed":
        raise ValueError("float training inputs require a fixed batch")
    input_gradient_order = cfg.get("training_input_gradients", [])
    if (not isinstance(input_gradient_order, list)
            or any(tid not in float_input_order for tid in input_gradient_order)
            or len(set(input_gradient_order)) != len(input_gradient_order)):
        raise ValueError("invalid training input gradient declaration")
    float_inputs = []
    float_offset = 0
    produced = {ref.get("tensor") for op in forward_ops
                for ref in op.get("dataflow", {}).get("outputs", {}).values()}
    for tid in float_input_order:
        meta = tensors.get(tid, {})
        if (tid not in tvars_f32 or meta.get("dtype") != "fp32"
                or meta.get("kind") != "input"
                or meta.get("requires_grad") is not (tid in input_gradient_order)
                or meta.get("persistent", False) or tid in produced):
            raise ValueError("invalid external FP32 training input: " + tid)
        n = tensor_numel[tid]
        if type(n) is not int or n <= 0 or float_offset + n > 2147483647:
            raise ValueError("float training input capacity exceeded")
        float_inputs.append(dict(tensor=tid, offset=float_offset, count=n, shape=list(meta["shape"]), dtype="fp32"))
        float_offset += n
    input_gradients = []
    gradient_count = 0
    if input_gradient_order:
        written = {ref.get("tensor") for op in backward_ops
                   for ref in op.get("dataflow", {}).get("outputs", {}).values()}
        for tid in input_gradient_order:
            gid = "grad.act." + tid
            meta = tensors.get(gid, {})
            if (gid not in written or gid not in tvars_f32
                    or meta.get("kind") != "grad_activation" or meta.get("dtype") != "fp32"
                    or meta.get("shape") != tensors[tid]["shape"]
                    or tensor_numel[gid] != tensor_numel[tid]):
                raise ValueError("missing or invalid input gradient: " + tid)
            input_gradients.append((tvars_f32[gid], gradient_count, tensor_numel[tid]))
            gradient_count += tensor_numel[tid]
    zero_input_order = cfg.get("training_zero_inputs", [])
    if (not isinstance(zero_input_order, list)
            or any(not isinstance(tid, str) for tid in zero_input_order)
            or len(set(zero_input_order)) != len(zero_input_order)):
        raise ValueError("training_zero_inputs must be a unique ordered tensor list")
    for tid in zero_input_order:
        meta = tensors.get(tid, {})
        if (tid not in tvars_f32 or meta.get("dtype") != "fp32"
                or meta.get("kind") != "input" or meta.get("requires_grad") is not False
                or meta.get("persistent", False) or tid in produced or tid in float_input_order
                or type(tensor_numel.get(tid)) is not int or tensor_numel[tid] <= 0):
            raise ValueError("invalid zero-initialized FP32 training input: " + tid)

    # A declared FP32 input must not silently read zeroed/stale workspace.
    for tid, meta in tensors.items():
        if meta.get("kind") == "input" and meta.get("dtype", "fp32") == "fp32" and tid not in float_input_order and tid not in zero_input_order:
            raise ValueError("unbound FP32 training input: " + tid)

    # Collect declarations required by kernels in this IR.
    used_decl: Dict[str, Tuple[str, List[Tuple[str, str]], str]] = {}
    emitted_training_maps = {}
    skipped_ops: List[str] = []
    explicit_forward_bridge_plans = 0
    explicit_backward_bridge_plans = 0
    checkpoint_rematerialize_ops = 0

    def resolve_decl_for_kernel(kernel_id: str) -> Optional[Tuple[str, List[Tuple[str, str]], str]]:
        k = kernel_map.get(kernel_id) or {}
        impl = k.get("impl") or {}
        fn = impl.get("function")
        decl = impl.get("c_declaration")

        if (not fn) and kernel_id in FALLBACK_FN_BY_KERNEL_ID:
            fn = FALLBACK_FN_BY_KERNEL_ID[kernel_id]
        if (not decl) and kernel_id in FALLBACK_DECLS:
            decl = FALLBACK_DECLS[kernel_id]

        if not fn and isinstance(decl, str):
            parsed = _parse_decl(decl)
            if parsed:
                fn = parsed[0]
        if not (fn and decl):
            return None
        parsed = _parse_decl(decl)
        if not parsed:
            return None
        return (parsed[0], parsed[1], decl)

    for op in all_ops:
        kid = op.get("kernel_id")
        if not isinstance(kid, str) or not kid:
            continue
        if kid in used_decl:
            continue
        resolved = resolve_decl_for_kernel(kid)
        if resolved is not None:
            used_decl[kid] = resolved

    # Optimizer kernels are required by generated ck_train_optimizer_step
    # even when the current IR2 does not carry explicit optimizer nodes.
    for opt_kernel in (
        "adamw_update_f32",
        "gradient_accumulate_multi_f32",
        "gradient_clip_norm_f32",
        "gradient_global_norm_multi_f32",
        "adamw_clip_update_multi_f32",
    ):
        if opt_kernel not in used_decl:
            resolved = resolve_decl_for_kernel(opt_kernel)
            if resolved is not None:
                used_decl[opt_kernel] = resolved

    # Optimizer state (AdamW moments) for each grad.weight.* tensor.
    # Storage admission above rejects unsupported dtypes; never skip updates.
    opt_pairs: List[Tuple[str, str, str, str, str, int]] = []
    skipped_opt_non_fp32: List[str] = []
    grad_weight_tids = sorted([tid for tid in tensors.keys() if tid.startswith("grad.weight.")])
    for gtid in grad_weight_tids:
        wname = gtid[len("grad.weight."):]
        wtid = "weight.%s" % wname
        gvar = tvars_f32.get(gtid)
        wvar = tvars_f32.get(wtid)
        if not (gvar and wvar):
            continue
        wdtype = str((tensors.get(wtid) or {}).get("dtype", "fp32")).lower()
        if wdtype not in ("fp32", "f32"):
            raise ValueError("unsupported optimizer parameter dtype: " + wname)
        mvar = _c_ident("m." + wname, prefix="m_")
        vvar = _c_ident("v." + wname, prefix="v_")
        numel = tensor_numel.get(gtid)
        if numel is None:
            numel = tensor_numel.get(wtid)
        if not isinstance(numel, int) or numel <= 0:
            raise RuntimeError("Missing positive numel for optimizer tensor pair: %s" % wname)
        opt_pairs.append((wname, gvar, wvar, mvar, vvar, int(numel)))
    # Prepare all selected candidates before publishing any matrix. The
    # existing first-moment slot holds Muon momentum across checkpoint resume.
    muon_shapes = {}
    muon_scratch = 0
    if muon_names:
        provider = kernel_map["muon_prepare_f32"]
        resolved = resolve_decl_for_kernel("muon_prepare_f32")
        abi = provider.get("call_abi", {})
        expected = ["grad", "weight", "momentum", "scratch", "capacity", "rows", "cols", "lr", "decay"]
        sources = ["activation:grad", "activation:weight", "activation:momentum", "output:scratch"]
        sources.extend("runtime:" + name for name in expected[4:])
        if ("adamw_update_f32" not in used_decl or not resolved
                or provider.get("operation_interface") != "optimizer.muon.fp32_nesterov_095_ns5.prepare.v1"
                or abi.get("version") != 1
                or [(p["name"], p["source"]) for p in abi["params"]] != list(zip(expected, sources))
                or [arg for _, arg in resolved[1]] != expected
                or resolved[0] != "ck_muon_prepare_f32"
                or provider.get("impl", {}).get("function") != resolved[0]
                or provider.get("modes", {}).get("training") is not True
                or provider.get("variant") != "fp32_nesterov_095_ns5"):
            raise ValueError("missing Muon training contract")
        used_decl["muon_prepare_f32"] = resolved
        for name, _, _, _, _, numel in opt_pairs:
            if name not in muon_names:
                continue
            shape = tensors["weight." + name].get("shape")
            if (not isinstance(shape, list) or len(shape) != 2
                    or any(type(d) is not int or d < 2 for d in shape)
                    or math.prod(shape) != numel or tensor_numel["weight." + name] != numel):
                raise ValueError("Muon requires a contiguous matrix: " + name)
            need = 3*numel + 2*min(shape)**2
            muon_shapes[name] = (*shape, need)
            muon_scratch += need
        if set(muon_shapes) != set(muon_names):
            raise ValueError("Muon targets must be trainable parameters")
        if muon_scratch > 16 * 1024 * 1024:
            raise ValueError("Muon candidate scratch exceeds 64 MiB")
    parameter_gradient_snapshot_floats = sum(int(row[5]) for row in opt_pairs)

    # Runtime weight hydration order for ck_train_init (flattened fp32 payload).
    init_weight_specs: List[Tuple[str, str, int]] = []
    for tid in sorted(tensors.keys()):
        if not isinstance(tid, str) or (not tid.startswith("weight.")):
            continue
        var = tvars_f32.get(tid)
        if not var:
            continue
        wname = tid[len("weight."):]
        numel = tensor_numel.get(tid)
        if not isinstance(numel, int) or numel <= 0:
            raise RuntimeError("Missing positive numel for weight tensor: %s" % tid)
        init_weight_specs.append((wname, var, int(numel)))

    layout_info = _load_train_layout_offsets(layout, tensor_numel, {tid: m.get("dtype", "fp32") for tid, m in tensors.items()})
    if __package__:
        from .validate_train_memory_layout_v8 import _validate_layout
    else:
        from validate_train_memory_layout_v8 import _validate_layout
    audit = _validate_layout(layout, ir2, strict=True)
    if not audit["passed"]:
        raise RuntimeError("invalid training layout: " + "; ".join(audit["failures"] + audit["warnings"]))
    typed_vars = {**tvars_f32, **tvars_bf16}
    tensor_offsets = layout_info["tensor_offsets_floats"]
    region_offsets = layout_info["region_offsets_floats"]

    tensor_offset_macros: Dict[str, str] = {}
    for tid, var in sorted(typed_vars.items(), key=lambda x: x[1]):
        tensor_offset_macros[tid] = "OFF_%s" % var

    opt_m_offset_macros: Dict[str, str] = {}
    opt_v_offset_macros: Dict[str, str] = {}
    opt_m_offsets = layout_info["optimizer_m_offsets"]
    opt_v_offsets = layout_info["optimizer_v_offsets"]
    for wname, _gvar, _wvar, mvar, vvar, _numel in opt_pairs:
        if wname not in opt_m_offsets:
            raise RuntimeError("layout_train.json missing optimizer.m offset for %s" % wname)
        if wname not in opt_v_offsets:
            raise RuntimeError("layout_train.json missing optimizer.v offset for %s" % wname)
        opt_m_offset_macros[mvar] = "OFF_%s" % mvar
        opt_v_offset_macros[vvar] = "OFF_%s" % vvar

    # Deterministic slot registry used for runtime diagnostics/canary checks.
    # Keep ordering stable so a failing canary index maps to the same range/slot
    # across runs and can be decoded consistently in strict mode.
    slot_rows: List[Dict[str, Any]] = []
    for tid, _var in sorted(typed_vars.items(), key=lambda x: x[1]):
        wf, wb = _slot_writable_flags(tid)
        slot_rows.append({
            "name": tid,
            "offset": int(tensor_offsets[tid]),
            "numel": (int(tensor_numel[tid]) + 1) // 2 if tid in tvars_bf16 else int(tensor_numel[tid]),
            "section": _classify_slot_section(tid),
            "writable_fwd": int(wf),
            "writable_bwd": int(wb),
        })

    for wname, _gvar, _wvar, _mvar, _vvar, numel in opt_pairs:
        wf, wb = _slot_writable_flags("optimizer.m." + wname)
        slot_rows.append({
            "name": "optimizer.m." + wname,
            "offset": int(opt_m_offsets[wname]),
            "numel": int(numel),
            "section": "optimizer_m",
            "writable_fwd": int(wf),
            "writable_bwd": int(wb),
        })
        wf, wb = _slot_writable_flags("optimizer.v." + wname)
        slot_rows.append({
            "name": "optimizer.v." + wname,
            "offset": int(opt_v_offsets[wname]),
            "numel": int(numel),
            "section": "optimizer_v",
            "writable_fwd": int(wf),
            "writable_bwd": int(wb),
        })

    slot_rows = sorted(slot_rows, key=lambda r: (int(r["offset"]), str(r["name"])))
    slot_name_to_idx: Dict[str, int] = {}
    prev_end = 0
    for idx, row in enumerate(slot_rows):
        off = int(row["offset"])
        numel = int(row["numel"])
        if numel <= 0:
            raise RuntimeError("Non-positive slot numel for `%s`" % row["name"])
        if off < prev_end:
            raise RuntimeError(
                "Overlapping train layout slots: `%s` starts at %d before prior end %d"
                % (row["name"], off, prev_end)
            )
        prev_end = max(prev_end, off + numel)
        slot_name_to_idx[str(row["name"])] = idx

    if prev_end > int(layout_info["total_floats"]):
        raise RuntimeError(
            "Slot coverage exceeds layout total floats: end=%d total=%d"
            % (prev_end, int(layout_info["total_floats"]))
        )

    canary_ranges: List[Tuple[int, int, int, int]] = []
    cursor = 0
    left_idx = -1
    for idx, row in enumerate(slot_rows):
        off = int(row["offset"])
        end = off + int(row["numel"])
        if off > cursor:
            canary_ranges.append((cursor, off - cursor, left_idx, idx))
        cursor = max(cursor, end)
        left_idx = idx
    if cursor < int(layout_info["total_floats"]):
        canary_ranges.append((cursor, int(layout_info["total_floats"]) - cursor, left_idx, -1))

    weight_slot_indices = [
        idx for idx, row in enumerate(slot_rows)
        if str(row["name"]).startswith("weight.")
    ]
    weight_snapshot_floats = sum(int(slot_rows[idx]["numel"]) for idx in weight_slot_indices)
    # Strict snapshot-oracle compares only forward activation slots here.
    # Exclude saved.* and aux.* because those are kernel-internal or reporting
    # artifacts and may not map 1:1 to oracle-forward tensors.
    activation_slot_indices = [
        idx for idx, row in enumerate(slot_rows)
        if str(row.get("section", "")) in ("activations",)
    ]
    activation_snapshot_floats = sum(int(slot_rows[idx]["numel"]) for idx in activation_slot_indices)
    optimizer_state_slot_indices = [
        idx for idx, row in enumerate(slot_rows)
        if str(row.get("section", "")) in ("optimizer_m", "optimizer_v")
    ]
    optimizer_state_snapshot_floats = sum(int(slot_rows[idx]["numel"]) for idx in optimizer_state_slot_indices)
    accum_snapshot_floats = 0
    if "grads" in region_offsets:
        accum_snapshot_floats += int(region_offsets["grads"][1])
    if "grad_activations" in region_offsets:
        accum_snapshot_floats += int(region_offsets["grad_activations"][1])

    lines: List[str] = []
    ap = lines.append
    ap("/*")
    ap(" * Auto-generated by codegen_train_runtime_v8.py")
    ap(" *")
    ap(" * Compile-ready v7 training runtime skeleton.")
    ap(" * Source: IR2 backward artifact (forward + backward op chains).")
    ap(" */")
    ap("")
    ap("#include <stdint.h>")
    ap("#include <stddef.h>")
    ap("#include <string.h>")
    ap("#include <stdlib.h>")
    ap("#include <math.h>")
    ap("#include <time.h>")
    ap("#include \"ckernel_engine.h\"")
    ap("")
    ap('static const char *CK_TRAIN_RUNTIME_CONTRACT_SHA256 = "%s";' % runtime_contract_sha256)
    ap("const char *ck_train_get_runtime_contract_sha256(void) { return CK_TRAIN_RUNTIME_CONTRACT_SHA256; }")
    ap("#ifndef CK_TRAIN_BUILD_IDENTITY_SHA256")
    ap('#define CK_TRAIN_BUILD_IDENTITY_SHA256 "UNSPECIFIED"')
    ap("#endif")
    ap("static const char *CK_TRAIN_BUILD_IDENTITY = CK_TRAIN_BUILD_IDENTITY_SHA256;")
    ap("const char *ck_train_get_build_identity_sha256(void) { return CK_TRAIN_BUILD_IDENTITY; }")
    ap("")
    fixed_tokens = cfg.get("train_tokens") if cfg.get("train_batch_policy") == "fixed" else None
    if cfg.get("train_batch_policy") == "fixed" and (type(fixed_tokens) is not int or not 0 < fixed_tokens <= 2147483647):
        raise ValueError("fixed training batch requires bounded train_tokens")
    ap("#ifndef CK_NUM_TOKENS")
    ap("#define CK_NUM_TOKENS %d" % (fixed_tokens or 1))
    ap("#endif")
    if fixed_tokens is not None:
        ap("#if CK_NUM_TOKENS != %d" % fixed_tokens)
        ap('#error "CK_NUM_TOKENS disagrees with fixed graph capacity"')
        ap("#endif")
    ap("#ifndef CK_GRAD_ACCUM_STEPS")
    ap("#define CK_GRAD_ACCUM_STEPS 1")
    ap("#endif")
    ap("#if (CK_GRAD_ACCUM_STEPS < 1)")
    ap("#undef CK_GRAD_ACCUM_STEPS")
    ap("#define CK_GRAD_ACCUM_STEPS 1")
    ap("#endif")
    ap("#ifndef CK_MAX_GRAD_NORM")
    ap("#define CK_MAX_GRAD_NORM 0.0f")
    ap("#endif")
    ap("#ifndef CK_ADAMW_BETA1")
    ap("#define CK_ADAMW_BETA1 0.9f")
    ap("#endif")
    ap("#ifndef CK_ADAMW_BETA2")
    ap("#define CK_ADAMW_BETA2 0.999f")
    ap("#endif")
    ap("#ifndef CK_ADAMW_EPS")
    ap("#define CK_ADAMW_EPS 1e-8f")
    ap("#endif")
    ap("#ifndef CK_ADAMW_WEIGHT_DECAY")
    ap("#define CK_ADAMW_WEIGHT_DECAY 0.01f")
    ap("#endif")
    ap("#ifndef CK_TRAIN_USE_CE_PTREF")
    ap("#define CK_TRAIN_USE_CE_PTREF 0")
    ap("#endif")
    ap("#ifndef CK_TRAIN_DIAG_WEIGHT_SNAPSHOT")
    ap("#define CK_TRAIN_DIAG_WEIGHT_SNAPSHOT 1")
    ap("#endif")
    ap("")

    ap("/* Training GEMM wrapper (threadpool dispatch + serial fallback). */")
    ap("void gemm_blocked_serial_train_parallel_dispatch(const float *A, const float *B, const float *bias, float *C, int M, int N, int K);")
    ap("void gemm_backward_f32_train_parallel_dispatch(const float *d_output, const float *input, const float *W, float *d_input, float *d_W, float *d_b, int T, int aligned_in, int aligned_out, int num_threads);")
    ap("void gemm_backward_f32_train_parallel_dispatch_v2(const float *d_output, const float *input, const float *W, float *d_input, float *d_W, float *d_b, int T, int aligned_in, int aligned_out, int num_threads);")
    ap("/* Attention materialized-score forward used when backward needs saved attn weights. */")
    ap("void attention_forward_causal_head_major_gqa(const float *q, const float *k, const float *v, float *scores, float *output, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int aligned_context_window);")
    ap("void attention_forward_causal_head_major_gqa_exact(const float *q, const float *k, const float *v, float *scores, float *output, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int aligned_context_window);")
    ap("/* Fallback declarations for kernels with incomplete registry declarations. */")
    for kid in sorted(used_decl.keys()):
        fn, args, decl = used_decl[kid]
        ap("/* %s -> %s */" % (kid, fn))
        ap(decl if decl.endswith(";") else (decl + ";"))
    ap("")
    ap("/* CE dispatch selectable at compile time for generated runtime. */")
    ap("static inline void ck_train_ce_dispatch(const float *logits, const int32_t *targets, int tokens, int vocab_size, float *d_logits, float *loss_out) {")
    ap("#if CK_TRAIN_USE_CE_PTREF")
    ap("    softmax_cross_entropy_loss_ptref(logits, targets, tokens, vocab_size, d_logits, loss_out);")
    ap("#else")
    ap("    softmax_cross_entropy_loss(logits, targets, tokens, vocab_size, d_logits, loss_out);")
    ap("#endif")
    ap("}")
    ap("")

    ap("#define CK_TRAIN_TOTAL_FLOATS ((size_t)%d)" % int(layout_info["total_floats"]))
    ap("#define CK_CANARY_TAIL_FLOATS ((size_t)16)")
    rope_heads = int(cfg.get("num_heads", 8) or 8)
    rope_kv_heads = int(cfg.get("num_kv_heads", max(1, rope_heads // 2)) or max(1, rope_heads // 2))
    rope_head_dim = int(cfg.get("head_dim", max(1, int(cfg.get("d_model", 128) or 128) // max(1, rope_heads))) or max(1, int(cfg.get("d_model", 128) or 128) // max(1, rope_heads)))
    rope_aligned_head_dim = int(cfg.get("aligned_head_dim", rope_head_dim) or rope_head_dim)
    rope_rotary_dim = int(cfg.get("rope_rotary_dim", rope_head_dim) or rope_head_dim)
    rope_theta = float(cfg.get("rope_theta", 10000.0) or 10000.0)
    ap("#define CK_ROPE_NUM_HEADS %d" % int(rope_heads))
    ap("#define CK_ROPE_NUM_KV_HEADS %d" % int(rope_kv_heads))
    ap("#define CK_ROPE_HEAD_DIM %d" % int(rope_head_dim))
    ap("#define CK_ROPE_ALIGNED_HEAD_DIM %d" % int(rope_aligned_head_dim))
    ap("#define CK_ROPE_ROTARY_DIM %d" % int(rope_rotary_dim))
    ap("#define CK_ROPE_THETA %.6ff" % float(rope_theta))
    for tid, var in sorted(typed_vars.items(), key=lambda x: x[1]):
        ap("#define %s ((size_t)%d)" % (tensor_offset_macros[tid], int(tensor_offsets[tid])))
    for _wname, _gvar, _wvar, mvar, vvar, _numel in sorted(opt_pairs, key=lambda x: x[0]):
        ap("#define %s ((size_t)%d)" % (opt_m_offset_macros[mvar], int(opt_m_offsets[_wname])))
        ap("#define %s ((size_t)%d)" % (opt_v_offset_macros[vvar], int(opt_v_offsets[_wname])))
    ap("")

    if "grads" in region_offsets:
        goff, gsize = region_offsets["grads"]
        ap("#define CK_GRADS_OFFSET ((size_t)%d)" % int(goff))
        ap("#define CK_GRADS_SIZE   ((size_t)%d)" % int(gsize))
    else:
        ap("#define CK_GRADS_OFFSET ((size_t)0)")
        ap("#define CK_GRADS_SIZE   ((size_t)0)")
    if "grad_activations" in region_offsets:
        gaoff, gasize = region_offsets["grad_activations"]
        ap("#define CK_GRAD_ACT_OFFSET ((size_t)%d)" % int(gaoff))
        ap("#define CK_GRAD_ACT_SIZE   ((size_t)%d)" % int(gasize))
    else:
        ap("#define CK_GRAD_ACT_OFFSET ((size_t)0)")
        ap("#define CK_GRAD_ACT_SIZE   ((size_t)0)")
    ap("")
    ap("typedef struct {")
    ap("    const char *name;")
    ap("    size_t offset_floats;")
    ap("    size_t numel;")
    ap("    const char *section;")
    ap("    int writable_fwd;")
    ap("    int writable_bwd;")
    ap("} CKTensorSlot;")
    ap("typedef struct {")
    ap("    size_t start_floats;")
    ap("    size_t len_floats;")
    ap("    int left_slot_idx;")
    ap("    int right_slot_idx;")
    ap("} CKCanaryRange;")
    ap("#define CK_CANARY_VALUE_U32 0xDEADBEEF")
    ap("#ifndef CK_RUNTIME_CANARY_CHECKS")
    ap("#define CK_RUNTIME_CANARY_CHECKS 0")
    ap("#endif")
    ap("#ifndef CK_RUNTIME_BOUNDS_ASSERT")
    ap("#define CK_RUNTIME_BOUNDS_ASSERT 0")
    ap("#endif")
    ap("#ifndef CK_RUNTIME_FAULT_INJECT")
    ap("#define CK_RUNTIME_FAULT_INJECT 0")
    ap("#endif")
    ap("#ifndef CK_FAULT_INJECT_OP_ID")
    ap("#define CK_FAULT_INJECT_OP_ID (-1)")
    ap("#endif")
    ap("#ifndef CK_ABLATE_QK_NORM_BACKWARD")
    ap("#define CK_ABLATE_QK_NORM_BACKWARD 0")
    ap("#endif")
    ap("#ifndef CK_ABLATE_ROPE_BACKWARD_QK")
    ap("#define CK_ABLATE_ROPE_BACKWARD_QK 0")
    ap("#endif")
    ap("#ifndef CK_ABLATE_ATTENTION_BACKWARD")
    ap("#define CK_ABLATE_ATTENTION_BACKWARD 0")
    ap("#endif")
    ap("#ifndef CK_ABLATE_GEMM_BACKWARD_BIAS")
    ap("#define CK_ABLATE_GEMM_BACKWARD_BIAS 0")
    ap("#endif")
    ap("#define CK_TENSOR_SLOT_COUNT %d" % len(slot_rows))
    ap("static const CKTensorSlot g_tensor_slots[CK_TENSOR_SLOT_COUNT] = {")
    for row in slot_rows:
        ap('    {"%s", (size_t)%d, (size_t)%d, "%s", %d, %d},' % (
            str(row["name"]), int(row["offset"]), int(row["numel"]), str(row["section"]), int(row["writable_fwd"]), int(row["writable_bwd"])
        ))
    ap("};")
    ap("#define CK_CANARY_RANGE_COUNT %d" % len(canary_ranges))
    ap("static const CKCanaryRange g_canary_ranges[CK_CANARY_RANGE_COUNT > 0 ? CK_CANARY_RANGE_COUNT : 1] = {")
    if canary_ranges:
        for start, length, left, right in canary_ranges:
            ap("    {(size_t)%d, (size_t)%d, %d, %d}," % (int(start), int(length), int(left), int(right)))
    else:
        ap("    {(size_t)0, (size_t)0, -1, -1},")
    ap("};")
    ap("#define CK_WEIGHT_SLOT_COUNT %d" % len(weight_slot_indices))
    ap("static const int g_weight_slot_indices[CK_WEIGHT_SLOT_COUNT > 0 ? CK_WEIGHT_SLOT_COUNT : 1] = {")
    if weight_slot_indices:
        for idx in weight_slot_indices:
            ap("    %d," % int(idx))
    else:
        ap("    -1,")
    ap("};")
    ap("#define CK_WEIGHT_SNAPSHOT_FLOATS ((size_t)%d)" % int(weight_snapshot_floats))
    ap("#define CK_ACTIVATION_SLOT_COUNT %d" % len(activation_slot_indices))
    ap("static const int g_activation_slot_indices[CK_ACTIVATION_SLOT_COUNT > 0 ? CK_ACTIVATION_SLOT_COUNT : 1] = {")
    if activation_slot_indices:
        for idx in activation_slot_indices:
            ap("    %d," % int(idx))
    else:
        ap("    -1,")
    ap("};")
    ap("#define CK_ACTIVATION_SNAPSHOT_FLOATS ((size_t)%d)" % int(activation_snapshot_floats))
    ap("#define CK_OPTIMIZER_STATE_SLOT_COUNT %d" % len(optimizer_state_slot_indices))
    ap("static const int g_optimizer_state_slot_indices[CK_OPTIMIZER_STATE_SLOT_COUNT > 0 ? CK_OPTIMIZER_STATE_SLOT_COUNT : 1] = {")
    if optimizer_state_slot_indices:
        for idx in optimizer_state_slot_indices:
            ap("    %d," % int(idx))
    else:
        ap("    -1,")
    ap("};")
    ap("#define CK_OPTIMIZER_STATE_SNAPSHOT_FLOATS ((size_t)%d)" % int(optimizer_state_snapshot_floats))
    ap("#define CK_ACCUM_SNAPSHOT_FLOATS ((size_t)(CK_GRADS_SIZE + CK_GRAD_ACT_SIZE))")
    ap("")

    ap("static float *g_memory = NULL;")
    ap("static size_t g_memory_floats = 0;")
    ap("""#ifdef CK_TRAIN_XRAY
typedef void (*CKTrainObserver)(int, int, const float *, size_t);
static CKTrainObserver g_observer = NULL;
void ck_train_set_observer(CKTrainObserver fn) { g_observer = fn; }
#define CK_OBSERVE(phase, id) do { if (g_observer) g_observer(phase, id, g_memory, CK_TRAIN_TOTAL_FLOATS); } while (0)
#else
#define CK_OBSERVE(phase, id) ((void)0)
#endif""")
    if float_inputs:
        ap("static int g_float_inputs_ready = 0;")
        if input_gradients:
            ap("static int g_input_gradients_ready = 0;")
        ap("static int g_float_forward_ready = 0;")
    ap("static float g_dummy_f32[1];")
    ap("static int32_t g_dummy_i32[(CK_NUM_TOKENS > 0 ? CK_NUM_TOKENS : 1)];")
    ap("static float g_loss_scalar[1];")
    ap("static float g_rope_cos_cache[((CK_NUM_TOKENS > 0 ? CK_NUM_TOKENS : 1) * ((CK_ROPE_ROTARY_DIM / 2) > 0 ? (CK_ROPE_ROTARY_DIM / 2) : 1))];")
    ap("static float g_rope_sin_cache[((CK_NUM_TOKENS > 0 ? CK_NUM_TOKENS : 1) * ((CK_ROPE_ROTARY_DIM / 2) > 0 ? (CK_ROPE_ROTARY_DIM / 2) : 1))];")
    ap("")

    for tid, var in sorted(tvars_f32.items(), key=lambda x: x[1]):
        ap("static float *%s; /* %s */" % (var, tid))
    for tid, var in sorted(tvars_bf16.items(), key=lambda x: x[1]):
        ap("static uint16_t *%s; /* %s: BF16 saved operands */" % (var, tid))
    for tid, var in sorted(tvars_i32.items(), key=lambda x: x[1]):
        if tid in integer_constants:
            values = ", ".join(str(v) for v in integer_constants[tid])
            ap("static const int32_t %s[%d] = {%s}; /* %s */" % (var, int(tensor_numel[tid]), values, tid))
        else:
            ap("static int32_t %s[%d]; /* %s */" % (var, int(tensor_numel[tid]), tid))
    ap("")

    if opt_pairs:
        ap("/* Optimizer state (AdamW moments) */")
        seen_m = set()
        seen_v = set()
        for _wname, _gvar, _wvar, mvar, vvar, _numel in opt_pairs:
            if mvar not in seen_m:
                ap("static float *%s;" % mvar)
                seen_m.add(mvar)
            if vvar not in seen_v:
                ap("static float *%s;" % vvar)
                seen_v.add(vvar)
    ap("static int g_opt_step = 0;")
    if native_context_specs:
        for line in _training_native_context_source(len(native_context_specs)):
            ap(line)
    ap("static int g_accum_step = 0;")
    ap("static int64_t g_accum_tokens = 0;")
    ap("static int g_active_tokens = CK_NUM_TOKENS;")
    ap("static int g_profile_steps = 0;")
    ap("static int g_profile_optimizer_steps = 0;")
    ap("static double g_last_step_ms = 0.0;")
    ap("static double g_last_fwd_ms = 0.0;")
    ap("static double g_last_bwd_ms = 0.0;")
    ap("static double g_last_opt_ms = 0.0;")
    ap("static int g_last_fwd_calls = 0;")
    ap("static int g_last_bwd_calls = 0;")
    ap("static int g_last_opt_calls = 0;")
    ap("static int g_last_opt_applied = 0;")
    ap("static float g_last_grad_norm = 0.0f;")
    ap("static double g_total_step_ms = 0.0;")
    ap("static double g_total_fwd_ms = 0.0;")
    ap("static double g_total_bwd_ms = 0.0;")
    ap("static double g_total_opt_ms = 0.0;")
    ap("")
    ap("static inline double ck_now_ms(void) {")
    ap("#if defined(TIME_UTC)")
    ap("    struct timespec ts;")
    ap("    if (timespec_get(&ts, TIME_UTC) == TIME_UTC) {")
    ap("        return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1000000.0;")
    ap("    }")
    ap("#endif")
    ap("    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;")
    ap("}")
    ap("")
    ap("static float ck_train_compute_global_grad_norm(void) {")
    if not opt_pairs:
        ap("    return 0.0f;")
    else:
        ap("    /*")
        ap("     * Global grad norm (L2 over all grad.weight.* tensors).")
        ap("     * This is telemetry for operator visibility; keep it on the shared")
        ap("     * vectorized/threadpool optimizer helper instead of emitting scalar")
        ap("     * per-tensor loops into every generated runtime.")
        ap("     */")
        ap("    const float *grads[%d] = {" % len(opt_pairs))
        for _wname, gvar, _wvar, _mvar, _vvar, numel in sorted(opt_pairs, key=lambda x: x[0]):
            ap("        %s," % gvar)
        ap("    };")
        ap("    const size_t numels[%d] = {" % len(opt_pairs))
        for _wname, _gvar, _wvar, _mvar, _vvar, numel in sorted(opt_pairs, key=lambda x: x[0]):
            ap("        (size_t)%d," % int(numel))
        ap("    };")
        ap("    return gradient_global_norm_multi_f32(grads, numels, %d);" % len(opt_pairs))
    ap("}")
    ap("")

    if init_weight_specs:
        ap("/* Runtime init hydration order (flattened fp32 payload) */")
        ap("#define CK_INIT_WEIGHT_COUNT %d" % len(init_weight_specs))
        ap("static const size_t g_init_weight_offsets[CK_INIT_WEIGHT_COUNT] = {")
        for _wname, _wvar, _numel in init_weight_specs:
            tid = "weight.%s" % _wname
            ap("    %s," % tensor_offset_macros[tid])
        ap("};")
        ap("static int g_init_weight_numel[CK_INIT_WEIGHT_COUNT] = {")
        for _wname, _wvar, _numel in init_weight_specs:
            ap("    %d," % int(_numel))
        ap("};")
        ap("static const char *g_init_weight_names[CK_INIT_WEIGHT_COUNT] = {")
        for _wname, _wvar, _numel in init_weight_specs:
            ap('    "%s",' % _wname)
        ap("};")
    else:
        ap("#define CK_INIT_WEIGHT_COUNT 0")
    ap("")

    ap("int ck_train_alloc(void) {")
    ap("    if (g_memory != NULL) return 0;")
    ap("    size_t alloc_floats = CK_TRAIN_TOTAL_FLOATS + CK_CANARY_TAIL_FLOATS;")
    ap("    g_memory = (float*)calloc(alloc_floats, sizeof(float));")
    ap("    if (g_memory == NULL) return -1;")
    ap("    g_memory_floats = alloc_floats;")
    for tid, var in sorted(tvars_f32.items(), key=lambda x: x[1]):
        ap("    %s = g_memory + %s;" % (var, tensor_offset_macros[tid]))
    for tid, var in sorted(tvars_bf16.items()):
        ap("    %s = (uint16_t *)(g_memory + %s);" % (var, tensor_offset_macros[tid]))
    for _wname, _gvar, _wvar, mvar, vvar, _numel in sorted(opt_pairs, key=lambda x: x[0]):
        ap("    %s = g_memory + %s;" % (mvar, opt_m_offset_macros[mvar]))
        ap("    %s = g_memory + %s;" % (vvar, opt_v_offset_macros[vvar]))
    ap("    return 0;")
    ap("}")
    ap("")

    ap("void ck_train_free(void) {")
    if native_context_specs:
        ap("    ck_train_clear_native_contexts();")
    if float_inputs:
        ap("    g_float_inputs_ready = 0;")
        if input_gradients:
            ap("    g_input_gradients_ready = 0;")
        ap("    g_float_forward_ready = 0;")
    ap("    if (g_memory != NULL) {")
    ap("        free(g_memory);")
    ap("        g_memory = NULL;")
    ap("    }")
    ap("    g_memory_floats = 0;")
    for _tid, var in sorted(typed_vars.items(), key=lambda x: x[1]):
        ap("    %s = NULL;" % var)
    for _wname, _gvar, _wvar, mvar, vvar, _numel in sorted(opt_pairs, key=lambda x: x[0]):
        ap("    %s = NULL;" % mvar)
        ap("    %s = NULL;" % vvar)
    ap("}")
    ap("")
    ap("int ck_train_forward_step(void);")
    ap("int ck_train_eval_step(float *loss_out);")
    ap("int ck_train_backward_step(void);")
    ap("int ck_train_backward_step_trace(int *failed_op_id, int *first_corrupt_idx);")
    ap("int ck_train_optimizer_step(float lr);")
    ap("int ck_train_flush_optimizer(float lr);")
    ap("int ck_train_get_accum_counter(void);")
    ap("int ck_train_get_accum_steps(void);")
    ap("int ck_train_set_accum_counter(int accum_step);")
    ap("int64_t ck_train_get_accum_tokens(void);")
    ap("int64_t ck_train_set_accum_tokens(int64_t accum_tokens);")
    ap("int ck_train_get_opt_step(void);")
    ap("int ck_train_set_opt_step(int opt_step);")
    ap("void ck_train_reset_profile(void);")
    ap("int ck_train_get_last_step_profile(double *step_ms, double *fwd_ms, double *bwd_ms, double *opt_ms, int *fwd_calls, int *bwd_calls, int *opt_calls, int *opt_applied);")
    ap("int ck_train_get_last_step_grad_norm(float *grad_norm);")
    ap("int ck_train_get_cumulative_profile(double *total_ms, double *fwd_ms, double *bwd_ms, double *opt_ms, int *steps, int *optimizer_steps);")
    ap("int ck_train_get_optimizer_state_snapshot_numel(void);")
    ap("int ck_train_export_optimizer_state_snapshot(float *dst, int dst_numel);")
    ap("int ck_train_import_optimizer_state_snapshot(const float *src, int src_numel);")
    ap("int ck_train_get_accum_snapshot_numel(void);")
    ap("int ck_train_export_accum_snapshot(float *dst, int dst_numel);")
    ap("int ck_train_import_accum_snapshot(const float *src, int src_numel);")
    ap("int ck_train_get_parameter_gradient_snapshot_numel(void);")
    ap("int ck_train_export_parameter_gradient_snapshot(float *dst, int dst_numel);")
    ap("int ck_train_get_loss(float *loss_out);")
    ap("int ck_train_set_batch_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens);")
    ap("int ck_train_step_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens, float *loss_out, float lr);")
    ap("")

    ap("static inline float ck_canary_value_f32(void) {")
    ap("    union { uint32_t u; float f; } v;")
    ap("    v.u = (uint32_t)CK_CANARY_VALUE_U32;")
    ap("    return v.f;")
    ap("}")
    ap("")
    ap("static int g_diag_failed_op_id = -1;")
    ap("static int g_diag_failed_canary_idx = -1;")
    ap("int ck_train_get_last_diag_failed_op(void) { return g_diag_failed_op_id; }")
    ap("int ck_train_get_last_diag_failed_canary(void) { return g_diag_failed_canary_idx; }")
    ap("")
    ap("static int ck_bounds_check_span_f32(const float *ptr, size_t need_numel) {")
    ap("    if (!CK_RUNTIME_BOUNDS_ASSERT) return 0;")
    ap("    if (g_memory == NULL || ptr == NULL) return -1;")
    ap("    if (ptr < g_memory) return -2;")
    ap("    const size_t off = (size_t)(ptr - g_memory);")
    ap("    if (off > CK_TRAIN_TOTAL_FLOATS) return -3;")
    ap("    if (need_numel > CK_TRAIN_TOTAL_FLOATS) return -4;")
    ap("    if ((off + need_numel) > CK_TRAIN_TOTAL_FLOATS) return -5;")
    ap("    return 0;")
    ap("}")
    ap("")
    ap("static int ck_train_snapshot_weights(float *dst, size_t dst_numel) {")
    ap("    if (g_memory == NULL || dst == NULL) return -1;")
    ap("    if (dst_numel < CK_WEIGHT_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_WEIGHT_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_weight_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        memcpy(dst + cursor, g_memory + s->offset_floats, s->numel * sizeof(float));")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    if init_weight_specs:
        ap("int ck_train_compare_weight(int index, const float *expected, size_t elements) {")
        ap("    if (g_memory == NULL || expected == NULL || index < 0 || index >= CK_INIT_WEIGHT_COUNT) return -1;")
        ap("    if (elements == 0 || elements != (size_t)g_init_weight_numel[index] ||")
        ap("        elements > SIZE_MAX / sizeof(float) || (uintptr_t)expected % _Alignof(float)) return -1;")
        ap("    size_t bytes = elements * sizeof(float);")
        ap("    uintptr_t address = (uintptr_t)expected;")
        ap("    uintptr_t begin = (uintptr_t)g_memory;")
        ap("    if (bytes > UINTPTR_MAX - address || CK_TRAIN_TOTAL_FLOATS > (UINTPTR_MAX - begin) / sizeof(float)) return -1;")
        ap("    uintptr_t end = begin + CK_TRAIN_TOTAL_FLOATS * sizeof(float);")
        ap("    if (address < end && begin < address + bytes) return -1;")
        ap("    return memcmp(g_memory + g_init_weight_offsets[index], expected, bytes) == 0 ? 1 : 0;")
        ap("}")
    else:
        ap("int ck_train_compare_weight(int index, const float *expected, size_t elements) { (void)index; (void)expected; (void)elements; return -1; }")
    ap("")
    ap("int ck_train_get_weight_snapshot_numel(void) {")
    ap("    return (int)CK_WEIGHT_SNAPSHOT_FLOATS;")
    ap("}")
    ap("")
    ap("int ck_train_export_weight_snapshot(float *dst, int dst_numel) {")
    ap("    if (dst_numel < 0) return -1;")
    ap("    return ck_train_snapshot_weights(dst, (size_t)dst_numel);")
    ap("}")
    ap("")
    ap("int ck_train_get_parameter_gradient_snapshot_numel(void) {")
    ap("    return %d;" % int(parameter_gradient_snapshot_floats))
    ap("}")
    ap("")
    ap("int ck_train_export_parameter_gradient_snapshot(float *dst, int dst_numel) {")
    ap("    if (g_memory == NULL || dst == NULL) return -1;")
    ap("    if (dst_numel < %d) return -2;" % int(parameter_gradient_snapshot_floats))
    ap("    size_t cursor = 0;")
    for _wname, gvar, _wvar, _mvar, _vvar, numel in sorted(opt_pairs, key=lambda x: x[0]):
        ap("    memcpy(dst + cursor, %s, (size_t)%d * sizeof(float));" % (gvar, int(numel)))
        ap("    cursor += (size_t)%d;" % int(numel))
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    if input_gradients:
        ap("int ck_train_get_input_gradient_snapshot_numel(void) { return %d; }" % gradient_count)
        ap("int ck_train_export_input_gradient_snapshot(float *dst, int dst_numel) {")
        ap("    if (g_memory == NULL || dst == NULL) return -1;")
        ap("    if (dst_numel < %d) return -2;" % gradient_count)
        ap("    uintptr_t begin = (uintptr_t)dst;")
        ap("    if (begin %% _Alignof(float) != 0 || begin > UINTPTR_MAX - (size_t)%d * sizeof(float)) return -2;" % gradient_count)
        ap("    uintptr_t end = begin + (size_t)%d * sizeof(float);" % gradient_count)
        ap("    uintptr_t arena = (uintptr_t)g_memory;")
        ap("    if (begin < arena + g_memory_floats * sizeof(float) && arena < end) return -2;")
        ap("    if (!g_input_gradients_ready) return -3;")
        for var, offset, count in input_gradients:
            ap("    memcpy(dst + %d, %s, (size_t)%d * sizeof(float));" % (offset, var, count))
        ap("    return %d;" % gradient_count)
        ap("}")
        ap("")
    ap("int ck_train_get_loss(float *loss_out) {")
    ap("    if (loss_out == NULL) return -1;")
    ap("    *loss_out = g_loss_scalar[0];")
    ap("    return 0;")
    ap("}")
    ap("")
    ap("static int ck_train_snapshot_activations(float *dst, size_t dst_numel) {")
    ap("    if (g_memory == NULL || dst == NULL) return -1;")
    ap("    if (dst_numel < CK_ACTIVATION_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_ACTIVATION_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_activation_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        memcpy(dst + cursor, g_memory + s->offset_floats, s->numel * sizeof(float));")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("int ck_train_get_activation_snapshot_numel(void) {")
    ap("    return (int)CK_ACTIVATION_SNAPSHOT_FLOATS;")
    ap("}")
    ap("")
    ap("int ck_train_export_activation_snapshot(float *dst, int dst_numel) {")
    ap("    if (dst_numel < 0) return -1;")
    ap("    return ck_train_snapshot_activations(dst, (size_t)dst_numel);")
    ap("}")
    ap("")
    ap("static int ck_train_snapshot_optimizer_state(float *dst, size_t dst_numel) {")
    ap("    if (g_memory == NULL || dst == NULL) return -1;")
    ap("    if (dst_numel < CK_OPTIMIZER_STATE_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_OPTIMIZER_STATE_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_optimizer_state_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        memcpy(dst + cursor, g_memory + s->offset_floats, s->numel * sizeof(float));")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("int ck_train_get_optimizer_state_snapshot_numel(void) {")
    ap("    return (int)CK_OPTIMIZER_STATE_SNAPSHOT_FLOATS;")
    ap("}")
    ap("")
    ap("int ck_train_export_optimizer_state_snapshot(float *dst, int dst_numel) {")
    ap("    if (dst_numel < 0) return -1;")
    ap("    return ck_train_snapshot_optimizer_state(dst, (size_t)dst_numel);")
    ap("}")
    ap("")
    ap("int ck_train_import_optimizer_state_snapshot(const float *src, int src_numel) {")
    ap("    if (g_memory == NULL || src == NULL) return -1;")
    ap("    if (src_numel < (int)CK_OPTIMIZER_STATE_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_OPTIMIZER_STATE_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_optimizer_state_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        memcpy(g_memory + s->offset_floats, src + cursor, s->numel * sizeof(float));")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("int ck_train_get_accum_snapshot_numel(void) {")
    ap("    return (int)CK_ACCUM_SNAPSHOT_FLOATS;")
    ap("}")
    ap("")
    ap("int ck_train_export_accum_snapshot(float *dst, int dst_numel) {")
    ap("    if (g_memory == NULL || dst == NULL) return -1;")
    ap("    if (dst_numel < (int)CK_ACCUM_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    if (CK_GRADS_SIZE > 0) {")
    ap("        memcpy(dst + cursor, g_memory + CK_GRADS_OFFSET, CK_GRADS_SIZE * sizeof(float));")
    ap("        cursor += CK_GRADS_SIZE;")
    ap("    }")
    ap("    if (CK_GRAD_ACT_SIZE > 0) {")
    ap("        memcpy(dst + cursor, g_memory + CK_GRAD_ACT_OFFSET, CK_GRAD_ACT_SIZE * sizeof(float));")
    ap("        cursor += CK_GRAD_ACT_SIZE;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("int ck_train_import_accum_snapshot(const float *src, int src_numel) {")
    ap("    if (g_memory == NULL || src == NULL) return -1;")
    ap("    if (src_numel < (int)CK_ACCUM_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    if (CK_GRADS_SIZE > 0) {")
    ap("        memcpy(g_memory + CK_GRADS_OFFSET, src + cursor, CK_GRADS_SIZE * sizeof(float));")
    ap("        cursor += CK_GRADS_SIZE;")
    ap("    }")
    ap("    if (CK_GRAD_ACT_SIZE > 0) {")
    ap("        memcpy(g_memory + CK_GRAD_ACT_OFFSET, src + cursor, CK_GRAD_ACT_SIZE * sizeof(float));")
    ap("        cursor += CK_GRAD_ACT_SIZE;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("int ck_train_import_weight_snapshot(const float *src, int src_numel) {")
    if native_context_specs:
        ap("    g_native_forward_ready = g_native_backward_ready = 0;")
    ap("    if (g_memory == NULL || src == NULL) return -1;")
    ap("    if (src_numel < (int)CK_WEIGHT_SNAPSHOT_FLOATS) return -2;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_WEIGHT_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_weight_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        memcpy(g_memory + s->offset_floats, src + cursor, s->numel * sizeof(float));")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return (int)cursor;")
    ap("}")
    ap("")
    ap("void ck_train_plant_canaries(void) {")
    ap("    if (g_memory == NULL) return;")
    ap("    const float cv = ck_canary_value_f32();")
    ap("    for (int i = 0; i < CK_CANARY_RANGE_COUNT; ++i) {")
    ap("        const CKCanaryRange *r = &g_canary_ranges[i];")
    ap("        for (size_t j = 0; j < r->len_floats; ++j) {")
    ap("            g_memory[r->start_floats + j] = cv;")
    ap("        }")
    ap("    }")
    ap("    for (size_t j = 0; j < CK_CANARY_TAIL_FLOATS; ++j) {")
    ap("        g_memory[CK_TRAIN_TOTAL_FLOATS + j] = cv;")
    ap("    }")
    ap("}")
    ap("")
    ap("int ck_train_check_canaries(const char *phase_name, int *first_corrupt_idx) {")
    ap("    (void)phase_name;")
    ap("    if (first_corrupt_idx != NULL) *first_corrupt_idx = -1;")
    ap("    if (g_memory == NULL) return -1;")
    ap("    const uint32_t expected = (uint32_t)CK_CANARY_VALUE_U32;")
    ap("    for (int i = 0; i < CK_CANARY_RANGE_COUNT; ++i) {")
    ap("        const CKCanaryRange *r = &g_canary_ranges[i];")
    ap("        for (size_t j = 0; j < r->len_floats; ++j) {")
    ap("            uint32_t got = 0u;")
    ap("            memcpy(&got, g_memory + r->start_floats + j, sizeof(uint32_t));")
    ap("            if (got != expected) {")
    ap("                if (first_corrupt_idx != NULL) *first_corrupt_idx = i;")
    ap("                return 1;")
    ap("            }")
    ap("        }")
    ap("    }")
    ap("    for (size_t j = 0; j < CK_CANARY_TAIL_FLOATS; ++j) {")
    ap("        uint32_t got = 0u;")
    ap("        memcpy(&got, g_memory + CK_TRAIN_TOTAL_FLOATS + j, sizeof(uint32_t));")
    ap("        if (got != expected) {")
    ap("            if (first_corrupt_idx != NULL) *first_corrupt_idx = CK_CANARY_RANGE_COUNT + (int)j;")
    ap("            return 2;")
    ap("        }")
    ap("    }")
    ap("    return 0;")
    ap("}")
    ap("")
    ap("int ck_train_check_weights_readonly(const float *weight_snapshot, int *first_corrupt_idx) {")
    ap("    if (first_corrupt_idx != NULL) *first_corrupt_idx = -1;")
    ap("    if (g_memory == NULL || weight_snapshot == NULL) return -1;")
    ap("    size_t cursor = 0;")
    ap("    for (int i = 0; i < CK_WEIGHT_SLOT_COUNT; ++i) {")
    ap("        int slot_idx = g_weight_slot_indices[i];")
    ap("        if (slot_idx < 0 || slot_idx >= CK_TENSOR_SLOT_COUNT) continue;")
    ap("        const CKTensorSlot *s = &g_tensor_slots[slot_idx];")
    ap("        const float *cur = g_memory + s->offset_floats;")
    ap("        const float *ref = weight_snapshot + cursor;")
    ap("        for (size_t j = 0; j < s->numel; ++j) {")
    ap("            if (cur[j] != ref[j]) {")
    ap("                if (first_corrupt_idx != NULL) *first_corrupt_idx = slot_idx;")
    ap("                return 1;")
    ap("            }")
    ap("        }")
    ap("        cursor += s->numel;")
    ap("    }")
    ap("    return 0;")
    ap("}")
    ap("")
    ap("/*")
    ap(" * Layout bridge helpers (token-major <-> head-major).")
    ap(" *")
    ap(" * IR tensors for q/k/v/attn are modeled token-major [T, H*Dh].")
    ap(" * Attention/RoPE kernels here consume head-major [H, T, aligned_Dh].")
    ap(" * Keep this conversion explicit in codegen to avoid silent contract drift.")
    ap(" */")
    ap("static inline void ck_reorder_token_to_head_major(const float *src, float *dst, int tokens, int heads, int head_dim, int aligned_head_dim) {")
    ap("    if (src == NULL || dst == NULL || tokens <= 0 || heads <= 0 || head_dim <= 0 || aligned_head_dim <= 0) return;")
    ap("    for (int h = 0; h < heads; ++h) {")
    ap("        for (int t = 0; t < tokens; ++t) {")
    ap("            const size_t src_base = ((size_t)t * (size_t)heads + (size_t)h) * (size_t)head_dim;")
    ap("            const size_t dst_base = ((size_t)h * (size_t)tokens + (size_t)t) * (size_t)aligned_head_dim;")
    ap("            for (int d = 0; d < head_dim; ++d) dst[dst_base + (size_t)d] = src[src_base + (size_t)d];")
    ap("            for (int d = head_dim; d < aligned_head_dim; ++d) dst[dst_base + (size_t)d] = 0.0f;")
    ap("        }")
    ap("    }")
    ap("}")
    ap("")
    ap("static inline void ck_reorder_head_to_token_major(const float *src, float *dst, int tokens, int heads, int head_dim, int aligned_head_dim) {")
    ap("    if (src == NULL || dst == NULL || tokens <= 0 || heads <= 0 || head_dim <= 0 || aligned_head_dim <= 0) return;")
    ap("    for (int t = 0; t < tokens; ++t) {")
    ap("        for (int h = 0; h < heads; ++h) {")
    ap("            const size_t src_base = ((size_t)h * (size_t)tokens + (size_t)t) * (size_t)aligned_head_dim;")
    ap("            const size_t dst_base = ((size_t)t * (size_t)heads + (size_t)h) * (size_t)head_dim;")
    ap("            for (int d = 0; d < head_dim; ++d) dst[dst_base + (size_t)d] = src[src_base + (size_t)d];")
    ap("        }")
    ap("    }")
    ap("}")
    ap("")
    ap("int ck_train_memory_diagnostic(const float *oracle_acts, const float *oracle_grads, float tolerance) {")
    ap("    (void)oracle_acts;")
    ap("    (void)oracle_grads;")
    ap("    (void)tolerance;")
    ap("    if (g_memory == NULL) return -1;")
    ap("    g_active_tokens = CK_NUM_TOKENS;")
    ap("    g_diag_failed_op_id = -1;")
    ap("    g_diag_failed_canary_idx = -1;")
    ap("    int first = -1;")
    ap("    ck_train_plant_canaries();")
    ap("    if (ck_train_check_canaries(\"after_plant\", &first) != 0) return -10 - first;")
    ap("    float *snap = NULL;")
    ap("    if (CK_TRAIN_DIAG_WEIGHT_SNAPSHOT && CK_WEIGHT_SNAPSHOT_FLOATS > 0) {")
    ap("        snap = (float*)malloc(CK_WEIGHT_SNAPSHOT_FLOATS * sizeof(float));")
    ap("        if (snap == NULL) return -2;")
    ap("        if (ck_train_snapshot_weights(snap, CK_WEIGHT_SNAPSHOT_FLOATS) < 0) { free(snap); return -3; }")
    ap("    }")
    ap("    int fwd = ck_train_forward_step();")
    ap("    if (ck_train_check_canaries(\"after_forward\", &first) != 0) { if (snap) free(snap); return -100 - first; }")
    ap("    if (snap != NULL && ck_train_check_weights_readonly(snap, &first) != 0) { free(snap); return -200 - first; }")
    ap("    int failed_op = -1;")
    ap("    int failed_canary = -1;")
    ap("    int bwd = ck_train_backward_step_trace(&failed_op, &failed_canary);")
    ap("    if (bwd < 0) {")
    ap("        g_diag_failed_op_id = failed_op;")
    ap("        g_diag_failed_canary_idx = failed_canary;")
    ap("        if (snap) free(snap);")
    ap("        return -5000;")
    ap("    }")
    ap("    if (ck_train_check_canaries(\"after_backward\", &first) != 0) { if (snap) free(snap); return -300 - first; }")
    ap("    int opt = ck_train_optimizer_step(1e-3f);")
    ap("    if (ck_train_check_canaries(\"after_optimizer\", &first) != 0) { if (snap) free(snap); return -400 - first; }")
    ap("    if (snap != NULL) free(snap);")
    ap("    return fwd + bwd + opt;")
    ap("}")
    ap("")

    token_input_i32_vars: List[str] = []
    target_input_i32_vars: List[str] = []
    for tid, var in sorted(tvars_i32.items(), key=lambda x: x[1]):
        if tid in integer_input_order or tid in integer_constants:
            continue
        lt = str(tid).lower()
        if "token" in lt and "target" not in lt:
            token_input_i32_vars.append(var)
        if "target" in lt:
            target_input_i32_vars.append(var)

    grad_vars_f32: List[str] = []
    for tid, var in sorted(tvars_f32.items(), key=lambda x: x[1]):
        if isinstance(tid, str) and tid.startswith("grad."):
            grad_vars_f32.append(var)
    ap("void ck_train_reset_buffers(void) {")
    if native_context_specs:
        ap("    ck_train_clear_native_contexts();")
    if float_inputs:
        ap("    g_float_inputs_ready = 0;")
        if input_gradients:
            ap("    g_input_gradients_ready = 0;")
        ap("    g_float_forward_ready = 0;")
    ap("    if (g_memory != NULL && g_memory_floats > 0) {")
    ap("        memset(g_memory, 0, g_memory_floats * sizeof(float));")
    ap("    }")
    for var in sorted({var for tid, var in tvars_i32.items() if tid not in integer_constants}):
        ap("    memset(%s, 0, sizeof(%s));" % (var, var))
    if opt_pairs:
        ap("    g_opt_step = 0;")
    ap("    g_accum_step = 0;")
    ap("    g_accum_tokens = 0;")
    ap("    g_active_tokens = CK_NUM_TOKENS;")
    ap("    ck_train_reset_profile();")
    ap("    g_loss_scalar[0] = 0.0f;")
    ap("}")
    ap("")
    ap("int ck_train_init(const float *bump, const int *manifest_sizes, int num_params) {")
    ap("    int alloc_rc = ck_train_alloc();")
    ap("    if (alloc_rc != 0) { return alloc_rc; }")
    ap("    ck_train_reset_buffers();")
    ap("    if (CK_INIT_WEIGHT_COUNT == 0) {")
    ap("        return 0;")
    ap("    }")
    ap("    if (bump == NULL) {")
    ap("        return -1;")
    ap("    }")
    ap("    if (num_params < CK_INIT_WEIGHT_COUNT) {")
    ap("        return -2;")
    ap("    }")
    ap("    const float *cursor = bump;")
    ap("    for (int i = 0; i < CK_INIT_WEIGHT_COUNT; ++i) {")
    ap("        int expected = g_init_weight_numel[i];")
    ap("        int src_n = expected;")
    ap("        int copy_n = expected;")
    ap("        if (manifest_sizes != NULL && manifest_sizes[i] > 0) {")
    ap("            src_n = manifest_sizes[i];")
    ap("            if (src_n < copy_n) copy_n = src_n;")
    ap("        }")
    ap("        if (copy_n > 0) {")
    ap("            memcpy(g_memory + g_init_weight_offsets[i], cursor, (size_t)copy_n * sizeof(float));")
    ap("        }")
    ap("        if (copy_n < expected) {")
    ap("            memset(g_memory + g_init_weight_offsets[i] + copy_n, 0, (size_t)(expected - copy_n) * sizeof(float));")
    ap("        }")
    ap("        cursor += (src_n > 0 ? src_n : expected);")
    ap("    }")
    if has_rope_forward_qk:
        # Do not remove: rope_forward_qk kernels read cos/sin tables directly.
        # Missing/NULL caches can silently skew intermediate activations while
        # keeping final logits deceptively close for tiny-token runs.
        ap("    if (CK_ROPE_ROTARY_DIM > 0) {")
        ap("        rope_precompute_cache_split(g_rope_cos_cache, g_rope_sin_cache, g_active_tokens, CK_ROPE_ROTARY_DIM, CK_ROPE_THETA);")
        ap("    }")
    ap("    return CK_INIT_WEIGHT_COUNT;")
    ap("}")
    ap("")
    tmp_grad_ptrs: List[Tuple[str, int, str]] = []
    for _tid, _var in sorted(tvars_f32.items(), key=lambda x: x[1]):
        _tid_s = str(_tid)
        if not (_tid_s.startswith("tmp.grad.") or _tid_s.startswith("tmp_grad.")):
            continue
        _n = int(tensor_numel.get(_tid, 0) or 0)
        if _n > 0:
            tmp_grad_ptrs.append((_var, _n, _tid_s))
    ap("void ck_zero_grad_weights(void) {")
    ap("    if (g_memory == NULL) return;")
    ap("    if (CK_GRADS_SIZE > 0) {")
    ap("        memset(g_memory + CK_GRADS_OFFSET, 0, CK_GRADS_SIZE * sizeof(float));")
    ap("    }")
    ap("}")
    ap("")
    ap("void ck_zero_grad_activations(void) {")
    if input_gradients:
        ap("    g_input_gradients_ready = 0;")
    ap("    if (g_memory == NULL) return;")
    ap("    if (CK_GRAD_ACT_SIZE > 0) {")
    ap("        memset(g_memory + CK_GRAD_ACT_OFFSET, 0, CK_GRAD_ACT_SIZE * sizeof(float));")
    ap("    }")
    ap("}")
    ap("")
    ap("void ck_zero_tmp_grads(void) {")
    ap("    if (g_memory == NULL) return;")
    for _var, _n, _tid in tmp_grad_ptrs:
        ap("    if (%s != NULL) { memset(%s, 0, (size_t)%d * sizeof(float)); } /* %s */" % (_var, _var, int(_n), _tid))
    ap("}")
    ap("")
    ap("void ck_zero_grad(void) {")
    if native_context_specs:
        ap("    g_native_backward_ready = 0;")
    ap("    ck_zero_grad_weights();")
    ap("    ck_zero_grad_activations();")
    ap("    ck_zero_tmp_grads();")
    ap("}")
    ap("")

    f32_ptr_numel: Dict[str, int] = {}
    for tid, var in tvars_f32.items():
        n = int(tensor_numel.get(tid, 0) or 0)
        if n > 0:
            f32_ptr_numel[var] = n
    for _wname, _gvar, _wvar, mvar, vvar, _numel in opt_pairs:
        n = int(_numel)
        if n > 0:
            f32_ptr_numel[mvar] = n
            f32_ptr_numel[vvar] = n

    tmp_float_pool: List[Tuple[str, str, int]] = []
    for _tid, _var in sorted(tvars_f32.items(), key=lambda x: x[1]):
        if not str(_tid).startswith("tmp."):
            continue
        _n = int(tensor_numel.get(_tid, 0) or 0)
        if _n > 0:
            tmp_float_pool.append((_tid, _var, _n))

    def _pick_tmp_scratch_var(min_numel: int, banned_vars: set[str]) -> Optional[str]:
        if min_numel <= 0:
            return None
        best: Optional[Tuple[int, str]] = None
        for _tid, _var, _n in tmp_float_pool:
            if _var in banned_vars:
                continue
            if _n < min_numel:
                continue
            cand = (_n, _var)
            if best is None or cand < best:
                best = cand
        return best[1] if best is not None else None

    def _bridge_var(tid: Any) -> str:
        return tvars_f32.get(str(tid or ""), "g_dummy_f32")

    def _bridge_numel(tid: Any) -> int:
        return int(tensor_numel.get(str(tid or ""), 0) or 0)

    def _emit_qk_norm_forward_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        comment: str,
        q_bridge: Dict[str, Any],
        k_bridge: Dict[str, Any],
        q_gamma_var: str,
        k_gamma_var: str,
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s (%s) */" % (op_id, op_name, kid, comment))
        for bridge in (q_bridge, k_bridge):
            in_var = str(bridge.get("in_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            out_var = str(bridge.get("out_var") or in_var)
            in_numel = int(bridge.get("in_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            out_numel = int(bridge.get("out_numel", 0) or 0)
            pre_group = _bridge_head_group_macro(bridge.get("pre_head_group"))
            post_group = _bridge_head_group_macro(bridge.get("post_head_group"))
            if in_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (in_var, int(in_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))
            if out_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (out_var, int(out_numel), op_id))
            ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (in_var, head_var, pre_group))
        ap("    qk_norm_forward(%s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, %s);" % (
            str(q_bridge.get("head_var") or "g_dummy_f32"),
            str(k_bridge.get("head_var") or "g_dummy_f32"),
            q_gamma_var,
            k_gamma_var,
            qk_eps["qk_norm_forward"],
        ))
        for bridge in (q_bridge, k_bridge):
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            out_var = str(bridge.get("out_var") or "g_dummy_f32")
            post_group = _bridge_head_group_macro(bridge.get("post_head_group"))
            ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (head_var, out_var, post_group))
        ap("    call_count++;")

    def _emit_rope_forward_qk_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        comment: str,
        rope_bridge_fn: str,
        q_bridge: Dict[str, Any],
        k_bridge: Dict[str, Any],
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s (%s) */" % (op_id, op_name, kid, comment))
        for bridge in (q_bridge, k_bridge):
            in_var = str(bridge.get("in_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            out_var = str(bridge.get("out_var") or in_var)
            in_numel = int(bridge.get("in_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            out_numel = int(bridge.get("out_numel", 0) or 0)
            pre_group = _bridge_head_group_macro(bridge.get("pre_head_group"))
            post_group = _bridge_head_group_macro(bridge.get("post_head_group"))
            if in_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (in_var, int(in_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))
            if out_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (out_var, int(out_numel), op_id))
            ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (in_var, head_var, pre_group))
        ap("    %s(%s, %s, g_rope_cos_cache, g_rope_sin_cache, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, 0, CK_ROPE_ROTARY_DIM);" % (
            rope_bridge_fn,
            str(q_bridge.get("head_var") or "g_dummy_f32"),
            str(k_bridge.get("head_var") or "g_dummy_f32"),
        ))
        for bridge in (q_bridge, k_bridge):
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            out_var = str(bridge.get("out_var") or "g_dummy_f32")
            post_group = _bridge_head_group_macro(bridge.get("post_head_group"))
            ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (head_var, out_var, post_group))
        ap("    call_count++;")

    def _emit_rope_backward_qk_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        comment: str,
        dq_out_bridge: Dict[str, Any],
        dk_out_bridge: Dict[str, Any],
        dq_bridge: Dict[str, Any],
        dk_bridge: Dict[str, Any],
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s (%s) */" % (op_id, op_name, kid, comment))
        for bridge in (dq_out_bridge, dk_out_bridge, dq_bridge, dk_bridge):
            token_var = str(bridge.get("token_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            token_numel = int(bridge.get("token_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            if token_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (token_var, int(token_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dq_out_bridge.get("token_var") or "g_dummy_f32"),
            str(dq_out_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dq_out_bridge.get("pre_head_group")),
        ))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dk_out_bridge.get("token_var") or "g_dummy_f32"),
            str(dk_out_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dk_out_bridge.get("pre_head_group")),
        ))
        if _is_pairwise_rope_backward_qk_kernel(kid):
            ap("    rope_backward_qk_pairwise_with_rotary_dim(%s, %s, %s, %s, g_rope_cos_cache, g_rope_sin_cache, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, 0, CK_ROPE_ROTARY_DIM);" % (
                str(dq_out_bridge.get("head_var") or "g_dummy_f32"),
                str(dk_out_bridge.get("head_var") or "g_dummy_f32"),
                str(dq_bridge.get("head_var") or "g_dummy_f32"),
                str(dk_bridge.get("head_var") or "g_dummy_f32"),
            ))
        else:
            ap("    rope_backward_qk(%s, %s, %s, %s, g_rope_cos_cache, g_rope_sin_cache, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, 0);" % (
                str(dq_out_bridge.get("head_var") or "g_dummy_f32"),
                str(dk_out_bridge.get("head_var") or "g_dummy_f32"),
                str(dq_bridge.get("head_var") or "g_dummy_f32"),
                str(dk_bridge.get("head_var") or "g_dummy_f32"),
            ))
        ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dq_bridge.get("head_var") or "g_dummy_f32"),
            str(dq_bridge.get("token_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dq_bridge.get("post_head_group")),
        ))
        ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dk_bridge.get("head_var") or "g_dummy_f32"),
            str(dk_bridge.get("token_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dk_bridge.get("post_head_group")),
        ))
        ap("#if CK_ABLATE_ROPE_BACKWARD_QK")
        ap("    /* Ablation fallback: treat RoPE backward as identity for dq/dk. */")
        dq_numel = int(dq_bridge.get("token_numel", 0) or 0)
        dk_numel = int(dk_bridge.get("token_numel", 0) or 0)
        dq_out_numel = int(dq_out_bridge.get("token_numel", 0) or 0)
        dk_out_numel = int(dk_out_bridge.get("token_numel", 0) or 0)
        dq_var = str(dq_bridge.get("token_var") or "g_dummy_f32")
        dk_var = str(dk_bridge.get("token_var") or "g_dummy_f32")
        dq_out_var = str(dq_out_bridge.get("token_var") or "g_dummy_f32")
        dk_out_var = str(dk_out_bridge.get("token_var") or "g_dummy_f32")
        if dq_numel > 0:
            cp = min(int(dq_numel), int(dq_out_numel))
            if cp > 0:
                ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (dq_var, dq_out_var, int(cp)))
            if int(dq_numel) > cp:
                ap("    memset(%s + (size_t)%d, 0, (size_t)%d * sizeof(float));" % (dq_var, int(cp), int(dq_numel - cp)))
        if dk_numel > 0:
            cp = min(int(dk_numel), int(dk_out_numel))
            if cp > 0:
                ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (dk_var, dk_out_var, int(cp)))
            if int(dk_numel) > cp:
                ap("    memset(%s + (size_t)%d, 0, (size_t)%d * sizeof(float));" % (dk_var, int(cp), int(dk_numel - cp)))
        ap("#endif")
        ap("    call_count++;")

    def _emit_qk_norm_backward_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        comment: str,
        dq_out_bridge: Dict[str, Any],
        dk_out_bridge: Dict[str, Any],
        q_in_bridge: Dict[str, Any],
        k_in_bridge: Dict[str, Any],
        dq_bridge: Dict[str, Any],
        dk_bridge: Dict[str, Any],
        q_gamma_var: str,
        k_gamma_var: str,
        dq_gamma_var: str,
        dk_gamma_var: str,
        dq_gamma_numel: int,
        dk_gamma_numel: int,
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s (%s) */" % (op_id, op_name, kid, comment))
        for bridge in (dq_out_bridge, dk_out_bridge, q_in_bridge, k_in_bridge, dq_bridge, dk_bridge):
            token_var = str(bridge.get("token_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            token_numel = int(bridge.get("token_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            if token_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (token_var, int(token_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dq_out_bridge.get("token_var") or "g_dummy_f32"),
            str(dq_out_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dq_out_bridge.get("pre_head_group")),
        ))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dk_out_bridge.get("token_var") or "g_dummy_f32"),
            str(dk_out_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dk_out_bridge.get("pre_head_group")),
        ))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(q_in_bridge.get("token_var") or "g_dummy_f32"),
            str(q_in_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(q_in_bridge.get("pre_head_group")),
        ))
        ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(k_in_bridge.get("token_var") or "g_dummy_f32"),
            str(k_in_bridge.get("head_var") or "g_dummy_f32"),
            _bridge_head_group_macro(k_in_bridge.get("pre_head_group")),
        ))
        ap("    qk_norm_backward(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, %s);" % (
            str(dq_out_bridge.get("head_var") or "g_dummy_f32"),
            str(dk_out_bridge.get("head_var") or "g_dummy_f32"),
            str(q_in_bridge.get("head_var") or "g_dummy_f32"),
            str(k_in_bridge.get("head_var") or "g_dummy_f32"),
            q_gamma_var,
            k_gamma_var,
            str(dq_bridge.get("head_var") or "g_dummy_f32"),
            str(dk_bridge.get("head_var") or "g_dummy_f32"),
            dq_gamma_var,
            dk_gamma_var,
            qk_eps["qk_norm_backward_f32"],
        ))
        ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dq_bridge.get("head_var") or "g_dummy_f32"),
            str(dq_bridge.get("token_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dq_bridge.get("post_head_group")),
        ))
        ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
            str(dk_bridge.get("head_var") or "g_dummy_f32"),
            str(dk_bridge.get("token_var") or "g_dummy_f32"),
            _bridge_head_group_macro(dk_bridge.get("post_head_group")),
        ))
        ap("#if CK_ABLATE_QK_NORM_BACKWARD")
        ap("    /* Ablation fallback: treat qk_norm backward as identity for dq/dk and zero gamma grads. */")
        dq_numel = int(dq_bridge.get("token_numel", 0) or 0)
        dk_numel = int(dk_bridge.get("token_numel", 0) or 0)
        dq_out_numel = int(dq_out_bridge.get("token_numel", 0) or 0)
        dk_out_numel = int(dk_out_bridge.get("token_numel", 0) or 0)
        dq_var = str(dq_bridge.get("token_var") or "g_dummy_f32")
        dk_var = str(dk_bridge.get("token_var") or "g_dummy_f32")
        dq_out_var = str(dq_out_bridge.get("token_var") or "g_dummy_f32")
        dk_out_var = str(dk_out_bridge.get("token_var") or "g_dummy_f32")
        if dq_numel > 0:
            cp = min(int(dq_numel), int(dq_out_numel))
            if cp > 0:
                ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (dq_var, dq_out_var, int(cp)))
            if int(dq_numel) > cp:
                ap("    memset(%s + (size_t)%d, 0, (size_t)%d * sizeof(float));" % (dq_var, int(cp), int(dq_numel - cp)))
        if dk_numel > 0:
            cp = min(int(dk_numel), int(dk_out_numel))
            if cp > 0:
                ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (dk_var, dk_out_var, int(cp)))
            if int(dk_numel) > cp:
                ap("    memset(%s + (size_t)%d, 0, (size_t)%d * sizeof(float));" % (dk_var, int(cp), int(dk_numel - cp)))
        if int(dq_gamma_numel) > 0:
            ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (dq_gamma_var, int(dq_gamma_numel)))
        if int(dk_gamma_numel) > 0:
            ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (dk_gamma_var, int(dk_gamma_numel)))
        ap("#endif")
        ap("    call_count++;")

    def _emit_attention_forward_runtime_call(
        *,
        op_id: Any,
        runtime_kid: str,
        q_head_var: str,
        k_head_var: str,
        v_head_var: str,
        out_head_var: str,
        attn_saved_var: str,
        has_attn_saved: bool,
        requires_saved_attn: bool,
        requires_zero_sliding_window: bool,
        sliding_window_expr: str,
        missing_saved_comment: str,
    ) -> None:
        if requires_saved_attn and not has_attn_saved:
            ap("    /* %s */" % missing_saved_comment)
            ap("    return -7001 - %s;" % op_id)
        elif runtime_kid == "attention_forward_causal_head_major_gqa_exact":
            if requires_zero_sliding_window:
                ap("    if ((int)(%s) > 0) return -7000 - %s;" % (sliding_window_expr, op_id))
            ap("    attention_forward_causal_head_major_gqa_exact(%s, %s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, g_active_tokens);" % (
                q_head_var,
                k_head_var,
                v_head_var,
                attn_saved_var,
                out_head_var,
            ))
        elif runtime_kid == "attention_forward_causal_head_major_gqa_flash_strided_sliding":
            ap("    attention_forward_causal_head_major_gqa_flash_strided_sliding(%s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, g_active_tokens, %s);" % (
                q_head_var,
                k_head_var,
                v_head_var,
                out_head_var,
                sliding_window_expr,
            ))
        elif runtime_kid == "attention_forward_causal_head_major_gqa_flash_strided":
            ap("    attention_forward_causal_head_major_gqa_flash_strided(%s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, g_active_tokens);" % (
                q_head_var,
                k_head_var,
                v_head_var,
                out_head_var,
            ))
        else:
            ap("    /* unsupported attention runtime kernel `%s` */" % runtime_kid)
            ap("    return -7002 - %s;" % op_id)

    def _emit_attention_forward_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        runtime_kid: str,
        comment: str,
        q_bridge: Dict[str, Any],
        k_bridge: Dict[str, Any],
        v_bridge: Dict[str, Any],
        out_bridge: Dict[str, Any],
        attn_saved_var: str,
        attn_saved_numel: int,
        requires_saved_attn: bool,
        requires_zero_sliding_window: bool,
        sliding_window_expr: str,
        missing_saved_comment: str = "attention runtime contract requires saved attn weights, but none were allocated",
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s runtime_kernel_id=%s (%s) */" % (op_id, op_name, kid, runtime_kid, comment))
        for bridge in (q_bridge, k_bridge, v_bridge):
            token_var = str(bridge.get("token_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            token_numel = int(bridge.get("token_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            if token_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (token_var, int(token_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))

        out_head_var = str(out_bridge.get("head_var") or "g_dummy_f32")
        out_token_var = str(out_bridge.get("token_var") or "g_dummy_f32")
        out_head_numel = int(out_bridge.get("head_numel", 0) or 0)
        out_token_numel = int(out_bridge.get("token_numel", 0) or 0)
        direct_head_output = bool(out_bridge.get("direct_head_output"))
        if out_head_numel > 0:
            ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (out_head_var, int(out_head_numel), op_id))
        if not direct_head_output and out_token_numel > 0:
            ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (out_token_var, int(out_token_numel), op_id))
        if requires_saved_attn and attn_saved_numel > 0:
            ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (attn_saved_var, int(attn_saved_numel), op_id))

        for bridge in (q_bridge, k_bridge, v_bridge):
            token_var = str(bridge.get("token_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            pre_head_group_expr = str(bridge.get("pre_head_group_expr") or "CK_ROPE_NUM_HEADS")
            ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
                token_var,
                head_var,
                pre_head_group_expr,
            ))

        has_attn_saved = bool(attn_saved_var and attn_saved_numel > 0)
        _emit_attention_forward_runtime_call(
            op_id=op_id,
            runtime_kid=runtime_kid,
            q_head_var=str(q_bridge.get("head_var") or "g_dummy_f32"),
            k_head_var=str(k_bridge.get("head_var") or "g_dummy_f32"),
            v_head_var=str(v_bridge.get("head_var") or "g_dummy_f32"),
            out_head_var=out_head_var,
            attn_saved_var=attn_saved_var,
            has_attn_saved=has_attn_saved,
            requires_saved_attn=requires_saved_attn,
            requires_zero_sliding_window=requires_zero_sliding_window,
            sliding_window_expr=sliding_window_expr,
            missing_saved_comment=missing_saved_comment,
        )

        if not direct_head_output:
            post_head_group_expr = str(out_bridge.get("post_head_group_expr") or "CK_ROPE_NUM_HEADS")
            ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
                out_head_var,
                out_token_var,
                post_head_group_expr,
            ))
        ap("    call_count++;")

    def _emit_attention_backward_bridge_core(
        *,
        op_id: Any,
        op_name: Any,
        kid: str,
        fn: str,
        comment: str,
        dy_bridge: Dict[str, Any],
        q_bridge: Dict[str, Any],
        k_bridge: Dict[str, Any],
        v_bridge: Dict[str, Any],
        dq_bridge: Dict[str, Any],
        dk_bridge: Dict[str, Any],
        dv_bridge: Dict[str, Any],
        attn_var: str,
        ds_var: str,
        ds_numel: int,
    ) -> None:
        ap("    /* op_id=%s op=%s kernel_id=%s (%s) */" % (op_id, op_name, kid, comment))
        for bridge in (dy_bridge, q_bridge, k_bridge, v_bridge, dq_bridge, dk_bridge, dv_bridge):
            token_var = str(bridge.get("token_var") or "g_dummy_f32")
            head_var = str(bridge.get("head_var") or "g_dummy_f32")
            token_numel = int(bridge.get("token_numel", 0) or 0)
            head_numel = int(bridge.get("head_numel", 0) or 0)
            if token_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (token_var, int(token_numel), op_id))
            if head_numel > 0:
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (head_var, int(head_numel), op_id))
        for bridge in (dy_bridge, q_bridge, k_bridge, v_bridge):
            ap("    ck_reorder_token_to_head_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
                str(bridge.get("token_var") or "g_dummy_f32"),
                str(bridge.get("head_var") or "g_dummy_f32"),
                _bridge_head_group_macro(bridge.get("pre_head_group")),
            ))
        ap("    %s(%s, %s, %s, %s, %s, %s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, g_active_tokens);" % (
            fn,
            str(dy_bridge.get("head_var") or "g_dummy_f32"),
            str(q_bridge.get("head_var") or "g_dummy_f32"),
            str(k_bridge.get("head_var") or "g_dummy_f32"),
            str(v_bridge.get("head_var") or "g_dummy_f32"),
            attn_var,
            str(dq_bridge.get("head_var") or "g_dummy_f32"),
            str(dk_bridge.get("head_var") or "g_dummy_f32"),
            str(dv_bridge.get("head_var") or "g_dummy_f32"),
            ds_var,
        ))
        for bridge in (dq_bridge, dk_bridge, dv_bridge):
            ap("    ck_reorder_head_to_token_major(%s, %s, g_active_tokens, %s, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM);" % (
                str(bridge.get("head_var") or "g_dummy_f32"),
                str(bridge.get("token_var") or "g_dummy_f32"),
                _bridge_head_group_macro(bridge.get("post_head_group")),
            ))
        ap("#if CK_ABLATE_ATTENTION_BACKWARD")
        ap("    /* Ablation fallback: bypass attention backward outputs with passthrough/zeros. */")
        dq_numel = int(dq_bridge.get("token_numel", 0) or 0)
        dk_numel = int(dk_bridge.get("token_numel", 0) or 0)
        dv_numel = int(dv_bridge.get("token_numel", 0) or 0)
        dy_numel = int(dy_bridge.get("token_numel", 0) or 0)
        dq_var = str(dq_bridge.get("token_var") or "g_dummy_f32")
        dk_var = str(dk_bridge.get("token_var") or "g_dummy_f32")
        dv_var = str(dv_bridge.get("token_var") or "g_dummy_f32")
        dy_var = str(dy_bridge.get("token_var") or "g_dummy_f32")
        if dq_numel > 0:
            cp = min(int(dq_numel), int(dy_numel))
            if cp > 0:
                ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (dq_var, dy_var, int(cp)))
            if int(dq_numel) > cp:
                ap("    memset(%s + (size_t)%d, 0, (size_t)%d * sizeof(float));" % (dq_var, int(cp), int(dq_numel - cp)))
        if dk_numel > 0:
            ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (dk_var, int(dk_numel)))
        if dv_numel > 0:
            ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (dv_var, int(dv_numel)))
        if int(ds_numel) > 0:
            ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (ds_var, int(ds_numel)))
        ap("#endif")
        ap("    call_count++;")

    def _emit_explicit_forward_bridge(op: Dict[str, Any], kid: str, io_inputs: Dict[str, str], io_outputs: Dict[str, str], io_weights: Dict[str, str]) -> bool:
        nonlocal explicit_forward_bridge_plans
        bridge_plan = op.get("bridge_plan")
        if not isinstance(bridge_plan, dict):
            return False
        if str(bridge_plan.get("mode", "")).strip().lower() != "explicit":
            return False

        op_id = op.get("op_id")
        op_name = op.get("op")

        if kid == "qk_norm_forward":
            q_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
            k_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
            q_post = _bridge_plan_entry(bridge_plan, "post", "q")
            k_post = _bridge_plan_entry(bridge_plan, "post", "k")
            if not all(isinstance(x, dict) for x in (q_pre, k_pre, q_post, k_post)):
                return False

            q_in_tid = io_inputs.get("q")
            k_in_tid = io_inputs.get("k")
            q_out_tid = io_outputs.get("q") or q_in_tid
            k_out_tid = io_outputs.get("k") or k_in_tid
            q_in_var = _bridge_var(q_in_tid)
            k_in_var = _bridge_var(k_in_tid)
            q_out_var = _bridge_var(q_out_tid)
            k_out_var = _bridge_var(k_out_tid)
            q_head_var = _bridge_var(q_pre.get("output_tensor"))
            k_head_var = _bridge_var(k_pre.get("output_tensor"))
            q_gamma_var = tvars_f32.get(io_weights.get("q_gamma", ""), "g_dummy_f32")
            k_gamma_var = tvars_f32.get(io_weights.get("k_gamma", ""), "g_dummy_f32")
            q_in_numel = _bridge_numel(q_in_tid)
            k_in_numel = _bridge_numel(k_in_tid)
            q_head_numel = _bridge_numel(q_pre.get("output_tensor"))
            k_head_numel = _bridge_numel(k_pre.get("output_tensor"))
            q_out_numel = _bridge_numel(q_out_tid)
            k_out_numel = _bridge_numel(k_out_tid)

            _emit_qk_norm_forward_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                comment="explicit bridge plan via shared qk_norm bridge",
                q_bridge={
                    "in_var": q_in_var,
                    "head_var": q_head_var,
                    "out_var": q_out_var,
                    "in_numel": q_in_numel,
                    "head_numel": q_head_numel,
                    "out_numel": q_out_numel,
                    "pre_head_group": q_pre.get("head_group"),
                    "post_head_group": q_post.get("head_group"),
                },
                k_bridge={
                    "in_var": k_in_var,
                    "head_var": k_head_var,
                    "out_var": k_out_var,
                    "in_numel": k_in_numel,
                    "head_numel": k_head_numel,
                    "out_numel": k_out_numel,
                    "pre_head_group": k_pre.get("head_group"),
                    "post_head_group": k_post.get("head_group"),
                },
                q_gamma_var=q_gamma_var,
                k_gamma_var=k_gamma_var,
            )
            explicit_forward_bridge_plans += 1
            return True

        if _is_rope_forward_qk_kernel(kid):
            q_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
            k_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
            q_post = _bridge_plan_entry(bridge_plan, "post", "q")
            k_post = _bridge_plan_entry(bridge_plan, "post", "k")
            if not all(isinstance(x, dict) for x in (q_pre, k_pre, q_post, k_post)):
                return False

            rope_bridge_fn = _rope_forward_qk_bridge_function(kid)
            q_in_tid = io_inputs.get("q")
            k_in_tid = io_inputs.get("k")
            q_out_tid = io_outputs.get("q") or q_in_tid
            k_out_tid = io_outputs.get("k") or k_in_tid
            q_in_var = _bridge_var(q_in_tid)
            k_in_var = _bridge_var(k_in_tid)
            q_out_var = _bridge_var(q_out_tid)
            k_out_var = _bridge_var(k_out_tid)
            q_head_var = _bridge_var(q_pre.get("output_tensor"))
            k_head_var = _bridge_var(k_pre.get("output_tensor"))
            q_in_numel = _bridge_numel(q_in_tid)
            k_in_numel = _bridge_numel(k_in_tid)
            q_head_numel = _bridge_numel(q_pre.get("output_tensor"))
            k_head_numel = _bridge_numel(k_pre.get("output_tensor"))
            q_out_numel = _bridge_numel(q_out_tid)
            k_out_numel = _bridge_numel(k_out_tid)

            _emit_rope_forward_qk_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                comment="explicit bridge plan via shared rope_forward_qk bridge",
                rope_bridge_fn=rope_bridge_fn,
                q_bridge={
                    "in_var": q_in_var,
                    "head_var": q_head_var,
                    "out_var": q_out_var,
                    "in_numel": q_in_numel,
                    "head_numel": q_head_numel,
                    "out_numel": q_out_numel,
                    "pre_head_group": q_pre.get("head_group"),
                    "post_head_group": q_post.get("head_group"),
                },
                k_bridge={
                    "in_var": k_in_var,
                    "head_var": k_head_var,
                    "out_var": k_out_var,
                    "in_numel": k_in_numel,
                    "head_numel": k_head_numel,
                    "out_numel": k_out_numel,
                    "pre_head_group": k_pre.get("head_group"),
                    "post_head_group": k_post.get("head_group"),
                },
            )
            explicit_forward_bridge_plans += 1
            return True

        if kid in (
            "attention_forward_causal_head_major_gqa_flash_strided",
            "attention_forward_causal_head_major_gqa_flash_strided_sliding",
        ):
            q_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
            k_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
            v_pre = _bridge_plan_entry(bridge_plan, "pre", "v")
            out_post = _bridge_plan_entry(bridge_plan, "post", "out")
            if not all(isinstance(x, dict) for x in (q_pre, k_pre, v_pre, out_post)):
                return False

            q_tid = io_inputs.get("q")
            k_tid = io_inputs.get("k")
            v_tid = io_inputs.get("v")
            y_tid = io_outputs.get("out") or io_outputs.get("output") or io_outputs.get("y")
            sfb = op.get("save_for_backward")
            attn_sfb = sfb.get("attn_weights") if isinstance(sfb, dict) else None
            attn_saved_tid = attn_sfb.get("tensor") if isinstance(attn_sfb, dict) else None
            q_var = _bridge_var(q_tid)
            k_var = _bridge_var(k_tid)
            v_var = _bridge_var(v_tid)
            y_var = _bridge_var(y_tid)
            q_head_var = _bridge_var(q_pre.get("output_tensor"))
            k_head_var = _bridge_var(k_pre.get("output_tensor"))
            v_head_var = _bridge_var(v_pre.get("output_tensor"))
            y_head_var = _bridge_var(out_post.get("input_tensor"))
            attn_saved_var = _bridge_var(attn_saved_tid)
            q_numel = _bridge_numel(q_tid)
            k_numel = _bridge_numel(k_tid)
            v_numel = _bridge_numel(v_tid)
            y_numel = _bridge_numel(y_tid)
            q_head_numel = _bridge_numel(q_pre.get("output_tensor"))
            k_head_numel = _bridge_numel(k_pre.get("output_tensor"))
            v_head_numel = _bridge_numel(v_pre.get("output_tensor"))
            y_head_numel = _bridge_numel(out_post.get("input_tensor"))
            attn_saved_numel = _bridge_numel(attn_saved_tid)
            runtime_contract = _attention_runtime_contract(op, kid)
            runtime_kid = str(runtime_contract.get("kernel_id", "") or kid)
            requires_saved_attn = bool(runtime_contract.get("materialize_saved_attn_weights"))
            requires_zero_sliding_window = bool(runtime_contract.get("requires_zero_sliding_window"))
            uses_sliding_window = bool(
                runtime_kid == "attention_forward_causal_head_major_gqa_flash_strided_sliding"
                or requires_zero_sliding_window
            )
            sliding_window_expr = _arg_scalar_expr("int", "sliding_window", cfg) if uses_sliding_window else "0"
            _emit_attention_forward_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                runtime_kid=runtime_kid,
                comment="explicit bridge plan via shared attention_forward bridge",
                q_bridge={
                    "token_var": q_var,
                    "head_var": q_head_var,
                    "token_numel": q_numel,
                    "head_numel": q_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(q_pre.get("head_group")),
                },
                k_bridge={
                    "token_var": k_var,
                    "head_var": k_head_var,
                    "token_numel": k_numel,
                    "head_numel": k_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(k_pre.get("head_group")),
                },
                v_bridge={
                    "token_var": v_var,
                    "head_var": v_head_var,
                    "token_numel": v_numel,
                    "head_numel": v_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(v_pre.get("head_group")),
                },
                out_bridge={
                    "head_var": y_head_var,
                    "head_numel": y_head_numel,
                    "token_var": y_var,
                    "token_numel": y_numel,
                    "post_head_group_expr": _bridge_head_group_macro(out_post.get("head_group")),
                },
                attn_saved_var=attn_saved_var,
                attn_saved_numel=attn_saved_numel,
                requires_saved_attn=requires_saved_attn,
                requires_zero_sliding_window=requires_zero_sliding_window,
                sliding_window_expr=sliding_window_expr,
                missing_saved_comment="explicit attention runtime contract requires saved attn weights, but none were allocated",
            )
            explicit_forward_bridge_plans += 1
            return True

        return False

    def _emit_explicit_backward_bridge(op: Dict[str, Any], kid: str, fn: str, io_inputs: Dict[str, str], io_outputs: Dict[str, str]) -> bool:
        nonlocal explicit_backward_bridge_plans
        bridge_plan = op.get("bridge_plan")
        if not isinstance(bridge_plan, dict):
            return False
        if str(bridge_plan.get("mode", "")).strip().lower() != "explicit":
            return False

        op_id = op.get("op_id")
        op_name = op.get("op")

        if kid in ("attention_backward_causal_head_major_gqa", "attention_backward_causal_head_major"):
            dy_pre = _bridge_plan_entry(bridge_plan, "pre", "dy")
            q_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
            k_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
            v_pre = _bridge_plan_entry(bridge_plan, "pre", "v")
            dq_post = _bridge_plan_entry(bridge_plan, "post", "d_q")
            dk_post = _bridge_plan_entry(bridge_plan, "post", "d_k")
            dv_post = _bridge_plan_entry(bridge_plan, "post", "d_v")
            if not all(isinstance(x, dict) for x in (dy_pre, q_pre, k_pre, v_pre, dq_post, dk_post, dv_post)):
                return False

            dy_tid = io_inputs.get("in_0")
            q_tid = io_inputs.get("in_1")
            k_tid = io_inputs.get("in_2")
            v_tid = io_inputs.get("in_3")
            attn_tid = io_inputs.get("in_4")
            dq_tid = io_outputs.get("d_q")
            dk_tid = io_outputs.get("d_k")
            dv_tid = io_outputs.get("d_v")
            ds_tid = io_outputs.get("d_scores")

            dy_var = _bridge_var(dy_tid)
            q_var = _bridge_var(q_tid)
            k_var = _bridge_var(k_tid)
            v_var = _bridge_var(v_tid)
            attn_var = _bridge_var(attn_tid)
            dq_var = _bridge_var(dq_tid)
            dk_var = _bridge_var(dk_tid)
            dv_var = _bridge_var(dv_tid)
            ds_var = _bridge_var(ds_tid)

            dy_head_var = _bridge_var(dy_pre.get("output_tensor"))
            q_head_var = _bridge_var(q_pre.get("output_tensor"))
            k_head_var = _bridge_var(k_pre.get("output_tensor"))
            v_head_var = _bridge_var(v_pre.get("output_tensor"))
            dq_head_var = _bridge_var(dq_post.get("input_tensor"))
            dk_head_var = _bridge_var(dk_post.get("input_tensor"))
            dv_head_var = _bridge_var(dv_post.get("input_tensor"))

            dy_numel = _bridge_numel(dy_tid)
            q_numel = _bridge_numel(q_tid)
            k_numel = _bridge_numel(k_tid)
            v_numel = _bridge_numel(v_tid)
            dq_numel = _bridge_numel(dq_tid)
            dk_numel = _bridge_numel(dk_tid)
            dv_numel = _bridge_numel(dv_tid)
            dy_head_numel = _bridge_numel(dy_pre.get("output_tensor"))
            q_head_numel = _bridge_numel(q_pre.get("output_tensor"))
            k_head_numel = _bridge_numel(k_pre.get("output_tensor"))
            v_head_numel = _bridge_numel(v_pre.get("output_tensor"))
            dq_head_numel = _bridge_numel(dq_post.get("input_tensor"))
            dk_head_numel = _bridge_numel(dk_post.get("input_tensor"))
            dv_head_numel = _bridge_numel(dv_post.get("input_tensor"))
            ds_numel = _bridge_numel(ds_tid)

            _emit_attention_backward_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                fn=fn,
                comment="explicit backward bridge plan via shared attention_backward bridge",
                dy_bridge={
                    "token_var": dy_var,
                    "head_var": dy_head_var,
                    "token_numel": dy_numel,
                    "head_numel": dy_head_numel,
                    "pre_head_group": dy_pre.get("head_group"),
                },
                q_bridge={
                    "token_var": q_var,
                    "head_var": q_head_var,
                    "token_numel": q_numel,
                    "head_numel": q_head_numel,
                    "pre_head_group": q_pre.get("head_group"),
                },
                k_bridge={
                    "token_var": k_var,
                    "head_var": k_head_var,
                    "token_numel": k_numel,
                    "head_numel": k_head_numel,
                    "pre_head_group": k_pre.get("head_group"),
                },
                v_bridge={
                    "token_var": v_var,
                    "head_var": v_head_var,
                    "token_numel": v_numel,
                    "head_numel": v_head_numel,
                    "pre_head_group": v_pre.get("head_group"),
                },
                dq_bridge={
                    "token_var": dq_var,
                    "head_var": dq_head_var,
                    "token_numel": dq_numel,
                    "head_numel": dq_head_numel,
                    "post_head_group": dq_post.get("head_group"),
                },
                dk_bridge={
                    "token_var": dk_var,
                    "head_var": dk_head_var,
                    "token_numel": dk_numel,
                    "head_numel": dk_head_numel,
                    "post_head_group": dk_post.get("head_group"),
                },
                dv_bridge={
                    "token_var": dv_var,
                    "head_var": dv_head_var,
                    "token_numel": dv_numel,
                    "head_numel": dv_head_numel,
                    "post_head_group": dv_post.get("head_group"),
                },
                attn_var=attn_var,
                ds_var=ds_var,
                ds_numel=ds_numel,
            )
            explicit_backward_bridge_plans += 1
            return True

        if _is_rope_backward_qk_kernel(kid):
            dq_out_pre = _bridge_plan_entry(bridge_plan, "pre", "grad_q")
            dk_out_pre = _bridge_plan_entry(bridge_plan, "pre", "grad_k")
            dq_post = _bridge_plan_entry(bridge_plan, "post", "d_q")
            dk_post = _bridge_plan_entry(bridge_plan, "post", "d_k")
            if not all(isinstance(x, dict) for x in (dq_out_pre, dk_out_pre, dq_post, dk_post)):
                return False

            dq_out_tid = io_inputs.get("in_0")
            dk_out_tid = io_inputs.get("in_1")
            dq_tid = io_outputs.get("d_q")
            dk_tid = io_outputs.get("d_k")

            dq_out_var = _bridge_var(dq_out_tid)
            dk_out_var = _bridge_var(dk_out_tid)
            dq_var = _bridge_var(dq_tid)
            dk_var = _bridge_var(dk_tid)
            dq_out_head_var = _bridge_var(dq_out_pre.get("output_tensor"))
            dk_out_head_var = _bridge_var(dk_out_pre.get("output_tensor"))
            dq_head_var = _bridge_var(dq_post.get("input_tensor"))
            dk_head_var = _bridge_var(dk_post.get("input_tensor"))

            dq_out_numel = _bridge_numel(dq_out_tid)
            dk_out_numel = _bridge_numel(dk_out_tid)
            dq_numel = _bridge_numel(dq_tid)
            dk_numel = _bridge_numel(dk_tid)
            dq_out_head_numel = _bridge_numel(dq_out_pre.get("output_tensor"))
            dk_out_head_numel = _bridge_numel(dk_out_pre.get("output_tensor"))
            dq_head_numel = _bridge_numel(dq_post.get("input_tensor"))
            dk_head_numel = _bridge_numel(dk_post.get("input_tensor"))

            _emit_rope_backward_qk_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                comment="explicit backward bridge plan via shared rope_backward_qk bridge",
                dq_out_bridge={
                    "token_var": dq_out_var,
                    "head_var": dq_out_head_var,
                    "token_numel": dq_out_numel,
                    "head_numel": dq_out_head_numel,
                    "pre_head_group": dq_out_pre.get("head_group"),
                },
                dk_out_bridge={
                    "token_var": dk_out_var,
                    "head_var": dk_out_head_var,
                    "token_numel": dk_out_numel,
                    "head_numel": dk_out_head_numel,
                    "pre_head_group": dk_out_pre.get("head_group"),
                },
                dq_bridge={
                    "token_var": dq_var,
                    "head_var": dq_head_var,
                    "token_numel": dq_numel,
                    "head_numel": dq_head_numel,
                    "post_head_group": dq_post.get("head_group"),
                },
                dk_bridge={
                    "token_var": dk_var,
                    "head_var": dk_head_var,
                    "token_numel": dk_numel,
                    "head_numel": dk_head_numel,
                    "post_head_group": dk_post.get("head_group"),
                },
            )
            explicit_backward_bridge_plans += 1
            return True

        if kid == "qk_norm_backward_f32":
            dq_out_pre = _bridge_plan_entry(bridge_plan, "pre", "grad_q")
            dk_out_pre = _bridge_plan_entry(bridge_plan, "pre", "grad_k")
            q_in_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
            k_in_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
            dq_post = _bridge_plan_entry(bridge_plan, "post", "d_q")
            dk_post = _bridge_plan_entry(bridge_plan, "post", "d_k")
            if not all(isinstance(x, dict) for x in (dq_out_pre, dk_out_pre, q_in_pre, k_in_pre, dq_post, dk_post)):
                return False

            dq_out_tid = io_inputs.get("in_0")
            dk_out_tid = io_inputs.get("in_1")
            q_in_tid = io_inputs.get("in_2")
            k_in_tid = io_inputs.get("in_3")
            q_gamma_tid = io_inputs.get("in_4")
            k_gamma_tid = io_inputs.get("in_5")
            dq_tid = io_outputs.get("d_q")
            dk_tid = io_outputs.get("d_k")
            dq_gamma_tid = io_outputs.get("d_q_gamma")
            dk_gamma_tid = io_outputs.get("d_k_gamma")

            dq_out_var = _bridge_var(dq_out_tid)
            dk_out_var = _bridge_var(dk_out_tid)
            q_in_var = _bridge_var(q_in_tid)
            k_in_var = _bridge_var(k_in_tid)
            q_gamma_var = _bridge_var(q_gamma_tid)
            k_gamma_var = _bridge_var(k_gamma_tid)
            dq_var = _bridge_var(dq_tid)
            dk_var = _bridge_var(dk_tid)
            dq_gamma_var = _bridge_var(dq_gamma_tid)
            dk_gamma_var = _bridge_var(dk_gamma_tid)

            dq_out_head_var = _bridge_var(dq_out_pre.get("output_tensor"))
            dk_out_head_var = _bridge_var(dk_out_pre.get("output_tensor"))
            q_in_head_var = _bridge_var(q_in_pre.get("output_tensor"))
            k_in_head_var = _bridge_var(k_in_pre.get("output_tensor"))
            dq_head_var = _bridge_var(dq_post.get("input_tensor"))
            dk_head_var = _bridge_var(dk_post.get("input_tensor"))

            dq_out_numel = _bridge_numel(dq_out_tid)
            dk_out_numel = _bridge_numel(dk_out_tid)
            q_in_numel = _bridge_numel(q_in_tid)
            k_in_numel = _bridge_numel(k_in_tid)
            dq_numel = _bridge_numel(dq_tid)
            dk_numel = _bridge_numel(dk_tid)
            dq_gamma_numel = _bridge_numel(dq_gamma_tid)
            dk_gamma_numel = _bridge_numel(dk_gamma_tid)
            dq_out_head_numel = _bridge_numel(dq_out_pre.get("output_tensor"))
            dk_out_head_numel = _bridge_numel(dk_out_pre.get("output_tensor"))
            q_in_head_numel = _bridge_numel(q_in_pre.get("output_tensor"))
            k_in_head_numel = _bridge_numel(k_in_pre.get("output_tensor"))
            dq_head_numel = _bridge_numel(dq_post.get("input_tensor"))
            dk_head_numel = _bridge_numel(dk_post.get("input_tensor"))

            _emit_qk_norm_backward_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=kid,
                comment="explicit backward bridge plan via shared qk_norm_backward bridge",
                dq_out_bridge={
                    "token_var": dq_out_var,
                    "head_var": dq_out_head_var,
                    "token_numel": dq_out_numel,
                    "head_numel": dq_out_head_numel,
                    "pre_head_group": dq_out_pre.get("head_group"),
                },
                dk_out_bridge={
                    "token_var": dk_out_var,
                    "head_var": dk_out_head_var,
                    "token_numel": dk_out_numel,
                    "head_numel": dk_out_head_numel,
                    "pre_head_group": dk_out_pre.get("head_group"),
                },
                q_in_bridge={
                    "token_var": q_in_var,
                    "head_var": q_in_head_var,
                    "token_numel": q_in_numel,
                    "head_numel": q_in_head_numel,
                    "pre_head_group": q_in_pre.get("head_group"),
                },
                k_in_bridge={
                    "token_var": k_in_var,
                    "head_var": k_in_head_var,
                    "token_numel": k_in_numel,
                    "head_numel": k_in_head_numel,
                    "pre_head_group": k_in_pre.get("head_group"),
                },
                dq_bridge={
                    "token_var": dq_var,
                    "head_var": dq_head_var,
                    "token_numel": dq_numel,
                    "head_numel": dq_head_numel,
                    "post_head_group": dq_post.get("head_group"),
                },
                dk_bridge={
                    "token_var": dk_var,
                    "head_var": dk_head_var,
                    "token_numel": dk_numel,
                    "head_numel": dk_head_numel,
                    "post_head_group": dk_post.get("head_group"),
                },
                q_gamma_var=q_gamma_var,
                k_gamma_var=k_gamma_var,
                dq_gamma_var=dq_gamma_var,
                dk_gamma_var=dk_gamma_var,
                dq_gamma_numel=dq_gamma_numel,
                dk_gamma_numel=dk_gamma_numel,
            )
            explicit_backward_bridge_plans += 1
            return True

        return False

    def _emit_checkpoint_rematerialize_saved_tensor(op: Dict[str, Any], io_inputs: Dict[str, str], io_outputs: Dict[str, str]) -> bool:
        nonlocal checkpoint_rematerialize_ops
        op_name = str(op.get("op", "")).strip().lower()
        if op_name not in ("checkpoint_rematerialize_saved_tensor", "checkpoint_rematerialize_attn_weights"):
            return False

        remat_contract = op.get("rematerialize_contract") if isinstance(op.get("rematerialize_contract"), dict) else {}
        saved_key = str(
            remat_contract.get("saved_key")
            or ((op.get("attrs") or {}).get("rematerialize_saved") if isinstance(op.get("attrs"), dict) else "")
            or ""
        ).strip()
        semantic_op = str(remat_contract.get("semantic_op", "") or "").strip().lower()
        if saved_key and saved_key != "attn_weights":
            return False
        if semantic_op and semantic_op not in ("attn", "attn_sliding"):
            return False

        runtime_contract = _attention_runtime_contract(op, str(op.get("kernel_id", "") or ""))
        runtime_kid = str(runtime_contract.get("kernel_id", "") or "attention_forward_causal_head_major_gqa_exact")
        if runtime_kid != "attention_forward_causal_head_major_gqa_exact":
            return False

        op_id = op.get("op_id")
        q_tid = io_inputs.get("q")
        k_tid = io_inputs.get("k")
        v_tid = io_inputs.get("v")
        out_tid = io_outputs.get("out")
        sfb = op.get("save_for_backward")
        attn_sfb = sfb.get("attn_weights") if isinstance(sfb, dict) else None
        attn_saved_tid = attn_sfb.get("tensor") if isinstance(attn_sfb, dict) else None

        q_var = _bridge_var(q_tid)
        k_var = _bridge_var(k_tid)
        v_var = _bridge_var(v_tid)
        out_var = _bridge_var(out_tid)
        attn_saved_var = _bridge_var(attn_saved_tid)

        q_numel = _bridge_numel(q_tid)
        k_numel = _bridge_numel(k_tid)
        v_numel = _bridge_numel(v_tid)
        out_numel = _bridge_numel(out_tid)
        attn_saved_numel = _bridge_numel(attn_saved_tid)

        bridge_plan = op.get("bridge_plan") if isinstance(op.get("bridge_plan"), dict) else {}
        q_pre = _bridge_plan_entry(bridge_plan, "pre", "q")
        k_pre = _bridge_plan_entry(bridge_plan, "pre", "k")
        v_pre = _bridge_plan_entry(bridge_plan, "pre", "v")
        if all(isinstance(x, dict) for x in (q_pre, k_pre, v_pre)):
            q_head_var = _bridge_var(q_pre.get("output_tensor"))
            k_head_var = _bridge_var(k_pre.get("output_tensor"))
            v_head_var = _bridge_var(v_pre.get("output_tensor"))
            q_head_numel = _bridge_numel(q_pre.get("output_tensor"))
            k_head_numel = _bridge_numel(k_pre.get("output_tensor"))
            v_head_numel = _bridge_numel(v_pre.get("output_tensor"))
            _emit_attention_forward_bridge_core(
                op_id=op_id,
                op_name=op_name,
                kid=runtime_kid,
                runtime_kid=runtime_kid,
                comment="explicit checkpoint rematerialization via shared attention_forward bridge",
                q_bridge={
                    "token_var": q_var,
                    "head_var": q_head_var,
                    "token_numel": q_numel,
                    "head_numel": q_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(q_pre.get("head_group")),
                },
                k_bridge={
                    "token_var": k_var,
                    "head_var": k_head_var,
                    "token_numel": k_numel,
                    "head_numel": k_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(k_pre.get("head_group")),
                },
                v_bridge={
                    "token_var": v_var,
                    "head_var": v_head_var,
                    "token_numel": v_numel,
                    "head_numel": v_head_numel,
                    "pre_head_group_expr": _bridge_head_group_macro(v_pre.get("head_group")),
                },
                out_bridge={
                    "head_var": out_var,
                    "head_numel": out_numel,
                    "direct_head_output": True,
                },
                attn_saved_var=attn_saved_var,
                attn_saved_numel=attn_saved_numel,
                requires_saved_attn=True,
                requires_zero_sliding_window=False,
                sliding_window_expr="0",
            )
            checkpoint_rematerialize_ops += 1
            return True

        banned: set[str] = {q_var, k_var, v_var, out_var, attn_saved_var}
        q_scratch = _pick_tmp_scratch_var(q_numel, banned)
        if q_scratch is not None:
            banned.add(q_scratch)
        k_scratch = _pick_tmp_scratch_var(k_numel, banned)
        if k_scratch is not None:
            banned.add(k_scratch)
        v_scratch = _pick_tmp_scratch_var(v_numel, banned)
        if v_scratch is not None:
            banned.add(v_scratch)
        if not (q_scratch and k_scratch and v_scratch):
            return False
        _emit_attention_forward_bridge_core(
            op_id=op_id,
            op_name=op_name,
            kid=runtime_kid,
            runtime_kid=runtime_kid,
            comment="checkpoint rematerialization via shared attention_forward bridge",
            q_bridge={
                "token_var": q_var,
                "head_var": q_scratch,
                "token_numel": q_numel,
                "head_numel": q_numel,
                "pre_head_group_expr": "CK_ROPE_NUM_HEADS",
            },
            k_bridge={
                "token_var": k_var,
                "head_var": k_scratch,
                "token_numel": k_numel,
                "head_numel": k_numel,
                "pre_head_group_expr": "CK_ROPE_NUM_KV_HEADS",
            },
            v_bridge={
                "token_var": v_var,
                "head_var": v_scratch,
                "token_numel": v_numel,
                "head_numel": v_numel,
                "pre_head_group_expr": "CK_ROPE_NUM_KV_HEADS",
            },
            out_bridge={
                "head_var": out_var,
                "head_numel": out_numel,
                "direct_head_output": True,
            },
            attn_saved_var=attn_saved_var,
            attn_saved_numel=attn_saved_numel,
            requires_saved_attn=True,
            requires_zero_sliding_window=False,
            sliding_window_expr="0",
        )
        checkpoint_rematerialize_ops += 1
        return True

    batched_grad_accumulate_calls = 0
    batched_grad_accumulate_tensors = 0

    def _collect_grad_accumulate_batch(ops: List[Dict[str, Any]], start: int) -> List[Dict[str, Any]]:
        batch: List[Dict[str, Any]] = []
        idx = start
        while idx < len(ops):
            op = ops[idx]
            if str(op.get("phase", "")).strip().lower() == "bridge":
                break
            if str(op.get("op", "")).strip().lower() != "grad_accumulate":
                break
            if str(op.get("kernel_id", "")).strip() != "gradient_accumulate_f32":
                break
            batch.append(op)
            idx += 1
        return batch

    def _emit_grad_accumulate_batch(batch: List[Dict[str, Any]]) -> bool:
        nonlocal batched_grad_accumulate_calls, batched_grad_accumulate_tensors
        if len(batch) <= 1 or "gradient_accumulate_multi_f32" not in used_decl:
            return False

        batch_rows: List[Tuple[str, str, int, Any]] = []
        seen_bounds: set[str] = set()
        for op in batch:
            op_id = op.get("op_id")
            io_inputs, io_outputs, _io_weights = _op_io(op, op_by_id)
            dst_tid = io_outputs.get("dst") or io_inputs.get("dst")
            src_tid = io_inputs.get("src")
            dst_var = tvars_f32.get(dst_tid or "", "g_dummy_f32")
            src_var = tvars_f32.get(src_tid or "", "g_dummy_f32")
            numel = int(tensor_numel.get(dst_tid or src_tid or "", 0) or 0)
            batch_rows.append((dst_var, src_var, numel, op_id))
            ap("    /* op_id=%s op=%s kernel_id=gradient_accumulate_f32 (batched) */" % (op_id, op.get("op")))
            for expr in (dst_var, src_var):
                if numel <= 0 or expr in seen_bounds:
                    continue
                seen_bounds.add(expr)
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (expr, numel, op_id))

        batch_name = "ck_accum_batch_%s_%s" % (batch[0].get("op_id"), batch[-1].get("op_id"))
        ap("    {")
        ap("        float *%s_dsts[%d] = { %s };" % (
            batch_name,
            len(batch_rows),
            ", ".join(row[0] for row in batch_rows),
        ))
        ap("        const float *%s_srcs[%d] = { %s };" % (
            batch_name,
            len(batch_rows),
            ", ".join(row[1] for row in batch_rows),
        ))
        ap("        const size_t %s_numels[%d] = { %s };" % (
            batch_name,
            len(batch_rows),
            ", ".join("(size_t)%d" % row[2] for row in batch_rows),
        ))
        ap("        gradient_accumulate_multi_f32(%s_dsts, %s_srcs, %s_numels, %d);" % (
            batch_name,
            batch_name,
            batch_name,
            len(batch_rows),
        ))
        ap("    }")
        for _dst_var, _src_var, _numel, op_id in batch_rows:
            ap("#if CK_RUNTIME_FAULT_INJECT")
            ap("    if ((CK_RUNTIME_FAULT_INJECT != 0) && (CK_FAULT_INJECT_OP_ID == %s)) {" % op_id)
            ap("        /* Deliberate +1 write for diagnostics: hit tail canary deterministically. */")
            ap("        g_memory[CK_TRAIN_TOTAL_FLOATS] = 123.0f;")
            ap("    }")
            ap("#endif")
        ap("    call_count += %d;" % len(batch_rows))
        batched_grad_accumulate_calls += 1
        batched_grad_accumulate_tensors += len(batch_rows)
        return True

    def emit_sequence_update(fn, args, call_args, inputs, outputs, reverse):
        """Run the native one-token update over one independent training sequence."""
        heads = _derived_recurrent_num_heads(cfg)
        dim = _derived_recurrent_head_dim(cfg)
        steps = int(cfg["train_tokens"])
        width = heads * dim
        state = width * dim
        if cfg.get("num_seqs", 1) != 1 or dim > 4096 or not 0 < steps * state <= 2147483647:
            raise ValueError("unsupported recurrent training state extent")
        ports = {**inputs, **outputs}
        offsets = {}
        for port, tid in ports.items():
            if port == "state_out":
                count = steps * state
            elif port in {"state_in", "d_state_in", "d_state_out"}:
                count = state
            else:
                stride = heads if port in {"g", "beta", "d_g", "d_beta"} else width
                count = steps * stride
                offsets[port] = f"{tvars_f32[tid]} + (size_t)step * {stride}"
            if tensor_numel[tid] != count:
                raise ValueError("incompatible DeltaNet sequence geometry: " + port)
        tape = tvars_f32[ports["state_out"]]
        initial = tvars_f32[ports["state_in"]]
        offsets.update(
            state_in=f"(step ? {tape} + (size_t)(step - 1) * {state} : {initial})",
            state_out=f"{tape} + (size_t)step * {state}",
            num_heads=str(heads), state_dim=str(dim),
        )
        if reverse:
            carry = tvars_f32[outputs["d_state_out"]]
            previous = tvars_f32[outputs["d_state_in"]]
            offsets.update(d_state_in=previous, d_state_out=carry)
            ap(f"    memset({carry}, 0, (size_t){state} * sizeof(float));")
            ap("    for (int step = g_active_tokens - 1; step >= 0; --step) {")
        else:
            ap("    for (int step = 0; step < g_active_tokens; ++step) {")
        actual = [offsets.get(name, value) for (_, name), value in zip(args, call_args)]
        ap(f"        {fn}({', '.join(actual)});")
        if reverse:
            ap(f"        memcpy({carry}, {previous}, (size_t){state} * sizeof(float));")
        ap("    }")

    def emit_ops(fn_name: str, ops: List[Dict[str, Any]], phase: str, *, trace_canary: bool = False) -> None:
        if trace_canary:
            ap("int %s(int *failed_op_id, int *first_corrupt_idx) {" % fn_name)
            ap("    if (failed_op_id != NULL) *failed_op_id = -1;")
            ap("    if (first_corrupt_idx != NULL) *first_corrupt_idx = -1;")
            ap("    int first = -1;")
        else:
            ap("int %s(void) {" % fn_name)
        if native_context_specs and phase in ("forward", "backward", "backward_trace", "evaluation_loss"):
            if phase == "forward":
                ap("    g_native_forward_ready = g_native_backward_ready = 0;")
                ap("    if (!g_native_contexts_ready) return -6;")
            else:
                ap("    g_native_backward_ready = 0;")
                ap("    if (!g_native_contexts_ready || !g_native_forward_ready) return -6;")
        if float_inputs and phase in ("forward", "backward", "backward_trace", "evaluation_loss"):
            ap("    if (!g_float_inputs_ready) return -5;")
            if input_gradients:
                ap("    g_input_gradients_ready = 0;")
            if phase == "forward":
                ap("    g_float_forward_ready = 0;")
            else:
                ap("    if (!g_float_forward_ready) return -5;")
        if phase == "forward" and zero_input_order:
            ap("    if (g_memory == NULL) return -1;")
            for tid in zero_input_order:
                ap("    memset(%s, 0, (size_t)%d * sizeof(float));" % (tvars_f32[tid], tensor_numel[tid]))
        ap("    /* %s ops: %d */" % (phase, len(ops)))
        ap("    int call_count = 0;")
        previous_forward = None
        idx = 0
        while idx < len(ops):
            op = ops[idx]
            if str(op.get("phase", "")).strip().lower() == "bridge":
                ap("    /* skip explicit bridge metadata op_id=%s (%s) */" % (op.get("op_id"), op.get("op")))
                idx += 1
                continue
            # A boundary also covers providers emitted through early continue paths.
            if phase == "forward":
                if previous_forward is not None:
                    ap(f"    CK_OBSERVE(0, {previous_forward});")
                previous_forward = int(op["op_id"])
            elif phase == "backward":
                ap(f"    CK_OBSERVE(1, {int(op['op_id'])});")
            if phase == "backward" and not trace_canary:
                accum_batch = _collect_grad_accumulate_batch(ops, idx)
                if _emit_grad_accumulate_batch(accum_batch):
                    idx += len(accum_batch)
                    continue
            kid = op.get("kernel_id")
            op_id = op.get("op_id")
            op_name = op.get("op")
            if not isinstance(kid, str):
                if op.get("requires_grad") or phase.startswith("backward"):
                    raise ValueError(f"missing kernel_id for {phase} op_id={op_id} {op_name}")
                skipped_ops.append("op_id=%s missing kernel_id" % op_id)
                ap("    /* skip op_id=%s (%s): missing kernel_id */" % (op_id, op_name))
                idx += 1
                continue

            io_inputs, io_outputs, io_weights = _op_io(op, op_by_id)
            if phase == "backward":
                if _emit_checkpoint_rematerialize_saved_tensor(op, io_inputs, io_outputs):
                    idx += 1
                    continue

            resolved = used_decl.get(kid)
            if resolved is None:
                if op.get("map_call"):
                    raise ValueError("training map call has no callable declaration: " + kid)
                if op.get("requires_grad") or phase.startswith("backward"):
                    raise ValueError(f"no callable declaration for {phase} op_id={op_id} {kid}")
                skipped_ops.append("op_id=%s kernel_id=%s no callable declaration" % (op_id, kid))
                ap("    /* skip op_id=%s (%s): kernel `%s` has no callable declaration */" % (op_id, op_name, kid))
                idx += 1
                continue

            fn, args, _decl = resolved
            if phase == "forward" and bridge_lowering == "explicit":
                if _emit_explicit_forward_bridge(op, str(kid), io_inputs, io_outputs, io_weights):
                    idx += 1
                    continue
            if phase == "backward" and bridge_lowering == "explicit":
                if _emit_explicit_backward_bridge(op, str(kid), fn, io_inputs, io_outputs):
                    idx += 1
                    continue

            # qk_norm_forward is in-place and head-major in kernel API, while IR
            # models token-major out-of-place tensors.
            if kid == "qk_norm_forward":
                q_in_tid = io_inputs.get("q")
                k_in_tid = io_inputs.get("k")
                q_out_tid = io_outputs.get("q") or q_in_tid
                k_out_tid = io_outputs.get("k") or k_in_tid
                q_in_var = tvars_f32.get(q_in_tid or "", "g_dummy_f32")
                k_in_var = tvars_f32.get(k_in_tid or "", "g_dummy_f32")
                q_out_var = tvars_f32.get(q_out_tid or "", q_in_var)
                k_out_var = tvars_f32.get(k_out_tid or "", k_in_var)
                q_gamma_var = tvars_f32.get(io_weights.get("q_gamma", ""), "g_dummy_f32")
                k_gamma_var = tvars_f32.get(io_weights.get("k_gamma", ""), "g_dummy_f32")
                q_numel = int(tensor_numel.get(q_out_tid or q_in_tid or "", 0) or 0)
                k_numel = int(tensor_numel.get(k_out_tid or k_in_tid or "", 0) or 0)
                banned: set[str] = {q_in_var, k_in_var, q_out_var, k_out_var}
                q_scratch = _pick_tmp_scratch_var(q_numel, banned)
                if q_scratch is not None:
                    banned.add(q_scratch)
                k_scratch = _pick_tmp_scratch_var(k_numel, banned)

                if q_numel > 0 and q_out_var != q_in_var:
                    ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (q_out_var, q_in_var, int(q_numel)))
                if k_numel > 0 and k_out_var != k_in_var:
                    ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (k_out_var, k_in_var, int(k_numel)))
                if q_scratch and k_scratch:
                    _emit_qk_norm_forward_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        comment="token-major IR <-> head-major kernel bridge via shared qk_norm bridge",
                        q_bridge={
                            "in_var": q_out_var,
                            "head_var": q_scratch,
                            "out_var": q_out_var,
                            "in_numel": q_numel,
                            "head_numel": q_numel,
                            "out_numel": q_numel,
                            "pre_head_group": "num_heads",
                            "post_head_group": "num_heads",
                        },
                        k_bridge={
                            "in_var": k_out_var,
                            "head_var": k_scratch,
                            "out_var": k_out_var,
                            "in_numel": k_numel,
                            "head_numel": k_numel,
                            "out_numel": k_numel,
                            "pre_head_group": "num_kv_heads",
                            "post_head_group": "num_kv_heads",
                        },
                        q_gamma_var=q_gamma_var,
                        k_gamma_var=k_gamma_var,
                    )
                else:
                    ap("    /* missing tmp.* scratch for qk_norm bridge; fallback direct call */")
                    if q_numel > 0:
                        ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (q_out_var, int(q_numel), op_id))
                    if k_numel > 0:
                        ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (k_out_var, int(k_numel), op_id))
                    ap("    qk_norm_forward(%s, %s, %s, %s, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, %s);" % (
                        q_out_var, k_out_var, q_gamma_var, k_gamma_var, qk_eps["qk_norm_forward"]
                    ))
                    ap("    call_count++;")
                idx += 1
                continue

            # recurrent_qk_l2_norm_forward is also in-place at the kernel level,
            # but IR carries explicit output tensors so the pre-normalized q/k can
            # be saved for backward and the normalized q/k can feed DeltaNet.
            if kid == "recurrent_qk_l2_norm_forward":
                q_in_tid = io_inputs.get("q")
                k_in_tid = io_inputs.get("k")
                q_out_tid = io_outputs.get("q") or q_in_tid
                k_out_tid = io_outputs.get("k") or k_in_tid
                q_in_var = tvars_f32.get(q_in_tid or "", "g_dummy_f32")
                k_in_var = tvars_f32.get(k_in_tid or "", "g_dummy_f32")
                q_out_var = tvars_f32.get(q_out_tid or "", q_in_var)
                k_out_var = tvars_f32.get(k_out_tid or "", k_in_var)
                q_numel = int(tensor_numel.get(q_out_tid or q_in_tid or "", 0) or 0)
                k_numel = int(tensor_numel.get(k_out_tid or k_in_tid or "", 0) or 0)
                q_dim = int(cfg.get("q_dim", 0) or 0)
                k_dim = int(cfg.get("k_dim", q_dim) or q_dim)
                recurrent_head_dim = _derived_recurrent_head_dim(cfg)
                recurrent_eps = _cfg_float(cfg, "rms_eps", default=1e-5)

                ap("    /* op_id=%s op=%s kernel_id=%s (copy-to-output, then normalize in place) */" % (op_id, op_name, kid))
                if q_numel > 0:
                    ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (q_in_var, int(q_numel), op_id))
                    ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (q_out_var, int(q_numel), op_id))
                    if q_out_var != q_in_var:
                        ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (q_out_var, q_in_var, int(q_numel)))
                if k_numel > 0:
                    ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (k_in_var, int(k_numel), op_id))
                    ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (k_out_var, int(k_numel), op_id))
                    if k_out_var != k_in_var:
                        ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (k_out_var, k_in_var, int(k_numel)))
                ap("    recurrent_qk_l2_norm_forward(%s, %s, g_active_tokens, %d, %d, %d, %.8ff);" % (
                    q_out_var,
                    k_out_var,
                    int(q_dim),
                    int(k_dim),
                    int(recurrent_head_dim),
                    float(recurrent_eps),
                ))
                ap("    call_count++;")
                idx += 1
                continue

            # rope_forward_qk* kernels are in-place and head-major, while IR tensors are token-major.
            # Keep IR-visible tensors token-major by converting around kernel invocation.
            if _is_rope_forward_qk_kernel(kid):
                rope_bridge_fn = _rope_forward_qk_bridge_function(kid)
                q_in_tid = io_inputs.get("q")
                k_in_tid = io_inputs.get("k")
                q_out_tid = io_outputs.get("q") or q_in_tid
                k_out_tid = io_outputs.get("k") or k_in_tid
                q_in_var = tvars_f32.get(q_in_tid or "", "g_dummy_f32")
                k_in_var = tvars_f32.get(k_in_tid or "", "g_dummy_f32")
                q_out_var = tvars_f32.get(q_out_tid or "", q_in_var)
                k_out_var = tvars_f32.get(k_out_tid or "", k_in_var)
                q_numel = int(tensor_numel.get(q_out_tid or q_in_tid or "", 0) or 0)
                k_numel = int(tensor_numel.get(k_out_tid or k_in_tid or "", 0) or 0)

                banned: set[str] = {q_in_var, k_in_var, q_out_var, k_out_var}
                q_scratch = _pick_tmp_scratch_var(q_numel, banned)
                if q_scratch is not None:
                    banned.add(q_scratch)
                k_scratch = _pick_tmp_scratch_var(k_numel, banned)

                if q_numel > 0 and q_out_var != q_in_var:
                    ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (q_out_var, q_in_var, int(q_numel)))
                if k_numel > 0 and k_out_var != k_in_var:
                    ap("    memcpy(%s, %s, (size_t)%d * sizeof(float));" % (k_out_var, k_in_var, int(k_numel)))

                if q_scratch and k_scratch:
                    _emit_rope_forward_qk_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        comment="IR token-major <-> kernel head-major bridge via shared rope_forward_qk bridge",
                        rope_bridge_fn=rope_bridge_fn,
                        q_bridge={
                            "in_var": q_out_var,
                            "head_var": q_scratch,
                            "out_var": q_out_var,
                            "in_numel": q_numel,
                            "head_numel": q_numel,
                            "out_numel": q_numel,
                            "pre_head_group": "num_heads",
                            "post_head_group": "num_heads",
                        },
                        k_bridge={
                            "in_var": k_out_var,
                            "head_var": k_scratch,
                            "out_var": k_out_var,
                            "in_numel": k_numel,
                            "head_numel": k_numel,
                            "out_numel": k_numel,
                            "pre_head_group": "num_kv_heads",
                            "post_head_group": "num_kv_heads",
                        },
                    )
                else:
                    ap("    /* missing tmp.* scratch for RoPE bridge; fallback direct call */")
                    if q_numel > 0:
                        ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (q_out_var, int(q_numel), op_id))
                    if k_numel > 0:
                        ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (k_out_var, int(k_numel), op_id))
                    ap("    %s(%s, %s, g_rope_cos_cache, g_rope_sin_cache, CK_ROPE_NUM_HEADS, CK_ROPE_NUM_KV_HEADS, g_active_tokens, CK_ROPE_HEAD_DIM, CK_ROPE_ALIGNED_HEAD_DIM, 0, CK_ROPE_ROTARY_DIM);" % (
                        rope_bridge_fn,
                        q_out_var,
                        k_out_var,
                    ))
                ap("    call_count++;")
                idx += 1
                continue

            # attention_forward_* kernels in this runtime are head-major contracts.
            # IR tensors are token-major, so bridge layouts explicitly here.
            if kid in (
                "attention_forward_causal_head_major_gqa_flash_strided",
                "attention_forward_causal_head_major_gqa_flash_strided_sliding",
            ):
                q_tid = io_inputs.get("q")
                k_tid = io_inputs.get("k")
                v_tid = io_inputs.get("v")
                y_tid = io_outputs.get("out") or io_outputs.get("output") or io_outputs.get("y")
                sfb = op.get("save_for_backward")
                attn_sfb = sfb.get("attn_weights") if isinstance(sfb, dict) else None
                attn_saved_tid = attn_sfb.get("tensor") if isinstance(attn_sfb, dict) else None
                q_var = tvars_f32.get(q_tid or "", "g_dummy_f32")
                k_var = tvars_f32.get(k_tid or "", "g_dummy_f32")
                v_var = tvars_f32.get(v_tid or "", "g_dummy_f32")
                y_var = tvars_f32.get(y_tid or "", "g_dummy_f32")
                attn_saved_var = tvars_f32.get(attn_saved_tid or "", "")
                q_numel = int(tensor_numel.get(q_tid or "", 0) or 0)
                k_numel = int(tensor_numel.get(k_tid or "", 0) or 0)
                v_numel = int(tensor_numel.get(v_tid or "", 0) or 0)
                y_numel = int(tensor_numel.get(y_tid or "", 0) or 0)
                attn_saved_numel = int(tensor_numel.get(attn_saved_tid or "", 0) or 0)
                runtime_contract = _attention_runtime_contract(op, kid)
                runtime_kid = str(runtime_contract.get("kernel_id", "") or kid)
                requires_saved_attn = bool(runtime_contract.get("materialize_saved_attn_weights"))
                requires_zero_sliding_window = bool(runtime_contract.get("requires_zero_sliding_window"))
                uses_sliding_window = bool(
                    runtime_kid == "attention_forward_causal_head_major_gqa_flash_strided_sliding"
                    or requires_zero_sliding_window
                )
                sliding_window_expr = _arg_scalar_expr("int", "sliding_window", cfg) if uses_sliding_window else "0"

                banned: set[str] = {q_var, k_var, v_var, y_var}
                q_scratch = _pick_tmp_scratch_var(q_numel, banned)
                if q_scratch is not None:
                    banned.add(q_scratch)
                k_scratch = _pick_tmp_scratch_var(k_numel, banned)
                if k_scratch is not None:
                    banned.add(k_scratch)
                v_scratch = _pick_tmp_scratch_var(v_numel, banned)
                if v_scratch is not None:
                    banned.add(v_scratch)
                y_scratch = _pick_tmp_scratch_var(y_numel, banned)

                if q_scratch and k_scratch and v_scratch and y_scratch:
                    _emit_attention_forward_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        runtime_kid=runtime_kid,
                        comment="token-major IR -> head-major kernel bridge via shared attention_forward bridge",
                        q_bridge={
                            "token_var": q_var,
                            "head_var": q_scratch,
                            "token_numel": q_numel,
                            "head_numel": q_numel,
                            "pre_head_group_expr": "CK_ROPE_NUM_HEADS",
                        },
                        k_bridge={
                            "token_var": k_var,
                            "head_var": k_scratch,
                            "token_numel": k_numel,
                            "head_numel": k_numel,
                            "pre_head_group_expr": "CK_ROPE_NUM_KV_HEADS",
                        },
                        v_bridge={
                            "token_var": v_var,
                            "head_var": v_scratch,
                            "token_numel": v_numel,
                            "head_numel": v_numel,
                            "pre_head_group_expr": "CK_ROPE_NUM_KV_HEADS",
                        },
                        out_bridge={
                            "head_var": y_scratch,
                            "head_numel": y_numel,
                            "token_var": y_var,
                            "token_numel": y_numel,
                            "post_head_group_expr": "CK_ROPE_NUM_HEADS",
                        },
                        attn_saved_var=attn_saved_var,
                        attn_saved_numel=attn_saved_numel,
                        requires_saved_attn=requires_saved_attn,
                        requires_zero_sliding_window=requires_zero_sliding_window,
                        sliding_window_expr=sliding_window_expr,
                    )
                    idx += 1
                    continue
                else:
                    ap("    /* op_id=%s op=%s kernel_id=%s: missing tmp.* scratch for layout bridge; falling back to direct kernel call */" % (op_id, op_name, kid))

            # attention_backward_* kernels consume/produce head-major tensors.
            # IR tensors are token-major, so bridge layouts explicitly.
            if kid in ("attention_backward_causal_head_major_gqa", "attention_backward_causal_head_major"):
                dy_tid = io_inputs.get("in_0")
                q_tid = io_inputs.get("in_1")
                k_tid = io_inputs.get("in_2")
                v_tid = io_inputs.get("in_3")
                attn_tid = io_inputs.get("in_4")
                dq_tid = io_outputs.get("d_q")
                dk_tid = io_outputs.get("d_k")
                dv_tid = io_outputs.get("d_v")
                ds_tid = io_outputs.get("d_scores")

                dy_var = tvars_f32.get(dy_tid or "", "g_dummy_f32")
                q_var = tvars_f32.get(q_tid or "", "g_dummy_f32")
                k_var = tvars_f32.get(k_tid or "", "g_dummy_f32")
                v_var = tvars_f32.get(v_tid or "", "g_dummy_f32")
                attn_var = tvars_f32.get(attn_tid or "", "g_dummy_f32")
                dq_var = tvars_f32.get(dq_tid or "", "g_dummy_f32")
                dk_var = tvars_f32.get(dk_tid or "", "g_dummy_f32")
                dv_var = tvars_f32.get(dv_tid or "", "g_dummy_f32")
                ds_var = tvars_f32.get(ds_tid or "", "g_dummy_f32")

                dy_numel = int(tensor_numel.get(dy_tid or "", 0) or 0)
                q_numel = int(tensor_numel.get(q_tid or "", 0) or 0)
                k_numel = int(tensor_numel.get(k_tid or "", 0) or 0)
                v_numel = int(tensor_numel.get(v_tid or "", 0) or 0)
                dq_numel = int(tensor_numel.get(dq_tid or "", 0) or 0)
                dk_numel = int(tensor_numel.get(dk_tid or "", 0) or 0)
                dv_numel = int(tensor_numel.get(dv_tid or "", 0) or 0)
                ds_numel = int(tensor_numel.get(ds_tid or "", 0) or 0)

                banned: set[str] = {dy_var, q_var, k_var, v_var, attn_var, dq_var, dk_var, dv_var, ds_var}
                dy_scratch = _pick_tmp_scratch_var(dy_numel, banned)
                if dy_scratch is not None:
                    banned.add(dy_scratch)
                q_scratch = _pick_tmp_scratch_var(q_numel, banned)
                if q_scratch is not None:
                    banned.add(q_scratch)
                k_scratch = _pick_tmp_scratch_var(k_numel, banned)
                if k_scratch is not None:
                    banned.add(k_scratch)
                v_scratch = _pick_tmp_scratch_var(v_numel, banned)
                if v_scratch is not None:
                    banned.add(v_scratch)
                dq_scratch = _pick_tmp_scratch_var(dq_numel, banned)
                if dq_scratch is not None:
                    banned.add(dq_scratch)
                dk_scratch = _pick_tmp_scratch_var(dk_numel, banned)
                if dk_scratch is not None:
                    banned.add(dk_scratch)
                dv_scratch = _pick_tmp_scratch_var(dv_numel, banned)

                if dy_scratch and q_scratch and k_scratch and v_scratch and dq_scratch and dk_scratch and dv_scratch:
                    _emit_attention_backward_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        fn=fn,
                        comment="token-major IR <-> head-major kernel bridge via shared attention_backward bridge",
                        dy_bridge={
                            "token_var": dy_var,
                            "head_var": dy_scratch,
                            "token_numel": dy_numel,
                            "head_numel": dy_numel,
                            "pre_head_group": "num_heads",
                        },
                        q_bridge={
                            "token_var": q_var,
                            "head_var": q_scratch,
                            "token_numel": q_numel,
                            "head_numel": q_numel,
                            "pre_head_group": "num_heads",
                        },
                        k_bridge={
                            "token_var": k_var,
                            "head_var": k_scratch,
                            "token_numel": k_numel,
                            "head_numel": k_numel,
                            "pre_head_group": "num_kv_heads",
                        },
                        v_bridge={
                            "token_var": v_var,
                            "head_var": v_scratch,
                            "token_numel": v_numel,
                            "head_numel": v_numel,
                            "pre_head_group": "num_kv_heads",
                        },
                        dq_bridge={
                            "token_var": dq_var,
                            "head_var": dq_scratch,
                            "token_numel": dq_numel,
                            "head_numel": dq_numel,
                            "post_head_group": "num_heads",
                        },
                        dk_bridge={
                            "token_var": dk_var,
                            "head_var": dk_scratch,
                            "token_numel": dk_numel,
                            "head_numel": dk_numel,
                            "post_head_group": "num_kv_heads",
                        },
                        dv_bridge={
                            "token_var": dv_var,
                            "head_var": dv_scratch,
                            "token_numel": dv_numel,
                            "head_numel": dv_numel,
                            "post_head_group": "num_kv_heads",
                        },
                        attn_var=attn_var,
                        ds_var=ds_var,
                        ds_numel=ds_numel,
                    )
                    idx += 1
                    continue
                else:
                    ap("    /* op_id=%s op=%s kernel_id=%s: missing tmp.* scratch for backward layout bridge; falling back to direct kernel call */" % (op_id, op_name, kid))

            # rope_backward_qk* expects head-major q/k gradient tensors.
            if _is_rope_backward_qk_kernel(kid):
                dq_out_tid = io_inputs.get("in_0")
                dk_out_tid = io_inputs.get("in_1")
                dq_tid = io_outputs.get("d_q")
                dk_tid = io_outputs.get("d_k")

                dq_out_var = tvars_f32.get(dq_out_tid or "", "g_dummy_f32")
                dk_out_var = tvars_f32.get(dk_out_tid or "", "g_dummy_f32")
                dq_var = tvars_f32.get(dq_tid or "", "g_dummy_f32")
                dk_var = tvars_f32.get(dk_tid or "", "g_dummy_f32")

                dq_out_numel = int(tensor_numel.get(dq_out_tid or "", 0) or 0)
                dk_out_numel = int(tensor_numel.get(dk_out_tid or "", 0) or 0)
                dq_numel = int(tensor_numel.get(dq_tid or "", 0) or 0)
                dk_numel = int(tensor_numel.get(dk_tid or "", 0) or 0)

                banned: set[str] = {dq_out_var, dk_out_var, dq_var, dk_var}
                dq_out_scratch = _pick_tmp_scratch_var(dq_out_numel, banned)
                if dq_out_scratch is not None:
                    banned.add(dq_out_scratch)
                dk_out_scratch = _pick_tmp_scratch_var(dk_out_numel, banned)
                if dk_out_scratch is not None:
                    banned.add(dk_out_scratch)
                dq_scratch = _pick_tmp_scratch_var(dq_numel, banned)
                if dq_scratch is not None:
                    banned.add(dq_scratch)
                dk_scratch = _pick_tmp_scratch_var(dk_numel, banned)

                if dq_out_scratch and dk_out_scratch and dq_scratch and dk_scratch:
                    _emit_rope_backward_qk_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        comment="token-major IR <-> head-major kernel bridge via shared rope_backward_qk bridge",
                        dq_out_bridge={
                            "token_var": dq_out_var,
                            "head_var": dq_out_scratch,
                            "token_numel": dq_out_numel,
                            "head_numel": dq_out_numel,
                            "pre_head_group": "num_heads",
                        },
                        dk_out_bridge={
                            "token_var": dk_out_var,
                            "head_var": dk_out_scratch,
                            "token_numel": dk_out_numel,
                            "head_numel": dk_out_numel,
                            "pre_head_group": "num_kv_heads",
                        },
                        dq_bridge={
                            "token_var": dq_var,
                            "head_var": dq_scratch,
                            "token_numel": dq_numel,
                            "head_numel": dq_numel,
                            "post_head_group": "num_heads",
                        },
                        dk_bridge={
                            "token_var": dk_var,
                            "head_var": dk_scratch,
                            "token_numel": dk_numel,
                            "head_numel": dk_numel,
                            "post_head_group": "num_kv_heads",
                        },
                    )
                    idx += 1
                    continue
                else:
                    ap("    /* op_id=%s op=%s kernel_id=%s: missing tmp.* scratch for rope backward layout bridge; falling back to direct kernel call */" % (op_id, op_name, kid))

            # qk_norm_backward expects head-major q/k tensors for grads + activations.
            if kid == "qk_norm_backward_f32":
                dq_out_tid = io_inputs.get("in_0")
                dk_out_tid = io_inputs.get("in_1")
                q_in_tid = io_inputs.get("in_2")
                k_in_tid = io_inputs.get("in_3")
                q_gamma_tid = io_inputs.get("in_4")
                k_gamma_tid = io_inputs.get("in_5")
                dq_tid = io_outputs.get("d_q")
                dk_tid = io_outputs.get("d_k")
                dq_gamma_tid = io_outputs.get("d_q_gamma")
                dk_gamma_tid = io_outputs.get("d_k_gamma")

                dq_out_var = tvars_f32.get(dq_out_tid or "", "g_dummy_f32")
                dk_out_var = tvars_f32.get(dk_out_tid or "", "g_dummy_f32")
                q_in_var = tvars_f32.get(q_in_tid or "", "g_dummy_f32")
                k_in_var = tvars_f32.get(k_in_tid or "", "g_dummy_f32")
                q_gamma_var = tvars_f32.get(q_gamma_tid or "", "g_dummy_f32")
                k_gamma_var = tvars_f32.get(k_gamma_tid or "", "g_dummy_f32")
                dq_var = tvars_f32.get(dq_tid or "", "g_dummy_f32")
                dk_var = tvars_f32.get(dk_tid or "", "g_dummy_f32")
                dq_gamma_var = tvars_f32.get(dq_gamma_tid or "", "g_dummy_f32")
                dk_gamma_var = tvars_f32.get(dk_gamma_tid or "", "g_dummy_f32")

                dq_out_numel = int(tensor_numel.get(dq_out_tid or "", 0) or 0)
                dk_out_numel = int(tensor_numel.get(dk_out_tid or "", 0) or 0)
                q_in_numel = int(tensor_numel.get(q_in_tid or "", 0) or 0)
                k_in_numel = int(tensor_numel.get(k_in_tid or "", 0) or 0)
                dq_numel = int(tensor_numel.get(dq_tid or "", 0) or 0)
                dk_numel = int(tensor_numel.get(dk_tid or "", 0) or 0)
                dq_gamma_numel = int(tensor_numel.get(dq_gamma_tid or "", 0) or 0)
                dk_gamma_numel = int(tensor_numel.get(dk_gamma_tid or "", 0) or 0)

                banned: set[str] = {dq_out_var, dk_out_var, q_in_var, k_in_var, q_gamma_var, k_gamma_var, dq_var, dk_var, dq_gamma_var, dk_gamma_var}
                dq_out_scratch = _pick_tmp_scratch_var(dq_out_numel, banned)
                if dq_out_scratch is not None:
                    banned.add(dq_out_scratch)
                dk_out_scratch = _pick_tmp_scratch_var(dk_out_numel, banned)
                if dk_out_scratch is not None:
                    banned.add(dk_out_scratch)
                q_in_scratch = _pick_tmp_scratch_var(q_in_numel, banned)
                if q_in_scratch is not None:
                    banned.add(q_in_scratch)
                k_in_scratch = _pick_tmp_scratch_var(k_in_numel, banned)
                if k_in_scratch is not None:
                    banned.add(k_in_scratch)
                dq_scratch = _pick_tmp_scratch_var(dq_numel, banned)
                if dq_scratch is not None:
                    banned.add(dq_scratch)
                dk_scratch = _pick_tmp_scratch_var(dk_numel, banned)

                if dq_out_scratch and dk_out_scratch and q_in_scratch and k_in_scratch and dq_scratch and dk_scratch:
                    _emit_qk_norm_backward_bridge_core(
                        op_id=op_id,
                        op_name=op_name,
                        kid=kid,
                        comment="token-major IR <-> head-major kernel bridge via shared qk_norm_backward bridge",
                        dq_out_bridge={
                            "token_var": dq_out_var,
                            "head_var": dq_out_scratch,
                            "token_numel": dq_out_numel,
                            "head_numel": dq_out_numel,
                            "pre_head_group": "num_heads",
                        },
                        dk_out_bridge={
                            "token_var": dk_out_var,
                            "head_var": dk_out_scratch,
                            "token_numel": dk_out_numel,
                            "head_numel": dk_out_numel,
                            "pre_head_group": "num_kv_heads",
                        },
                        q_in_bridge={
                            "token_var": q_in_var,
                            "head_var": q_in_scratch,
                            "token_numel": q_in_numel,
                            "head_numel": q_in_numel,
                            "pre_head_group": "num_heads",
                        },
                        k_in_bridge={
                            "token_var": k_in_var,
                            "head_var": k_in_scratch,
                            "token_numel": k_in_numel,
                            "head_numel": k_in_numel,
                            "pre_head_group": "num_kv_heads",
                        },
                        dq_bridge={
                            "token_var": dq_var,
                            "head_var": dq_scratch,
                            "token_numel": dq_numel,
                            "head_numel": dq_numel,
                            "post_head_group": "num_heads",
                        },
                        dk_bridge={
                            "token_var": dk_var,
                            "head_var": dk_scratch,
                            "token_numel": dk_numel,
                            "head_numel": dk_numel,
                            "post_head_group": "num_kv_heads",
                        },
                        q_gamma_var=q_gamma_var,
                        k_gamma_var=k_gamma_var,
                        dq_gamma_var=dq_gamma_var,
                        dk_gamma_var=dk_gamma_var,
                        dq_gamma_numel=dq_gamma_numel,
                        dk_gamma_numel=dk_gamma_numel,
                    )
                    idx += 1
                    continue
                else:
                    ap("    /* op_id=%s op=%s kernel_id=%s: missing tmp.* scratch for qk_norm backward layout bridge; falling back to direct kernel call */" % (op_id, op_name, kid))

            op_plan = exec_plan_by_op.get(int(op_id)) if isinstance(op_id, int) else None
            # gemm_backward_f32 uses op-local inferred dims from IR tensor sizes.
            # Avoid generic defaults here: wrong aligned_out can corrupt
            # tmp.grad.weight.* and trip canary/heap checks.
            gemm_dims = None
            if kid == "gemm_backward_f32":
                # Keep backward dims sourced from IR tensor numel map only.
                # Plan metadata is advisory for dispatch, not numeric kernel contracts.
                gemm_dims = _infer_gemm_backward_dims(io_inputs, io_outputs, tensors, tensor_numel, cfg)
            gemm_fwd_mnk = None
            if kid == "gemm_blocked_serial":
                gemm_fwd_mnk = _exec_plan_shape_mnk(op_plan) or _infer_gemm_forward_mnk(op, cfg)
            activation_dim: Optional[int] = None
            if kid in (
                "swiglu_forward",
                "swiglu_forward_exact",
                "swiglu_backward",
                "swiglu_backward_exact",
                "geglu_backward_exact",
                "geglu_forward_fp32",
                "geglu_forward_exact",
                "geglu_forward_bf16",
            ):
                # SwiGLU/GeGLU kernels expect `dim` as per-token hidden width (D),
                # where input is [T, 2D], output/grad_output is [T, D], and
                # d_input is [T, 2D].
                tok = int(cfg.get("train_tokens", cfg.get("tokens", 1)) or 1)
                tok = max(1, tok)

                def _num(tid: Optional[str]) -> int:
                    if not isinstance(tid, str):
                        return 0
                    return int(tensor_numel.get(tid, 0) or 0)

                cands: List[int] = []

                if kid in ("swiglu_forward", "swiglu_forward_exact", "geglu_forward_fp32", "geglu_forward_exact", "geglu_forward_bf16"):
                    # Forward: prefer output [T,D], fallback to input [T,2D].
                    for key in ("out", "y"):
                        n = _num(io_outputs.get(key))
                        if n > 0 and (n % tok) == 0:
                            cands.append(n // tok)
                    for key in ("input", "x", "in_0"):
                        n = _num(io_inputs.get(key))
                        denom = 2 * tok
                        if n > 0 and denom > 0 and (n % denom) == 0:
                            cands.append(n // denom)
                else:
                    # Backward: prefer grad_output [T,D], fallback to d_input/input [T,2D].
                    for key in ("d_output", "grad_output", "dy", "in_0"):
                        n = _num(io_inputs.get(key))
                        if n > 0 and (n % tok) == 0:
                            cands.append(n // tok)
                    for key in ("input", "x", "in_1"):
                        n = _num(io_inputs.get(key))
                        denom = 2 * tok
                        if n > 0 and denom > 0 and (n % denom) == 0:
                            cands.append(n // denom)
                    for key in ("d_input", "dx"):
                        n = _num(io_outputs.get(key))
                        denom = 2 * tok
                        if n > 0 and denom > 0 and (n % denom) == 0:
                            cands.append(n // denom)

                cands = [int(v) for v in cands if int(v) > 0]
                if cands:
                    activation_dim = int(min(cands))
                else:
                    # Legacy fallback for unusual IR wiring.
                    raw: List[int] = []
                    for tid in list(io_outputs.values()) + list(io_inputs.values()):
                        n = _num(tid)
                        if n > 0:
                            raw.append(n)
                    if raw:
                        activation_dim = int(min(raw))

            call_args: List[str] = []
            ptr_fallback_state: Dict[str, int] = {}
            bounds_checks: List[Tuple[str, int]] = []
            binding_param_sources = {}
            binding_row = kernel_bindings.get(kid)
            if isinstance(binding_row, dict):
                for param in (binding_row.get("params") or []):
                    if not isinstance(param, dict):
                        continue
                    pname = param.get("name")
                    psource = param.get("source")
                    if isinstance(pname, str) and isinstance(psource, str):
                        binding_param_sources[pname.lower()] = psource
            if op.get("map_call"):
                call_args = _declared_training_call(
                    op, kernel_map[kid], args,
                    {"activation": io_inputs, "output": io_outputs, "weight": io_weights, "scratch": io_outputs},
                    tensors, tensor_numel, {**tvars_f32, **tvars_i32, **tvars_bf16}, fixed_batch=cfg.get("train_batch_policy") == "fixed", native_contexts=native_context_bindings)
                bounds_checks = [(tvars_f32[tid], tensor_numel[tid])
                                 for tid in list(io_inputs.values()) + list(io_outputs.values()) + list(io_weights.values())
                                 if tid in tvars_f32]
            for atype, aname in ([] if op.get("map_call") else args):
                is_ptr = "*" in atype
                if is_ptr:
                    if kid == "gemm_blocked_serial":
                        lname = str(aname).lower()
                        mapped: Optional[str] = None
                        if lname in ("a", "x", "in", "input", "lhs"):
                            mapped = tvars_f32.get(io_inputs.get("input", ""))
                        elif lname in ("b", "w", "weight", "rhs"):
                            mapped = tvars_f32.get(io_weights.get("W", ""))
                        elif "bias" in lname:
                            mapped = tvars_f32.get(io_weights.get("bias", ""))
                            if mapped is None:
                                # Some GEMM ops (e.g. logits) intentionally have no bias.
                                mapped = "NULL"
                        elif lname in ("c", "y", "out", "output", "dst"):
                            mapped = tvars_f32.get(io_outputs.get("y", ""))
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif kid == "gemm_backward_f32":
                        lname = str(aname).lower()
                        mapped = None
                        # Prefer positional pointer mapping first because registry declarations
                        # may use opaque arg names after normalization.
                        ptr_idx = int(ptr_fallback_state.get("__gemm_bwd_ptr_idx", 0) or 0)
                        ptr_fallback_state["__gemm_bwd_ptr_idx"] = int(ptr_idx + 1)
                        if ptr_idx == 0:
                            mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                        elif ptr_idx == 1:
                            mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                        elif ptr_idx == 2:
                            mapped = tvars_f32.get(io_inputs.get("in_2", ""))
                        elif ptr_idx == 3:
                            mapped = tvars_f32.get(io_outputs.get("d_input", ""))
                        elif ptr_idx == 4:
                            mapped = tvars_f32.get(io_outputs.get("d_W", ""))
                        elif ptr_idx == 5:
                            mapped = tvars_f32.get(io_outputs.get("d_bias", "")) or "NULL"
                            if mapped != "NULL":
                                mapped = "(CK_ABLATE_GEMM_BACKWARD_BIAS ? NULL : %s)" % mapped
                        # Fallback name-based mapping for unexpected signatures.
                        if mapped is None:
                            if lname in ("d_output", "grad_output", "dy"):
                                mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                            elif lname in ("input", "x", "in"):
                                mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                            elif lname in ("w", "weight"):
                                mapped = tvars_f32.get(io_inputs.get("in_2", ""))
                            elif lname in ("d_input", "dx"):
                                mapped = tvars_f32.get(io_outputs.get("d_input", ""))
                            elif lname in ("d_w", "dw", "d_weight", "dweight"):
                                mapped = tvars_f32.get(io_outputs.get("d_W", ""))
                            elif lname in ("d_b", "db", "d_bias", "dbias", "bias"):
                                mapped = tvars_f32.get(io_outputs.get("d_bias", ""))
                                if mapped is None:
                                    mapped = "NULL"
                                if mapped != "NULL":
                                    mapped = "(CK_ABLATE_GEMM_BACKWARD_BIAS ? NULL : %s)" % mapped
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif kid in ("attention_backward_causal_head_major_gqa", "attention_backward_causal_head_major"):
                        lname = str(aname).lower()
                        mapped: Optional[str] = None
                        if lname in ("d_output", "grad_output", "dy"):
                            mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                        elif lname == "q":
                            mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                        elif lname == "k":
                            mapped = tvars_f32.get(io_inputs.get("in_2", ""))
                        elif lname == "v":
                            mapped = tvars_f32.get(io_inputs.get("in_3", ""))
                        elif lname in ("attn_weights", "weights", "softmax_weights"):
                            mapped = tvars_f32.get(io_inputs.get("in_4", ""))
                        elif lname in ("d_q", "dq"):
                            mapped = tvars_f32.get(io_outputs.get("d_q", ""))
                        elif lname in ("d_k", "dk"):
                            mapped = tvars_f32.get(io_outputs.get("d_k", ""))
                        elif lname in ("d_v", "dv"):
                            mapped = tvars_f32.get(io_outputs.get("d_v", ""))
                        elif lname in ("d_scores", "dscores"):
                            mapped = tvars_f32.get(io_outputs.get("d_scores", ""))
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif kid == "rmsnorm_backward":
                        # Keep backward argument binding stable for:
                        # rmsnorm_backward(d_output, input, gamma, rstd_cache, d_input, d_gamma, ...)
                        lname = str(aname).lower()
                        mapped = None
                        if lname in ("d_output", "grad_output", "dy"):
                            mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                        elif lname in ("input", "x"):
                            mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                        elif lname in ("gamma", "weight", "w"):
                            mapped = tvars_f32.get(io_inputs.get("in_2", ""))
                        elif lname in ("rstd_cache", "rstd", "inv_rms", "inv_rms_cache"):
                            mapped = tvars_f32.get(io_inputs.get("in_3", ""))
                        elif lname in ("d_input", "dx"):
                            mapped = tvars_f32.get(io_outputs.get("d_input", ""))
                        elif lname in ("d_gamma", "dgamma"):
                            mapped = tvars_f32.get(io_outputs.get("d_gamma", ""))
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif kid == "qk_norm_backward_f32":
                        # qk_norm_backward(d_q_out, d_k_out, q_in, k_in, q_gamma, k_gamma, d_q_in, d_k_in, d_q_gamma, d_k_gamma, ...)
                        lname = str(aname).lower()
                        mapped = None
                        if lname in ("d_q_out", "dq_out", "d_q", "dq"):
                            mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                        elif lname in ("d_k_out", "dk_out"):
                            mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                        elif lname in ("q_in", "q"):
                            mapped = tvars_f32.get(io_inputs.get("in_2", ""))
                        elif lname in ("k_in", "k"):
                            mapped = tvars_f32.get(io_inputs.get("in_3", ""))
                        elif lname in ("q_gamma", "gamma_q"):
                            mapped = tvars_f32.get(io_inputs.get("in_4", ""))
                        elif lname in ("k_gamma", "gamma_k"):
                            mapped = tvars_f32.get(io_inputs.get("in_5", ""))
                        elif lname in ("d_q_in", "dq_in"):
                            mapped = tvars_f32.get(io_outputs.get("d_q", ""))
                        elif lname in ("d_k_in", "dk_in"):
                            mapped = tvars_f32.get(io_outputs.get("d_k", ""))
                        elif lname in ("d_q_gamma", "dq_gamma", "d_gamma_q"):
                            mapped = tvars_f32.get(io_outputs.get("d_q_gamma", ""))
                        elif lname in ("d_k_gamma", "dk_gamma", "d_gamma_k"):
                            mapped = tvars_f32.get(io_outputs.get("d_k_gamma", ""))
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif _is_rope_backward_qk_kernel(kid):
                        # rope_backward_qk(d_q_out, d_k_out, d_q, d_k, cos_cache, sin_cache, ...)
                        lname = str(aname).lower()
                        mapped = None
                        if lname in ("d_q_out", "dq_out"):
                            mapped = tvars_f32.get(io_inputs.get("in_0", ""))
                        elif lname in ("d_k_out", "dk_out"):
                            mapped = tvars_f32.get(io_inputs.get("in_1", ""))
                        elif lname in ("d_q", "dq"):
                            mapped = tvars_f32.get(io_outputs.get("d_q", ""))
                        elif lname in ("d_k", "dk"):
                            mapped = tvars_f32.get(io_outputs.get("d_k", ""))
                        elif lname in ("cos_cache", "cos"):
                            mapped = "g_rope_cos_cache"
                        elif lname in ("sin_cache", "sin"):
                            mapped = "g_rope_sin_cache"
                        elif _is_pairwise_rope_backward_qk_kernel(kid) and lname in ("rotary_dim",):
                            mapped = "CK_ROPE_ROTARY_DIM"
                        if mapped is not None:
                            expr = mapped
                        else:
                            expr = _choose_tensor_for_ptr(
                                atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                                fallback_state=ptr_fallback_state,
                            )
                    elif kid == "rmsnorm_forward":
                        # Train IR materializes rstd_cache for backward parity, while
                        # shared inference bindings intentionally keep it NULL.
                        lname = str(aname).lower()
                        bound_source = binding_param_sources.get(lname)
                        if (
                            lname in ("rstd_cache", "rstd", "inv_rms", "inv_rms_cache")
                            and isinstance(io_outputs.get("rstd_cache"), str)
                        ):
                            bound_source = "output:rstd_cache"
                        expr = _choose_tensor_for_ptr(
                            atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                            param_source=bound_source,
                            fallback_state=ptr_fallback_state,
                        )
                    else:
                        bound_source = binding_param_sources.get(str(aname).lower())
                        expr = _choose_tensor_for_ptr(
                            atype, aname, io_inputs, io_outputs, io_weights, tensors, tvars_f32, tvars_i32,
                            param_source=bound_source,
                            fallback_state=ptr_fallback_state,
                        )
                    call_args.append(expr)
                    if ("float" in atype) and ("*" in atype):
                        n = f32_ptr_numel.get(expr)
                        if isinstance(n, int) and n > 0:
                            bounds_checks.append((expr, int(n)))
                else:
                    lname = str(aname).lower()
                    scalar_source = binding_param_sources.get(lname)
                    if gemm_fwd_mnk is not None:
                        m_i, n_i, k_i = gemm_fwd_mnk
                        if lname in ("m", "rows"):
                            call_args.append(str(int(m_i)))
                            continue
                        if lname in ("n", "cols", "out_dim"):
                            call_args.append(str(int(n_i)))
                            continue
                        if lname in ("k", "inner", "in_dim"):
                            call_args.append(str(int(k_i)))
                            continue
                    if activation_dim is not None and lname in ("dim", "hidden_dim", "intermediate_dim"):
                        call_args.append(str(int(activation_dim)))
                        continue
                    if ("numel" in lname) or ("size_t" in atype):
                        call_args.append(_choose_numel_expr(aname, io_inputs, io_outputs, io_weights, tensor_numel))
                    elif gemm_dims is not None and "aligned_in" in lname:
                        call_args.append(str(int(gemm_dims.get("aligned_in", 1))))
                    elif gemm_dims is not None and "aligned_out" in lname:
                        call_args.append(str(int(gemm_dims.get("aligned_out", 1))))
                    else:
                        call_args.append(_arg_scalar_expr(atype, aname, cfg, param_source=scalar_source))

            ap("    /* op_id=%s op=%s kernel_id=%s */" % (op_id, op_name, kid))
            disp_note = _exec_plan_dispatch_comment(op_plan)
            if disp_note:
                ap("    /* dispatch_plan: %s */" % disp_note)
            seen_bounds: set[str] = set()
            for expr, n in bounds_checks:
                if expr in seen_bounds:
                    continue
                seen_bounds.add(expr)
                ap("    if (CK_RUNTIME_BOUNDS_ASSERT && ck_bounds_check_span_f32(%s, (size_t)%d) != 0) return -6000 - %s;" % (expr, int(n), op_id))
            call_fn = fn
            if kid == "gemm_blocked_serial":
                call_fn = "gemm_blocked_serial_train_parallel_dispatch"
            elif kid == "gemm_backward_f32":
                call_fn = "gemm_backward_f32_train_parallel_dispatch_v2"
            elif kid == "softmax_cross_entropy_loss":
                # Keep IR/kernel id stable while allowing runtime CE backend selection
                # via CK_TRAIN_USE_CE_PTREF for parity diagnostics.
                call_fn = "ck_train_ce_dispatch"
            if kid == "recurrent_conv_state_update_backward_f32":
                boundary = io_outputs["d_state_out"]
                ap(f"    memset({tvars_f32[boundary]}, 0, (size_t){tensor_numel[boundary]} * sizeof(float));")
            if kid in ("gated_deltanet_autoregressive_forward", "gated_deltanet_autoregressive_backward_f32"):
                emit_sequence_update(call_fn, args, call_args, io_inputs, io_outputs,
                                     reverse=kid.endswith("backward_f32"))
            elif op.get("map_call") and kernel_map[kid].get("training_contract", {}).get("return_status") == "zero_success":
                ap("    if (%s(%s) != 0) return -7000 - %s;" % (call_fn, ", ".join(call_args), op_id))
            else:
                ap("    %s(%s);" % (call_fn, ", ".join(call_args)))
            if op.get("map_call") and not trace_canary:
                provider = kernel_map[kid]
                if provider.get("_source_file"):
                    entry = emitted_training_maps.setdefault(kid, {
                        "map": "version/v8/kernel_maps/" + provider["_source_file"],
                        "sources": sorted(provider["impl"]["sources"]),
                        "calls": 0, "scalar_bindings": [],
                    })
                    entry["calls"] += 1
                    constants = (op.get("params") or {}).get("call_constants", {})
                    entry["scalar_bindings"].append(sorted((k, str(v)) for k, v in constants.items()))
            if op.get("loss_value_tensor") is not None:
                loss_tid = op["loss_value_tensor"]
                if (op.get("role") != "loss_seed" or loss_tid not in io_outputs.values()
                        or loss_tid not in tvars_f32 or tensor_numel.get(loss_tid) != 1):
                    raise ValueError("invalid declared scalar loss publication")
                ap("    g_loss_scalar[0] = %s[0];" % tvars_f32[loss_tid])
            if phase.startswith("backward"):
                inj_tid: Optional[str] = None
                for _k, _tid in _sorted_pool_items(io_outputs):
                    if isinstance(_tid, str) and _tid in tvars_f32 and int(tensor_numel.get(_tid, 0) or 0) > 0:
                        inj_tid = _tid
                        break
                if inj_tid is not None:
                    inj_var = tvars_f32[inj_tid]
                    inj_numel = int(tensor_numel.get(inj_tid, 0) or 0)
                    ap("#if CK_RUNTIME_FAULT_INJECT")
                    ap("    if ((CK_RUNTIME_FAULT_INJECT != 0) && (CK_FAULT_INJECT_OP_ID == %s)) {" % op_id)
                    ap("        /* Deliberate +1 write for diagnostics: hit tail canary deterministically. */")
                    ap("        g_memory[CK_TRAIN_TOTAL_FLOATS] = 123.0f;")
                    ap("    }")
                    ap("#endif")
            ap("    call_count++;")
            if trace_canary:
                ap("    if (ck_train_check_canaries(\"trace_after_op_%s\", &first) != 0) {" % op_id)
                ap("        if (failed_op_id != NULL) *failed_op_id = %s;" % op_id)
                ap("        if (first_corrupt_idx != NULL) *first_corrupt_idx = first;")
                ap("        return -2;")
                ap("    }")
            idx += 1

        if previous_forward is not None:
            ap(f"    CK_OBSERVE(0, {previous_forward});")
        if phase == "backward":
            ap("    CK_OBSERVE(2, 0);")
        if float_inputs and phase == "forward":
            ap("    g_float_forward_ready = 1;")
        if native_context_specs:
            if phase == "forward":
                ap("    g_native_forward_ready = 1;")
            elif phase in ("backward", "backward_trace"):
                ap("    g_native_backward_ready = 1;")
        ap("    return call_count;")
        ap("}")
        ap("")

    if float_inputs:
        ap("int ck_train_set_float_inputs_ex(const float *inputs, size_t count) {")
        if native_context_specs:
            ap("    g_native_forward_ready = g_native_backward_ready = 0;")
        ap("    g_float_inputs_ready = 0;")
        if input_gradients:
            ap("    g_input_gradients_ready = 0;")
        ap("    g_float_forward_ready = 0;")
        ap("    if (!g_memory || !inputs || count != (size_t)%d) return -1;" % float_offset)
        ap("    uintptr_t begin = (uintptr_t)inputs;")
        ap("    if (begin %% _Alignof(float) != 0 || begin > UINTPTR_MAX - (size_t)%d * sizeof(float)) return -2;" % float_offset)
        ap("    uintptr_t end = begin + (size_t)%d * sizeof(float);" % float_offset)
        ap("    uintptr_t arena = (uintptr_t)g_memory;")
        ap("    if (begin < arena + g_memory_floats * sizeof(float) && arena < end) return -2;")
        ap("    for (size_t i = 0; i < count; ++i) if (!isfinite(inputs[i])) return -3;")
        for item in float_inputs:
            ap("    memcpy(%s, inputs + %d, (size_t)%d * sizeof(float));" %
               (tvars_f32[item["tensor"]], item["offset"], item["count"]))
        ap("    g_float_inputs_ready = 1;")
        ap("    return %d;" % float_offset)
        ap("}")
        ap("")

    emit_ops("ck_train_forward_step", forward_ops, "forward")
    # Loss seeds are deliberately separate from forward-only feature execution.
    # Evaluation executes the declared scalar loss/seed, never parameter VJPs or
    # an optimizer update. The seed may refresh d_logits and its own scratch.
    evaluation_loss_ops = [op for op in backward_ops if op.get("role") == "loss_seed"]
    emit_ops("ck_train_eval_loss_step", evaluation_loss_ops if len(evaluation_loss_ops) == 1 else [], "evaluation_loss")
    ap("int ck_train_eval_step(float *loss_out) {")
    ap("    if (g_memory == NULL || loss_out == NULL) return -1;")
    ap("    g_loss_scalar[0] = NAN;")
    if len(evaluation_loss_ops) != 1:
        ap("    return -3; /* Evaluation requires one declared scalar loss seed. */")
    else:
        ap("    int fwd = ck_train_forward_step();")
        ap("    if (fwd < 0) return fwd;")
        ap("    int loss = ck_train_eval_loss_step();")
        ap("    if (loss <= 0) return loss < 0 ? loss : -3;")
        ap("    if (!isfinite(g_loss_scalar[0])) return -4;")
        ap("    *loss_out = g_loss_scalar[0];")
        ap("    return fwd + loss;")
    ap("}")
    ap("")
    emit_ops("ck_train_backward_step", backward_ops, "backward")
    emit_ops("ck_train_backward_step_trace", backward_ops, "backward_trace", trace_canary=True)

    ap("int ck_train_optimizer_step(float lr) {")
    if native_context_specs:
        ap("    if (!g_native_contexts_ready || !g_native_backward_ready) return -6;")
        ap("    g_native_forward_ready = g_native_backward_ready = 0;")
    if "adamw_update_f32" not in used_decl:
        ap("    (void)lr;")
        ap("    /* adamw_update_f32 is unavailable; optimizer kernel call path is disabled. */")
        ap("    return 0;")
    elif not opt_pairs:
        ap("    (void)lr;")
        ap("    /* No grad.weight.* tensors available for optimizer updates. */")
        ap("    return 0;")
    else:
        ap("    const float beta1 = (float)CK_ADAMW_BETA1;")
        ap("    const float beta2 = (float)CK_ADAMW_BETA2;")
        ap("    const float eps = (float)CK_ADAMW_EPS;")
        ap("    const float weight_decay = (float)CK_ADAMW_WEIGHT_DECAY;")
        ap("    const float max_grad_norm = (float)CK_MAX_GRAD_NORM;")
        ap("    int call_count = 0;")
        ap("    /* Parameter gradients are already a token-weighted mean. */")
        if muon_shapes:
            ap("    if (max_grad_norm != 0.0f || !isfinite(lr) || lr < 0.0f) return -7;")
            for name, grad, weight, moment, variance, count in opt_pairs:
                if name not in muon_shapes:
                    ap(f"    for (size_t j = 0; j < {count}; ++j) {{")
                    ap(f"        if (!isfinite({grad}[j]) || !isfinite({weight}[j]) || "
                       f"!isfinite({moment}[j]) || !isfinite({variance}[j]) || {variance}[j] < 0.0f) return -8;")
                    ap("    }")
            for i, (name, grad, weight, moment, _, _) in enumerate(opt_pairs):
                if name in muon_shapes:
                    rows, cols, need = muon_shapes[name]
                    ap(f"    static float candidate_{i}[{need}];")
                    ap(f"    if (ck_muon_prepare_f32({grad}, {weight}, {moment}, candidate_{i}, "
                       f"{need}, {rows}, {cols}, lr, weight_decay) != 0) return -8;")
        ap("    g_opt_step += 1;")
        if skipped_opt_non_fp32:
            ap("    /* skipped non-fp32 optimizer params: %d */" % len(skipped_opt_non_fp32))

        if muon_shapes:
            for i, (name, grad, weight, moment, variance, numel) in enumerate(opt_pairs):
                if name in muon_shapes:
                    ap(f"    memcpy({weight}, candidate_{i}, {numel} * sizeof(float));")
                    ap(f"    memcpy({moment}, candidate_{i} + {numel}, {numel} * sizeof(float));")
                else:
                    ap(f"    adamw_update_f32({grad}, {weight}, {moment}, {variance}, {numel}, "
                       "lr, beta1, beta2, eps, weight_decay, g_opt_step);")
            ap(f"    call_count = {len(opt_pairs)};")
        elif "adamw_clip_update_multi_f32" in used_decl and len(opt_pairs) > 0:
            ap("    /* Fused multi-tensor AdamW + per-tensor norm clip update. */")
            ap("    float *grads[%d] = {%s};" % (len(opt_pairs), ", ".join([gvar for (_wname, gvar, _wvar, _mvar, _vvar, _numel) in opt_pairs])))
            ap("    float *weights[%d] = {%s};" % (len(opt_pairs), ", ".join([wvar for (_wname, _gvar, wvar, _mvar, _vvar, _numel) in opt_pairs])))
            ap("    float *m_states[%d] = {%s};" % (len(opt_pairs), ", ".join([mvar for (_wname, _gvar, _wvar, mvar, _vvar, _numel) in opt_pairs])))
            ap("    float *v_states[%d] = {%s};" % (len(opt_pairs), ", ".join([vvar for (_wname, _gvar, _wvar, _mvar, vvar, _numel) in opt_pairs])))
            ap("    size_t numels[%d] = {%s};" % (len(opt_pairs), ", ".join(["(size_t)%d" % int(numel) for (_wname, _gvar, _wvar, _mvar, _vvar, numel) in opt_pairs])))
            ap("    adamw_clip_update_multi_f32(grads, weights, m_states, v_states, numels, %d, lr, beta1, beta2, eps, weight_decay, max_grad_norm, g_opt_step);" % len(opt_pairs))
            ap("    call_count += %d;" % len(opt_pairs))
        else:
            for wname, gvar, wvar, mvar, vvar, numel in opt_pairs:
                n_expr = str(int(numel))
                ap("    /* AdamW update: %s */" % wname)
                if "gradient_clip_norm_f32" in used_decl:
                    ap("    gradient_clip_norm_f32(%s, (size_t)%s, max_grad_norm);" % (gvar, n_expr))
                ap("    adamw_update_f32(%s, %s, %s, %s, (size_t)%s, lr, beta1, beta2, eps, weight_decay, g_opt_step);" % (
                    gvar, wvar, mvar, vvar, n_expr
                ))
                ap("    call_count++;")
        ap("    return call_count;")
    ap("}")
    ap("")
    ap("int ck_train_flush_optimizer(float lr) {")
    ap("    if (g_accum_step <= 0) return 0;")
    ap("    double t_opt0 = ck_now_ms();")
    ap("    g_last_grad_norm = ck_train_compute_global_grad_norm();")
    ap("    int opt = ck_train_optimizer_step(lr);")
    ap("    double t_opt1 = ck_now_ms();")
    ap("    double opt_ms = t_opt1 - t_opt0;")
    ap("    g_accum_step = 0;")
    ap("    g_accum_tokens = 0;")
    ap("    ck_zero_grad();")
    ap("    g_last_step_ms = opt_ms;")
    ap("    g_last_fwd_ms = 0.0;")
    ap("    g_last_bwd_ms = 0.0;")
    ap("    g_last_opt_ms = opt_ms;")
    ap("    g_last_fwd_calls = 0;")
    ap("    g_last_bwd_calls = 0;")
    ap("    g_last_opt_calls = opt;")
    ap("    g_last_opt_applied = (opt > 0) ? 1 : 0;")
    ap("    g_total_step_ms += opt_ms;")
    ap("    g_total_opt_ms += opt_ms;")
    ap("    if (opt > 0) g_profile_optimizer_steps += 1;")
    ap("    return opt;")
    ap("}")
    ap("")
    ap("int ck_train_get_accum_counter(void) { return g_accum_step; }")
    ap("int ck_train_get_accum_steps(void) { return CK_GRAD_ACCUM_STEPS; }")
    ap("int ck_train_set_accum_counter(int accum_step) {")
    ap("    if (accum_step < 0) accum_step = 0;")
    ap("    if (CK_GRAD_ACCUM_STEPS > 0) accum_step = accum_step % CK_GRAD_ACCUM_STEPS;")
    ap("    g_accum_step = accum_step;")
    ap("    return g_accum_step;")
    ap("}")
    ap("int64_t ck_train_get_accum_tokens(void) { return g_accum_tokens; }")
    ap("int64_t ck_train_set_accum_tokens(int64_t accum_tokens) {")
    ap("    if (accum_tokens < 0) accum_tokens = 0;")
    ap("    g_accum_tokens = accum_tokens;")
    ap("    return g_accum_tokens;")
    ap("}")
    ap("int ck_train_get_opt_step(void) { return g_opt_step; }")
    ap("int ck_train_set_opt_step(int opt_step) {")
    ap("    if (opt_step < 0) opt_step = 0;")
    ap("    g_opt_step = opt_step;")
    ap("    return g_opt_step;")
    ap("}")
    ap("void ck_train_reset_profile(void) {")
    ap("    g_profile_steps = 0;")
    ap("    g_profile_optimizer_steps = 0;")
    ap("    g_last_step_ms = 0.0;")
    ap("    g_last_fwd_ms = 0.0;")
    ap("    g_last_bwd_ms = 0.0;")
    ap("    g_last_opt_ms = 0.0;")
    ap("    g_last_fwd_calls = 0;")
    ap("    g_last_bwd_calls = 0;")
    ap("    g_last_opt_calls = 0;")
    ap("    g_last_opt_applied = 0;")
    ap("    g_last_grad_norm = 0.0f;")
    ap("    g_total_step_ms = 0.0;")
    ap("    g_total_fwd_ms = 0.0;")
    ap("    g_total_bwd_ms = 0.0;")
    ap("    g_total_opt_ms = 0.0;")
    ap("}")
    ap("int ck_train_get_last_step_profile(double *step_ms, double *fwd_ms, double *bwd_ms, double *opt_ms, int *fwd_calls, int *bwd_calls, int *opt_calls, int *opt_applied) {")
    ap("    if (step_ms != NULL) *step_ms = g_last_step_ms;")
    ap("    if (fwd_ms != NULL) *fwd_ms = g_last_fwd_ms;")
    ap("    if (bwd_ms != NULL) *bwd_ms = g_last_bwd_ms;")
    ap("    if (opt_ms != NULL) *opt_ms = g_last_opt_ms;")
    ap("    if (fwd_calls != NULL) *fwd_calls = g_last_fwd_calls;")
    ap("    if (bwd_calls != NULL) *bwd_calls = g_last_bwd_calls;")
    ap("    if (opt_calls != NULL) *opt_calls = g_last_opt_calls;")
    ap("    if (opt_applied != NULL) *opt_applied = g_last_opt_applied;")
    ap("    return 0;")
    ap("}")
    ap("int ck_train_get_last_step_grad_norm(float *grad_norm) {")
    ap("    if (grad_norm != NULL) *grad_norm = g_last_grad_norm;")
    ap("    return 0;")
    ap("}")
    ap("int ck_train_get_cumulative_profile(double *total_ms, double *fwd_ms, double *bwd_ms, double *opt_ms, int *steps, int *optimizer_steps) {")
    ap("    if (total_ms != NULL) *total_ms = g_total_step_ms;")
    ap("    if (fwd_ms != NULL) *fwd_ms = g_total_fwd_ms;")
    ap("    if (bwd_ms != NULL) *bwd_ms = g_total_bwd_ms;")
    ap("    if (opt_ms != NULL) *opt_ms = g_total_opt_ms;")
    ap("    if (steps != NULL) *steps = g_profile_steps;")
    ap("    if (optimizer_steps != NULL) *optimizer_steps = g_profile_optimizer_steps;")
    ap("    return 0;")
    ap("}")
    ap("")

    ap("static inline int ck_clamp_active_tokens(int valid_tokens) {")
    ap("    if (valid_tokens < 1) return 1;")
    ap("    if (valid_tokens > CK_NUM_TOKENS) return CK_NUM_TOKENS;")
    ap("    return valid_tokens;")
    ap("}")
    ap("")
    ap("static int ck_train_set_batch_inputs_impl(const int32_t *token_ids, const int32_t *targets, int valid_tokens, const int32_t *integer_inputs, size_t integer_count) {")
    if native_context_specs:
        ap("    g_native_forward_ready = g_native_backward_ready = 0;")
    ap("    if (integer_count != (size_t)%d) return -2;" % integer_offset)
    if integer_inputs:
        ap("    if (!integer_inputs || (uintptr_t)integer_inputs %% sizeof(int32_t) != 0 || (uintptr_t)integer_inputs > UINTPTR_MAX - (size_t)%d * sizeof(int32_t)) return -2;" % integer_offset)

    if cfg.get("train_batch_policy") == "fixed":
        vocab = int(cfg.get("vocab_size", 0))
        if vocab <= 0:
            raise ValueError("fixed training batch requires positive vocabulary capacity")
        ap("    if (!token_ids || !targets || valid_tokens != CK_NUM_TOKENS) return -2;")
        ap("    for (int i = 0; i < CK_NUM_TOKENS; ++i) if (token_ids[i] < 0 || token_ids[i] >= %d || targets[i] < 0 || targets[i] >= %d) return -2;" % (vocab, vocab))
    for item in integer_inputs:
        ap("    memcpy(%s, integer_inputs + %d, (size_t)%d * sizeof(int32_t));" %
           (tvars_i32[item["tensor"]], item["offset"], item["count"]))
    ap("    const int active = ck_clamp_active_tokens(valid_tokens);")
    ap("    if (token_ids != NULL) {")
    if token_input_i32_vars:
        for var in sorted(set(token_input_i32_vars)):
            ap("        memcpy(%s, token_ids, sizeof(int32_t) * (size_t)active);" % var)
            ap("        if (active < CK_NUM_TOKENS) memset(%s + active, 0, sizeof(int32_t) * (size_t)(CK_NUM_TOKENS - active));" % var)
    else:
        ap("        memcpy(g_dummy_i32, token_ids, sizeof(int32_t) * (size_t)active);")
        ap("        if (active < CK_NUM_TOKENS) memset(g_dummy_i32 + active, 0, sizeof(int32_t) * (size_t)(CK_NUM_TOKENS - active));")
    ap("    }")
    ap("    if (targets != NULL) {")
    if target_input_i32_vars:
        for var in sorted(set(target_input_i32_vars)):
            ap("        memcpy(%s, targets, sizeof(int32_t) * (size_t)active);" % var)
            ap("        if (active < CK_NUM_TOKENS) memset(%s + active, 0, sizeof(int32_t) * (size_t)(CK_NUM_TOKENS - active));" % var)
    else:
        ap("        memcpy(g_dummy_i32, targets, sizeof(int32_t) * (size_t)active);")
        ap("        if (active < CK_NUM_TOKENS) memset(g_dummy_i32 + active, 0, sizeof(int32_t) * (size_t)(CK_NUM_TOKENS - active));")
    ap("    }")
    ap("    g_active_tokens = active;")
    ap("    return active;")
    ap("}")
    ap("")
    ap("int ck_train_set_batch_with_i32_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens, const int32_t *integer_inputs, size_t integer_count) {")
    ap("    return ck_train_set_batch_inputs_impl(token_ids, targets, valid_tokens, integer_inputs, integer_count);")
    ap("}")
    ap("int ck_train_set_batch_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens) {")
    ap("    return ck_train_set_batch_inputs_impl(token_ids, targets, valid_tokens, NULL, 0);")
    ap("}")
    ap("int ck_train_set_batch(const int32_t *token_ids, const int32_t *targets) {")
    ap("    return ck_train_set_batch_ex(token_ids, targets, CK_NUM_TOKENS);")
    ap("}")
    ap("")

    ap("int ck_train_step_with_i32_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens, const int32_t *integer_inputs, size_t integer_count, float *loss_out, float lr) {")
    if input_gradients:
        ap("    g_input_gradients_ready = 0;")
    ap("    double t_step0 = ck_now_ms();")
    ap("    g_last_opt_applied = 0;")
    ap("    g_last_opt_calls = 0;")
    ap("    int batch_status = ck_train_set_batch_inputs_impl(token_ids, targets, valid_tokens, integer_inputs, integer_count);")
    ap("    if (batch_status < 0) return batch_status;")
    ap("    /*")
    ap("     * Grad-accum window contract (must match PyTorch):")
    ap("     * - zero grads once at window start")
    ap("     * - maintain a token-weighted gradient mean across micro-steps")
    ap("     * - run optimizer exactly at accumulation boundary")
    ap("     */")
    ap("    if (g_accum_step <= 0) {")
    ap("        /* Window start: clear param + activation grad buffers. */")
    ap("        ck_zero_grad();")
    ap("    } else {")
    ap("        /* Mid-window micro-step: keep param-grad accumulation, reset activation/tmp-grad buffers. */")
    ap("        ck_zero_grad_activations();")
    ap("        ck_zero_tmp_grads();")
    ap("    }")
    ap("    int first = -1;")
    ap("    if (CK_RUNTIME_CANARY_CHECKS) ck_train_plant_canaries();")
    ap("    double t_fwd0 = ck_now_ms();")
    ap("    int fwd = ck_train_forward_step();")
    ap("    if (fwd < 0) { ck_zero_grad(); g_accum_step = 0; g_accum_tokens = 0; return fwd; }")
    ap("    double t_fwd1 = ck_now_ms();")
    ap("    if (CK_RUNTIME_CANARY_CHECKS && ck_train_check_canaries(\"step_forward\", &first) != 0) return -1000 - first;")
    ap("    double t_bwd0 = ck_now_ms();")
    if opt_pairs:
        ap("    /* Convert the retained weighted mean so adding this batch's mean can be reweighted exactly. */")
        ap("    if (g_accum_tokens > 0) {")
        ap("        const float old_scale = (float)g_accum_tokens / (float)g_active_tokens;")
        for _wname, gvar, _wvar, _mvar, _vvar, numel in opt_pairs:
            ap("        for (size_t gi = 0; gi < (size_t)%d; ++gi) %s[gi] *= old_scale;" % (int(numel), gvar))
        ap("    }")
    ap("    int bwd = ck_train_backward_step();")
    ap("    if (bwd < 0) { ck_zero_grad(); g_accum_step = 0; g_accum_tokens = 0; return bwd; }")
    if opt_pairs:
        ap("    {")
        ap("        const int64_t total_tokens = g_accum_tokens + (int64_t)g_active_tokens;")
        ap("        const float mean_scale = (float)g_active_tokens / (float)total_tokens;")
        for _wname, gvar, _wvar, _mvar, _vvar, numel in opt_pairs:
            ap("        for (size_t gi = 0; gi < (size_t)%d; ++gi) %s[gi] *= mean_scale;" % (int(numel), gvar))
        ap("        g_accum_tokens = total_tokens;")
        ap("    }")
    ap("    double t_bwd1 = ck_now_ms();")
    ap("    if (CK_RUNTIME_CANARY_CHECKS && ck_train_check_canaries(\"step_backward\", &first) != 0) return -1100 - first;")
    ap("    g_last_grad_norm = ck_train_compute_global_grad_norm();")
    ap("    g_accum_step += 1;")
    ap("    int opt = 0;")
    ap("    int opt_applied = 0;")
    ap("    double opt_ms = 0.0;")
    ap("    if (g_accum_step >= CK_GRAD_ACCUM_STEPS) {")
    ap("        /* Boundary reached: apply one optimizer update per window. */")
    ap("        double t_opt0 = ck_now_ms();")
    ap("        opt = ck_train_optimizer_step(lr);")
    if muon_shapes:
        ap("        if (opt < 0) { ck_zero_grad(); g_accum_step = 0; g_accum_tokens = 0; return opt; }")
    ap("        double t_opt1 = ck_now_ms();")
    ap("        opt_ms = t_opt1 - t_opt0;")
    ap("        opt_applied = 1;")
    ap("        g_accum_step = 0;")
    ap("        g_accum_tokens = 0;")
    ap("        if (CK_RUNTIME_CANARY_CHECKS && ck_train_check_canaries(\"step_optimizer\", &first) != 0) return -1200 - first;")
    ap("    }")
    ap("    double t_step1 = ck_now_ms();")
    ap("    g_last_step_ms = t_step1 - t_step0;")
    ap("    g_last_fwd_ms = t_fwd1 - t_fwd0;")
    ap("    g_last_bwd_ms = t_bwd1 - t_bwd0;")
    ap("    g_last_opt_ms = opt_ms;")
    ap("    g_last_fwd_calls = fwd;")
    ap("    g_last_bwd_calls = bwd;")
    ap("    g_last_opt_calls = opt;")
    ap("    g_last_opt_applied = opt_applied;")
    ap("    g_profile_steps += 1;")
    ap("    g_total_step_ms += g_last_step_ms;")
    ap("    g_total_fwd_ms += g_last_fwd_ms;")
    ap("    g_total_bwd_ms += g_last_bwd_ms;")
    ap("    g_total_opt_ms += g_last_opt_ms;")
    ap("    if (opt_applied && opt > 0) g_profile_optimizer_steps += 1;")
    ap("    if (loss_out != NULL) {")
    ap("        *loss_out = g_loss_scalar[0];")
    ap("    }")
    if input_gradients:
        ap("    g_input_gradients_ready = 1;")
    ap("    return fwd + bwd + opt;")
    ap("}")
    ap("")
    ap("int ck_train_step_ex(const int32_t *token_ids, const int32_t *targets, int valid_tokens, float *loss_out, float lr) {")
    ap("    return ck_train_step_with_i32_ex(token_ids, targets, valid_tokens, NULL, 0, loss_out, lr);")
    ap("}")
    ap("int ck_train_step(const int32_t *token_ids, const int32_t *targets, float *loss_out, float lr) {")
    ap("    return ck_train_step_ex(token_ids, targets, CK_NUM_TOKENS, loss_out, lr);")
    ap("}")
    ap("")

    summary = {
        "evaluation_loss_ops": len(evaluation_loss_ops),
        "evaluation_entry": "ck_train_eval_step",
        "float_inputs": float_inputs,
        "input_gradient_order": input_gradient_order,
        "input_gradient_snapshot_floats": gradient_count,
        "native_contexts": native_context_specs,
        "float_input_count": float_offset,
        "zero_input_order": zero_input_order,
        "zero_input_policy": "each_forward",
        "integer_inputs": integer_inputs,
        "integer_constants": integer_constants,
        "integer_input_count": integer_offset,
        "forward_ops": len(forward_ops),
        "backward_ops": len(backward_ops),
        "bridge_lowering": bridge_lowering,
        "explicit_forward_bridge_plans": int(explicit_forward_bridge_plans),
        "explicit_backward_bridge_plans": int(explicit_backward_bridge_plans),
        "checkpoint_rematerialize_ops": int(checkpoint_rematerialize_ops),
        "batched_grad_accumulate_calls": int(batched_grad_accumulate_calls),
        "batched_grad_accumulate_tensors": int(batched_grad_accumulate_tensors),
        "callable_kernels": len(used_decl),
        "declared_kernel_providers": {
            kid: declaration[0] for kid, declaration in sorted(used_decl.items())
        },
        "optimizer_pairs": len(opt_pairs),
        "muon_parameters": sorted(muon_shapes),
        "muon_candidate_bytes": 4 * muon_scratch,
        "runtime_contract_sha256": runtime_contract_sha256,
        "parameter_gradient_order": [wname for (wname, _gvar, _wvar, _mvar, _vvar, _numel) in sorted(opt_pairs, key=lambda x: x[0])],
        "parameter_gradient_numel": [int(_numel) for (_wname, _gvar, _wvar, _mvar, _vvar, _numel) in sorted(opt_pairs, key=lambda x: x[0])],
        "parameter_gradient_snapshot_floats": int(parameter_gradient_snapshot_floats),
        "optimizer_skipped_non_fp32": skipped_opt_non_fp32,
        "init_weight_count": len(init_weight_specs),
        "init_weight_order": [wname for (wname, _wvar, _numel) in init_weight_specs],
        "init_weight_numel": [int(_numel) for (_wname, _wvar, _numel) in init_weight_specs],
        "tensor_numel_count": len(tensor_numel),
        "memory_total_floats": int(layout_info["total_floats"]),
        "bf16_auxiliary_storage": [
            {"tensor": tid, "elements": tensor_numel[tid], "bytes": tensor_numel[tid] * 2,
             "offset_bytes": tensor_offsets[tid] * 4, "checkpointed": False}
            for tid in sorted(tvars_bf16)
        ],
        "memory_regions": sorted(list(region_offsets.keys())),
        "tensor_slot_count": len(slot_rows),
        "canary_range_count": len(canary_ranges),
        "canary_tail_floats": 16,
        "exec_plan_schema": exec_plan_info.get("schema"),
        "exec_plan_runtime": exec_plan_info.get("runtime"),
        "exec_plan_ops": len(exec_plan_by_op),
        "weight_snapshot_floats": int(weight_snapshot_floats),
        "activation_snapshot_floats": int(activation_snapshot_floats),
        "optimizer_state_snapshot_floats": int(optimizer_state_snapshot_floats),
        "accum_snapshot_floats": int(accum_snapshot_floats),
        "training_ir_sha256": training_digest(ir2),
        "gradient_edges": gradient_edges,
        "accum_snapshot_regions": {
            region: list(region_offsets[region]) for region in ("grads", "grad_activations")
            if region in region_offsets
        },
        "tensor_slots": [
            {
                "index": int(i),
                "name": str(row["name"]),
                "offset": int(row["offset"]),
                "numel": int(row["numel"]),
                "section": str(row["section"]),
                "writable_fwd": int(row["writable_fwd"]),
                "writable_bwd": int(row["writable_bwd"]),
            }
            for i, row in enumerate(slot_rows)
        ],
        "canary_ranges": [
            {
                "index": int(i),
                "start": int(start),
                "length": int(length),
                "left_slot_idx": int(left),
                "right_slot_idx": int(right),
                "left_slot": (str(slot_rows[left]["name"]) if (left >= 0 and left < len(slot_rows)) else None),
                "right_slot": (str(slot_rows[right]["name"]) if (right >= 0 and right < len(slot_rows)) else None),
            }
            for i, (start, length, left, right) in enumerate(canary_ranges)
        ],
        "backward_op_trace": [
            {
                "op_id": int(op.get("op_id", -1)),
                "op": str(op.get("op", "")),
                "kernel_id": str(op.get("kernel_id", "")),
            }
            for op in backward_ops
        ],
        "emitted_training_maps": emitted_training_maps,
        "skipped_ops": skipped_ops,
    }
    return ("\n".join(lines), summary)


def main() -> int:
    p = argparse.ArgumentParser(description="Generate compile-ready v7 training C runtime skeleton from IR2.")
    p.add_argument("--ir2", type=Path, required=True, help="Path to ir2_train_backward_*.json")
    p.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY, help="Kernel registry JSON path")
    p.add_argument("--manifest", type=Path, default=None, help="Optional weights manifest for exact optimizer numel mapping")
    p.add_argument("--layout", type=Path, required=True, help="Path to layout_train.json (authoritative offsets)")
    p.add_argument("--exec-plan", type=Path, default=None, help="Optional train_exec_plan.json (dispatch metadata)")
    p.add_argument("--output", type=Path, required=True, help="Output C file path")
    p.add_argument("--summary-out", type=Path, default=None, help="Optional summary JSON")
    args = p.parse_args()

    ir2 = _load_json(args.ir2)
    reg = _load_json(args.registry)
    manifest = _load_json(args.manifest) if args.manifest is not None else None
    layout = _load_json(args.layout) if args.layout is not None else None
    exec_plan = _load_json(args.exec_plan) if args.exec_plan is not None else None
    c_src, summary = generate_c(ir2, reg, manifest=manifest, layout=layout, exec_plan=exec_plan)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(c_src, encoding="utf-8")
    print("Generated C: %s" % args.output)
    print("forward_ops=%d backward_ops=%d callable_kernels=%d skipped=%d" % (
        summary["forward_ops"],
        summary["backward_ops"],
        summary["callable_kernels"],
        len(summary["skipped_ops"]),
    ))

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Summary: %s" % args.summary_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
