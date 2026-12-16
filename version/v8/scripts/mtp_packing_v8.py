"""Optional weight-only packing for checked token graphs. All arithmetic at replay is native."""
import copy
import math

import numpy as np


def storage_bytes(shape, dtype):
    block, size = {"F32": (1, 4), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q8_K": (256, 292)}[dtype]
    if shape[-1] % block:
        raise ValueError(f"{dtype} requires complete {block}-element rows")
    return math.prod(shape) // block * size


def packed_graph(graph, *, q8_activations=False, q8_experts=False):
    found_experts = False
    g = copy.deepcopy(graph)
    block = g.circuit["block_types"]["block"]
    nodes = block["header"] + block["body"]["ops"] + block["footer"]
    routing = {op["graph_slots"]["inputs"]["logits"] for op in nodes
               if op["op"] in ("sigmoid_topk_router_checked", "grouped_sigmoid_router_checked")}
    for node in nodes:
        if node["id"] in routing:
            continue
        p = node["params"]
        refs = node.get("weight_refs", {})

        def bind(port, dtype="Q8_0"):
            key = refs[port]
            shape, old = g.weights[key]
            if old != "F32":
                raise ValueError("expected unique FP32 source for " + key)
            g.weights[key] = (shape, dtype)
            return storage_bytes(shape, dtype)

        if node["kernel"] == "audio_text_embedding_token_major_f32":
            node.update(op="embedding_lookup_q8_0_checked", kernel="embedding_lookup_q8_0_checked_f32")
            p["call_constants"] = dict(ids_elements=p["T"], table_bytes=bind("table"),
                                       output_elements=p["T"]*p["C"], tokens=p["T"],
                                       vocabulary=p["V"], width=p["C"])
        elif node["kernel"] == "linear_rows_checked_no_bias_f32":
            node.update(op="linear_rows_q8_0_checked", kernel="linear_rows_q8_0_checked_f32")
            p["call_constants"] = dict(rows=p["M"], width=p["K"], channels=p["N"],
                                       input_elements=p["M"]*p["K"], output_elements=p["M"]*p["N"],
                                       weight_bytes=bind("weight"))
            if q8_activations:
                node["kernel"] = "linear_rows_q8_0_checked_q8_activation"
                p["call_constants"]["activation_bytes"] = p["M"] * (p["K"] // 32 * 34 + p["N"] * 4)
        elif node["kernel"] == "routed_swiglu_experts_checked_f32":
            node["kernel"] = "routed_swiglu_experts_checked_q4_k_q8_0"
            found_experts = True
            if q8_experts:
                node["kernel"] += "_q8_activation"
                c = p["call_constants"]
                hidden = storage_bytes([c["hidden_dim"]], "Q8_K")
                down = storage_bytes([c["inner"]], "Q8_0")
                p["W"] += c["top_k"] * ((hidden + down + 3) // 4)
                c["work_elements"] = p["W"]
            size = bind("gate", "Q4_K")
            if bind("up", "Q4_K") != size:
                raise ValueError("inconsistent expert banks")
            p["call_constants"].update(matrix_bytes=size, down_matrix_bytes=bind("down"))
    if q8_experts and not found_experts:
        raise ValueError("Q8 experts require routed SwiGLU")
    return g


def half_scale(x):
    with np.errstate(over="ignore"):
        s = x.astype("<f2")
    s[(s == 0) & (x > 0)] = np.finfo(np.float16).smallest_subnormal
    if not np.isfinite(s).all():
        raise ValueError("unrepresentable packed scale")
    return s


def pack(a, dtype):
    if dtype == "F32":
        return a
    size = storage_bytes(a.shape, dtype)
    if dtype == "Q8_0":
        x = a.reshape(-1, 32)
        scale = half_scale(np.abs(x).max(axis=1, keepdims=True)/127)
        out = np.empty((size//34, 34), "u1")
        out[:, :2] = scale.view("u1")
        out[:, 2:] = np.rint(x / np.where(scale == 0, 1, scale)).clip(-127, 127).astype("i1")
        return out
    # Eight affine groups per K block. Pack the upper two scale bits into the
    # first eight bytes, with the low nibbles of groups 4..7 sharing a byte.
    x = a.reshape(-1, 8, 32)
    lo = np.maximum(-x.min(axis=2), 0)
    scales = (np.maximum(x.max(axis=2), 0) + lo)/15
    out = np.empty((size//144, 144), "u1")

    def encode(values, offset):
        d = half_scale(values.max(axis=1, keepdims=True)/63)
        out[:, offset:offset+2] = d.view("u1")
        codes = np.rint(values/np.where(d == 0, 1, d)).clip(0, 63).astype("u1")
        out[:, 4+offset*2:8+offset*2] = codes[:, :4] | ((codes[:, 4:] >> 4) << 6)
        return codes, (codes*d.astype("f4"))[:, :, None]

    s, step = encode(scales, 0)
    m, bias = encode(lo, 2)
    out[:, 12:16] = (s[:, 4:] & 15) | (m[:, 4:] << 4)
    q = np.rint((x+bias)/np.where(step == 0, 1, step)).clip(0, 15).astype("u1")
    out[:, 16:] = (q[:, ::2] | (q[:, 1::2] << 4)).reshape(-1, 128)
    return out
