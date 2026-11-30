"""Author one Inkling JointSchemaHead question on supplied FP32 backbone rows."""

from math import sqrt

from version.v8.scripts.checked_circuit_authoring_v8 import (
    declared_f32_weight_shapes, indexed_scaled_dot, linear,
)


def build_circuit(options, context, *, channels=2304, width=512, heads=8):
    if any(type(n) is not int or not 1 <= n <= limit for n, limit in (
        (options, 128), (context, 64), (channels, 4096), (width, 1024), (heads, 32),
    )) or width % heads:
        raise ValueError("unsupported Inkling joint head geometry")

    rows = options + 1
    shapes = {
        "decision_and_options": [rows, channels], "evidence_rows": [context, channels],
        "type_ids": [rows], "query_span": [1, 2], "option_spans": [options, 2], "owner": [options],
    }
    ops = []

    def append(name, op, kernel, inputs, shape, params, weights=None):
        shapes[name] = shape
        item = {"id": name, "op": op, "kernel": kernel, "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": {"output": name}}, "params": params}
        if weights:
            item["weight_refs"] = weights
        ops.append(item)
        return name

    def project(name, source, count, inp, out, weights):
        shapes[name] = [count, out]
        ops.append(linear(name, source, name, inp, out, count, weights))
        return name

    def norm(name, source, count, weights):
        size = count * width
        kind = "rmsnorm_rows_checked"
        return append(name, kind, kind + "_f32", {"input": source}, [count, width],
                      {"R": count, "C": width, "eps": 2.0 ** -23, "call_constants": {
                          "input_elements": size, "input_stride": width, "gamma_elements": width,
                          "output_elements": size, "output_stride": width, "rows": count, "width": width,
                      }}, {"gamma": weights + ".weight"})

    def add(name, left, right, count, cols):
        size = count * cols
        kind = "add_rows_checked"
        return append(name, kind, kind + "_f32", {"left": left, "right": right}, [count, cols],
                      {"N": size, "call_constants": {
                          "left_elements": size, "right_elements": size, "output_elements": size,
                          "elements": size,
                      }})

    def attention(name, query, memory, count, weights):
        q = project(name + "_q", query, rows, width, width, weights + ".q_proj")
        k = project(name + "_k", memory, count, width, width, weights + ".k_proj")
        v = project(name + "_v", memory, count, width, width, weights + ".v_proj")
        scratch = count + rows * width
        kind = "attention_cross_token_major_checked"
        attended = append(name + "_context", kind, kind + "_f32",
                          {"query": q, "key": k, "value": v}, [rows, width],
                          {"Q": rows, "S": count, "H": heads, "D": width // heads, "X": scratch,
                           "call_constants": {
                               "query_elements": rows * width, "key_elements": count * width,
                               "value_elements": count * width, "output_elements": rows * width,
                               "scratch_elements": scratch, "query_tokens": rows, "memory_tokens": count,
                               "heads": heads, "head_dim": width // heads,
                           }})
        return project(name + "_output", attended, rows, width, width, weights + ".out_proj")

    def gather(name, source, spans, count):
        kind = "token_span_mean_checked"
        return append(name, kind, kind + "_f32", {"input": source, "spans": "external:" + spans},
                      [count, width], {"T": rows, "S": count, "C": width, "call_constants": {
                          "input_elements": rows * width, "input_stride": width, "token_capacity": rows,
                          "valid_tokens": rows, "channels": width, "span_elements": 2 * count,
                          "span_count": count, "output_elements": count * width, "output_stride": width,
                      }})

    projected = project("query_rows", "external:decision_and_options", rows, channels, width, "proj_q")
    typed = append("type_rows", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
                   {"ids": "external:type_ids"}, [rows, width],
                   {"T": rows, "V": 2, "C": width, "call_constants": {
                       "id_elements": rows, "table_elements": 2 * width, "vocabulary": 2,
                       "channels": width, "table_stride": width, "output_elements": rows * width,
                       "tokens": rows, "output_stride": width,
                   }}, {"table": "type_emb.weight"})
    evidence = project("evidence_projected", "external:evidence_rows", context, channels, width, "proj_ctx")
    merged = add("typed_queries", projected, typed, rows, width)
    q = norm("cross_norm_query", merged, rows, "norm1_q")
    kv = norm("cross_norm_evidence", evidence, context, "norm1_kv")
    cross = attention("cross", q, kv, context, "cross_attn")
    cross_residual = add("cross_residual", merged, cross, rows, width)
    normalized = norm("self_norm", cross_residual, rows, "norm2")
    self_attention = attention("self", normalized, normalized, rows, "self_attn")
    residual = add("self_residual", cross_residual, self_attention, rows, width)
    activated_input = norm("mlp_norm", residual, rows, "norm3")
    inner = 2 * width
    up = project("up", activated_input, rows, width, inner, "ffn_up")
    activated = append("activated", "silu_strided_checked", "silu_strided_f32_checked",
                       {"input": up}, [rows, inner], {"R": rows, "C": inner, "call_constants": {
                           "silu_input_elements": rows * inner, "silu_input_stride": inner,
                           "silu_output_elements": rows * inner, "silu_output_stride": inner,
                           "silu_rows": rows, "silu_columns": inner,
                       }})
    down = project("down", activated, rows, inner, width, "ffn_down")
    final = norm("final", add("mlp_residual", residual, down, rows, width), rows, "norm_out")
    q = project("pointer_query", gather("decision_row", final, "query_span", 1), 1, width, width, "ptr_q")
    candidates = gather("candidate_rows", final, "option_spans", options)
    k = project("pointer_key", candidates, options, width, width, "ptr_k")
    bias = project("option_bias", candidates, options, width, 1, "opt_bias")
    shapes["pointer_dot"] = [options]
    ops.append(indexed_scaled_dot(
        "pointer_dot", q, k, "external:owner", "pointer_dot",
        groups=1, rows=options, channels=width, scale=1.0 / sqrt(width),
    ))
    add("scores", "pointer_dot", bias, options, 1)
    graph = {
        "version": 3, "name": "inkling_decision_joint_head", "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {
            "function": "ck_inkling_decision_joint_head",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["head"],
        "block_types": {"head": {"sequence": ["header", "body", "footer"], "header": [],
                                 "body": {"type": "dense", "ops": ops}, "footer": []}},
    }
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
        "head_dim": width // heads, "intermediate_size": inner,
        "context_length": max(rows, context), "max_seq_len": max(rows, context),
        "activation_buffer_dtypes": {key: "i32" for key in ("owner", "type_ids", "option_spans", "query_span")},
    }
    return graph, config, {name: (shape, "F32") for name, shape in declared_f32_weight_shapes(graph).items()}


def split_attention_weights(weights):
    """Split PyTorch's packed QKV projection into mapped parameter tensors."""
    result = dict(weights)
    for name in ("cross_attn", "self_attn"):
        for suffix in ("weight", "bias"):
            value = result.pop(f"{name}.in_proj_{suffix}")
            if value.shape[0] == 0 or value.shape[0] % 3:
                raise ValueError("joint head requires three equal attention projections")
            size = value.shape[0] // 3
            for index, letter in enumerate("qkv"):
                result[f"{name}.{letter}_proj.{suffix}"] = value[index * size:(index + 1) * size]
    return result
