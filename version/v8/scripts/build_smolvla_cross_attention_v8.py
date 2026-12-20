"""Declare SmolVLA expert cross-attention from a prepared query and prefix cache."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows=50, memory=64, heads=15, kv_heads=5, head_dim=64, *, layer=1):
    if (any(type(n) is not int or not 1 <= n <= 4096 for n in (rows, memory, heads, kv_heads, head_dim))
            or heads % kv_heads or heads * head_dim > 4096
            or type(layer) is not int or layer < 1 or layer % 2 != 1):
        raise ValueError("invalid SmolVLA cross-attention geometry")
    query_width, kv_width = heads * head_dim, kv_heads * head_dim
    query_elements, memory_elements = rows * query_width, memory * kv_width
    graph = projection_graph(rows, query_width, query_width)
    graph["name"] = "smolvla_cross_attention"
    graph["native_entry"]["function"] = "ck_smolvla_cross_attention"
    shapes = {
        "query": [rows, query_width], "prefix_key": [memory, kv_width], "prefix_value": [memory, kv_width],
        "key": [memory, kv_width], "value": [memory, kv_width],
        "ranges": [rows, 4], "context": [rows, query_width],
    }
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    dtypes = dict.fromkeys(shapes, "fp32")
    dtypes["ranges"] = "i32"
    weights, ops = {}, []
    for port in ("key", "value"):
        prefix = f"model.vlm_with_expert.lm_expert.layers.{layer}.self_attn.{port[0]}_proj"
        op = linear(port, f"external:prefix_{port}", port, kv_width, kv_width, memory, prefix)
        op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
        del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        weights[prefix + ".weight"] = ([kv_width, kv_width], "F32")
        ops.append(op)
    ops.append({
        "id": "context", "op": "attention_ranges_checked", "kernel": "attention_ranges_checked_f32",
        "returns_status": True,
        "graph_slots": {"inputs": {
            "query": "external:query", "key": "key", "value": "value", "ranges": "external:ranges",
        }, "outputs": {"output": "context"}},
        "params": {
            "Q": rows, "S": memory, "H": heads, "G": kv_heads, "D": head_dim,
            "X": query_elements + memory, "scale": head_dim ** -0.5, "call_constants": {
                "query_elements": query_elements, "key_elements": memory_elements, "value_elements": memory_elements,
                "output_elements": query_elements, "scratch_elements": query_elements + memory,
                "range_elements": rows * 4, "query_tokens": rows, "memory_tokens": memory,
                "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
            },
        },
    })
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = dict(num_layers=1, embed_dim=query_width, num_heads=heads, num_kv_heads=kv_heads,
                  head_dim=head_dim, intermediate_size=query_width, context_length=max(rows, memory),
                  max_seq_len=max(rows, memory), activation_buffer_dtypes=dtypes)
    return graph, config, weights
