"""Declare a checked, single-token self-attention step with sequence-owned KV."""
from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def append_attention(g: Graph, prefix, query, key, value, *, heads, head_dim, capacity):
    """Bind a private pair of banks per layer to the graph's position parameter."""
    p, h, d = prefix, heads, head_dim
    if g.rows != 1 or any(type(n) is not int or n < 1 for n in (h, d, capacity)):
        raise ValueError("expected single-token attention with positive dimensions")
    w = h * d
    if any(p + k in g.buffers for k in ("cache_k", "cache_v", "scores", "staged", "context")):
        raise ValueError("attention step would overwrite another layer's buffers")
    cache = {name: "external:"+p+name for name in ("cache_k", "cache_v")}
    for name in cache:
        g.buffers[p+name] = dict(shape=[h, capacity, d], lifetime="sequence", mutable=True)
    g.buffers[p+"scores"] = {"shape": [h, capacity]}
    g.buffers[p+"staged"] = {"shape": [h, d]}
    g.op(p+"context", "attention_decode_append_checked",
         "attention_decode_append_entry_position_checked_f32",
         dict(q=query, k_new=key, v_new=value, **cache), w,
         dict(heads=h, kv_heads=h, head_dim=d, cache_capacity=capacity, q_elements=w,
              k_new_elements=w, v_new_elements=w, k_cache_elements=w*capacity,
              v_cache_elements=w*capacity, score_elements=h*capacity,
              staged_output_elements=w, output_elements=w), H=h, KV=h, S=capacity, D=d)
    g.ops[-1]["graph_slots"]["outputs"] = dict(
        work_scores=p+"scores", staged=p+"staged", out=p+"context", **cache)


def append_rotary_attention(g: Graph, prefix, *, heads, head_dim, capacity, theta):
    """Compose single-token full split RoPE and sequence-owned MHA from Q/K/V."""
    width = heads * head_dim
    if head_dim % 2 or g.rows != 1:
        raise ValueError("expected even split rotary dimension and one token")
    for side in ("q", "k"):
        source = prefix + side
        g.op(source + "_rope", "rope_split_partial_position_checked",
             "rope_split_partial_position_f32_checked", {"input": source}, width,
             dict(input_elements=width, output_elements=width, heads=heads,
                  head_dim=head_dim, rotary_dim=head_dim, capacity=capacity),
             H=heads, D=head_dim, RD=head_dim, S=capacity, freq_base=float(theta))
        g.buffers[source + "_rope"]["shape"] = [heads, head_dim]
    append_attention(g, prefix, prefix + "q_rope", prefix + "k_rope", prefix + "v",
                     heads=heads, head_dim=head_dim, capacity=capacity)
