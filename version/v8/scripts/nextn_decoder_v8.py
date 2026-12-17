"""Shared checked declarations for cached token graphs with a single NextN block."""
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port, linear


def decoder(config, capacity, *, draft, prefix, joins, ingress, table, final, head, rotary,
            projections=None, routed=None, norm_provider=("rmsnorm_rows_checked", "rmsnorm_rows_checked_f32")):
    w, n, v = (config[key] for key in ("hidden_size", "intermediate_size", "vocab_size"))
    h, kv, d = (config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    eps, theta = config["rms_norm_eps"], config["rope_theta"]
    layers = config["num_hidden_layers"]
    role = "draft" if draft else "target"
    g = Graph(("routed_" if routed else "dense_") + role, 1, w, h, n)
    del g.buffers["input"]
    g.buffers["token"] = {"shape": [1]}
    g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})

    def norm(name, source, key, w=w):
        g.op(name, *norm_provider, {"input": source}, w,
             dict(input_elements=w, input_stride=w, gamma_elements=w, output_elements=w,
                  output_stride=w, rows=1, width=w),
             refs={"gamma": g.weight(key+".weight", w)}, R=1, C=w, eps=eps)
        return name

    def project(name, source, k, out, key):
        g.weight(key+".weight", out, k)
        g.buffers[name] = {"shape": [1, out]}
        op = linear(name, source, name, k, out, 1, key)
        op.update(op="linear_rows_checked_no_bias", kernel="linear_rows_checked_no_bias_f32")
        del op["weight_refs"]["bias"], op["params"]["call_constants"]["linear_bias_elements"]
        g.ops.append(op)
        return name

    block = g.circuit["block_types"]["block"]
    g.ops = block["header"]
    g.op("embedding", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
         {"ids": "external:token"}, w,
         dict(id_elements=1, table_elements=v*w, vocabulary=v, channels=w,
              table_stride=w, output_elements=w, tokens=1, output_stride=w),
         refs={"table": g.weight(table+".weight", v, w)}, T=1, V=v, C=w)
    state = "embedding"
    mtp = prefix
    if draft:
        g.buffers["hidden"] = {"shape": [1, w]}
        norm("enorm", state, mtp+ingress[0])
        norm("hnorm", "external:hidden", mtp+ingress[1])
        g.op("joined", "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
             {"left": joins[0], "right": joins[1]}, 2*w,
             dict(left_elements=w, right_elements=w, output_elements=2*w, rows=1,
                  left_width=w, right_width=w, width=2*w), R=1, L=w, C=w, J=2*w)
        state = project("projected", "joined", 2*w, w, mtp+ingress[2])

    g.ops = block["body"]["ops"]
    for i in range(1 if draft else layers):
        layer = mtp if draft else f"model.layers.{i}."
        p = f"b{i}_"
        x = norm(p+"input", state, layer+"input_layernorm")
        attn = layer+"self_attn."
        if projections:
            projections(g, p, attn, x, project, norm)
        else:
            for name, heads in (("q", h), ("k", kv), ("v", kv)):
                g.project(p+name, x, w, heads*d, attn+name+"_proj")
                if name != "v":
                    g.op(p+name+"_rope", "rope_split_partial_position_checked",
                         "rope_split_partial_position_f32_checked", {"input": p+name}, heads*d,
                         dict(input_elements=heads*d, output_elements=heads*d, heads=heads,
                              head_dim=d, rotary_dim=rotary, capacity=capacity),
                         H=heads, D=d, RD=rotary, S=capacity, freq_base=float(theta))
                    g.buffers[p+name+"_rope"]["shape"] = [heads, d]
        cache = {key: "external:"+p+key for key in ("cache_k", "cache_v")}
        for key in cache:
            g.buffers[p+key] = dict(shape=[kv, capacity, d], lifetime="sequence", mutable=True)
        g.buffers[p+"scores"] = {"shape": [h, capacity]}
        g.buffers[p+"staged"] = {"shape": [h, d]}
        g.op(p+"attention", "attention_decode_append_checked", "attention_decode_append_entry_position_checked_f32",
             dict(q=p+"q_rope", k_new=p+"k_rope", v_new=p+"v", **cache), h*d,
             dict(heads=h, kv_heads=kv, head_dim=d, cache_capacity=capacity,
                  q_elements=h*d, k_new_elements=kv*d, v_new_elements=kv*d,
                  k_cache_elements=kv*capacity*d, v_cache_elements=kv*capacity*d,
                  score_elements=h*capacity, staged_output_elements=h*d, output_elements=h*d),
             H=h, KV=kv, S=capacity, D=d)
        g.ops[-1]["graph_slots"]["outputs"] = dict(work_scores=p+"scores", staged=p+"staged",
                                                  out=p+"attention", **cache)
        project(p+"out", p+"attention", h*d, w, attn+"o_proj")
        g.add(p+"residual", state, p+"out", w)
        x = norm(p+"norm", p+"residual", layer+"post_attention_layernorm")
        use_experts = routed and (draft or i >= config["first_k_dense_replace"])
        mlp = layer+"mlp." + ("shared_experts." if use_experts else "")
        inner = config["moe_intermediate_size"] if use_experts else n
        for key in ("gate", "up"):
            project(p+key, x, w, inner, mlp+key+"_proj")
        g.op(p+"activated", "silu_mul_rows_checked", "silu_mul_rows_checked_f32",
             {"gate": p+"gate", "up": p+"up"}, inner,
             dict(gate_elements=inner, up_elements=inner, output_elements=inner, elements=inner), N=inner)
        project(p+"down", p+"activated", inner, w, mlp+"down_proj")
        if use_experts:
            routed(g, p, layer+"mlp.", x)
        state = p+"state"
        g.add(state, p+"residual", p+("combined" if use_experts else "down"), w)

    g.ops = block["footer"]
    norm("feedback", state, mtp+final if draft else "model.norm")
    project("scores_out", "feedback", w, v, head)
    g.op("proposal", "argmax_last_row_checked", "audio_argmax_last_row_checked_f32",
         {"values": "scores_out"}, 1,
         dict(values_elements=v, rows=1, channels=v, row_stride=v, selected_elements=1), R=1, C=v)
    g.ops[-1]["graph_slots"]["outputs"] = {"index": "proposal"}
    g.buffers["proposal"]["shape"] = [1]
    ports = dict(anchor="token", feedback="feedback", candidate="proposal", logits="scores_out")
    if draft:
        ports["predecessor"] = "hidden"
    g.circuit["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1",
        "entries": {role: g.circuit["native_entry"]["function"]},
        "ports": {k: execution_port(g.circuit, name) for k, name in ports.items()},
    }
    # The body already contains every block with distinct KV banks.
    source = dict(num_layers=1, embed_dim=w, intermediate_size=n, num_heads=h,
                  num_kv_heads=kv, head_dim=d, context_length=capacity, max_seq_len=capacity,
                  vocab_size=v, activation_buffer_dtypes={
                      k: "i32" if k in ("token", "proposal", "expert_slots") or k.endswith("_indices") else "fp32" for k in g.buffers})
    return g.finish(), source
