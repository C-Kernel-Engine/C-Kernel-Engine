"""MiMo dense target and hidden-first draft declarations for checked v8."""
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, execution_port, linear


def dense_decoder(config, capacity, *, draft):
    w, n, v = (config[key] for key in ("hidden_size", "intermediate_size", "vocab_size"))
    h, kv, d = (config[key] for key in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    eps, theta = config["rms_norm_eps"], config["rope_theta"]
    layers = config["num_hidden_layers"]
    if (any(type(x) is not int or x <= 0 for x in (w, n, v, h, kv, d, layers, capacity))
            or w != h*d or h % kv or d % 2 or not 0 < eps < 1 or not 1 < theta < 1e12
            or capacity > config["max_position_embeddings"] or config["model_type"] != "mimo"
            or config["hidden_act"] != "silu" or config["attention_bias"] is not True
            or config["tie_word_embeddings"] is not False or config.get("use_sliding_window")
            or config.get("use_mrope") or config.get("rope_scaling")
            or type(config["num_nextn_predict_layers"]) is not int or config["num_nextn_predict_layers"] != 1):
        raise ValueError("unsupported dense MTP configuration")
    role = "draft" if draft else "target"
    g = Graph("dense_" + role, 1, w, h, n)
    del g.buffers["input"]
    g.buffers["token"] = {"shape": [1]}
    g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})

    def norm(name, source, key):
        g.op(name, "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32", {"input": source}, w,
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
         refs={"table": g.weight("model.embed_tokens.weight", v, w)}, T=1, V=v, C=w)
    state = "embedding"
    mtp = "model.mtp_layers.0."
    if draft:
        g.buffers["hidden"] = {"shape": [1, w]}
        norm("enorm", state, mtp+"token_layernorm")
        norm("hnorm", "external:hidden", mtp+"hidden_layernorm")
        g.op("joined", "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
             {"left": "hnorm", "right": "enorm"}, 2*w,
             dict(left_elements=w, right_elements=w, output_elements=2*w, rows=1,
                  left_width=w, right_width=w, width=2*w), R=1, L=w, C=w, J=2*w)
        state = project("projected", "joined", 2*w, w, mtp+"input_proj")

    g.ops = block["body"]["ops"]
    for i in range(1 if draft else layers):
        layer = mtp if draft else f"model.layers.{i}."
        p = f"b{i}_"
        x = norm(p+"input", state, layer+"input_layernorm")
        attn = layer+"self_attn."
        for name, heads in (("q", h), ("k", kv), ("v", kv)):
            g.project(p+name, x, w, heads*d, attn+name+"_proj")
            if name != "v":
                g.op(p+name+"_rope", "rope_split_partial_position_checked",
                     "rope_split_partial_position_f32_checked", {"input": p+name}, heads*d,
                     dict(input_elements=heads*d, output_elements=heads*d, heads=heads,
                          head_dim=d, rotary_dim=d, capacity=capacity),
                     H=heads, D=d, RD=d, S=capacity, freq_base=float(theta))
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
        for key in ("gate", "up"):
            project(p+key, x, w, n, layer+"mlp."+key+"_proj")
        g.op(p+"activated", "silu_mul_rows_checked", "silu_mul_rows_checked_f32",
             {"gate": p+"gate", "up": p+"up"}, n,
             dict(gate_elements=n, up_elements=n, output_elements=n, elements=n), N=n)
        project(p+"down", p+"activated", n, w, layer+"mlp.down_proj")
        state = p+"state"
        g.add(state, p+"residual", p+"down", w)

    g.ops = block["footer"]
    norm("feedback", state, mtp+"final_layernorm" if draft else "model.norm")
    project("scores_out", "feedback", w, v, "lm_head")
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
                      k: "i32" if k in ("token", "proposal") else "fp32" for k in g.buffers})
    return g.finish(), source
