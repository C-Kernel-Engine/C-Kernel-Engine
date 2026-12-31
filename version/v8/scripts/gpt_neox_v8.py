"""GPT-NeoX/Pythia FP32 cached token circuit with parallel residual branches."""
import json
import math

from jsonschema import Draft202012Validator

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear


CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type", "hidden_act"],
    "properties": {"model_type": {"const": "gpt_neox"}, "hidden_act": {"const": "gelu"}},
})


def decoder(config, capacity):
    """Declare one token at an explicit position. Each layer owns a KV bank."""
    if (not CONFIG.is_valid(config)
            or config.get("use_parallel_residual") is not True
            or config.get("attention_bias", True) is not True
            or config.get("tie_word_embeddings", False) is not False
            or config.get("rope_scaling") is not None):
        raise ValueError("expected parallel-residual GPT-NeoX with biased attention and untied head")
    w, h, n, layers, v, limit = (config.get(k) for k in (
        "hidden_size", "num_attention_heads", "intermediate_size", "num_hidden_layers",
        "vocab_size", "max_position_embeddings"))
    if (any(type(x) is not int or x < 1 for x in (w, h, n, layers, v, limit, capacity))
            or capacity > limit or w % h):
        raise ValueError("invalid GPT-NeoX geometry")
    d = w // h
    rope = config.get("rope_parameters", {})
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        raise ValueError("expected default split-half RoPE")
    theta = rope.get("rope_theta", config.get("rotary_emb_base", 10000.0))
    fraction = rope.get("partial_rotary_factor", config.get("rotary_pct", 0.25))
    eps = config.get("layer_norm_eps", 1e-5)
    if (any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0
            for x in (theta, fraction, eps)) or fraction > 1):
        raise ValueError("invalid normalization or rotary parameters")
    rotary = int(d * fraction)
    if rotary < 2 or rotary % 2:
        raise ValueError("expected a positive even rotary dimension")

    g = Graph("gpt_neox_decode", 1, w, h, n)
    del g.buffers["input"]
    g.buffers["token"] = {"shape": [1]}
    g.circuit["native_entry"]["params"].append({"c_type": "size_t", "name": "position"})
    block = g.circuit["block_types"]["block"]
    g.ops = block["header"]
    g.op("embedding", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
         {"ids": "external:token"}, w,
         dict(id_elements=1, table_elements=v*w, vocabulary=v, channels=w,
              table_stride=w, output_elements=w, tokens=1, output_stride=w),
         refs={"table": g.weight("gpt_neox.embed_in.weight", v, w)}, T=1, V=v, C=w)
    state = "embedding"
    g.ops = block["body"]["ops"]
    for layer in range(layers):
        p, key = f"b{layer}_", f"gpt_neox.layers.{layer}."
        g.norm(p+"input", state, w, key+"input_layernorm", epsilon=eps)
        g.project(p+"qkv", p+"input", w, 3*w, key+"attention.query_key_value")
        # The projection packs Q,K,V within each head. Preserve checkpoint row order.
        for index, side in enumerate(("q", "k", "v")):
            g.op(p+side, "column_slice_f32_checked", "column_slice_f32_checked",
                 {"input": p+"qkv"}, w,
                 dict(input_elements=3*w, output_elements=w, r=h, c=3*d, n=d, start=index*d),
                 R=h, C=3*d, N=d, START=index*d)
            g.buffers[p+side]["shape"] = [h, d]
            if side != "v":
                g.op(p+side+"_rope", "rope_split_partial_position_checked",
                     "rope_split_partial_position_f32_checked", {"input": p+side}, w,
                     dict(input_elements=w, output_elements=w, heads=h, head_dim=d,
                          rotary_dim=rotary, capacity=capacity),
                     H=h, D=d, RD=rotary, S=capacity, freq_base=float(theta))
                g.buffers[p+side+"_rope"]["shape"] = [h, d]
        cache = {name: "external:"+p+name for name in ("cache_k", "cache_v")}
        for name in cache:
            g.buffers[p+name] = dict(shape=[h, capacity, d], lifetime="sequence", mutable=True)
        g.buffers[p+"scores"] = {"shape": [h, capacity]}
        g.buffers[p+"staged"] = {"shape": [h, d]}
        g.op(p+"context", "attention_decode_append_checked",
             "attention_decode_append_entry_position_checked_f32",
             dict(q=p+"q_rope", k_new=p+"k_rope", v_new=p+"v", **cache), w,
             dict(heads=h, kv_heads=h, head_dim=d, cache_capacity=capacity, q_elements=w,
                  k_new_elements=w, v_new_elements=w, k_cache_elements=w*capacity,
                  v_cache_elements=w*capacity, score_elements=h*capacity,
                  staged_output_elements=w, output_elements=w), H=h, KV=h, S=capacity, D=d)
        g.ops[-1]["graph_slots"]["outputs"] = dict(
            work_scores=p+"scores", staged=p+"staged", out=p+"context", **cache)
        g.project(p+"attn", p+"context", w, w, key+"attention.dense")

        # Both normalizations consume the same residual stream.
        g.norm(p+"mlp_input", state, w, key+"post_attention_layernorm", epsilon=eps)
        g.project(p+"up", p+"mlp_input", w, n, key+"mlp.dense_h_to_4h")
        g.op(p+"gelu", "gelu", "gelu_rows_erf_checked_f32", {"input": p+"up"}, n,
             dict(gelu_input_elements=n, gelu_input_stride=n, gelu_output_elements=n,
                  gelu_output_stride=n, gelu_scratch_elements=n, gelu_rows=1, gelu_channels=n),
             M=1, C=n, Q=n)
        g.project(p+"down", p+"gelu", n, w, key+"mlp.dense_4h_to_h")
        g.add(p+"branches", p+"down", p+"attn", w)
        g.add(p+"state", p+"branches", state, w)
        state = p+"state"

    g.ops = block["footer"]
    g.norm("final", state, w, "gpt_neox.final_layer_norm", epsilon=eps)
    g.buffers["logits"] = {"shape": [1, v]}
    head = linear("logits", "final", "logits", w, v, 1, "embed_out")
    head.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                weight_refs={"weight": g.weight("embed_out.weight", v, w)})
    del head["params"]["call_constants"]["linear_bias_elements"]
    g.ops.append(head)
    source = dict(num_layers=1, embed_dim=w, num_heads=h, num_kv_heads=h, head_dim=d,
                  intermediate_size=n, context_length=capacity, max_seq_len=capacity,
                  vocab_size=v, activation_buffer_dtypes={"token": "i32"})
    return g.finish(), source


def compile_checkpoint(folder, checkpoint, capacity, **build_policy):
    """Bind SafeTensors directly to the checked graph without rewriting packed QKV."""
    from version.v8.scripts.convert_safetensors_to_bump_v8 import dense_checkpoint_reader
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    graph, source = decoder(json.loads((checkpoint / "config.json").read_text()), capacity)
    names, read = dense_checkpoint_reader(checkpoint)
    missing = graph.weights.keys() - names
    if missing:
        raise ValueError(f"missing GPT-NeoX parameters: {sorted(missing)}")
    return compile_checked_weight_graph(
        folder, graph.circuit, None, graph.weights, source_config=source,
        weight_loader=lambda key: (read(key, "F32"),), **build_policy)
