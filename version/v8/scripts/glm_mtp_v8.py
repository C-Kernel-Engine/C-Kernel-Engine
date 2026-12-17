"""GLM draft and target declarations. Projection packing is performed at import."""
from functools import partial

from version.v8.scripts.nextn_decoder_v8 import decoder
from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph


def _experts(g, p, stem, x, *, config):
    w, inner = config["hidden_size"], config["moe_intermediate_size"]
    e, k = config["n_routed_experts"], config["num_experts_per_tok"]
    router, _, weights = sigmoid_router_graph("router", 1, w, e, k, config["routed_scaling_factor"],
                                             stem+"gate.weight", stem+"gate.e_score_correction_bias")
    g.weights.update(weights)
    for key, value in router["activation_buffers"].items():
        if key != "hidden":
            g.buffers[p+key] = value
    for op in router["block_types"]["block"]["body"]["ops"]:
        if op["id"] == "routes" and config["n_group"] > 1:
            op.update(op="grouped_sigmoid_router_checked", kernel="grouped_sigmoid_router_checked_f32")
            op["params"]["call_constants"].update(groups=config["n_group"],
                                                   selected_groups=config["topk_group"])
        op["id"] = p+op["id"]
        for ports in op["graph_slots"].values():
            for key, name in ports.items():
                ports[key] = x if name == "external:hidden" else p+name
        g.ops.append(op)
    g.buffers["expert_slots"] = {"shape": [e]}
    g.buffers[p+"expert_output"] = {"shape": [k, w]}
    refs = {key: g.weight(stem+"bank."+key, e, *dims) for key, dims in
            (("gate", (inner, w)), ("up", (inner, w)), ("down", (w, inner)))}
    # Each selected expert needs independent gate, up and activation rows.
    # A single scratch row forces serial projection even with a full pool.
    work = (k+1)*w + k*3*inner
    g.op(p+"mixture", "routed_swiglu_experts_checked", "routed_swiglu_experts_checked_f32",
         dict(hidden=x, ids=p+"indices", route_weights=p+"route_weights", expert_slots="external:expert_slots"),
         w, dict(rows=1, hidden_dim=w, inner=inner, experts=e, slots=e, top_k=k,
                 matrix_bytes=4*e*w*inner, hidden_elements=w, id_elements=k, route_elements=k,
                 expert_slot_elements=e, expert_output_elements=k*w, output_capacity=w, work_elements=work),
         refs=refs, R=1, H=w, I=inner, E=e, S=e, K=k, P=k, W=work)
    g.ops[-1]["graph_slots"]["outputs"]["expert_output"] = p+"expert_output"
    g.add(p+"combined", p+"mixture", p+"down", w)


def _compressed(g, p, stem, x, project, norm, *, config, capacity):
    w, h = config["hidden_size"], config["num_attention_heads"]
    qr, kr = config["q_lora_rank"], config["kv_lora_rank"]
    r, a, d = config["qk_rope_head_dim"], config["qk_nope_head_dim"], config["head_dim"]
    project(p+"qa", x, w, qr, stem+"q_a_proj")
    norm(p+"qn", p+"qa", stem+"q_a_layernorm", qr)
    project(p+"q_plain", p+"qn", qr, h*a, stem+"q_plain")
    project(p+"q_rot", p+"qn", qr, h*r, stem+"q_rot")
    project(p+"ka", x, w, kr, stem+"ka")
    project(p+"k_rot", x, w, r, stem+"k_rot")
    norm(p+"kn", p+"ka", stem+"kv_a_layernorm", kr)
    project(p+"k_plain", p+"kn", kr, h*a, stem+"k_plain")
    project(p+"v", p+"kn", kr, h*d, stem+"value")
    for side, heads in (("q", h), ("k", 1)):
        g.op(p+side+"_pos", "rope_split_partial_position_checked", "rope_split_partial_position_f32_checked",
             {"input": p+side+"_rot"}, heads*r, dict(input_elements=heads*r, output_elements=heads*r,
             heads=heads, head_dim=r, rotary_dim=r, capacity=capacity),
             H=heads, D=r, RD=r, S=capacity, freq_base=float(config["rope_theta"]))
        if config.get("rope_scaling"):
            from version.v8.scripts.deepseek_mtp_v8 import yarn_parameters
            op = g.ops[-1]
            op.update(op="rope_split_yarn_position_checked", kernel="rope_split_yarn_position_f32_checked")
            op["params"].update(yarn_parameters(config))
        g.buffers[p+side+"_pos"]["shape"] = [heads, r]
    # The projection writes one flat row. Broadcast reads a separate per-head view.
    g.op(p+"k_rows", "copy_last_row_checked", "copy_last_row_checked_f32",
         {"input": p+"k_plain"}, h*a, dict(rows=1, width=h*a, input_elements=h*a, output_elements=h*a),
         R=1, C=h*a)
    g.buffers[p+"k_rows"]["shape"] = [h, a]
    g.op(p+"q_rope", "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
         {"left": p+"q_plain", "right": p+"q_pos"}, h*d,
         dict(left_elements=h*a, right_elements=h*r, output_elements=h*d, rows=h,
              left_width=a, right_width=r, width=d), R=h, L=a, C=r, J=d)
    g.op(p+"k_rope", "feature_concat_broadcast_rows", "feature_concat_broadcast_rows_f32",
         {"input": p+"k_rows", "feature": p+"k_pos"}, h*d,
         dict(concat_input_elements=h*a, concat_input_stride=a, concat_feature_elements=r,
              concat_output_elements=h*d, concat_output_stride=d, concat_rows=h,
              concat_input_channels=a, concat_feature_channels=r, concat_output_channels=d),
         T=h, C=a, S=r, N=d)
    for side in "qk":
        g.buffers[p+side+"_rope"]["shape"] = [h, d]


def glm_decoder(config, capacity, *, draft):
    c = config.copy()
    lite = c["model_type"] == "glm4_moe_lite"
    if (not lite and c["model_type"] != "glm4_moe" or c["attention_bias"] is not (not lite)
            or c.get("rope_scaling") or c.get("use_qk_norm") or c["tie_word_embeddings"] is not False
            or c["norm_topk_prob"] is not True or c["hidden_act"] != "silu"
            or c.get("topk_method", "noaux_tc") != "noaux_tc" or not 0 < c["rms_norm_eps"] < 1
            or not 1 < c["rope_theta"] < 1e12 or not 0 < c["routed_scaling_factor"] < 1e6
            or any(type(c[k]) is not int or c[k] != 1 for k in
                   ("num_nextn_predict_layers", "n_group", "topk_group", "n_shared_experts"))):
        raise ValueError("unsupported GLM contract")
    if lite:
        c.update(num_key_value_heads=c["num_attention_heads"], head_dim=c["v_head_dim"])
        if (c["qk_nope_head_dim"] + c["qk_rope_head_dim"] != c["head_dim"]
                or c["partial_rotary_factor"] != 1 or c["qk_rope_head_dim"] % 2
                or any(type(c[k]) is not int or c[k] < 1 for k in
                       ("qk_nope_head_dim", "qk_rope_head_dim", "q_lora_rank", "kv_lora_rank"))):
            raise ValueError("invalid compressed geometry")
    elif c["partial_rotary_factor"] != 0.5 or c["head_dim"] % 4:
        raise ValueError("unsupported partial rotation")
    if (type(capacity) is not int or not 0 < capacity <= c["max_position_embeddings"]
            or any(type(c[k]) is not int or c[k] < 1 for k in
                   ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_size",
                    "head_dim", "intermediate_size", "moe_intermediate_size", "n_routed_experts",
                    "num_experts_per_tok", "vocab_size"))
            or c["num_attention_heads"] % c["num_key_value_heads"]
            or c["num_experts_per_tok"] > c["n_routed_experts"]
            or c["first_k_dense_replace"] != 1):
        raise ValueError("unsupported GLM dimensions")
    return routed_decoder(c, capacity, draft, lite)


def routed_decoder(c, capacity, draft, compressed):
    prefix = f"model.layers.{c['num_hidden_layers']}."
    return decoder(c, capacity, draft=draft, prefix=prefix, joins=("enorm", "hnorm"),
                   norm_provider=("rmsnorm_f32_square_f64_sum_rows_checked",)*2,
                   ingress=("enorm", "hnorm", "eh_proj"),
                   table=prefix+"embed_tokens" if draft else "model.embed_tokens",
                   final="shared_head.norm", head=prefix+"shared_head.head" if draft else "lm_head",
                   rotary=c["head_dim"]//2, routed=partial(_experts, config=c),
                   projections=partial(_compressed, config=c, capacity=capacity) if compressed else None)


def glm_reader(config, read):
    """Split packed projections and permute interleaved rotary pairs to split halves."""
    import math
    from version.v8.scripts.convert_safetensors_to_bump_v8 import collect_checkpoint_matrix, pad_projection_channels

    def load(key, shape):
        if ".mlp.bank." in key:
            stem, role = key.split("bank.")
            for i in range(shape[0]):
                matrix = collect_checkpoint_matrix(read, f"{stem}experts.{i}.{role}_proj.weight", shape[1:])
                yield matrix[None]
            return
        if "q_lora_rank" in config and ".self_attn." in key:
            stem, role = key.rsplit(".", 2)[:2]
            if role == "o_proj" and config["v_head_dim"] < config["qk_nope_head_dim"]+config["qk_rope_head_dim"]:
                h, d = config["num_attention_heads"], config["v_head_dim"]
                for part in read(key, [shape[0], h*d]):
                    yield pad_projection_channels(part.reshape(-1, h, d), 2, shape[1]//h).reshape(len(part), -1)
                return
            if role in ("ka", "k_rot", "q_rot", "q_plain", "value", "k_plain"):
                h, a, r = config["num_attention_heads"], config["qk_nope_head_dim"], config["qk_rope_head_dim"]
                kr, d = config["kv_lora_rank"], config["v_head_dim"]
                if role in ("ka", "k_rot"):
                    name, rows, heads = "kv_a_proj_with_mqa", kr+r, 1
                    cols = slice(None, kr) if role == "ka" else slice(kr, None)
                elif role.startswith("q"):
                    name, rows, heads = "q_b_proj", a+r, h
                    cols = slice(None, a) if role == "q_plain" else slice(a, None)
                else:
                    name, rows, heads = "kv_b_proj", a+d, h
                    cols = slice(None, a) if role == "k_plain" else slice(a, None)
                x = collect_checkpoint_matrix(read, stem+"."+name+".weight", [heads*rows, shape[1]])
                x = x.reshape(heads, rows, -1)[:, cols]
                if role.endswith("_rot"):
                    x = x.reshape(heads, r//2, 2, -1).transpose(0, 2, 1, 3)
                if role == "value" and d < a+r:
                    x = pad_projection_channels(x, 1, a+r)
                if role in ("q_plain", "q_rot") and config.get("rope_scaling"):
                    # Fold the constant attention temperature into Q before rotation.
                    x = x * x.dtype.type((1 + 0.1 * math.log(config["rope_scaling"]["factor"]))**2)
                yield x.reshape(shape).copy(order="C")
                return
        yield from read(key, shape)
    return load
