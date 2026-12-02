"""Declare a dense GEN block with cached prefix K/V and explicit replay positions."""

from version.v8.scripts.build_sigma_bf16_block_v8 import build_circuit as grouped_block


PUBLISHED = {
    "input_layernorm.weight": "input_layernorm_moe_gen.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm_moe_gen.weight",
    "q_proj.weight": "self_attn.add_q_proj.weight",
    "k_proj.weight": "self_attn.add_k_proj.weight",
    "v_proj.weight": "self_attn.add_v_proj.weight",
    "q_norm.weight": "self_attn.norm_added_q.weight",
    "k_norm.weight": "self_attn.norm_added_k.weight",
    "o_proj.weight": "self_attn.to_add_out.weight",
    "up_proj.weight": "mlp_moe_gen.up_proj.weight",
    "down_proj.weight": "mlp_moe_gen.down_proj.weight",
}


def build_circuit(rows, *, width=2048, heads=16, kv_heads=8, dim=128, inner=9216,
                  prefix_rows=0, axis_pairs=None, position_dtype="i32"):
    if position_dtype not in ("i32", "fp32") or (position_dtype == "fp32" and axis_pairs is None):
        raise ValueError("FP32 positions require three-axis rotary")
    graph, config, weights = grouped_block(rows, width=width, heads=heads, kv_heads=kv_heads,
                                            dim=dim, inner=inner, prefix_rows=prefix_rows)
    graph["name"] = "cosmos_dense_generator_block"
    graph["native_entry"]["function"] = "ck_cosmos_dense_generator_block"
    if axis_pairs is not None:
        if (len(axis_pairs) != 2 or any(type(n) is not int for n in axis_pairs)
                or not 0 <= axis_pairs[0] <= (dim // 2 + 1) // 3
                or not 0 <= axis_pairs[1] <= dim // 6):
            raise ValueError("invalid spatial rotary pair counts")
        graph["activation_buffers"]["positions"] = {"shape": [rows, 3]}
        config["activation_buffer_dtypes"]["positions"] = position_dtype
    ops = graph["block_types"]["block"]["body"]["ops"]
    weights.pop("gate_proj.weight")
    for section in ("activation_buffers", "activation_bindings"):
        graph[section].pop("gate")
        graph[section].pop("swiglu")
    config["activation_buffer_dtypes"].pop("gate")
    config["activation_buffer_dtypes"].pop("swiglu")
    name = "rmsnorm_rows_weighted_single_round_bf16_checked"
    rebuilt = []
    for op in ops:
        label = op["id"]
        if label == "gate":
            continue
        if op["op"] == "rmsnorm_rows_bf16_checked":
            op["kernel"] = name
        if label in ("q_rotary", "k_rotary"):
            port = label[0]
            heads_for_port = heads if port == "q" else kv_heads
            channels = heads_for_port * dim
            target = port + "_norm"
            graph["activation_buffers"][target] = {"shape": [rows, channels]}
            graph["activation_bindings"][target] = target
            config["activation_buffer_dtypes"][target] = "bf16"
            weights[target + ".weight"] = ([dim], "BF16")
            count = rows * channels
            rebuilt.append({
                "id": target, "op": "rmsnorm_rows_bf16_checked", "kernel": name, "returns_status": True,
                "graph_slots": {"inputs": {"input": port}, "outputs": {"output": target}},
                "weight_refs": {"gamma": target + ".weight"},
                "params": {"M": rows * heads_for_port, "K": dim, "epsilon": 1e-5, "call_constants": {
                    "rows": rows * heads_for_port, "width": dim, "input_elements": count,
                    "gamma_elements": dim, "output_elements": count, "work_elements": count + dim,
                }},
            })
            op["graph_slots"]["inputs"]["input"] = target
            if axis_pairs is not None:
                provider = ("rope_split_interleaved_3d_fp32_pos_bf16_checked" if position_dtype == "fp32"
                            else "rope_split_interleaved_3d_bf16_checked")
                op.update(op=provider, kernel=provider)
                op["params"]["call_constants"].update(
                    position_elements=rows * 3, axis1_pairs=axis_pairs[0], axis2_pairs=axis_pairs[1])
        if label == "swiglu":
            graph["activation_buffers"]["relu2"] = {"shape": [rows, inner]}
            graph["activation_bindings"]["relu2"] = "relu2"
            config["activation_buffer_dtypes"]["relu2"] = "bf16"
            op.update(id="relu2", op="relu2_bf16_checked", kernel="relu2_bf16_checked",
                      graph_slots={"inputs": {"input": "up"}, "outputs": {"out": "relu2"}})
        elif label == "down":
            op["graph_slots"]["inputs"]["input"] = "relu2"
        rebuilt.append(op)
    graph["block_types"]["block"]["body"]["ops"] = rebuilt
    return graph, config, weights


def build_stack(layers, rows, *, block_builder=build_circuit, **geometry):
    """Stitch GEN blocks with separate per-layer prefix state and tied RoPE frequencies."""
    if type(layers) is not int or not 1 <= layers <= 32:
        raise ValueError("generator depth is outside the checked range")
    if layers == 1:
        return block_builder(rows, **geometry)

    from copy import deepcopy

    graph, config, block_weights = block_builder(rows, **geometry)
    graph["name"] = "cosmos_dense_generator_stack"
    graph["native_entry"]["function"] = "ck_cosmos_dense_generator_stack"
    body = graph["block_types"]["block"]["body"]
    source, body["ops"] = body["ops"], []
    buffers, graph["activation_buffers"] = graph["activation_buffers"], {}
    dtypes, config["activation_buffer_dtypes"] = config["activation_buffer_dtypes"], {}
    shared_buffers = {"input", "positions", "ranges"}
    weights = {"inv_freq": block_weights["inv_freq"]}

    for layer in range(layers):
        prefix = f"layer_{layer}."

        def name(key):
            return key if key in shared_buffers else prefix + key

        def source_ref(ref):
            if ref == "external:input" and layer:
                return f"layer_{layer - 1}.output"
            if ref.startswith("external:"):
                return "external:" + name(ref.removeprefix("external:"))
            return name(ref)

        for key, spec in buffers.items():
            graph["activation_buffers"][name(key)] = spec
            config["activation_buffer_dtypes"][name(key)] = dtypes[key]
        for key, spec in block_weights.items():
            if key != "inv_freq":
                weights[prefix + key] = spec
        for template in source:
            op = deepcopy(template)
            op["id"] = prefix + op["id"]
            slots = op["graph_slots"]
            slots["inputs"] = {port: source_ref(ref) for port, ref in slots["inputs"].items()}
            slots["outputs"] = {port: name(ref) for port, ref in slots["outputs"].items()}
            op["weight_refs"] = {port: key if key == "inv_freq" else prefix + key
                                 for port, key in op.get("weight_refs", {}).items()}
            body["ops"].append(op)

    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    return graph, config, weights
