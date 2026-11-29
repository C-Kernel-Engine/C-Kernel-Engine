"""Compose the sliding layers before the first full-attention layer."""

from copy import deepcopy

from version.v8.decision.build_inkling_decision_bf16_first_layer import build_circuit as first_layer
from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_conversion


def build_circuit(rows, *, layers=2, **geometry):
    if type(layers) is not int or not 1 <= layers <= 5:
        raise ValueError("the sliding prefix contains one to five layers")
    graph, config, weights = first_layer(rows, **geometry)
    graph["name"] = "inkling_decision_bf16_sliding_prefix"
    graph["native_entry"]["function"] = "ck_inkling_decision_bf16_sliding_prefix"
    ops = graph["block_types"]["block"]["body"]["ops"]
    fragment = tuple(ops)
    buffers = dict(graph["activation_buffers"])
    dtypes = dict(config["activation_buffer_dtypes"])
    schema = dict(weights)
    width = config["embed_dim"]
    previous = "first_layer_output"

    for layer in range(1, layers):
        prefix = f"layer{layer}."
        # Both depth-mixing queries use the original block state until the
        # next block boundary. Causal histories belong to the individual layer.
        bindings = {"first_block_state": "first_block_state"}
        for name, spec in buffers.items():
            if name in {"ids", "input", "embedded", "first_block_state"}:
                continue
            port = bindings[name] = prefix + name
            graph["activation_buffers"][port] = dict(spec)
            graph["activation_bindings"][port] = port
            config["activation_buffer_dtypes"][port] = dtypes[name]

        def port(name):
            origin, _, value = name.rpartition(":")
            return (origin + ":" if origin else "") + bindings[value]

        def buffer(name):
            port_name = prefix + name
            graph["activation_buffers"][port_name] = {"shape": [rows, width]}
            graph["activation_bindings"][port_name] = port_name
            config["activation_buffer_dtypes"][port_name] = "fp32"
            return port_name

        prior = buffer("prior_residual")
        mixed = buffer("attention_depth_mix")
        normalized = buffer("attention_norm_wide")
        ops.append(bf16_conversion(prior, previous, prior, rows * width, "fp32"))
        depth_mix = next(op for op in fragment if op["id"] == "expert_depth_mix")
        before_attention = deepcopy(depth_mix)
        before_attention.update(id=mixed, weight_refs={"query": prefix + "attn_res_query.weight"},
                                graph_slots={"inputs": {"bank": "first_block_state", "current": prior},
                                             "outputs": {"output": mixed}})
        ops.append(before_attention)
        weights[prefix + "attn_res_query.weight"] = ([width], "F32")
        before_attention_norm = deepcopy(next(op for op in fragment if op["id"] == "expert_norm"))
        before_attention_norm.update(id=normalized, weight_refs={"gamma": prefix + "input_layernorm.weight"},
                                     graph_slots={"inputs": {"input": mixed}, "outputs": {"output": normalized}})
        ops.append(before_attention_norm)
        ops.append(bf16_conversion(prefix + "normalize", normalized, bindings["normalized"], rows * width, "bf16"))
        weights[prefix + "input_layernorm.weight"] = ([width], "F32")

        for name, spec in schema.items():
            if name not in {"embed.weight", "embed_norm.weight", "input_layernorm.weight"}:
                weights[prefix + name] = spec

        for op in fragment:
            if op["id"] in {"token_lookup", "embedding_norm", "normalize", "first_block_state"}:
                continue
            node = deepcopy(op)
            node["id"] = prefix + node["id"]
            node["graph_slots"] = {side: {role: port(value) for role, value in slots.items()}
                                   for side, slots in node["graph_slots"].items()}
            if "weight_refs" in node:
                node["weight_refs"] = {role: prefix + name for role, name in node["weight_refs"].items()}
            ops.append(node)
            if op["id"] == "attention_residual":
                # The non-boundary layer retains the incoming partial block
                # in FP32 until the final BF16 residual store.
                contribution = buffer("attention_contribution")
                node["id"] = contribution
                node["graph_slots"]["outputs"]["out"] = contribution
                add = deepcopy(next(op for op in fragment if op["id"] == "first_layer_output_wide"))
                result = bindings["attention_residual"]
                add.update(id=result, graph_slots={"inputs": {"left": prior, "right": contribution},
                                                   "outputs": {"output": result}})
                ops.append(add)
        previous = bindings["first_layer_output"]

    return graph, config, weights
