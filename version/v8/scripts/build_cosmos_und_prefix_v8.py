"""Declare UND self-attention with a separate normalized K cache for GEN."""

from copy import deepcopy

from version.v8.scripts.build_cosmos_generator_block_v8 import build_circuit as dense_block, build_stack
from version.v8.scripts.build_cosmos_native_timestep_v8 import build_circuit as action_loop


UND_WEIGHTS = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "q_proj.weight": "self_attn.to_q.weight",
    "k_proj.weight": "self_attn.to_k.weight",
    "v_proj.weight": "self_attn.to_v.weight",
    "k_norm.weight": "self_attn.k_norm_und_for_gen.weight",
    "o_proj.weight": "self_attn.to_out.weight",
    "up_proj.weight": "mlp.up_proj.weight",
    "down_proj.weight": "mlp.down_proj.weight",
}


def prefix_block(rows, **geometry):
    graph, config, weights = dense_block(rows, prefix_rows=0, **geometry)
    ops = graph["block_types"]["block"]["body"]["ops"]
    buffers = graph["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    ops[:] = [op for op in ops if op["id"] != "q_norm"]
    del buffers["q_norm"], dtypes["q_norm"], weights["q_norm.weight"]
    for op in ops:
        if op["id"] == "q_rotary":
            op["graph_slots"]["inputs"]["input"] = "q"
        if op["id"] == "k_rotary":
            cross = deepcopy(op)
            cross["id"] = "cross_key"
            cross["graph_slots"]["outputs"]["out"] = "cross_key"
            op["graph_slots"]["inputs"]["input"] = "k"
    ops.insert(next(i + 1 for i, op in enumerate(ops) if op["id"] == "k_rotary"), cross)
    buffers["cross_key"] = buffers["k_rotary"]
    dtypes["cross_key"] = "bf16"
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights


def build_prefix(layers, rows, **geometry):
    graph, config, schema = build_stack(layers, rows, block_builder=prefix_block, **geometry)
    graph["name"] = "cosmos_understanding_prefix"
    graph["native_entry"]["function"] = "ck_cosmos_understanding_prefix"
    return graph, config, schema


def build_circuit(layers, observation_rows, action_rows, steps, shift, *,
                  width=2048, heads=16, kv_heads=8, dim=128, inner=9216,
                  axis_pairs=(20, 20), vocabulary=None, native_unconditional=False, **action_geometry):
    geometry = dict(width=width, heads=heads, kv_heads=kv_heads, dim=dim, inner=inner,
                    axis_pairs=axis_pairs)
    negative_rows = action_geometry.get("unconditional_prefix_rows")
    if type(native_unconditional) is not bool or (native_unconditional and negative_rows is None):
        raise ValueError("native unconditional text requires an unconditional prefix")
    if vocabulary is not None and (type(vocabulary) is not int or not 1 <= vocabulary <= 1 << 20):
        raise ValueError("invalid text embedding vocabulary")

    action, config, schema, times = action_loop(layers, action_rows, steps, shift, prefix_rows=observation_rows,
                                                **geometry, **action_geometry)
    buffers = action["activation_buffers"]
    dtypes = config["activation_buffer_dtypes"]
    cached = {}

    def attach_prefix(rows, namespace, cache_namespace):
        prefix, source_cfg, source_schema = build_prefix(layers, rows, **geometry)
        weights = {name: f"und.{name}" if name != "inv_freq" else name for name in source_schema}
        for source, target in weights.items():
            spec = source_schema[source]
            if target in schema and schema[target] != spec:
                raise ValueError(f"text prefix weight declarations disagree for {target}")
            schema[target] = spec

        kept = {}
        for name, spec in prefix["activation_buffers"].items():
            target = namespace + name
            buffers[target] = spec
            dtypes[target] = source_cfg["activation_buffer_dtypes"][name]
            kept[name] = target

        prefix_ops = prefix["block_types"]["block"]["body"]["ops"]
        for op in prefix_ops:
            op["id"] = namespace + op["id"]
            slots = op["graph_slots"]
            slots["inputs"] = {
                port: ("external:" if ref.startswith("external:") else "") + kept[ref.removeprefix("external:")]
                for port, ref in slots["inputs"].items()
            }
            slots["outputs"] = {port: kept[ref] for port, ref in slots["outputs"].items()}
            op["weight_refs"] = {port: weights[name] for port, name in op.get("weight_refs", {}).items()}

        if vocabulary is not None:
            token_ids = namespace + "token_ids"
            prefix_input = namespace + "input"
            buffers[token_ids] = {"shape": [rows]}
            dtypes[token_ids] = "i32"
            schema["und.embed_tokens.weight"] = ([vocabulary, width], "BF16")
            for op in prefix_ops:
                inputs = op["graph_slots"]["inputs"]
                for port, ref in inputs.items():
                    if ref == "external:" + prefix_input:
                        inputs[port] = prefix_input
            prefix_ops.insert(0, {
                "id": namespace + "embed_tokens", "op": "gather_rows_bf16_checked",
                "kernel": "gather_weight_rows_bf16_checked", "returns_status": True,
                "graph_slots": {"inputs": {"indices": "external:" + token_ids},
                                "outputs": {"output": prefix_input}},
                "weight_refs": {"input": "und.embed_tokens.weight"},
                "params": {"R": vocabulary, "S": rows, "D": width, "call_constants": {
                    "input_elements": vocabulary * width, "index_elements": rows,
                    "output_elements": rows * width, "input_rows": vocabulary,
                    "output_rows": rows, "width": width,
                }},
            })

        for layer in range(layers):
            scope = f"layer_{layer}." if layers > 1 else ""
            for kind, output in (("key", "cross_key"), ("value", "v")):
                cache = cache_namespace + scope + "prefix_" + kind
                cached["external:" + cache] = kept[scope + output]
                del buffers[cache], dtypes[cache]
        return prefix_ops

    prefix_ops = attach_prefix(observation_rows, "und.", "")
    if native_unconditional:
        prefix_ops.extend(attach_prefix(negative_rows, "unconditional.und.", "unconditional."))
    body = action["block_types"]["block"]["body"]
    for op in body["ops"]:
        slots = op["graph_slots"]
        slots["inputs"] = {port: cached.get(ref, ref) for port, ref in slots["inputs"].items()}
    body["ops"] = prefix_ops + body["ops"]
    action["name"] = "cosmos_action_with_native_prefix"
    action["native_entry"]["function"] = "ck_cosmos_action_with_native_prefix"
    action["activation_bindings"] = {name: name for name in buffers}
    return action, config, schema, times
