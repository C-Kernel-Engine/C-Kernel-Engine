"""Declare a RoboTwin action layer with a read-only, already rotated VLM cache."""

from version.v8.scripts.build_lingbot_routed_mlp_v8 import EXPERT, build_circuit as routed_mlp
from version.v8.scripts.checked_circuit_authoring_v8 import linear


def build_circuit(rows, prefix_rows, *, layer=0):
    if type(prefix_rows) is not int or not 1 <= prefix_rows <= 4096:
        raise ValueError("invalid LingBot prefix capacity")
    graph, config, weights = routed_mlp(rows, layer=layer)
    width, heads, kv_heads, dim = 768, 32, 8, 128
    memory = prefix_rows + rows
    stem = f"{EXPERT}.{layer}"
    body = graph["block_types"]["block"]["body"]
    mlp_ops = body["ops"]
    ops = body["ops"] = []

    def buffer(name, shape, dtype="fp32"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype
        return name

    def external(name, shape, dtype="fp32"):
        return "external:" + buffer(name, shape, dtype)

    def emit(name, shape, op, inputs, dims, constants, *, kernel=None, params=None, weight=None):
        buffer(name, shape)
        node = dict(id=name, op=op, kernel=kernel or op + "_f32", returns_status=True,
                    graph_slots=dict(inputs=inputs, outputs={"output": name}),
                    params={**dims, **(params or {}), "call_constants": constants})
        if weight:
            node["weight_refs"] = weight
        ops.append(node)
        return name

    def project(name, source, count, outgoing, role, bias=True, incoming=width):
        path = stem + "." + role
        buffer(name, [count, outgoing])
        weights[path + ".weight"] = ([outgoing, incoming], "F32")
        node = linear(name, source, name, incoming, outgoing, count, path)
        if bias:
            weights[path + ".bias"] = ([outgoing], "F32")
        else:
            node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
            del node["weight_refs"]["bias"], node["params"]["call_constants"]["linear_bias_elements"]
        ops.append(node)
        return name

    cond = external("time_condition", [1, width])

    def adaptive_norm(role, source):
        gamma = f"{stem}.{role}.weight"
        weights[gamma] = ([width], "F32")
        norm = emit(role + ".normalized", [rows, width], "rmsnorm_f32_square_f64_sum_rows_checked", {"input": source},
                    {"R": rows, "C": width}, {
                        "rows": rows, "width": width, "input_stride": width, "output_stride": width,
                        "input_elements": rows * width, "output_elements": rows * width, "gamma_elements": width,
                    }, params={"eps": 1e-6}, kernel="rmsnorm_f32_square_f64_sum_rows_checked", weight={"gamma": gamma})
        factor = project(role + ".factor", cond, 1, width, role + ".gamma")
        addend = project(role + ".addend", cond, 1, width, role + ".beta")
        return emit(role, [rows, width], "multiply_add_rows_checked",
                    {"input": norm, "factor": factor, "addend": addend}, {"R": rows, "C": width}, {
                        "rows": rows, "channels": width, "input_elements": rows * width,
                        "output_elements": rows * width, "factor_elements": width, "addend_elements": width,
                    }, kernel="multiply_add_channels_checked_f32", params={"factor_offset": 1.0})

    cosine = external("cosine", [rows, dim // 2])
    sine = external("sine", [rows, dim // 2])

    def rotate(name, source, nheads):
        return emit(name, [rows, nheads * dim], "rope_split_rows_checked",
                    {"input": source, "cosine": cosine, "sine": sine}, {"T": rows, "H": nheads, "D": dim}, {
                        "rotation_input_elements": rows * nheads * dim,
                        "rotation_output_elements": rows * nheads * dim,
                        "rotation_table_elements": rows * dim // 2,
                        "rotation_tokens": rows, "rotation_heads": nheads, "rotation_head_dim": dim,
                    }, kernel="rope_split_rows_f32_checked")

    def attach_cache(role, source):
        columns = kv_heads * dim
        cache = external("prefix_" + role, [prefix_rows, columns])
        left, right = prefix_rows * columns, rows * columns
        return emit("cached_" + role, [memory, columns], "concat_feature_rows_checked",
                    {"left": cache, "right": source}, {"R": 1, "L": left, "C": right, "J": left + right}, {
                        "rows": 1, "left_elements": left, "right_elements": right,
                        "output_elements": left + right, "left_width": left, "right_width": right,
                        "width": left + right,
                    })

    def add(name, left, right):
        count = rows * width
        return emit(name, [rows, width], "add_rows_checked", {"left": left, "right": right},
                    {"N": count}, dict.fromkeys(("left_elements", "right_elements", "output_elements", "elements"), count))

    hidden = "external:hidden"
    norm = adaptive_norm("input_layernorm", hidden)
    query = rotate("query", project("q_proj", norm, rows, heads * dim, "self_attn.q_proj"), heads)
    key = attach_cache("key", rotate("key", project("k_proj", norm, rows, kv_heads * dim, "self_attn.k_proj"), kv_heads))
    value = attach_cache("value", project("v_proj", norm, rows, kv_heads * dim, "self_attn.v_proj"))
    ranges = external("ranges", [rows, 4], "i32")
    workspace = rows * heads * dim + memory
    context = emit("attention", [rows, heads * dim], "attention_ranges_checked",
                   {"query": query, "key": key, "value": value, "ranges": ranges},
                   {"Q": rows, "S": memory, "H": heads, "G": kv_heads, "D": dim, "X": workspace}, {
                       "query_elements": rows * heads * dim, "key_elements": memory * kv_heads * dim,
                       "value_elements": memory * kv_heads * dim, "output_elements": rows * heads * dim,
                       "scratch_elements": workspace, "range_elements": rows * 4, "query_tokens": rows,
                       "memory_tokens": memory, "heads": heads, "kv_heads": kv_heads, "head_dim": dim,
                   }, params={"scale": dim ** -0.5})
    residual = add("attention_residual", hidden, project("o_proj", context, rows, width, "self_attn.o_proj",
                                                         bias=False, incoming=heads * dim))
    mlp_input = adaptive_norm("post_attention_layernorm", residual)
    for node in mlp_ops:
        inputs = node["graph_slots"]["inputs"]
        for key, ref in inputs.items():
            if ref == hidden:
                inputs[key] = mlp_input
    mlp_ops[-1]["id"] = "mlp_output"
    mlp_ops[-1]["graph_slots"]["outputs"]["output"] = buffer("mlp_output", [rows, width])
    ops.extend(mlp_ops)
    add("output", residual, "mlp_output")
    graph["name"] = "lingbot_action_layer"
    graph["native_entry"]["function"] = "ck_lingbot_action_layer"
    return graph, config, weights


def build_stack(rows, prefix_rows, *, layers=36):
    """Connect action layers through their hidden states and publish final RMSNorm."""
    if type(layers) is not int or not 1 <= layers <= 36:
        raise ValueError("invalid LingBot action-expert depth")
    shared = {"hidden", "time_condition", "cosine", "sine", "ranges", "expert_slots"}
    ops, buffers, dtypes, weights = [], {}, {}, {}
    for layer in range(layers):
        graph, config, schema = build_circuit(rows, prefix_rows, layer=layer)
        namespace = f"layer_{layer}."

        def resolve(ref):
            if not ref.startswith("external:"):
                return namespace + ref
            tensor = ref.removeprefix("external:")
            if tensor == "hidden" and layer:
                return f"layer_{layer - 1}.output"
            return "external:" + (tensor if tensor in shared else namespace + tensor)

        for name, spec in graph["activation_buffers"].items():
            scoped = name if name in shared else namespace + name
            buffers[scoped] = spec
            dtypes[scoped] = config["activation_buffer_dtypes"][name]
        for node in graph["block_types"]["block"]["body"]["ops"]:
            node["id"] = namespace + node["id"]
            slots = node["graph_slots"]
            slots["inputs"] = {port: resolve(ref) for port, ref in slots["inputs"].items()}
            slots["outputs"] = {port: resolve(ref) for port, ref in slots["outputs"].items()}
            ops.append(node)
        weights.update(schema)

    width = 768
    name = EXPERT.removesuffix(".layers") + ".norm.weight"
    weights[name] = ([width], "F32")
    buffers["output"] = {"shape": [rows, width]}
    dtypes["output"] = "fp32"
    ops.append({
        "id": "output", "op": "rmsnorm_f32_square_f64_sum_rows_checked", "kernel": "rmsnorm_f32_square_f64_sum_rows_checked",
        "returns_status": True, "weight_refs": {"gamma": name},
        "graph_slots": {"inputs": {"input": f"layer_{layers - 1}.output"}, "outputs": {"output": "output"}},
        "params": {"R": rows, "C": width, "eps": 1e-6, "call_constants": {
            "rows": rows, "width": width, "input_stride": width, "output_stride": width,
            "input_elements": rows * width, "output_elements": rows * width, "gamma_elements": width,
        }},
    })
    graph["name"] = "lingbot_action_stack"
    graph["native_entry"]["function"] = "ck_lingbot_action_stack"
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {name: name for name in buffers}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config["activation_buffer_dtypes"] = dtypes
    return graph, config, weights
