"""Author one checked streaming Conformer block with explicit history operands."""

from copy import deepcopy

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, history, *, width=1024, heads=8, inner=4096, taps=9):
    if (any(type(n) is not int or n < 1 for n in (rows, width, heads, inner))
            or type(taps) is not int or taps < 2 or type(history) is not int or history < 0
            or width % heads):
        raise ValueError("invalid streaming Conformer geometry")

    memory, dim = rows + history, width // heads
    relative_rows = 2 * memory - 1
    graph = projection_graph(rows, width, width)
    graph["name"] = "nemotron_asr_conformer_block"
    graph["native_entry"]["function"] = "ck_nemotron_asr_conformer_block"
    shapes = {"input": [rows, width], "ranges": [rows, 4], "relative_input": [relative_rows, width],
              "content_bias": [width], "position_bias": [width], "conv_history": [width, taps - 1]}
    if history:
        shapes.update(key_history=[history, width], value_history=[history, width])
    weights, ops = {}, []
    elements = rows * width

    def emit(name, op, kernel, inputs, shape, params, refs=None):
        shapes[name] = shape
        node = {"id": name, "op": op, "kernel": kernel, "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": {"output": name}}, "params": params}
        if refs:
            node["weight_refs"] = refs
        ops.append(node)
        return name

    def norm(name, source, stem):
        weights[stem + ".weight"] = ([width], "F32")
        weights[stem + ".bias"] = ([width], "F32")
        scratch = rows * (width + 2)
        return emit(name, "layernorm", "layernorm_rows_checked_param_epsilon_f32",
            {"input": source}, [rows, width], {
                "M": rows, "C": width, "Q": scratch, "epsilon": 1e-5, "call_constants": {
                    "norm_input_elements": elements, "norm_input_stride": width,
                    "norm_gamma_elements": width, "norm_beta_elements": width,
                    "norm_output_elements": elements, "norm_output_stride": width,
                    "norm_scratch_elements": scratch, "norm_rows": rows, "norm_channels": width,
                }}, {"gamma": stem + ".weight", "beta": stem + ".bias"})

    def project(name, source, stem, inp=width, out=width, count=rows):
        node = linear(name, source, name, inp, out, count, stem)
        weights[stem + ".weight"] = ([out, inp], "F32")
        node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
        del node["weight_refs"]["bias"]
        del node["params"]["call_constants"]["linear_bias_elements"]
        shapes[name] = [count, out]
        ops.append(node)
        return name

    def silu(name, source, channels):
        size = rows * channels
        params = {"input_elements": size, "input_stride": channels, "output_elements": size,
                  "output_stride": channels, "rows": rows, "columns": channels}
        params = {"R": rows, "C": channels,
                  "call_constants": {"silu_" + key: value for key, value in params.items()}}
        return emit(name, "silu_strided_checked", "silu_strided_f32_checked",
                    {"input": source}, [rows, channels], params)

    def add(name, src, branch):
        return emit(name, "add_rows_checked", "add_rows_checked_f32", {"left": src, "right": branch},
                    [rows, width], {"N": elements, "call_constants": {
                        "left_elements": elements, "right_elements": elements,
                        "output_elements": elements, "elements": elements,
                    }})

    def feed_forward(index, src):
        prefix = f"ff{index}_"
        stem = f"feed_forward{index}"
        value = norm(prefix + "norm", src, f"norm_feed_forward{index}")
        value = project(prefix + "expand", value, stem + ".linear1", out=inner)
        value = silu(prefix + "silu", value, inner)
        value = project(prefix + "project", value, stem + ".linear2", inp=inner)
        scale = "constant.macaron_half"
        weights[scale] = ([width], "F32")
        half = emit(prefix + "half", "channel_scale_rows_checked", "channel_scale_rows_checked_f32",
                    {"input": value}, [rows, width], {
                        "R": rows, "C": width, "call_constants": {
                            "input_elements": elements, "input_stride": width, "scale_elements": width,
                            "output_elements": elements, "output_stride": width,
                            "rows": rows, "channels": width,
                        }}, {"scale": scale})
        return add(prefix + "residual", src, half)

    def prefix_pad(name, src, state, channels, count, prefix, row_width, shape):
        return emit(name, "prefix_pad_channel_rows_checked", "prefix_pad_channel_rows_f32_checked",
                    {"rows": src, "prefix": "external:" + state}, shape,
                    {"channels": channels, "row_count": count, "prefix_count": prefix,
                     "width": row_width, "left": 0, "right": 0})

    def transpose(name, src, source_channels, source_rows):
        return emit(name, "channel_time_transpose_checked", "channel_time_transpose_f32_checked",
                    {"input": src}, [source_rows, source_channels],
                    {"channels": source_channels, "rows": source_rows, "width": 1})

    value = feed_forward(1, "external:input")
    normalized = norm("attn_norm", value, "norm_self_att")
    q, k, v = [project(role, normalized, f"self_attn.{role}_proj") for role in ("q", "k", "v")]
    if history:
        k = prefix_pad("key", k, "key_history", 1, rows, history, width, [memory, width])
        v = prefix_pad("value", v, "value_history", 1, rows, history, width, [memory, width])
    relative = project("relative", "external:relative_input", "self_attn.relative_k_proj",
                       count=relative_rows)
    bias_refs = {name: "external:" + name for name in ("content_bias", "position_bias")}
    attention = emit("context", "attention_relative_ranges_checked", "attention_relative_ranges_checked_f32",
        {"query": q, "key": k, "value": v, "ranges": "external:ranges", "relative_key": relative, **bias_refs},
        [rows, width], {"Q": rows, "S": memory, "H": heads, "G": heads, "D": dim, "P": relative_rows,
                       "X": elements + memory, "scale": dim ** -0.5, "call_constants": {
                           "query_elements": elements, "key_elements": memory * width, "value_elements": memory * width,
                           "range_elements": rows * 4, "relative_elements": relative_rows * width,
                           "relative_rows": relative_rows, "bias_elements": width, "output_elements": elements,
                           "scratch_elements": elements + memory, "query_tokens": rows, "memory_tokens": memory,
                           "heads": heads, "kv_heads": heads, "head_dim": dim,
                       }})
    attention = project("attn_out", attention, "self_attn.o_proj")
    value = add("attn_residual", value, attention)

    conv = norm("conv_norm", value, "norm_conv")
    conv = project("conv_expand", conv, "conv.pointwise_conv1", out=2 * width)
    conv = transpose("conv_channel_input", conv, rows, 2 * width)
    conv = emit("glu", "audio_glu", "audio_glu_split_channel_major_f32",
                {"input": conv}, [width, rows], {"channels": width, "frames": rows})
    time = rows + taps - 1
    conv = prefix_pad("conv_pad", conv, "conv_history", width, rows, taps - 1, 1, [width, time])
    stem = "conv.depthwise_conv"
    weights[stem + ".weight"] = ([width, taps], "F32")
    weights[stem + ".bias"] = ([width], "F32")
    params = {"input_elements": width * time, "input_stride": time, "weight_elements": width * taps,
              "bias_elements": width, "output_elements": elements, "output_stride": rows,
              "scratch_elements": elements, "channels": width, "input_frames": time,
              "kernel_size": taps, "stride": 1, "output_frames": rows}
    params = {"C": width, "T": time, "K": taps, "U": rows, "Q": elements,
              "call_constants": {"conv_" + key: value for key, value in params.items()}}
    conv = emit("depthwise", "audio_conv1d_depthwise_checked", "audio_conv1d_depthwise_channel_major_f32_checked",
                {"input": conv}, [width, rows], params, {"weight": stem + ".weight", "bias": stem + ".bias"})
    conv = transpose("conv_token_output", conv, width, rows)
    conv = norm("conv_mid_norm", conv, "conv.norm")
    conv = silu("conv_silu", conv, width)
    conv = project("conv_project", conv, "conv.pointwise_conv2")
    value = add("conv_residual", value, conv)
    value = feed_forward(2, value)
    norm("output", value, "norm_out")

    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    config = {"num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
              "head_dim": dim, "intermediate_size": inner, "context_length": memory,
              "max_seq_len": memory, "activation_buffer_dtypes": {"ranges": "i32"}}
    return graph, config, weights


def build_stack(rows, history, *, width=1024, heads=8, inner=4096, taps=9, layers=24):
    """Repeat the same checked block with independent weights and cache ports."""
    if type(layers) is not int or layers < 1:
        raise ValueError("the Conformer stack needs at least one block")
    template, config, declarations = build_circuit(rows, history, width=width, heads=heads, inner=inner, taps=taps)
    graph = deepcopy(template)
    graph["name"] = "nemotron_asr_conformer_stack"
    graph["native_entry"]["function"] = "ck_nemotron_asr_conformer_stack"
    source_ops = template["block_types"]["block"]["body"]["ops"]
    source_buffers = template["activation_buffers"]
    shared = {"input", "ranges", "relative_input"}
    buffers = {name: source_buffers[name] for name in shared}
    ops, weights = [], {}
    source = "external:input"
    for layer in range(layers):
        prefix = f"l{layer}."
        output = "output" if layer == layers - 1 else prefix + "output"
        bindings = {name: name if name in shared else prefix + name for name in source_buffers}
        bindings["output"] = output
        buffers.update({bindings[name]: spec for name, spec in source_buffers.items() if name not in shared})
        names = {name: name if name.startswith("constant.") else prefix + name for name in declarations}
        weights.update({names[name]: spec for name, spec in declarations.items()})
        for base in source_ops:
            op = deepcopy(base)
            op["id"] = f"l{layer}_" + op["id"]
            for port, name in op["graph_slots"]["inputs"].items():
                if name == "external:input":
                    op["graph_slots"]["inputs"][port] = source
                elif name.startswith("external:"):
                    op["graph_slots"]["inputs"][port] = "external:" + bindings[name.removeprefix("external:")]
                else:
                    op["graph_slots"]["inputs"][port] = bindings[name]
            op["graph_slots"]["outputs"] = {port: bindings[name]
                                           for port, name in op["graph_slots"]["outputs"].items()}
            if "weight_refs" in op:
                op["weight_refs"] = {port: names[name] for port, name in op["weight_refs"].items()}
            ops.append(op)
        source = output
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {name: name for name in buffers}
    return graph, config, weights
