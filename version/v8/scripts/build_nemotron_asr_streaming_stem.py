"""Declare the causal first convolution over explicitly padded acoustic rows."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(frames, *, bins=128, channels=256, first):
    if any(type(value) is not int or value < 1 for value in (frames, bins, channels)):
        raise ValueError("expected positive stem dimensions")
    if not first and frames < 2:
        raise ValueError("a continuation needs at least two mel rows")
    height, width = frames + (2 if first else 1), bins + 3
    rows, columns = (height - 3) // 2 + 1, (width - 3) // 2 + 1
    shapes = {"padded": [1, height, width], "stem": [channels, rows, columns],
              "output": [channels, rows, columns]}
    graph = projection_graph(rows, bins, channels)
    graph["name"] = "nemotron_asr_causal_conv_stem"
    graph["native_entry"]["function"] = "ck_nemotron_asr_causal_conv_stem"
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    activation_rows = channels * rows
    elements = activation_rows * columns
    graph["block_types"]["block"]["body"]["ops"] = [
        {
            "id": "convolution", "op": "audio_conv2d", "kernel": "audio_conv2d_whc_grouped_f32",
            "returns_status": True, "weight_refs": {"weight": "weight", "bias": "bias"},
            "graph_slots": {"inputs": {"input": "external:padded"}, "outputs": {"output": "stem"}},
            "params": {"input_width": width, "input_height": height, "input_channels": 1,
                       "output_channels": channels, "kernel_width": 3, "kernel_height": 3,
                       "stride_width": 2, "stride_height": 2, "padding_width": 0, "padding_height": 0,
                       "groups": 1, "output_width": columns, "output_height": rows},
        },
        {
            "id": "relu", "op": "clip_strided_checked", "kernel": "clip_strided_f32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": "stem"}, "outputs": {"output": "output"}},
            "params": {"R": activation_rows, "C": columns, "minimum": 0.0, "maximum": 3.4028234663852886e38,
                       "call_constants": {"clip_input_elements": elements,
                           "clip_input_stride": columns, "clip_output_elements": elements,
                           "clip_output_stride": columns, "clip_rows": activation_rows,
                           "clip_columns": columns}},
        },
    ]
    config = {"num_layers": 1, "embed_dim": bins, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": bins, "intermediate_size": bins, "context_length": rows, "max_seq_len": rows}
    return graph, config, {"weight": ([channels, 1, 3, 3], "F32"), "bias": ([channels], "F32")}


def build_subsampling(frames, *, bins=128, channels=256, hidden=1024, first):
    if type(hidden) is not int or hidden < 1 or (not first and frames < 8):
        raise ValueError("subsampling requires enough rows to emit a token")
    graph, config, _ = build_circuit(frames, bins=bins, channels=channels, first=first)
    graph["name"] = "nemotron_asr_causal_subsampling"
    graph["native_entry"]["function"] = "ck_nemotron_asr_causal_subsampling"
    buffers = graph["activation_buffers"]
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops.clear()
    buffers.clear()
    weights = {}
    prefix_count = 2 if first else 1

    def buffer(name, shape):
        buffers[name] = {"shape": shape}

    def op(name, kind, kernel, inputs, shape, params, weight_refs=None):
        buffer(name, shape)
        node = {"id": name, "op": kind, "kernel": kernel, "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": {"output": name}}, "params": params}
        if weight_refs:
            node["weight_refs"] = weight_refs
        ops.append(node)
        return name

    def conv(name, source, weight, input_shape, output_shape, *, kernel, stride, groups):
        c_in, h_in, w_in = input_shape
        c_out, h_out, w_out = output_shape
        refs = {"weight": weight + ".weight", "bias": weight + ".bias"}
        weights[refs["weight"]] = ([c_out, c_in // groups, kernel, kernel], "F32")
        weights[refs["bias"]] = ([c_out], "F32")
        return op(name, "audio_conv2d", "audio_conv2d_whc_grouped_f32", {"input": source}, output_shape,
            {"input_width": w_in, "input_height": h_in, "input_channels": c_in,
             "output_channels": c_out, "kernel_width": kernel, "kernel_height": kernel,
             "stride_width": stride, "stride_height": stride, "padding_width": 0, "padding_height": 0,
             "groups": groups, "output_width": w_out, "output_height": h_out}, refs)

    time, frequency = frames, bins
    buffer("mel", [1, time, frequency])
    source = "external:mel"
    for layer in range(3):
        c_in = 1 if layer == 0 else channels
        cache = f"history{layer}"
        buffer(cache, [c_in, prefix_count, frequency])
        padded_shape = [c_in, time + prefix_count, frequency + 3]
        pad = op(f"padded{layer}", "prefix_pad_channel_rows_checked", "prefix_pad_channel_rows_f32_checked",
            {"rows": source, "prefix": "external:" + cache}, padded_shape,
            {"channels": c_in, "row_count": time, "prefix_count": prefix_count,
             "width": frequency, "left": 2, "right": 1})
        time, frequency = (time + prefix_count - 3) // 2 + 1, frequency // 2 + 1
        shape = [channels, time, frequency]
        stem = f"layers.{layer - 1}"
        name = "conv_in" if layer == 0 else stem + ".depthwise_conv"
        value = conv(f"conv{layer}", pad, name, padded_shape, shape, kernel=3, stride=2, groups=c_in)
        if layer:
            value = conv(f"pointwise{layer}", value, stem + ".pointwise_conv", shape, shape,
                         kernel=1, stride=1, groups=1)
        rows, elements = channels * time, channels * time * frequency
        source = op(f"stage{layer}", "clip_strided_checked", "clip_strided_f32_checked",
            {"input": value}, shape, {"R": rows, "C": frequency,
                "minimum": 0.0, "maximum": 3.4028234663852886e38, "call_constants": {
                    "clip_input_elements": elements, "clip_input_stride": frequency,
                    "clip_output_elements": elements, "clip_output_stride": frequency,
                    "clip_rows": rows, "clip_columns": frequency,
                }})
    flattened = channels * frequency
    op("encoder_rows", "channel_time_transpose_checked", "channel_time_transpose_f32_checked",
       {"input": source}, [time, flattened], {"channels": channels, "rows": time, "width": frequency})
    buffer("output", [time, hidden])
    ops.append(linear("project", "encoder_rows", "output", flattened, hidden, time, "linear"))
    weights.update({"linear.weight": ([hidden, flattened], "F32"), "linear.bias": ([hidden], "F32")})
    graph["activation_bindings"] = {name: name for name in buffers}
    config.update(context_length=time, max_seq_len=time)
    return graph, config, weights
