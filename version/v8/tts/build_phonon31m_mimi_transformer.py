"""Compose the Phonon Mimi decoder transformer over bounded feature rows."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph
from version.v8.tts.build_phonon31m_mimi_upsample import build_circuit as build_upsample


def build_circuit(rows, *, width=512, heads=8, inner=2048, layers=2,
                  weight_prefix="mimi.decoder_transformer.transformer.layers.", layer_scale=True):
    if any(type(n) is not int or n < 1 for n in (rows, width, heads, inner, layers)):
        raise ValueError("expected positive Mimi transformer dimensions")
    dim, remainder = divmod(width, heads)
    if remainder or dim % 2:
        raise ValueError("Mimi rotary heads must have an even width")
    graph = projection_graph(rows, width, width)
    graph["name"] = "phonon31m_mimi_transformer"
    graph["native_entry"]["function"] = "ck_phonon_mimi_transformer"
    buffers = {"input": [rows, width], "ranges": [rows, 4],
               "cosine": [rows, dim // 2], "sine": [rows, dim // 2]}
    weights, ops = {}, []
    elements = rows * width

    def emit(name, op, kernel, inputs, size, params, refs=None):
        buffers[name] = [rows, size]
        node = {"id": name, "op": op, "kernel": kernel, "returns_status": True,
                "graph_slots": {"inputs": inputs, "outputs": {"output": name}}, "params": params}
        if refs:
            node["weight_refs"] = refs
        ops.append(node)
        return name

    def norm(name, source, stem):
        for part in ("weight", "bias"):
            weights[f"{stem}.{part}"] = ([width], "F32")
        scratch = rows * (width + 2)
        return emit(name, "layernorm", "layernorm_rows_checked_param_epsilon_f32",
            {"input": source}, width, {
                "M": rows, "C": width, "Q": scratch, "epsilon": 1e-5, "call_constants": {
                    "norm_input_elements": elements, "norm_input_stride": width,
                    "norm_gamma_elements": width, "norm_beta_elements": width,
                    "norm_output_elements": elements, "norm_output_stride": width,
                    "norm_scratch_elements": scratch, "norm_rows": rows, "norm_channels": width,
                }},
            {"gamma": stem + ".weight", "beta": stem + ".bias"})

    def project(name, source, inp, out, stem):
        node = linear(name, source, name, inp, out, rows, stem)
        node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
        del node["weight_refs"]["bias"]
        del node["params"]["call_constants"]["linear_bias_elements"]
        weights[stem + ".weight"] = ([out, inp], "F32")
        buffers[name] = [rows, out]
        ops.append(node)
        return name

    def rotate(name, source):
        return emit(name, "rope_pairwise_rows_checked", "rope_pairwise_rows_f32_checked",
            {"input": source, "cosine": "external:cosine", "sine": "external:sine"},
            width, {"T": rows, "H": heads, "D": dim, "call_constants": {
                "rotation_input_elements": elements, "rotation_table_elements": rows * dim // 2,
                "rotation_output_elements": elements, "rotation_tokens": rows,
                "rotation_heads": heads, "rotation_head_dim": dim,
            }})

    def residual(name, left, right, scale):
        if not layer_scale:
            return add(name, left, right)
        weights[scale] = ([width], "F32")
        scaled = emit(name + "_scale", "channel_scale_rows_checked", "channel_scale_rows_checked_f32",
            {"input": right}, width, {"R": rows, "C": width, "call_constants": {
                "input_elements": elements, "input_stride": width, "scale_elements": width,
                "output_elements": elements, "output_stride": width,
                "rows": rows, "channels": width,
            }}, {"scale": scale})
        return add(name, left, scaled)

    def add(name, left, right):
        return emit(name, "add_rows_checked", "add_rows_checked_f32",
            {"left": left, "right": right}, width, {"N": elements, "call_constants": {
                "left_elements": elements, "right_elements": elements,
                "output_elements": elements, "elements": elements,
            }})

    source = "external:input"
    for layer in range(layers):
        name = f"l{layer}_"
        stem = f"{weight_prefix}{layer}."
        normalized = norm(name + "norm1", source, stem + "norm1")
        projected = [project(name + kind, normalized, width, width, stem + "self_attn." + kind)
                     for kind in ("q", "k", "v")]
        query = rotate(name + "rotated_q", projected[0])
        key = rotate(name + "rotated_k", projected[1])
        scratch = elements + rows
        attended = emit(name + "attention", "attention_ranges_checked", "attention_ranges_checked_f32",
            {"query": query, "key": key, "value": projected[2], "ranges": "external:ranges"},
            width, {"Q": rows, "S": rows, "H": heads, "G": heads, "D": dim, "X": scratch,
                    "scale": dim ** -0.5, "call_constants": {
                        "query_elements": elements, "key_elements": elements, "value_elements": elements,
                        "output_elements": elements, "range_elements": rows * 4, "scratch_elements": scratch,
                        "query_tokens": rows, "memory_tokens": rows, "heads": heads,
                        "kv_heads": heads, "head_dim": dim,
                    }})
        output = project(name + "attn_out", attended, width, width, stem + "self_attn.out_proj")
        source = residual(name + "attention_residual", source, output, stem + "layer_scale_1.scale")
        normalized = norm(name + "norm2", source, stem + "norm2")
        hidden = project(name + "linear1", normalized, width, inner, stem + "linear1")
        activated = emit(name + "gelu", "gelu", "gelu_rows_erf_checked_f32", {"input": hidden},
            inner, {"M": rows, "C": inner, "Q": rows * inner, "call_constants": {
                "gelu_input_elements": rows * inner, "gelu_input_stride": inner,
                "gelu_output_elements": rows * inner, "gelu_output_stride": inner,
                "gelu_scratch_elements": rows * inner, "gelu_rows": rows, "gelu_channels": inner,
            }})
        hidden = project(name + "linear2", activated, inner, width, stem + "linear2")
        result = "output" if layer + 1 == layers else name + "output"
        source = residual(result, source, hidden, stem + "layer_scale_2.scale")
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in buffers.items()}
    graph["activation_bindings"] = {name: name for name in buffers}
    config = {"num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
              "head_dim": dim, "intermediate_size": inner, "context_length": rows,
              "max_seq_len": rows, "activation_buffer_dtypes": {"ranges": "i32"}}
    return graph, config, weights


def build_connected(frames, *, width=512, heads=8, inner=2048, layers=2, stride=16):
    upsample, _, upsample_weights = build_upsample(frames, channels=width, stride=stride)
    rows = frames * stride
    graph, config, weights = build_circuit(rows, width=width, heads=heads, inner=inner, layers=layers)
    graph["name"] = "phonon31m_mimi_upsample_transformer"
    graph["native_entry"]["function"] = "ck_phonon_mimi_upsample_transformer"
    graph["activation_buffers"].update(upsample["activation_buffers"])
    graph["activation_bindings"].update(upsample["activation_bindings"])
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["inputs"]["input"] = "input"
    elements = rows * width
    transpose = {
        "id": "to_token_major", "op": "transpose_strided_checked",
        "kernel": "transpose_strided_f32_checked", "returns_status": True,
        "graph_slots": {"inputs": {"input": "upsampled"}, "outputs": {"output": "input"}},
        "params": {"R": width, "C": rows, "call_constants": {
            "transpose_input_elements": elements, "transpose_input_stride": rows,
            "transpose_output_elements": elements, "transpose_output_stride": width,
            "transpose_rows": width, "transpose_columns": rows,
        }},
    }
    ops[:0] = [*upsample["block_types"]["block"]["body"]["ops"], transpose]
    return graph, config, {**upsample_weights, **weights}
