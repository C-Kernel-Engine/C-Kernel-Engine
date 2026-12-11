"""Declare BF16 projections, temporal mixers, and value delay in ZAYA CCA."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm
from version.v8.scripts.checked_circuit_authoring_v8 import concat_bf16, slice_bf16
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


NORM_WEIGHT = "input_layernorm.weight"
PROJECTION_STEM = "self_attn.qkv_proj."


def _valid_conv(name, source, rows, channels, groups, weight):
    taps = 2
    input_rows = rows + taps - 1
    group_width = channels // groups
    provider = "conv1d_token_major_bf16_checked"
    constants = {
        "input_elements": input_rows * channels,
        "weight_elements": channels * group_width * taps,
        "bias_elements": channels,
        "output_elements": rows * channels, "staged_elements": rows * channels,
        "input_rows": input_rows, "rows": rows, "channels": channels,
        "out_channels": channels, "taps": taps, "groups": groups, "input_group_width": group_width,
    }
    return {
        "id": name, "op": provider, "kernel": provider, "returns_status": True,
        "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
        "weight_refs": {"weight": weight + ".weight", "bias": weight + ".bias"},
        "params": {"T": input_rows, "R": rows, "C": channels, "O": channels,
                   "I": group_width, "K": taps, "call_constants": constants},
    }


def build_circuit(rows, *, width=2048, heads=8, kv_heads=2, head_dim=128, epsilon=1e-5):
    if (any(type(value) is not int or value < 1 for value in (rows, width, heads, kv_heads, head_dim))
            or heads % kv_heads or head_dim % 2):
        raise ValueError("invalid CCA projection geometry")
    projections = (
        ("q", "q_proj", heads * head_dim),
        ("k", "k_proj", kv_heads * head_dim),
        ("v_current", "v_proj_current", kv_heads * head_dim // 2),
        ("v_delayed", "v_proj_delayed", kv_heads * head_dim // 2),
    )
    graph = projection_graph(rows, width, heads * head_dim)
    graph["name"] = "zaya_cca_ingress"
    graph["native_entry"]["function"] = "ck_zaya_cca_ingress"
    buffers = {"input": {"shape": [rows, width]}, "normalized": {"shape": [rows, width]}}
    weights = {NORM_WEIGHT: ([width], "BF16")}
    ops = [bf16_row_norm(
        "normalize", "external:input", "normalized", rows, width, epsilon, "rmsnorm_rows_bf16_checked", NORM_WEIGHT,
    )]
    for name, stem, channels in projections:
        weight = f"{PROJECTION_STEM}{stem}.weight"
        projection = projection_graph(rows, width, channels)["block_types"]["block"]["body"]["ops"][0]
        projection.update(
            id=name, weight_refs={"weight": weight},
            graph_slots={"inputs": {"input": "normalized"}, "outputs": {"output": name}},
        )
        buffers[name] = {"shape": [rows, channels]}
        weights[weight] = ([channels, width], "BF16")
        ops.append(projection)
    q_width, k_width = heads * head_dim, kv_heads * head_dim
    channels = q_width + k_width
    value_half = k_width // 2
    intermediates = {
        "qk": [rows, channels], "qk_history": [2, channels],
        "qk_padded": [rows + 2, channels], "qk_depthwise": [rows + 1, channels],
        "qk_mixed": [rows, channels], "qk_next_history": [2, channels],
        "v_history": [1, value_half], "v_padded": [rows + 1, value_half],
        "v_previous": [rows, value_half], "v_next_history": [1, value_half],
        "v_mixed": [rows, k_width],
    }
    buffers.update({name: {"shape": shape} for name, shape in intermediates.items()})
    depthwise = PROJECTION_STEM + "conv_qk_depthwise"
    grouped = PROJECTION_STEM + "conv_qk_grouped"
    weights.update({
        depthwise + ".weight": ([channels, 1, 2], "BF16"),
        depthwise + ".bias": ([channels], "BF16"),
        grouped + ".weight": ([channels, head_dim, 2], "BF16"),
        grouped + ".bias": ([channels], "BF16"),
    })
    ops.extend((
        concat_bf16("qk", "q", "k", q_width, k_width, rows=rows),
        concat_bf16("qk_padded", "external:qk_history", "qk", 2 * channels, rows * channels),
        _valid_conv("qk_depthwise", "qk_padded", rows + 1, channels, channels, depthwise),
        _valid_conv("qk_mixed", "qk_depthwise", rows, channels, heads + kv_heads, grouped),
        slice_bf16("qk_next_history", "qk_padded", (rows + 2) * channels, rows * channels, 2 * channels),
        concat_bf16("v_padded", "external:v_history", "v_delayed", value_half, rows * value_half),
        slice_bf16("v_previous", "v_padded", (rows + 1) * value_half, 0, rows * value_half),
        concat_bf16("v_mixed", "v_current", "v_previous", value_half, value_half, rows=rows),
        slice_bf16("v_next_history", "v_delayed", rows * value_half, (rows - 1) * value_half, value_half),
    ))
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {name: name for name in buffers}
    config = {
        "num_layers": 1, "embed_dim": width, "intermediate_size": width,
        "num_heads": heads, "num_kv_heads": kv_heads, "head_dim": head_dim,
        "context_length": rows, "max_seq_len": rows,
        "activation_buffer_dtypes": dict.fromkeys(buffers, "bf16"),
    }
    return graph, config, weights
