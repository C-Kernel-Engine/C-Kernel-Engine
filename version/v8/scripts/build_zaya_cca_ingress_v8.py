"""Declare BF16 projections, temporal mixers, and value delay in ZAYA CCA."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import bf16_row_norm
from version.v8.scripts.checked_circuit_authoring_v8 import concat_bf16, slice_bf16
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


NORM_WEIGHT = "input_layernorm.weight"
PROJECTION_STEM = "self_attn.qkv_proj."


def _valid_conv(name, source, rows, channels, groups, weight, *, packed=False):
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
    params = {"T": input_rows, "R": rows, "C": channels, "O": channels,
              "I": group_width, "K": taps, "call_constants": constants}
    kernel = provider
    if packed:
        kernel = "conv1d_token_major_bf16_packed_checked"
        work = rows * (channels + 2 * group_width + group_width * taps)
        del constants["staged_elements"]
        constants.update(workspace_elements=work, input_block=16, pair_chunk=group_width * taps // 2)
        params["P"] = work
    return {
        "id": name, "op": provider, "kernel": kernel, "returns_status": True,
        "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
        "weight_refs": {"weight": weight + ".weight", "bias": weight + ".bias"},
        "params": params,
    }


def build_circuit(rows, *, width=2048, heads=8, kv_heads=2, head_dim=128, epsilon=1e-5, packed=False):
    if (any(type(value) is not int or value < 1 for value in (rows, width, heads, kv_heads, head_dim))
            or heads % kv_heads or head_dim % 2):
        raise ValueError("invalid CCA projection geometry")
    if packed and (width % 16 or head_dim % 16 or (kv_heads * head_dim // 2) % 16):
        raise ValueError("packed CCA requires complete 16-channel tiles")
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
        if packed:
            projection["kernel"] = "linear_rows_bf16_packed_checked"
            projection["params"]["call_constants"]["pair_chunk"] = min(width // 2, 256 if rows == 1 else 512)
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
        _valid_conv("qk_mixed", "qk_depthwise", rows, channels, heads + kv_heads, grouped, packed=packed),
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


def build_attention(rows, *, prefix_rows=0, width=2048, heads=8, kv_heads=2, head_dim=128,
                    rotary_dim=64, epsilon=1e-5, packed=False, reference_arithmetic=False):
    """Compose CCA, key visibility, split-half RoPE, and attention readout."""
    if (type(prefix_rows) is not int or prefix_rows < 0 or rows + prefix_rows > 131072
            or type(rotary_dim) is not int or not 2 <= rotary_dim <= head_dim or rotary_dim % 2):
        raise ValueError("invalid attention geometry")
    graph, config, weights = build_circuit(
        rows, width=width, heads=heads, kv_heads=kv_heads, head_dim=head_dim, epsilon=epsilon, packed=packed,
    )
    graph["name"] = "zaya_cca_attention"
    graph["native_entry"]["function"] = "ck_zaya_cca_attention"
    ops = graph["block_types"]["block"]["body"]["ops"]
    q_width, k_width = heads * head_dim, kv_heads * head_dim

    def buffer(name, shape, dtype="bf16"):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = dtype

    buffer("query_normalized", [rows, q_width])
    buffer("key_normalized", [rows, k_width])
    temp = "self_attn.qk_norm.temp"
    weights[temp] = ([kv_heads], "BF16")
    op = "gqa_mix_l2_bf16_checked"
    ops.append({
        "id": "qk_mix_normalize", "op": op, "kernel": op, "returns_status": True,
        "graph_slots": {"inputs": {"query": "q", "key": "k", "mixed": "qk_mixed"},
                        "outputs": {"query_out": "query_normalized", "key_out": "key_normalized"}},
        "weight_refs": {"temperature": temp},
        "params": {"T": rows, "H": heads, "G": kv_heads, "D": head_dim, "call_constants": {
            "rows": rows, "heads": heads, "kv_heads": kv_heads, "dim": head_dim,
            "query_elements": rows * q_width, "key_elements": rows * k_width,
            "mixed_elements": rows * (q_width + k_width),
        }},
    })

    for table in ("cosine", "sine"):
        buffer(table, [rows, rotary_dim // 2])
    for name, count in (("query", heads), ("key", kv_heads)):
        target = name + "_rotary"
        buffer(target, [rows, count * head_dim])
        op = "rope_split_tables_bf16_checked"
        ops.append({
            "id": target, "op": op, "kernel": op, "returns_status": True,
            "graph_slots": {"inputs": {"input": name + "_normalized", "cosine": "external:cosine",
                                       "sine": "external:sine"}, "outputs": {"out": target}},
            "params": {"T": rows, "H": count, "D": head_dim, "U": rotary_dim, "call_constants": {
                "tokens": rows, "heads": count, "dim": head_dim, "rotary_dim": rotary_dim,
                "elements": rows * count * head_dim, "table_elements": rows * rotary_dim // 2,
            }},
        })

    memory_rows = prefix_rows + rows
    key, value = "key_rotary", "v_mixed"
    if prefix_rows:
        for name, tail in (("key", key), ("value", value)):
            buffer("prefix_" + name, [prefix_rows, k_width])
            buffer("memory_" + name, [memory_rows, k_width])
            ops.append(concat_bf16("memory_" + name, "external:prefix_" + name, tail,
                                   prefix_rows * k_width, rows * k_width))
        key, value = "memory_key", "memory_value"
    buffer("ranges", [rows, 4], "i32")
    buffer("context", [rows, q_width])
    scratch = rows * q_width + (16 if rows >= 64 else 1) * memory_rows
    if reference_arithmetic:
        attention = "attention_ranges_checked_bf16_softmax_lanes_pv_pairs"
    else:
        attention = "attention_ranges_checked_bf16_pv_f32" if packed else "attention_ranges_checked_bf16"
    ops.append({
        "id": "context", "op": "attention_ranges_checked", "kernel": attention,
        "returns_status": True,
        "graph_slots": {"inputs": {"query": "query_rotary", "key": key, "value": value,
                                   "ranges": "external:ranges"}, "outputs": {"output": "context"}},
        "params": {"Q": rows, "S": memory_rows, "H": heads, "G": kv_heads, "D": head_dim,
                   "X": scratch, "scale": head_dim ** -0.5, "call_constants": {
            "query_elements": rows * q_width, "key_elements": memory_rows * k_width,
            "value_elements": memory_rows * k_width, "output_elements": rows * q_width,
            "scratch_elements": scratch, "range_elements": rows * 4, "query_tokens": rows,
            "memory_tokens": memory_rows, "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim,
        }},
    })
    buffer("attention_output", [rows, width])
    projection = projection_graph(rows, q_width, width)["block_types"]["block"]["body"]["ops"][0]
    weight = "self_attn.o_proj.weight"
    weights[weight] = ([width, q_width], "BF16")
    projection.update(
        id="attention_output", weight_refs={"weight": weight},
        graph_slots={"inputs": {"input": "context"}, "outputs": {"output": "attention_output"}},
    )
    if packed:
        projection["kernel"] = "linear_rows_bf16_packed_checked"
        projection["params"]["call_constants"]["pair_chunk"] = min(q_width // 2, 256)
    ops.append(projection)
    return graph, config, weights
