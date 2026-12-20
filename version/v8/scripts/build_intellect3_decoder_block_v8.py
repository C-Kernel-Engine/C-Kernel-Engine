"""Compose INTELLECT-3 block 1 with checked packed projections and experts."""

from version.v8.scripts.build_intellect3_routed_mlp_v8 import connect_mlp
from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear, sigmoid_router_graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0, ggml_row_bytes,
)

ATTENTION_STORAGE = {"q": "Q3_K", "k": "Q8_0", "v": "Q5_K", "output": "Q3_K"}
PACKED_TYPES = {"Q3_K": GGML_TYPE_Q3_K, "Q4_K": GGML_TYPE_Q4_K,
                "Q5_K": GGML_TYPE_Q5_K, "Q5_1": GGML_TYPE_Q5_1,
                "Q6_K": GGML_TYPE_Q6_K, "Q8_0": GGML_TYPE_Q8_0}
DENSE_STORAGE = ("Q3_K", "Q3_K", "Q5_1")


def build_circuit(capacity, *, slots=128, packed_attention=True):
    """Caller supplies contiguous positions and discards state after a failed block."""
    return decoder_block(capacity, width=4096, heads=96, kv_heads=8, dim=128,
                         rotary=64, experts=128, inner=1408, slots=slots,
                         packed_attention=packed_attention)


def decoder_block(capacity, *, width, heads, kv_heads, dim, rotary, experts, inner, slots,
                  packed_attention=True, dense=False, layer=1, routed_gate="Q3_K",
                  routed_down="Q5_1", shared_types=("Q8_0", "Q8_0", "Q8_0"),
                  attention_types=None, dense_types=DENSE_STORAGE):
    if (any(type(x) is not int or x <= 0 for x in
            (capacity, width, heads, kv_heads, dim, rotary, experts, inner))
            or capacity > 131072 or heads % kv_heads or rotary > dim or rotary % 2 or experts < 8):
        raise ValueError("invalid GLM MoE block geometry")
    prefix = "blk.0" if dense else f"blk.{layer}"
    attention_types = ATTENTION_STORAGE if attention_types is None else attention_types
    if dense:
        author = Graph("intellect3_decoder_block", 1, width, heads, inner)
        author.buffers["hidden"] = author.buffers.pop("input")
        graph, weights = author.finish().circuit, author.weights
        config = dict(num_layers=1, embed_dim=width, intermediate_size=inner,
                      activation_buffer_dtypes={"hidden": "fp32"})
    else:
        graph, config, weights = connect_mlp(
            *sigmoid_router_graph("intellect3_decoder_block", 1, width, experts, 8, 1.0,
                                  f"{prefix}.ffn_gate_inp.weight", f"{prefix}.exp_probs_b.bias"),
            inner, slots, prefix=prefix, routed_gate=routed_gate, routed_down=routed_down,
            shared_types=shared_types,
        )
    graph["name"] = "intellect3_decoder_block"
    entry = graph["native_entry"]
    entry["function"] = "ck_intellect3_decoder_block"
    entry["params"].append({"c_type": "size_t", "name": "position"})
    config.update(num_heads=heads, num_kv_heads=kv_heads, head_dim=dim,
                  context_length=capacity, max_seq_len=capacity)
    block = graph["block_types"]["block"]["body"]
    mlp = block["ops"]
    ops = []

    def buffer(name, shape, **properties):
        graph["activation_buffers"][name] = {"shape": shape, **properties}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = "fp32"

    def emit(name, op, kernel, sources, outputs, constants, *, refs=None, **params):
        node = {
            "id": name, "op": op, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": sources, "outputs": outputs},
            "params": {**params, "call_constants": constants},
        }
        if refs:
            node["weight_refs"] = refs
        ops.append(node)

    def norm(name, source, weight):
        buffer(name, [1, width])
        weights[weight] = ([width], "F32")
        emit(name, "rmsnorm_rows_checked", "rmsnorm_rows_checked_f32",
             {"input": source}, {"output": name},
             dict.fromkeys(("input_elements", "input_stride", "gamma_elements",
                            "output_elements", "output_stride", "width"), width) | {"rows": 1},
             refs={"gamma": weight}, R=1, C=width, eps=1e-5)

    def project(name, source, input_width, channels, key, *, bias, dtype):
        weight = key + ".weight"
        weights[weight] = ([channels, input_width], dtype)
        buffer(name, [1, channels])
        dot = name + "_dot" if bias else name
        if bias:
            buffer(dot, [1, channels])
        if dtype != "F32":
            if dtype not in PACKED_TYPES:
                raise ValueError(f"{weight}: unsupported checked projection storage {dtype}")
            op = f"linear_rows_{dtype.lower()}_checked"
            emit(dot, op, op + "_f32", {"input": source}, {"output": dot}, {
                "input_elements": input_width,
                "weight_bytes": channels * ggml_row_bytes(PACKED_TYPES[dtype], input_width),
                "output_elements": channels, "rows": 1, "width": input_width, "channels": channels,
            }, refs={"weight": weight}, M=1, K=input_width, N=channels)
        else:
            node = linear(dot, source, dot, input_width, channels, 1, key)
            node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
            del node["weight_refs"]["bias"], node["params"]["call_constants"]["linear_bias_elements"]
            ops.append(node)
        if bias:
            weights[f"{key}.bias"] = ([channels], "F32")
            emit(name, "add_rows_checked", "add_weight_vector_checked_f32",
                 {"left": dot}, {"output": name}, dict.fromkeys(
                     ("left_elements", "right_elements", "output_elements", "elements"), channels),
                 refs={"right": key + ".bias"}, N=channels)

    def add(name, left, right):
        buffer(name, [1, width])
        emit(name, "add_rows_checked", "add_rows_checked_f32", {"left": left, "right": right},
             {"output": name}, dict.fromkeys(("left_elements", "right_elements",
                                             "output_elements", "elements"), width), N=width)

    norm("attn_norm", "external:hidden", f"{prefix}.attn_norm.weight")
    for role, count in (("q", heads), ("k", kv_heads), ("v", kv_heads)):
        project(role, "attn_norm", width, count * dim, f"{prefix}.attn_{role}", bias=True,
                dtype=attention_types[role] if packed_attention else "F32")
        if role != "v":
            name = role + "_positioned"
            buffer(name, [count, dim])
            emit(name, "rope_split_partial_position_checked", "rope_split_partial_position_f32_checked",
                 {"input": role}, {"output": name}, {
                     "input_elements": count * dim, "output_elements": count * dim, "heads": count,
                     "head_dim": dim, "rotary_dim": rotary, "capacity": capacity,
                 }, H=count, D=dim, RD=rotary, S=capacity, freq_base=1000000.0)
    for name in ("cache_k", "cache_v"):
        buffer(name, [kv_heads, capacity, dim], lifetime="sequence", mutable=True)
    buffer("attention_scores", [heads, capacity])
    buffer("attention_stage", [heads, dim])
    buffer("attention_out", [1, heads * dim])
    emit("attention", "attention_decode_append_checked", "attention_decode_append_entry_position_checked_f32",
         {"q": "q_positioned", "k_new": "k_positioned", "v_new": "v",
          "cache_k": "external:cache_k", "cache_v": "external:cache_v"},
         {"work_scores": "attention_scores", "staged": "attention_stage", "out": "attention_out",
          "cache_k": "external:cache_k", "cache_v": "external:cache_v"}, {
             "heads": heads, "kv_heads": kv_heads, "head_dim": dim, "cache_capacity": capacity,
             "q_elements": heads * dim, "k_new_elements": kv_heads * dim, "v_new_elements": kv_heads * dim,
             "k_cache_elements": kv_heads * capacity * dim, "v_cache_elements": kv_heads * capacity * dim,
             "score_elements": heads * capacity, "staged_output_elements": heads * dim,
             "output_elements": heads * dim,
         }, H=heads, KV=kv_heads, S=capacity, D=dim)
    project("attn_projected", "attention_out", heads * dim, width, f"{prefix}.attn_output", bias=False,
            dtype=attention_types["output"] if packed_attention else "F32")
    add("ffn_input", "external:hidden", "attn_projected")
    norm("ffn_norm", "ffn_input", f"{prefix}.post_attention_norm.weight")
    if dense:
        for role, dtype in zip(("gate", "up"), dense_types[:2], strict=True):
            project("ffn_" + role, "ffn_norm", width, inner, f"{prefix}.ffn_{role}",
                    bias=False, dtype=dtype)
        buffer("ffn_activation", [1, inner])
        emit("ffn_activation", "silu_mul_rows_checked", "silu_mul_rows_checked_f32",
             {"gate": "ffn_gate", "up": "ffn_up"}, {"output": "ffn_activation"},
             dict.fromkeys(("gate_elements", "up_elements", "output_elements", "elements"), inner),
             N=inner)
        project("output", "ffn_activation", inner, width, f"{prefix}.ffn_down",
                bias=False, dtype=dense_types[2])
    else:
        for node in mlp:
            inputs = node["graph_slots"]["inputs"]
            for key, value in inputs.items():
                if value == "external:hidden":
                    inputs[key] = "ffn_norm"
        ops.extend(mlp)
    add("block_output", "ffn_input", "output")
    block["ops"] = ops
    return graph, config, weights


def decoder_pair(capacity, *, dense_inner, **geometry):
    """Two blocks with independent cache regions and a direct residual-stream edge."""
    first, config, weights = decoder_block(
        capacity, **(geometry | {"inner": dense_inner}), dense=True)
    append_decoder_block(first, config, weights, decoder_block(capacity, **geometry), 1)
    first["name"] = "intellect3_decoder_pair"
    first["native_entry"]["function"] = "ck_intellect3_decoder_pair"
    return first, config, weights


def append_decoder_block(first, config, weights, block, layer):
    second, second_config, second_weights = block
    prefix = f"layer{layer}_"
    previous = "block_output" if layer == 1 else f"layer{layer - 1}_block_output"

    def next_slot(slot):
        if slot == "external:hidden":
            return previous
        if slot.startswith("external:"):
            return "external:" + prefix + slot.removeprefix("external:")
        return prefix + slot

    for key, value in second["activation_buffers"].items():
        if key == "hidden":
            continue
        name = next_slot(key)
        first["activation_buffers"][name] = value
        first["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = second_config["activation_buffer_dtypes"][key]
    # Checked graphs lower this explicit schedule as one flat native entry.
    ops = first["block_types"]["block"]["body"]["ops"]
    for node in second["block_types"]["block"]["body"]["ops"]:
        node["id"] = next_slot(node["id"])
        for direction in ("inputs", "outputs"):
            ports = node["graph_slots"][direction]
            for name, slot in ports.items():
                ports[name] = next_slot(slot)
        ops.append(node)
    weights.update(second_weights)


def build_pair(capacity, *, slots=128):
    return decoder_pair(capacity, dense_inner=10944, width=4096, heads=96, kv_heads=8,
                        dim=128, rotary=64, experts=128, inner=1408, slots=slots)
