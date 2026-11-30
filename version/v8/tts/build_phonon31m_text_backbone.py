"""Compose the released Phonon text/voice backbone and EOS readout."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.tts.build_phonon31m_mimi_transformer import build_circuit as transformer


def build_circuit(rows, *, width=512, heads=8, inner=2048, layers=6):
    graph, config, schema = transformer(rows, width=width, heads=heads, inner=inner, layers=layers,
                                       weight_prefix="flow_lm.transformer.layers.", layer_scale=False)
    graph["name"] = "phonon31m_text_backbone"
    graph["native_entry"]["function"] = "ck_phonon31m_text_backbone"
    buffers = graph["activation_buffers"]
    buffers["transformer_output"] = buffers.pop("output")
    buffers["condition"] = {"shape": [rows, width]}
    buffers["eos"] = {"shape": [rows, 1]}
    graph["activation_bindings"] = {name: name for name in buffers}
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[-1]["graph_slots"]["outputs"]["output"] = "transformer_output"
    stem = "flow_lm.out_norm"
    elements, scratch = rows * width, rows * (width + 2)
    ops.append({
        "id": "condition", "op": "layernorm", "kernel": "layernorm_rows_checked_param_epsilon_f32",
        "returns_status": True, "graph_slots": {"inputs": {"input": "transformer_output"},
                                               "outputs": {"output": "condition"}},
        "weight_refs": {"gamma": stem + ".weight", "beta": stem + ".bias"},
        "params": {"M": rows, "C": width, "Q": scratch, "epsilon": 1e-5, "call_constants": {
            "norm_input_elements": elements, "norm_input_stride": width,
            "norm_gamma_elements": width, "norm_beta_elements": width,
            "norm_output_elements": elements, "norm_output_stride": width,
            "norm_scratch_elements": scratch, "norm_rows": rows, "norm_channels": width,
        }},
    })
    ops.append(linear("eos_projection", "condition", "eos", width, 1, rows, "flow_lm.out_eos"))
    schema.update({stem + ".weight": ([width], "F32"), stem + ".bias": ([width], "F32"),
                   "flow_lm.out_eos.weight": ([1, width], "F32"), "flow_lm.out_eos.bias": ([1], "F32")})
    return graph, config, schema


def build_first_frame(rows):
    from version.v8.tts.build_phonon31m_lsd_flow import build_flow_to_pcm

    upstream, _, backbone_weights = build_circuit(rows)
    graph, config, flow_weights, codec_weights = build_flow_to_pcm(1)
    graph["name"] = "phonon31m_prompt_first_frame"
    graph["native_entry"]["function"] = "ck_phonon31m_prompt_first_frame"
    graph["activation_buffers"].pop("condition")
    graph["activation_buffers"].update({"prompt_" + name: schema
                                        for name, schema in upstream["activation_buffers"].items()})
    graph["activation_buffers"].update(bos_span={"shape": [1, 2]}, bos_condition={"shape": [1, 512]})
    graph["activation_bindings"] = {name: name for name in graph["activation_buffers"]}
    config["activation_buffer_dtypes"].update(prompt_ranges="i32", bos_span="i32")
    upstream_ops = upstream["block_types"]["block"]["body"]["ops"]

    def namespaced(source):
        return "external:prompt_" + source.removeprefix("external:") if source.startswith("external:") else "prompt_" + source

    for node in upstream_ops:
        node["id"] = "prompt_" + node["id"]
        slots = node["graph_slots"]
        slots["inputs"] = {port: namespaced(source) for port, source in slots["inputs"].items()}
        slots["outputs"] = {port: namespaced(output) for port, output in slots["outputs"].items()}
    upstream_ops.append({
        "id": "select_bos_condition", "op": "last_valid_row_checked", "kernel": "last_valid_row_checked_f32",
        "returns_status": True, "graph_slots": {"inputs": {"input": "prompt_condition", "span": "external:bos_span"},
                                               "outputs": {"output": "bos_condition"}},
        "params": {"T": rows, "C": 512, "call_constants": {
            "input_elements": rows * 512, "input_stride": 512, "token_capacity": rows,
            "valid_tokens": rows, "channels": 512, "span_elements": 2, "output_elements": 512,
        }},
    })
    downstream = graph["block_types"]["block"]["body"]["ops"]
    for node in downstream:
        for port, source in node["graph_slots"]["inputs"].items():
            if source == "external:condition":
                node["graph_slots"]["inputs"][port] = "bos_condition"
    downstream[:0] = upstream_ops
    return graph, config, backbone_weights, flow_weights, codec_weights


def build_decode(capacity, *, width=512, heads=8, inner=2048, layers=6):
    """Use the same projections and residual graph with checked cache append."""
    from version.v8.scripts.checked_circuit_authoring_v8 import bind_runtime_scalars, runtime_extent

    if type(capacity) is not int or not 2 <= capacity <= 512:
        raise ValueError("expected 2–512 cache slots")
    graph, config, schema = build_circuit(1, width=width, heads=heads, inner=inner, layers=layers)
    graph["name"] = "phonon31m_text_decode"
    graph["native_entry"]["function"] = "ck_phonon31m_text_decode"
    graph["runtime_lengths"] = {
        "decode_slot": {"producer": "check_slot", "result": "valid_extent",
                        "capacity": capacity - 1, "allow_zero": True},
    }
    graph["runtime_constants"] = {"value_elements": 1, "phoneme_count": 1,
                                  "max_duration": capacity - 1, "expanded_capacity": capacity - 1}
    shapes = graph["activation_buffers"]
    del shapes["ranges"]
    shapes.update(slot={"shape": [1]}, checked_slot={"shape": [1]})
    config["activation_buffer_dtypes"] = {"slot": "i32", "checked_slot": "i32"}
    dim = width // heads
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops.insert(0, runtime_extent("check_slot", "runtime_extent_sum", "slot", "decode_slot",
                                 "checked_slot", capacity=capacity - 1))
    for layer in range(layers):
        prefix = f"l{layer}_"
        attention = next(op for op in ops if op["id"] == prefix + "attention")
        cache_k, cache_v = prefix + "cache_k", prefix + "cache_v"
        work, staged = prefix + "work_scores", prefix + "staged"
        for name in (cache_k, cache_v):
            shapes[name] = {"shape": [heads, capacity, dim], "lifetime": "sequence"}
        shapes[work], shapes[staged] = {"shape": [heads, capacity]}, {"shape": [heads, dim]}
        attention.update(
            op="attention_decode_append_checked", kernel="attention_decode_append_checked_f32",
            graph_slots={
                "inputs": {"q": prefix + "rotated_q", "k_new": prefix + "rotated_k", "v_new": prefix + "v",
                           "cache_k": "external:" + cache_k, "cache_v": "external:" + cache_v},
                "outputs": {"out": prefix + "attention", "work_scores": work, "staged": staged,
                            "cache_k": "external:" + cache_k, "cache_v": "external:" + cache_v},
            },
            params={"H": heads, "KV": heads, "S": capacity, "D": dim, "call_constants": {
                "q_elements": width, "k_new_elements": width, "v_new_elements": width,
                "k_cache_elements": capacity * width, "v_cache_elements": capacity * width,
                "score_elements": heads * capacity, "staged_output_elements": width, "output_elements": width,
                "heads": heads, "kv_heads": heads, "cache_capacity": capacity, "head_dim": dim, "position": 0,
            }},
        )
        bind_runtime_scalars(attention, position="decode_slot")
    graph["activation_bindings"] = {name: name for name in shapes}
    return graph, config, schema
