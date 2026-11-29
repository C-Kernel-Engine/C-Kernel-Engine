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
