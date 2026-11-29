"""Declare the Nemotron RNNT predictor's embedding, LSTM state and projection."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(*, width=640, vocab=1025):
    if any(type(value) is not int or not 1 <= value <= 8192 for value in (width, vocab)):
        raise ValueError("invalid bounded predictor geometry")
    graph = projection_graph(1, width, width)
    graph["name"] = "nemotron_asr_rnnt_predictor"
    graph["native_entry"]["function"] = "ck_nemotron_asr_rnnt_predictor"
    shapes = {"token": [1], "embedded": [1, width], "prediction": [1, width]}
    weights = {"embedding.weight": ([vocab, width], "F32"),
               "decoder_projector.weight": ([width, width], "F32"),
               "decoder_projector.bias": ([width], "F32")}
    ops = [{
        "id": "embed", "op": "embedding_lookup_token_major_checked",
        "kernel": "audio_text_embedding_token_major_f32", "returns_status": True,
        "weight_refs": {"table": "embedding.weight"},
        "graph_slots": {"inputs": {"ids": "external:token"}, "outputs": {"output": "embedded"}},
        "params": {"T": 1, "V": vocab, "C": width,
                   "call_constants": {"id_elements": 1, "table_elements": vocab * width,
                       "vocabulary": vocab, "channels": width, "table_stride": width,
                       "output_elements": width, "tokens": 1, "output_stride": width}},
    }]
    source = "embedded"
    for layer in range(2):
        state = {}
        for name in ("hidden_in", "cell_in", "hidden_out", "cell_out"):
            state[name] = f"{name}_{layer}"
            shapes[state[name]] = [width]
        refs = {}
        for role in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            name = f"lstm.{role}_l{layer}"
            refs[role] = name
            weights[name] = ([4 * width, width] if role.startswith("weight") else [4 * width], "F32")
        ops.append({
            "id": f"lstm_{layer}", "op": "audio_lstm_step_out_of_place",
            "kernel": "audio_lstm_step_out_of_place_f32", "returns_status": True,
            "weight_refs": refs,
            "graph_slots": {
                "inputs": {"input": source, "hidden_in": "external:" + state["hidden_in"],
                           "cell_in": "external:" + state["cell_in"]},
                "outputs": {"hidden_out": state["hidden_out"], "cell_out": state["cell_out"]},
            },
            "params": {"I": width, "H": width, "input_size": width, "hidden_size": width},
        })
        source = state["hidden_out"]
    ops.append(linear("project", source, "prediction", width, width, 1, "decoder_projector"))
    graph["block_types"]["block"]["body"]["ops"] = ops
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": width, "context_length": 1, "max_seq_len": 1,
              "activation_buffer_dtypes": {"token": "i32"}}
    return graph, config, weights
