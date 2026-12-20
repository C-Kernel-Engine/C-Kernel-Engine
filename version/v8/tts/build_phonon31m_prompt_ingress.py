"""Declare native text, default-voice and feedback input projections."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


WIDTH, VOCAB, LATENT = 512, 4000, 32
PREFIX = "flow_lm.condition_provider.conditioners."


def entry(name, shapes, ops, rows, *, ids=False):
    graph = projection_graph(rows, WIDTH, WIDTH)
    graph["name"] = name
    graph["native_entry"]["function"] = "ck_" + name
    graph["activation_buffers"] = {slot: {"shape": shape} for slot, shape in shapes.items()}
    graph["activation_bindings"] = {slot: slot for slot in shapes}
    graph["block_types"]["block"]["body"]["ops"] = ops
    return graph, {"num_layers": 1, "embed_dim": WIDTH, "num_heads": 1, "num_kv_heads": 1,
                   "head_dim": WIDTH, "intermediate_size": WIDTH, "context_length": rows,
                   "max_seq_len": rows, "activation_buffer_dtypes": {"ids": "i32"} if ids else {}}


def projection(name, source, weight, rows, columns):
    node = linear(name, "external:" + source, name, columns, WIDTH, rows, weight.removesuffix(".weight"))
    node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32")
    del node["weight_refs"]["bias"]
    del node["params"]["call_constants"]["linear_bias_elements"]
    return node


def prefix(voice_rows, tokens):
    if min(voice_rows, tokens) < 1:
        raise ValueError("expected nonempty voice and token rows")
    voice_weight = PREFIX + "speaker_wavs.output_proj.weight"
    token_weight = PREFIX + "transcript_in_segment.embed.weight"
    shape = {"voice": [voice_rows, WIDTH], "voice_projected": [voice_rows, WIDTH],
             "ids": [tokens], "text": [tokens, WIDTH], "output": [voice_rows + tokens, WIDTH]}
    lookup = {
        "id": "lookup", "op": "embedding_lookup_token_major_checked", "kernel": "audio_text_embedding_token_major_f32",
        "returns_status": True, "weight_refs": {"table": token_weight},
        "graph_slots": {"inputs": {"ids": "external:ids"}, "outputs": {"output": "text"}},
        "params": {"T": tokens, "V": VOCAB, "C": WIDTH, "call_constants": {
            "table_elements": VOCAB * WIDTH, "id_elements": tokens, "output_elements": tokens * WIDTH,
            "tokens": tokens, "vocabulary": VOCAB, "channels": WIDTH,
            "table_stride": WIDTH, "output_stride": WIDTH,
        }},
    }
    concat = {
        "id": "prefix", "op": "prefix_pad_channel_rows_checked", "kernel": "prefix_pad_channel_rows_f32_checked",
        "returns_status": True, "graph_slots": {"inputs": {"rows": "text", "prefix": "voice_projected"},
                                               "outputs": {"output": "output"}},
        "params": {"channels": 1, "row_count": tokens, "prefix_count": voice_rows,
                   "width": WIDTH, "left": 0, "right": 0},
    }
    graph, config = entry("phonon31m_prompt_prefix", shape, [
        projection("voice_projected", "voice", voice_weight, voice_rows, WIDTH), lookup, concat,
    ], voice_rows + tokens, ids=True)
    return graph, config, {voice_weight: ([WIDTH, WIDTH], "F32"), token_weight: ([VOCAB, WIDTH], "F32")}


def feedback():
    parameters = (("latent", 32, "flow_lm.input_linear.weight"),
                  ("speaker", 16, PREFIX + "num_speakers.output_proj.weight"),
                  ("duration", 128, PREFIX + "duration_delta.output_proj.weight"))
    shapes = {"condition": [1, WIDTH], "output": [1, WIDTH]}
    weights, ops = {}, []
    for role, columns, weight in parameters:
        shapes[role], shapes[role + "_projected"] = [1, columns], [1, WIDTH]
        weights[weight] = ([WIDTH, columns], "F32")
        ops.append(projection(role + "_projected", role, weight, 1, columns))

    def sum_rows(name, left, right):
        return {"id": name, "op": "add_rows_checked", "kernel": "add_rows_checked_f32", "returns_status": True,
                "graph_slots": {"inputs": {"left": left, "right": right}, "outputs": {"output": name}},
                "params": {"N": WIDTH, "call_constants": {"left_elements": WIDTH, "right_elements": WIDTH,
                                                          "output_elements": WIDTH, "elements": WIDTH}}}

    ops.extend((sum_rows("condition", "speaker_projected", "duration_projected"),
                sum_rows("output", "latent_projected", "condition")))
    graph, config = entry("phonon31m_latent_ingress", shapes, ops, 1)
    return graph, config, weights
