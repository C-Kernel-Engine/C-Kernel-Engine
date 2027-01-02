"""Declare the streaming RNNT encoder projector and joint scoring graph."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, *, encoder_width=1024, joint_width=640, vocab=1025):
    if any(type(n) is not int or not 1 <= n <= 8192
           for n in (rows, encoder_width, joint_width, vocab)):
        raise ValueError("RNNT dimensions must be positive and bounded")
    graph = projection_graph(rows, encoder_width, vocab)
    graph["name"] = "nemotron_asr_streaming_rnnt_joint"
    graph["native_entry"]["function"] = "ck_nemotron_asr_rnnt_joint"
    shapes = {
        "acoustic": [rows, encoder_width], "prediction": [rows, joint_width],
        "projected": [rows, joint_width], "combined": [rows, joint_width],
        "selected": [1], "activated": [rows, joint_width], "scores": [rows, vocab],
    }
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    elements = rows * joint_width
    graph["block_types"]["block"]["body"]["ops"] = [
        linear("encoder_projector", "external:acoustic", "projected",
               encoder_width, joint_width, rows, "encoder_projector"),
        {
            "id": "sum", "op": "add_rows_checked", "kernel": "add_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": "projected", "right": "external:prediction"},
                            "outputs": {"output": "combined"}},
            "params": {"N": elements, "call_constants": {
                "left_elements": elements, "right_elements": elements,
                "output_elements": elements, "elements": elements,
            }},
        },
        {
            "id": "relu", "op": "clip_strided_checked", "kernel": "clip_strided_f32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": "combined"}, "outputs": {"output": "activated"}},
            "params": {"R": rows, "C": joint_width, "minimum": 0.0,
                       "maximum": 3.4028234663852886e38,
                       "call_constants": {
                           "clip_input_elements": elements, "clip_input_stride": joint_width,
                           "clip_output_elements": elements, "clip_output_stride": joint_width,
                           "clip_rows": rows, "clip_columns": joint_width,
                       }},
        },
        linear("joint_head", "activated", "scores", joint_width, vocab, rows, "joint.head"),
        {
            "id": "readout", "op": "argmax_last_row_checked",
            "kernel": "audio_argmax_last_row_checked_f32", "returns_status": True,
            "graph_slots": {"inputs": {"values": "scores"}, "outputs": {"index": "selected"}},
            "params": {"R": rows, "C": vocab, "call_constants": {
                "values_elements": rows * vocab, "rows": rows, "channels": vocab,
                "row_stride": vocab, "selected_elements": 1,
            }},
        },
    ]
    config = {
        "num_layers": 1, "embed_dim": encoder_width, "num_heads": 1,
        "num_kv_heads": 1, "head_dim": encoder_width, "intermediate_size": joint_width,
        "context_length": rows, "max_seq_len": rows,
    }
    return graph, config
