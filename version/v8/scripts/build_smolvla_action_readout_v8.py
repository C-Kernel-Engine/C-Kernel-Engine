"""Declare SmolVLA's action velocity readout and one Euler update."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows=50, action_width=32, hidden=720):
    if any(type(n) is not int or not 1 <= n <= 4096 for n in (rows, action_width, hidden)):
        raise ValueError("expected bounded positive action geometry")
    graph = projection_graph(rows, hidden, action_width)
    graph["name"] = "smolvla_action_readout"
    graph["native_entry"]["function"] = "ck_smolvla_action_readout"
    count = rows * action_width
    shapes = {
        "normalized_suffix": [rows, hidden], "current_action": [rows, action_width],
        "dt": [1], "velocity": [rows, action_width], "scaled_velocity": [rows, action_width],
        "next_action": [rows, action_width],
    }
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = [
        linear("velocity", "external:normalized_suffix", "velocity",
               hidden, action_width, rows, "model.action_out_proj"),
        {
            "id": "scaled_velocity", "op": "scale_vector_checked", "kernel": "scale_vector_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": "velocity", "gain": "external:dt"},
                            "outputs": {"output": "scaled_velocity"}},
            "params": {"R": count, "X": count, "call_constants": {
                "input_elements": count, "gain_elements": 1, "output_elements": count,
                "scratch_elements": count, "rows": count,
            }},
        },
        {
            "id": "next_action", "op": "add_rows_checked", "kernel": "add_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": "external:current_action", "right": "scaled_velocity"},
                            "outputs": {"output": "next_action"}},
            "params": {"N": count, "call_constants": dict.fromkeys(
                ("left_elements", "right_elements", "output_elements", "elements"), count)},
        },
    ]
    config = dict(num_layers=1, embed_dim=hidden, num_heads=1, num_kv_heads=1, head_dim=hidden,
                  intermediate_size=hidden, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "fp32"))
    weights = {
        "model.action_out_proj.weight": ([action_width, hidden], "F32"),
        "model.action_out_proj.bias": ([action_width], "F32"),
    }
    return graph, config, weights
