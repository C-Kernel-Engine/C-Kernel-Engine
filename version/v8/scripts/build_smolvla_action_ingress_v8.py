"""Declare SmolVLA's checked action and timestep embedding circuit."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows=50, action_width=32, hidden=720):
    if any(type(n) is not int or not 1 <= n <= 4096 for n in (rows, action_width, hidden)) or hidden % 2:
        raise ValueError("expected positive action geometry and even hidden width")
    graph = projection_graph(rows, action_width, hidden)
    graph["name"] = "smolvla_action_ingress"
    graph["native_entry"]["function"] = "ck_smolvla_action_ingress"
    shapes = {
        "actions": [rows, action_width], "timestep": [1], "action_rows": [rows, hidden],
        "time_features": [1, hidden], "joint_rows": [rows, 2 * hidden],
        "mlp_in": [rows, hidden], "activated": [rows, hidden], "suffix": [rows, hidden],
    }
    count = rows * hidden
    frequencies = hidden // 2
    ops = [
        linear("action_rows", "external:actions", "action_rows", action_width, hidden, rows, "model.action_in_proj"),
        {
            "id": "time_features", "op": "sinusoidal_features_checked",
            "kernel": "sinusoidal_features_f32_checked", "returns_status": True,
            "graph_slots": {"inputs": {"positions": "external:timestep"}, "outputs": {"output": "time_features"}},
            "weight_refs": {"frequencies": "time.frequencies"},
            "params": {"R": 1, "C": frequencies, "scale": 1.0, "call_constants": {
                "sinusoid_position_elements": 1, "sinusoid_frequency_elements": frequencies,
                "sinusoid_output_elements": hidden, "sinusoid_rows": 1, "sinusoid_columns": frequencies,
            }},
        },
        {
            "id": "joint_rows", "op": "feature_concat_broadcast_rows",
            "kernel": "feature_concat_broadcast_rows_f32", "returns_status": True,
            "graph_slots": {"inputs": {"input": "action_rows", "feature": "time_features"},
                            "outputs": {"output": "joint_rows"}},
            "params": {"T": rows, "C": hidden, "S": hidden, "N": 2 * hidden, "call_constants": {
                "concat_input_elements": count, "concat_input_stride": hidden, "concat_feature_elements": hidden,
                "concat_output_elements": 2 * count, "concat_output_stride": 2 * hidden, "concat_rows": rows,
                "concat_input_channels": hidden, "concat_feature_channels": hidden, "concat_output_channels": 2 * hidden,
            }},
        },
        linear("mlp_in", "joint_rows", "mlp_in", 2 * hidden, hidden, rows, "model.action_time_mlp_in"),
        {
            "id": "activated", "op": "silu_strided_checked", "kernel": "silu_strided_f32_checked",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": "mlp_in"}, "outputs": {"output": "activated"}},
            "params": {"R": rows, "C": hidden, "call_constants": {
                "silu_input_elements": count, "silu_input_stride": hidden, "silu_output_elements": count,
                "silu_output_stride": hidden, "silu_rows": rows, "silu_columns": hidden,
            }},
        },
        linear("suffix", "activated", "suffix", hidden, hidden, rows, "model.action_time_mlp_out"),
    ]
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = dict(num_layers=1, embed_dim=hidden, num_heads=1, num_kv_heads=1, head_dim=hidden,
                  intermediate_size=2 * hidden, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "fp32"))
    weights = {"time.frequencies": ([frequencies], "F32")}
    for name, columns in (("action_in_proj", action_width), ("action_time_mlp_in", 2 * hidden),
                          ("action_time_mlp_out", hidden)):
        weights[f"model.{name}.weight"] = ([hidden, columns], "F32")
        weights[f"model.{name}.bias"] = ([hidden], "F32")
    return graph, config, weights
