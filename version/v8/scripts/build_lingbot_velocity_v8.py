"""Generate one RoboTwin denoiser evaluation against a prepared VLM cache."""

from version.v8.scripts.build_lingbot_action_layer_v8 import build_stack
from version.v8.scripts.checked_circuit_authoring_v8 import execution_port, linear

# Offline artifact preparation supplies the publisher-rounded FP32 time table.
FREQUENCY_WEIGHT = "lingbot.timestep.frequencies"


def build_circuit(action_rows, prefix_rows, *, layers=36):
    if type(action_rows) is not int or not 1 <= action_rows <= 50:
        raise ValueError("invalid LingBot action chunk size")
    graph, config, weights = build_stack(action_rows + 1, prefix_rows, layers=layers)
    width, channels = 768, 55
    body = graph["block_types"]["block"]["body"]
    stack = body["ops"]
    ops = body["ops"] = []

    def buffer(name, shape):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name
        config["activation_buffer_dtypes"][name] = "fp32"
        return name

    def emit(name, shape, op, kernel, inputs, dims, constants, *, weight_refs=None, params=None):
        buffer(name, shape)
        node = dict(id=name, op=op, kernel=kernel, returns_status=True,
                    graph_slots=dict(inputs=inputs, outputs={"output": name}),
                    params={**dims, **(params or {}), "call_constants": constants})
        if weight_refs:
            node["weight_refs"] = weight_refs
        ops.append(node)
        return name

    def project(source, name, role, count, incoming, outgoing):
        buffer(name, [count, outgoing])
        key = "model." + role
        weights[key + ".weight"] = ([outgoing, incoming], "F32")
        weights[key + ".bias"] = ([outgoing], "F32")
        ops.append(linear(name, source, name, incoming, outgoing, count, key))
        return name

    buffer("time", [1])
    buffer("noisy_actions", [action_rows, channels])
    buffer("robot_state", [1, channels])
    weights[FREQUENCY_WEIGHT] = ([width // 2], "F32")
    time = emit("time_condition", [1, width], "sinusoidal_features_checked", "sinusoidal_features_f32_checked",
                {"positions": "external:time"}, {"R": 1, "C": width // 2}, {
                    "sinusoid_position_elements": 1, "sinusoid_frequency_elements": width // 2,
                    "sinusoid_output_elements": width, "sinusoid_rows": 1, "sinusoid_columns": width // 2,
                }, weight_refs={"frequencies": FREQUENCY_WEIGHT}, params={"scale": 1.0})
    state = project("external:robot_state", "state_embedding", "state_proj", 1, channels, width)
    action = project("external:noisy_actions", "action_embedding", "action_in_proj", action_rows, channels, width)
    joined = emit("action_with_time", [action_rows, 2 * width], "feature_concat_broadcast_rows",
                  "feature_concat_broadcast_rows_f32", {"input": action, "feature": time},
                  {"T": action_rows, "C": width, "S": width, "N": 2 * width}, {
                      "concat_input_elements": action_rows * width, "concat_input_stride": width,
                      "concat_feature_elements": width, "concat_output_elements": action_rows * 2 * width,
                      "concat_output_stride": 2 * width, "concat_rows": action_rows,
                      "concat_input_channels": width, "concat_feature_channels": width,
                      "concat_output_channels": 2 * width,
                  })
    before = project(joined, "action_time_projected", "action_time_mlp_in", action_rows, 2 * width, width)
    activated = emit("action_time_activated", [action_rows, width], "silu_strided_checked",
                     "silu_strided_f32_checked", {"input": before}, {"R": action_rows, "C": width}, {
                         "silu_input_elements": action_rows * width, "silu_input_stride": width,
                         "silu_output_elements": action_rows * width, "silu_output_stride": width,
                         "silu_rows": action_rows, "silu_columns": width,
                     })
    suffix = project(activated, "action_time_embedding", "action_time_mlp_out", action_rows, width, width)
    tail = action_rows * width
    emit("hidden", [action_rows + 1, width], "concat_feature_rows_checked", "concat_feature_rows_checked_f32",
         {"left": state, "right": suffix}, {"R": 1, "L": width, "C": tail, "J": width + tail}, {
             "rows": 1, "left_elements": width, "right_elements": tail, "output_elements": width + tail,
             "left_width": width, "right_width": tail, "width": width + tail,
         })
    feeds = {"external:hidden": "hidden", "external:time_condition": "time_condition"}
    for node in stack:
        inputs = node["graph_slots"]["inputs"]
        node["graph_slots"]["inputs"] = {port: feeds.get(ref, ref) for port, ref in inputs.items()}
    ops.extend(stack)
    project("output", "velocity_rows", "action_out_proj", action_rows + 1, width, channels)
    graph["name"] = "lingbot_velocity"
    entry = graph["native_entry"]["function"] = "ck_lingbot_velocity"
    ingress = ["robot_state", "noisy_actions", "time", "cosine", "sine", "ranges", "expert_slots"]
    ingress.extend(f"layer_{layer}.prefix_{kind}" for layer in range(layers) for kind in ("key", "value"))
    graph["execution_exports"] = {
        "schema": "cke.checked.execution_exports.v1", "entries": {"step": entry},
        "ports": {
            **{name.replace(".", "_", 1): execution_port(graph, name) for name in ingress},
            "velocity": execution_port(graph, "velocity_rows", leading_slice=(1, action_rows)),
        },
        "properties": {"layers": layers, "prefix_rows": prefix_rows, "action_rows": action_rows},
    }
    return graph, config, weights
