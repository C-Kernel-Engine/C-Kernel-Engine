"""Author an FP32 projection with a declared low-rank update for inference."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_projection(rows, input_width, output_width, rank):
    if any(type(n) is not int or not 1 <= n <= 16384
           for n in (rows, input_width, output_width, rank)):
        raise ValueError("projection dimensions must be positive and bounded")
    graph = projection_graph(rows, input_width, output_width)
    graph["name"] = "factored_lora_projection"
    graph["native_entry"]["function"] = "ck_factored_lora_projection"
    shapes = {
        "input": [rows, input_width], "gain": [1],
        "base": [rows, output_width], "adapter_hidden": [rows, rank],
        "adapter_output": [rows, output_width], "scaled_update": [rows, output_width],
        "output": [rows, output_width],
    }
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}

    def project(name, source, width, channels):
        operation = linear(name, source, name, width, channels, rows, name)
        operation.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                         weight_refs={"weight": f"{name}.weight"})
        del operation["params"]["call_constants"]["linear_bias_elements"]
        return operation

    elements = rows * output_width
    graph["block_types"]["block"]["body"]["ops"] = [
        project("base", "external:input", input_width, output_width),
        project("adapter_hidden", "external:input", input_width, rank),
        project("adapter_output", "adapter_hidden", rank, output_width),
        {
            "id": "scale_update", "op": "scale_vector_checked", "kernel": "scale_vector_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"input": "adapter_output", "gain": "external:gain"},
                            "outputs": {"output": "scaled_update"}},
            "params": {"R": elements, "X": elements, "call_constants": {
                "input_elements": elements, "gain_elements": 1, "output_elements": elements,
                "scratch_elements": elements, "rows": elements,
            }},
        },
        {
            "id": "apply_update", "op": "add_rows_checked", "kernel": "add_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {"inputs": {"left": "base", "right": "scaled_update"},
                            "outputs": {"output": "output"}},
            "params": {"N": elements, "call_constants": {
                "left_elements": elements, "right_elements": elements,
                "output_elements": elements, "elements": elements,
            }},
        },
    ]
    config = {
        "num_layers": 1, "embed_dim": input_width, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": input_width, "intermediate_size": output_width,
        "context_length": rows, "max_seq_len": rows,
    }
    return graph, config, {
        "base.weight": ([output_width, input_width], "F32"),
        "adapter_hidden.weight": ([rank, input_width], "F32"),
        "adapter_output.weight": ([output_width, rank], "F32"),
    }
