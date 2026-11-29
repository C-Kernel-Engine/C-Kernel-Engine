"""Declare bank-indexed action ingress and readout with an explicit hidden-state boundary."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, action_width, hidden_width, banks):
    geometry = (rows, action_width, hidden_width, banks)
    if (any(type(n) is not int or not 1 <= n <= 4096 for n in geometry)
            or banks * action_width * hidden_width > 1 << 26):
        raise ValueError("action projection geometry exceeds the configured bounds")
    graph = projection_graph(rows, action_width, hidden_width)
    graph["name"] = "indexed_action_projection"
    entry = graph["native_entry"]
    entry["function"] = "ck_action_encode"
    entry["segments"] = [
        {"function": "ck_action_encode", "last_op": "modality_bias"},
        {"function": "ck_action_readout", "last_op": "readout"},
    ]
    buffers = graph["activation_buffers"] = {}
    dtypes = {}

    def bind(name, shape, dtype="bf16"):
        buffers[name] = {"shape": shape}
        dtypes[name] = dtype

    bind("actions", [rows, action_width])
    bind("domains", [rows], "i32")
    bind("hidden", [rows, hidden_width])
    bind("projected", [rows, hidden_width])
    bind("action_embedding", [rows, hidden_width])
    bind("velocity", [rows, action_width])
    weights = {"modality_bias": ([hidden_width], "BF16")}
    ops = graph["block_types"]["block"]["body"]["ops"] = []

    def project(name, source, target, incoming, outgoing):
        kernel = "indexed_linear_rows_bf16_checked"
        weights[name + ".weight"] = ([banks, incoming, outgoing], "BF16")
        weights[name + ".bias"] = ([banks, outgoing], "BF16")
        ops.append({
            "id": name, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {
                "inputs": {"input": "external:" + source, "indices": "external:domains"},
                "outputs": {"output": target},
            },
            "weight_refs": {"weight": name + ".weight", "bias": name + ".bias"},
            "params": {
                "M": rows, "K": incoming, "N": outgoing, "D": banks,
                "call_constants": {
                    "rows": rows, "input_width": incoming, "output_width": outgoing,
                    "banks": banks, "input_elements": rows * incoming, "index_elements": rows,
                    "weight_elements": banks * incoming * outgoing, "bias_elements": banks * outgoing,
                    "output_elements": rows * outgoing, "staged_elements": rows * outgoing,
                },
            },
        })

    project("ingress", "actions", "projected", action_width, hidden_width)
    ops.append({
        "id": "modality_bias", "op": "bias_rows_bf16_checked", "kernel": "bias_rows_bf16_checked",
        "returns_status": True,
        "graph_slots": {"inputs": {"input": "projected"}, "outputs": {"out": "action_embedding"}},
        "weight_refs": {"bias": "modality_bias"},
        "params": {"N": rows * hidden_width, "D": hidden_width, "call_constants": {
            "elements": rows * hidden_width, "bias_elements": hidden_width,
        }},
    })
    project("readout", "hidden", "velocity", hidden_width, action_width)

    graph["activation_bindings"] = {name: name for name in buffers}
    config = {
        "num_layers": 1, "embed_dim": hidden_width, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": hidden_width, "intermediate_size": hidden_width, "context_length": rows,
        "max_seq_len": rows, "activation_buffer_dtypes": dtypes,
    }
    return graph, config, weights
