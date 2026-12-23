"""Declare register/action attention over supplied, already rotated BF16 keys."""

import numpy as np

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(registers, actions, heads, head_dim, *, history_frames=0, capacity=2):
    values = (registers, actions, heads, head_dim, history_frames, capacity)
    if (any(type(value) is not int for value in values)
            or min(registers, actions, heads, head_dim, capacity) < 1
            or not 0 <= history_frames <= capacity
            or heads * head_dim > 4096 or capacity * registers + registers + actions > 4096):
        raise ValueError("invalid register attention geometry")

    rows = registers + actions
    prefix_rows = capacity * registers
    memory_rows = prefix_rows + rows
    width = heads * head_dim
    graph = projection_graph(rows, width, width)
    graph["name"] = "reki_register_attention"
    graph["native_entry"]["function"] = "ck_reki_register_attention"
    graph["activation_buffers"].pop("input")
    graph["activation_bindings"].pop("input")

    def buffer(name, shape):
        graph["activation_buffers"][name] = {"shape": shape}
        graph["activation_bindings"][name] = name

    buffer("query", [rows, width])
    buffer("ranges", [rows, 4])
    ops = []
    for port in ("key", "value"):
        buffer(f"prior_{port}", [prefix_rows, width])
        buffer(f"current_{port}", [rows, width])
        buffer(port, [memory_rows, width])
        sizes = {"left": prefix_rows * width, "right": rows * width, "out": memory_rows * width}
        ops.append({
            "id": port,
            "op": "concat_features_bf16_checked",
            "kernel": "concat_features_bf16_checked",
            "returns_status": True,
            "graph_slots": {
                "inputs": {"left": f"external:prior_{port}", "right": f"external:current_{port}"},
                "outputs": {"out": port},
            },
            "params": {
                "R": 1, "A": sizes["left"], "B": sizes["right"], "C": sizes["out"],
                "call_constants": {
                    "rows": 1,
                    **{f"{side}_width": size for side, size in sizes.items()},
                    **{f"{side}_elements": size for side, size in sizes.items()},
                },
            },
        })

    workspace = rows * width + memory_rows
    ops.append({
        "id": "read_registers",
        "op": "attention_ranges_bf16_output_only",
        "kernel": "attention_ranges_checked_bf16_math",
        "returns_status": True,
        "graph_slots": {
            "inputs": {"query": "external:query", "key": "key", "value": "value", "ranges": "external:ranges"},
            "outputs": {"output": "output"},
        },
        "params": {
            "Q": rows, "S": memory_rows, "H": heads, "G": heads, "D": head_dim,
            "X": workspace, "scale": head_dim ** -0.5,
            "call_constants": {
                "query_elements": rows * width, "key_elements": memory_rows * width,
                "value_elements": memory_rows * width, "output_elements": rows * width,
                "scratch_elements": workspace, "range_elements": rows * 4,
                "query_tokens": rows, "memory_tokens": memory_rows,
                "heads": heads, "kv_heads": heads, "head_dim": head_dim,
            },
        },
    })
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
        "head_dim": head_dim, "intermediate_size": width, "context_length": memory_rows,
        "max_seq_len": memory_rows,
        "activation_buffer_dtypes": {
            name: "i32" if name == "ranges" else "bf16" for name in graph["activation_buffers"]
        },
    }

    first_valid = (capacity - history_frames) * registers
    ranges = np.empty((rows, 4), dtype=np.int32)
    ranges[:registers] = [first_valid, prefix_rows + registers, memory_rows, memory_rows]
    ranges[registers:] = [first_valid, memory_rows, memory_rows, memory_rows]
    return graph, config, ranges
