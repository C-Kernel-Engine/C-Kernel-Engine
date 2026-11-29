"""Author the released Inkling decision confidence probe on supplied FP32 rows."""

from math import sqrt

from version.v8.scripts.checked_circuit_authoring_v8 import indexed_scaled_dot, linear


def build_circuit(questions, options, *, width=2304, pointer_width=256):
    if any(type(n) is not int or not 1 <= n <= limit for n, limit in (
        (questions, 128), (options, 4096), (width, 4096), (pointer_width, 1024),
    )):
        raise ValueError("unsupported Inkling core-gate geometry")

    def norm(name, source, rows):
        kind = "rmsnorm_rows_checked"
        return {
            "id": name, "op": kind, "kernel": kind + "_f32", "returns_status": True,
            "weight_refs": {"gamma": "norm.weight"},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"R": rows, "C": width, "eps": 2.0 ** -23, "call_constants": {
                "input_elements": rows * width, "input_stride": width,
                "gamma_elements": width, "output_elements": rows * width, "output_stride": width,
                "rows": rows, "width": width,
            }},
        }

    buffers = {
        "decide": [questions, width], "option": [options, width], "owner": [options],
        "norm_decide": [questions, width], "norm_option": [options, width],
        "query": [questions, pointer_width], "key": [options, pointer_width], "scores": [options],
    }
    ops = [
        norm("norm_decide", "external:decide", questions),
        norm("norm_option", "external:option", options),
        linear("project_query", "norm_decide", "query", width, pointer_width, questions, "q"),
        linear("project_key", "norm_option", "key", width, pointer_width, options, "k"),
        indexed_scaled_dot(
            "option_score", "query", "key", "external:owner", "scores",
            groups=questions, rows=options, channels=pointer_width, scale=1.0 / sqrt(pointer_width),
        ),
    ]
    graph = {
        "version": 3, "name": "inkling_decision_core_gate", "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in buffers.items()},
        "activation_bindings": {name: name for name in buffers},
        "native_entry": {
            "function": "ck_inkling_decision_core_gate",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header", "body", "footer"], "header": [], "footer": [],
                                  "body": {"type": "dense", "ops": ops}}},
    }
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": width, "context_length": options,
              "max_seq_len": options, "activation_buffer_dtypes": {"owner": "i32"}}
    weights = {"norm.weight": ([width], "F32")}
    for name in ("q", "k"):
        weights[f"{name}.weight"] = ([pointer_width, width], "F32")
        weights[f"{name}.bias"] = ([pointer_width], "F32")
    return graph, config, weights
