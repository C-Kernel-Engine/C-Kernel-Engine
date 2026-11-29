"""Author the released Strands pointer head over explicit backbone rows."""

from math import sqrt

from version.v8.scripts.checked_circuit_authoring_v8 import linear


def build_circuit(questions, options, width=2048, pointer_width=768):
    if any(type(n) is not int or n < 1 for n in (questions, options, width, pointer_width)):
        raise ValueError("pointer head dimensions must be positive integers")

    def normalization(name, source, rows):
        size = rows * width
        scratch = rows * (width + 2)
        return {
            "id": name, "op": "layernorm", "kernel": "layernorm_rows_checked_param_epsilon_f32",
            "returns_status": True, "weight_refs": {"gamma": "norm.weight", "beta": "norm.bias"},
            "graph_slots": {"inputs": {"input": source}, "outputs": {"output": name}},
            "params": {"M": rows, "C": width, "Q": scratch, "epsilon": 1e-5, "call_constants": {
                "norm_input_elements": size, "norm_input_stride": width,
                "norm_gamma_elements": width, "norm_beta_elements": width,
                "norm_output_elements": size, "norm_output_stride": width,
                "norm_scratch_elements": scratch, "norm_rows": rows, "norm_channels": width,
            }},
        }

    buffers = {
        "decide": [questions, width], "option": [options, width], "owner": [options],
        "norm_decide": [questions, width], "norm_option": [options, width],
        "query": [questions, pointer_width], "key": [options, pointer_width], "scores": [options],
    }
    kind = "indexed_scaled_dot_rows_checked"
    scoring = {
        "id": "option_score", "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"left": "query", "right": "key", "indices": "external:owner"},
                        "outputs": {"output": "scores"}},
        "params": {"G": questions, "R": options, "C": pointer_width, "X": options,
                   "scale": 1.0 / sqrt(pointer_width), "call_constants": {
                       "left_elements": questions * pointer_width,
                       "right_elements": options * pointer_width, "indices_elements": options,
                       "output_elements": options, "scratch_elements": options,
                       "groups": questions, "rows": options, "channels": pointer_width,
                   }},
    }
    ops = [
        normalization("norm_decide", "external:decide", questions),
        normalization("norm_option", "external:option", options),
        linear("project_query", "norm_decide", "query", width, pointer_width, questions, "q"),
        linear("project_key", "norm_option", "key", width, pointer_width, options, "k"),
        scoring,
    ]
    graph = {
        "version": 3, "name": "strands_pointer_head", "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name, shape in buffers.items()},
        "activation_bindings": {name: name for name in buffers},
        "native_entry": {
            "function": "ck_strands_pointer_head",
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
    weights = {f"norm.{name}": ([width], "F32") for name in ("weight", "bias")}
    for name in ("q", "k"):
        weights[f"{name}.weight"] = ([pointer_width, width], "F32")
        weights[f"{name}.bias"] = ([pointer_width], "F32")
    return graph, config, weights
