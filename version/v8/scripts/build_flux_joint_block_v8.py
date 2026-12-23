"""Declare the BF16 joint attention path and residual for text, vision and action rows."""

from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def build_circuit(rows, width, heads, streams, inner):
    geometry = (rows, width, heads, streams, inner)
    if (any(type(n) is not int or not 1 <= n <= 4096 for n in geometry)
            or width % (2 * heads) or streams > rows):
        raise ValueError("unsupported joint attention geometry")
    dim, count = width // heads, rows * width
    graph = projection_graph(rows, width, width)
    graph["required_numerical_contracts"] = {
        "layernorm": {
            "op": "layernorm",
            "operation_interface": "normalization.layernorm.rows.checked.fp32.v1",
            "template_ops": [
                "layernorm"
            ],
            "phases": {
                "prefill": {
                    "contract_id": "layernorm_rows_checked_fp32_ggml_chunked_contracted_param_epsilon",
                    "validation": "validated",
                    "evidence": "tests/test_v8_flux_joint_block.py"
                }
            },
            "checkpoint": {
                "id": "checked.layernorm",
                "producer": "layernorm",
                "logical_layout": "token_major",
                "axis_names": [
                    "token",
                    "channel"
                ]
            }
        },
        "rope_pairwise_rows_checked": {
            "op": "rope_pairwise_rows_checked",
            "operation_interface": "rope.pairwise.explicit_tables.checked.fp32.v1",
            "template_ops": [
                "rope_pairwise_rows_checked"
            ],
            "phases": {
                "prefill": {
                    "contract_id": "rope_pairwise_explicit_tables_fp32",
                    "validation": "validated",
                    "evidence": "tests/test_v8_flux_joint_block.py"
                }
            },
            "checkpoint": {
                "id": "checked.rope_pairwise_rows_checked",
                "producer": "rope_pairwise_rows_checked",
                "logical_layout": "token_major",
                "axis_names": [
                    "token",
                    "channel"
                ]
            }
        }
    }
    graph["name"] = "joint_stream_block"
    graph["native_entry"]["function"] = "ck_joint_stream_block"
    buffers = graph["activation_buffers"] = {}
    ops = graph["block_types"]["block"]["body"]["ops"] = []
    weights = {
        "pre_norm.gamma": ([width], "F32"), "pre_norm.beta": ([width], "F32"),
        "q_norm.scale": ([dim], "BF16"), "k_norm.scale": ([dim], "BF16"),
    }
    dtypes = {}

    def bind(name, shape, dtype="bf16"):
        buffers[name] = {"shape": shape}
        dtypes[name] = dtype

    def emit(name, op, provider, inputs, output_port, shape, constants, refs=None):
        node = {
            "id": name, "op": op, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": inputs, "outputs": {output_port: name}},
            "params": {**shape, "call_constants": constants},
        }
        if refs:
            node["weight_refs"] = refs
        ops.append(node)

    def cast(name, op, source, dtype):
        bind(name, [rows, width], dtype)
        emit(name, op, op, {"input": source}, "out", {"N": count}, {"elements": count})

    bind("input", [rows, width])
    bind("stream_ids", [rows], "i32")
    bind("scales", [streams, width])
    bind("shifts", [streams, width])
    bind("cosine", [rows, dim // 2], "fp32")
    bind("sine", [rows, dim // 2], "fp32")
    bind("ranges", [rows, 4], "i32")
    cast("input_float", "widen_bf16_checked", "external:input", "fp32")
    bind("norm_float", [rows, width], "fp32")
    emit("norm_float", "layernorm", "layernorm_rows_checked_param_epsilon_f32",
         {"input": "input_float"}, "output", {"M": rows, "C": width, "Q": count + 2 * rows, "epsilon": 1e-6},
         {"norm_input_elements": count, "norm_output_elements": count,
          "norm_input_stride": width, "norm_output_stride": width, "norm_gamma_elements": width,
          "norm_beta_elements": width, "norm_scratch_elements": count + 2 * rows,
          "norm_rows": rows, "norm_channels": width}, {"gamma": "pre_norm.gamma", "beta": "pre_norm.beta"})
    cast("normalized", "narrow_f32_bf16_checked", "norm_float", "bf16")

    affine = "indexed_affine_bf16_checked"
    bind("modulated", [rows, width])
    emit("modulated", affine, affine,
         {"input": "normalized", "indices": "external:stream_ids", "scale": "external:scales", "shift": "external:shifts"},
         "out", {"M": rows, "K": width, "D": streams}, {
             "rows": rows, "width": width, "banks": streams,
             "elements": count, "bank_elements": streams * width,
         })

    def project(name, source, incoming, outgoing, weight=None):
        proj = projection_graph(rows, incoming, outgoing)["block_types"]["block"]["body"]["ops"][0]
        weight = weight or name + "_proj.weight"
        weights[weight] = ([outgoing, incoming], "BF16")
        bind(name, [rows, outgoing])
        emit(name, proj["op"], proj["kernel"], {"input": source}, "output",
             {"M": rows, "K": incoming, "N": outgoing}, proj["params"]["call_constants"], {"weight": weight})

    for role in ("q", "k", "v"):
        project(role, "modulated", width, width)

    for role in ("q", "k"):
        norm = role + "_norm"
        bind(norm, [rows, width])
        emit(norm, "rmsnorm_rows_bf16_checked", "rmsnorm_rows_bf16_checked", {"input": role}, "output",
             {"M": rows * heads, "K": dim, "epsilon": 1e-6}, {
                 "rows": rows * heads, "width": dim, "input_elements": count, "gamma_elements": dim,
                 "output_elements": count, "work_elements": count + dim,
             }, {"gamma": norm + ".scale"})
        cast(role + "_float", "widen_bf16_checked", norm, "fp32")
        rotated = role + "_rotated"
        bind(rotated, [rows, width], "fp32")
        emit(rotated, "rope_pairwise_rows_checked", "rope_pairwise_rows_f32_checked", {
            "input": role + "_float", "cosine": "external:cosine", "sine": "external:sine",
        }, "output", {"T": rows, "H": heads, "D": dim}, {
            "rotation_input_elements": count, "rotation_output_elements": count,
            "rotation_table_elements": rows * dim // 2, "rotation_tokens": rows,
            "rotation_heads": heads, "rotation_head_dim": dim,
        })
        cast(role + "_ready", "narrow_f32_bf16_checked", rotated, "bf16")

    workspace = count + rows
    bind("context", [rows, width])
    emit("context", "attention_ranges_bf16_output_only", "attention_ranges_checked_bf16_math",
         {"query": "q_ready", "key": "k_ready", "value": "v", "ranges": "external:ranges"}, "output",
         {"Q": rows, "S": rows, "H": heads, "G": heads, "D": dim, "X": workspace, "scale": dim ** -0.5}, {
             "query_tokens": rows, "memory_tokens": rows, "heads": heads, "kv_heads": heads,
             "head_dim": dim, "query_elements": count, "key_elements": count,
             "value_elements": count, "output_elements": count, "scratch_elements": workspace,
             "range_elements": rows * 4,
         })

    project("attention_output", "context", width, width, "attn_out.weight")
    project("mlp_gate", "modulated", width, inner, "mlp_in.gate_weight")
    project("mlp_up", "modulated", width, inner, "mlp_in.up_weight")
    bind("activated", [rows, inner])
    emit("activated", "swiglu_bf16_checked", "swiglu_bf16_checked",
         {"gate": "mlp_gate", "up": "mlp_up"}, "out", {"N": rows * inner}, {"elements": rows * inner})
    project("mlp_output", "activated", inner, width, "mlp_out.weight")
    bind("update", [rows, width])
    emit("update", "add_bf16_checked", "add_bf16_checked",
         {"left": "attention_output", "right": "mlp_output"}, "out", {"N": count}, {"elements": count})

    bind("gates", [streams, width])
    bind("output", [rows, width])
    emit("output", "indexed_residual_bf16_checked", "indexed_residual_bf16_checked", {
        "input": "external:input", "scale": "external:gates", "indices": "external:stream_ids", "update": "update",
    }, "out", {"M": rows, "K": width, "D": streams}, {
        "rows": rows, "width": width, "banks": streams, "elements": count, "bank_elements": streams * width,
    })

    graph["activation_bindings"] = {name: name for name in buffers}
    config = {
        "num_layers": 1, "embed_dim": width, "num_heads": heads, "num_kv_heads": heads,
        "head_dim": dim, "intermediate_size": inner, "context_length": rows,
        "max_seq_len": rows, "activation_buffer_dtypes": dtypes,
    }
    return graph, config, weights
