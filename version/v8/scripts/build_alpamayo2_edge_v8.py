"""Checked native entry points on either side of the Alpamayo 2 Edge expert."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph

ROWS, FEATURES, WIDTH, ACTIONS = 64, 60, 512, 2
TRUNK = "expert.action_in_proj.encoder.trunk."


def build_circuit():
    builder = Graph("alpamayo2_edge_projections", ROWS, WIDTH, 1, WIDTH)
    graph = builder.circuit
    graph["native_entry"].update(function="ck_alpamayo_encode", segments=[
        {"function": "ck_alpamayo_encode", "last_op": "embedding"},
        {"function": "ck_alpamayo_readout", "last_op": "velocity"},
    ])
    buffers, ops, weights = builder.buffers, builder.ops, builder.weights
    del buffers["input"]
    count = ROWS * WIDTH

    def buffer(name, width):
        buffers[name] = {"shape": [ROWS, width]}

    def emit(name, kernel, source, dims, constants, refs=None, width=WIDTH, port="output"):
        buffer(name, width)
        node = {
            "id": name, "op": kernel, "kernel": kernel, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {port: name}},
            "params": {**dims, "call_constants": constants},
        }
        if refs:
            node["weight_refs"] = refs
        ops.append(node)

    def project(name, source, prefix, incoming, outgoing):
        weights[prefix + ".weight"] = ([outgoing, incoming], "BF16")
        weights[prefix + ".bias"] = ([outgoing], "BF16")
        emit(name, "linear_rows_bias_bf16_checked", source,
             {"M": ROWS, "K": incoming, "N": outgoing}, {
                 "input_elements": ROWS * incoming, "weight_elements": incoming * outgoing,
                 "bias_elements": outgoing, "output_elements": ROWS * outgoing,
                 "staged_elements": ROWS * outgoing, "rows": ROWS,
                 "input_width": incoming, "output_width": outgoing,
             }, {"weight": prefix + ".weight", "bias": prefix + ".bias"}, outgoing)

    buffer("features", FEATURES)
    source = "external:features"
    for idx in (0, 3):
        project(f"linear{idx}", source, TRUNK + str(idx), WIDTH if idx else FEATURES, WIDTH)
        emit(f"silu{idx}", "silu_bf16_checked", f"linear{idx}", {"N": count},
             {"elements": count}, port="out")
        gamma = TRUNK + str(idx + 2) + ".weight"
        weights[gamma] = ([WIDTH], "BF16")
        source = f"rms{idx}"
        emit(source, "rmsnorm_rows_bf16_checked", f"silu{idx}",
             {"M": ROWS, "K": WIDTH, "epsilon": 1e-5}, {
                 "input_elements": count, "gamma_elements": WIDTH, "output_elements": count,
                 "work_elements": count + WIDTH, "rows": ROWS, "width": WIDTH,
             }, {"gamma": gamma})
    project("encoded", source, TRUNK + "6", WIDTH, WIDTH)
    # Match the fused LayerNorm boundary with FP32 statistics and affine.
    emit("encoded_float", "widen_bf16_checked", "encoded",
         {"N": count}, {"elements": count}, port="out")
    builder.norm("normalized", "encoded_float", WIDTH, "expert.action_in_proj.norm")
    emit("embedding", "narrow_f32_bf16_checked", "normalized",
         {"N": count}, {"elements": count}, port="out")

    buffer("hidden", WIDTH)
    project("velocity", "external:hidden", "expert.action_out_proj", WIDTH, ACTIONS)
    graph["activation_bindings"] = {name: name for name in buffers}
    config = {
        "num_layers": 1, "embed_dim": WIDTH, "num_heads": 1, "num_kv_heads": 1,
        "head_dim": WIDTH, "intermediate_size": WIDTH, "context_length": ROWS,
        "max_seq_len": ROWS, "activation_buffer_dtypes": dict.fromkeys(buffers, "bf16"),
    }
    config["activation_buffer_dtypes"].update(encoded_float="fp32", normalized="fp32")
    return graph, config, weights
