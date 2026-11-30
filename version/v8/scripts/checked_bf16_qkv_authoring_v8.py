"""Author a compact BF16 row normalization followed by Q/K/V projections."""
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def bf16_row_norm(name, source, output, rows, width, epsilon, provider, gamma):
    count = rows * width
    return {
        "id": name, "op": "rmsnorm_rows_bf16_checked", "kernel": provider, "returns_status": True,
        "graph_slots": {"inputs": {"input": source}, "outputs": {"output": output}},
        "weight_refs": {"gamma": gamma},
        "params": {"M": rows, "K": width, "epsilon": epsilon, "call_constants": {
            "input_elements": count, "gamma_elements": width, "output_elements": count,
            "work_elements": count + width, "rows": rows, "width": width}},
    }


def bf16_weight_lookup(name, indices, output, vocabulary, rows, width, weight):
    return {
        "id": name, "op": "gather_rows_bf16_checked",
        "kernel": "gather_weight_rows_bf16_checked", "returns_status": True,
        "weight_refs": {"input": weight},
        "graph_slots": {"inputs": {"indices": indices}, "outputs": {"output": output}},
        "params": {"R": vocabulary, "S": rows, "D": width, "call_constants": {
            "input_elements": vocabulary * width, "index_elements": rows, "output_elements": rows * width,
            "input_rows": vocabulary, "output_rows": rows, "width": width,
        }},
    }


def bf16_conversion(name, source, output, elements, target_dtype):
    kind = {"fp32": "widen_bf16_checked", "bf16": "narrow_f32_bf16_checked"}[target_dtype]
    return {
        "id": name, "op": kind, "kernel": kind, "returns_status": True,
        "graph_slots": {"inputs": {"input": source}, "outputs": {"out": output}},
        "params": {"N": elements, "call_constants": {"elements": elements}},
    }


def bf16_qkv_ingress(*, name, entry, rows, width, q_width, kv_width, epsilon, norm):
    if any(type(n) is not int or n < 1 for n in (rows, width, q_width, kv_width)):
        raise ValueError("BF16 attention ingress dimensions must be positive integers")
    graph = projection_graph(rows, width, q_width)
    graph["name"] = name
    graph["native_entry"]["function"] = entry
    block = graph["block_types"]["block"]["body"]
    buffers = graph["activation_buffers"]
    buffers.pop("output")
    buffers["normalized"] = {"shape": [rows, width]}
    block["ops"] = [bf16_row_norm(
        "normalize", "external:input", "normalized", rows, width, epsilon, norm, "input_layernorm.weight",
    )]
    for port, channels in (("q", q_width), ("k", kv_width), ("v", kv_width)):
        fragment = projection_graph(rows, width, channels)
        projection = fragment["block_types"]["block"]["body"]["ops"][0]
        projection.update(id=port, weight_refs={"weight": f"{port}_proj.weight"},
                          graph_slots={"inputs": {"input": "normalized"}, "outputs": {"output": port}})
        block["ops"].append(projection)
        buffers[port] = {"shape": [rows, channels]}
    graph["activation_bindings"] = {name: name for name in buffers}
    config = {"num_layers": 1, "embed_dim": width, "num_heads": 1, "num_kv_heads": 1,
              "head_dim": width, "intermediate_size": width, "context_length": rows, "max_seq_len": rows,
              "activation_buffer_dtypes": dict.fromkeys(buffers, "bf16")}
    return graph, config
