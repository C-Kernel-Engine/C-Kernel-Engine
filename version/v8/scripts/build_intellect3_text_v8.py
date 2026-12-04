"""Declare the checked INTELLECT-3 text path from one token ID to vocabulary logits."""

from version.v8.scripts.build_intellect3_decoder_block_v8 import append_decoder_block, decoder_block
from version.v8.scripts.convert_gguf_to_bump_v8 import GGML_TYPE_Q8_0, ggml_row_bytes


def build_circuit(capacity, layer_formats, *, vocab=151552, width=4096, heads=96,
                  kv_heads=8, dim=128, rotary=64, experts=128, inner=1408, dense_inner=10944):
    """Use complete expert banks; the arena owner initializes identity slot maps."""
    if not layer_formats or type(vocab) is not int or not 1 <= vocab <= (1 << 31) - 1:
        raise ValueError("INTELLECT-3 requires routed layers and an i32 vocabulary")
    geometry = dict(width=width, heads=heads, kv_heads=kv_heads, dim=dim, rotary=rotary,
                    experts=experts, slots=experts)
    graph, config, weights = decoder_block(capacity, **geometry, inner=dense_inner, dense=True)
    for layer, (routed_down, shared_types) in enumerate(layer_formats, 1):
        block = decoder_block(capacity, **geometry, inner=inner, layer=layer,
                              routed_down=routed_down, shared_types=shared_types)
        append_decoder_block(graph, config, weights, block, layer)
    graph["name"] = "intellect3_text"
    graph["native_entry"]["function"] = "ck_intellect3_text"
    config["vocab_size"] = vocab
    buffers = graph["activation_buffers"]
    bindings = graph["activation_bindings"]
    dtypes = config["activation_buffer_dtypes"]
    for name, shape, dtype in (
        ("text_token_id", [1], "i32"), ("final_norm", [1, width], "fp32"), ("text_logits", [1, vocab], "fp32"),
    ):
        buffers[name] = {"shape": shape}
        bindings[name] = name
        dtypes[name] = dtype
    table_bytes = vocab * ggml_row_bytes(GGML_TYPE_Q8_0, width)
    weights.update({"token_embd.weight": ([vocab, width], "Q8_0"),
                    "output_norm.weight": ([width], "F32"), "output.weight": ([vocab, width], "Q8_0")})
    ops = graph["block_types"]["block"]["body"]["ops"]
    for node in ops:
        ports = node["graph_slots"]["inputs"]
        for port, slot in ports.items():
            if slot == "external:hidden":
                ports[port] = "hidden"
    ops.insert(0, {
        "id": "embedding", "op": "embedding_lookup_q8_0_checked",
        "kernel": "embedding_lookup_q8_0_checked_f32", "returns_status": True,
        "weight_refs": {"table": "token_embd.weight"},
        "graph_slots": {"inputs": {"ids": "external:text_token_id"}, "outputs": {"output": "hidden"}},
        "params": {"T": 1, "V": vocab, "C": width, "call_constants": {
            "tokens": 1, "vocabulary": vocab, "width": width, "ids_elements": 1,
            "table_bytes": table_bytes, "output_elements": width,
        }},
    })
    ops.extend((
        {"id": "final_norm", "op": "rmsnorm_rows_checked", "kernel": "rmsnorm_rows_checked_f32",
         "returns_status": True, "weight_refs": {"gamma": "output_norm.weight"},
         "graph_slots": {"inputs": {"input": f"layer{len(layer_formats)}_block_output"},
                         "outputs": {"output": "final_norm"}},
         "params": {"R": 1, "C": width, "eps": 1e-5, "call_constants": {
             "rows": 1, **dict.fromkeys(("width", "gamma_elements", "input_elements", "input_stride",
                                        "output_elements", "output_stride"), width),
         }}},
        {"id": "text_logits", "op": "linear_rows_q8_0_checked", "kernel": "linear_rows_q8_0_checked_f32",
         "returns_status": True, "weight_refs": {"weight": "output.weight"},
         "graph_slots": {"inputs": {"input": "final_norm"}, "outputs": {"output": "text_logits"}},
         "params": {"M": 1, "K": width, "N": vocab, "call_constants": {
             "rows": 1, "width": width, "channels": vocab, "input_elements": width,
             "weight_bytes": table_bytes, "output_elements": vocab,
         }}},
    ))
    return graph, config, weights
