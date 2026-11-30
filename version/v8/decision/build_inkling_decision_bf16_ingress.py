"""Author Inkling Decision's layer-zero token and attention projection prefix."""

from version.v8.scripts.checked_bf16_qkv_authoring_v8 import (
    bf16_qkv_ingress, bf16_row_norm, bf16_weight_lookup,
)
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph

WEIGHT_NAMES = {
    "embed.weight": "embed.weight",
    "embed_norm.weight": "embed_norm.weight",
    "input_layernorm.weight": "layers.0.attn_norm.weight",
    "q_proj.weight": "layers.0.attn.wq_du.weight",
    "k_proj.weight": "layers.0.attn.wk_dv.weight",
    "v_proj.weight": "layers.0.attn.wv_dv.weight",
    "relative_proj.weight": "layers.0.attn.wr_du.weight",
    "sink_proj.weight": "layers.0.attn.attn_sink_proj.weight",
}


def build_circuit(rows, *, vocabulary=201024, width=2304, q_width=3072, kv_width=1024,
                  relative_width=384, heads=24):
    if any(type(value) is not int or not 1 <= value <= limit for value, limit in (
        (rows, 128), (vocabulary, 262144), (width, 4096), (q_width, 4096),
        (kv_width, 4096), (relative_width, 1024), (heads, 64),
    )):
        raise ValueError("unsupported Inkling BF16 ingress geometry")
    norm = "rmsnorm_rows_weighted_single_round_bf16_checked"
    graph, config = bf16_qkv_ingress(
        name="inkling_decision_bf16_ingress", entry="ck_inkling_decision_bf16_ingress",
        rows=rows, width=width, q_width=q_width, kv_width=kv_width, epsilon=1e-6, norm=norm,
    )
    ops = graph["block_types"]["block"]["body"]["ops"]
    ops[0]["graph_slots"]["inputs"]["input"] = "embedded"
    ops[:0] = [
        bf16_weight_lookup("token_lookup", "external:ids", "input", vocabulary, rows, width, "embed.weight"),
        bf16_row_norm("embedding_norm", "input", "embedded", rows, width, 1e-6, norm, "embed_norm.weight"),
    ]
    buffers = graph["activation_buffers"]
    buffers.update(ids={"shape": [rows]}, embedded={"shape": [rows, width]})
    for name, channels in (("relative", relative_width), ("sink", heads)):
        node = projection_graph(rows, width, channels)["block_types"]["block"]["body"]["ops"][0]
        node.update(id=name, weight_refs={"weight": f"{name}_proj.weight"},
                    graph_slots={"inputs": {"input": "normalized"}, "outputs": {"output": name}})
        ops.append(node)
        buffers[name] = {"shape": [rows, channels]}
    graph["activation_bindings"] = {name: name for name in buffers}
    config["activation_buffer_dtypes"] = dict.fromkeys(buffers, "bf16") | {"ids": "i32"}
    config["vocab_size"] = vocabulary
    schema = {
        "embed.weight": ([vocabulary, width], "BF16"),
        "embed_norm.weight": ([width], "BF16"),
        "input_layernorm.weight": ([width], "BF16"),
        "q_proj.weight": ([q_width, width], "BF16"),
        "k_proj.weight": ([kv_width, width], "BF16"),
        "v_proj.weight": ([kv_width, width], "BF16"),
        "relative_proj.weight": ([relative_width, width], "BF16"),
        "sink_proj.weight": ([heads, width], "BF16"),
    }
    return graph, config, schema
