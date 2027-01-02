"""Laguna GGUF feed-forward normalization and corrected sigmoid routing."""

import json
import math
from pathlib import Path

from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph
from version.v8.scripts.packed_attention_inputs_v8 import PackedGraph


def router(metadata, rows, *, layer):
    """Bind the checkpoint's expert count, selection count and mixing scale."""
    width = metadata["laguna.embedding_length"]
    experts = metadata["laguna.expert_count"]
    k = metadata["laguna.expert_used_count"]
    scale = metadata["laguna.expert_weights_scale"]
    eps = metadata["laguna.attention.layer_norm_rms_epsilon"]
    if (any(type(n) is not int or n < 1 for n in (rows, width, experts, k))
            or rows > 2**31 - 1 or k > experts or experts > 1024 or type(layer) is not int or layer < 0
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                   for v in (eps, scale))):
        raise ValueError("invalid router dimensions or scale")
    if (metadata["laguna.expert_gating_func"] != 2
            or metadata["laguna.expert_weights_norm"] is not True):
        raise ValueError("expected normalized sigmoid routing")
    prefix = f"blk.{layer}."
    graph, config, weights = sigmoid_router_graph(
        "laguna_router", rows, width, experts, k, scale,
        prefix + "ffn_gate_inp.weight", prefix + "exp_probs_b.bias",
    )
    g = PackedGraph("laguna_router", rows, width, 1, experts)
    del g.buffers["input"]
    g.buffers.update(graph["activation_buffers"])
    g.weights.update(weights)
    g.normalize("normalized", "external:hidden", prefix + "ffn_norm.weight", width, eps)
    config["activation_buffer_dtypes"]["normalized"] = "fp32"
    routing = graph["block_types"]["block"]["body"]["ops"]
    routing[0]["graph_slots"]["inputs"]["input"] = "normalized"
    for node in routing:
        node.pop("kernel", None)
    g.ops.extend(routing)
    shared = Path(__file__).resolve().parents[1] / "circuits/shared/sigmoid_router.json"
    g.circuit["required_numerical_contracts"] = json.loads(shared.read_text())
    config["numerical_contract_mode"] = "production"
    return g.finish().circuit, config, g.weights
