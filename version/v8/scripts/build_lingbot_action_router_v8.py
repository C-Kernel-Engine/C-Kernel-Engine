"""Declare LingBot-VLA 2.0's FP32 action-expert routing."""

from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph

EXPERT = "model.qwenvl_with_expert.qwen_expert.model.layers"


def build_circuit(rows, *, layer=0):
    if type(rows) is not int or not 1 <= rows <= 4096 or type(layer) is not int or not 0 <= layer < 36:
        raise ValueError("invalid LingBot action-router geometry")
    prefix = f"{EXPERT}.{layer}.mlp"
    return sigmoid_router_graph(
        "lingbot_action_router", rows, 768, 32, 4, 4.0,
        f"{prefix}.gate.weight", f"{prefix}.e_score_correction_bias",
    )
