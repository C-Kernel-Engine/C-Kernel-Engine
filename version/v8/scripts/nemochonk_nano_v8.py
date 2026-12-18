"""Mistral 5 Nano preview. Only the post-normalization router is implemented."""

import json
from pathlib import Path

from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph


def router(rows):
    if type(rows) is not int or not 1 <= rows <= 128:
        raise ValueError("expected 1..128 normalized shortcut rows")
    graph, config, declarations = sigmoid_router_graph(
        "nemochonk_nano_router", rows, 3072, 512, 10, 3.16, "gate.weight", "router_biases"
    )
    profile = Path(__file__).resolve().parents[1] / "circuits/shared/sigmoid_router.json"
    graph["required_numerical_contracts"] = json.loads(profile.read_text())
    for node in graph["block_types"]["block"]["body"]["ops"]:
        del node["kernel"]
    config["numerical_contract_mode"] = "production"
    return graph, config, declarations
