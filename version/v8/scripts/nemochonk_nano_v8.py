"""Mistral 5 Nano preview router, bounded decoder and one-step MTP draft circuits."""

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


def decoder(*, draft=False, context=128, template=None):
    from version.v8.scripts.checked_sequence_v8 import Sequence, read, V8

    root = V8 / "circuits"
    if template is None:
        template = read(root / "components/nemochonk_nano.json")
    if type(context) != int or not 1 <= context <= template["capacity"]:
        raise ValueError("context exceeds dense attention budget")
    template["dimensions"]["context"] = context
    contracts = {**read(root / "shared/wide_decoder.json"), **read(root / "shared/sigmoid_router.json")}
    seq = Sequence(template["name"] + ("_draft" if draft else "_decode"), template, contracts)
    if draft:
        for part in template["draft"]:
            seq.section(part, "mtp_layers.0.")
    else:
        seq.section("embedding")
        pattern = template["pattern"]
        for i, kind in enumerate(pattern):
            prefix = f"layers.{i - (kind == 'E')}."
            if pattern[i + 1 : i + 2] == "E":
                seq.section("shortcut", prefix)
            for part in template["blocks"][kind]:
                seq.section(part, prefix)
        seq.section("readout").section("logits")
    return seq
