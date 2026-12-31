"""Weight-free circuit shared by Indra footer compilation and diagnostic replay."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TILE = 32
WIDTH = 56
CLASSES = 1698


def footer_circuit():
    from version.v8.scripts.checked_circuit_authoring_v8 import linear
    from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit

    shapes = {
        "frames": [TILE, WIDTH],
        "logits": [TILE, CLASSES],
        "planes": [CLASSES, TILE],
        "ids": [TILE],
        "confidence": [TILE],
    }
    head = linear("head", "external:frames", "logits", WIDTH, CLASSES, TILE, "head")
    del head["kernel"]
    graph = checked_circuit(
        "indra_tiny_footer",
        {k: {"shape": v} for k, v in shapes.items()},
        [
            head,
            {
                "id": "planes",
                "op": "channel_time_transpose_checked",
                "kernel": "channel_time_transpose_f32_checked",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {"input": "logits"},
                    "outputs": {"output": "planes"},
                },
                "params": {"channels": TILE, "rows": CLASSES, "width": 1},
            },
            {
                "id": "top1",
                "op": "ctc_top1_confidence_checked",
                "kernel": "ctc_top1_confidence_f32",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {"input": "planes"},
                    "outputs": {"ids": "ids", "confidence": "confidence"},
                },
                "params": {
                    "C": CLASSES,
                    "T": TILE,
                    "call_constants": {
                        "input_elements": CLASSES * TILE,
                        "ids_elements": TILE,
                        "confidence_elements": TILE,
                        "classes": CLASSES,
                        "steps": TILE,
                    },
                },
            },
        ],
    )
    spec = ROOT / "version/v8/circuits/components/indra_tiny_footer.json"
    graph["required_numerical_contracts"] = json.loads(spec.read_text())["required_numerical_contracts"]
    return graph
