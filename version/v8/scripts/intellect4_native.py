"""Compatibility API for the declarative IQ2_XS request."""

import json
from pathlib import Path
from version.v8.scripts import convert_gguf_to_bump_v8 as gguf
from version.v8.dsl_compiler.resident_graph import resident_graph

CIRCUIT = Path(__file__).resolve().parents[1] / "circuits/requests/intellect4.json"
SPEC = json.loads(CIRCUIT.read_bytes())
D = SPEC["config"]["embed_dim"]
V = SPEC["config"]["vocab_size"]
RATIOS = tuple(SPEC["ratios"])


def decoder(capacity):
    return resident_graph(SPEC, capacity)
