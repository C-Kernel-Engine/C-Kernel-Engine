"""Compatibility entry point for the declarative LingSanté circuit."""

import json
from pathlib import Path
from version.v8.scripts import compile_mapped_stages_v8 as compiler

CIRCUIT = Path(__file__).resolve().parents[1] / "circuits/requests/lingsante.json"


def stages(capacity, packed=None, mixed=False):
    return compiler.stages(json.loads(CIRCUIT.read_bytes()), capacity, packed, mixed)


if __name__ == "__main__":
    compiler.build(json.loads(CIRCUIT.read_bytes()))
