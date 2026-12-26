"""Compile every distinct published gate/up/down combination with pinned synthetic rows."""
import json
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.intellect4_preflight import FORMATS, expert_circuit, gguf, inventory, report

TRIPLES = sorted({triple for layers in inventory().values() for triple in layers})
REFERENCE = Path(__file__).parent / "fixtures/intellect4_ggml_rows.json"


def block(name):
    size = gguf.ggml_row_bytes(FORMATS[name], 256)
    p = np.random.default_rng(384).integers(0, 256, size, np.uint8)
    if name == "iq1_m":
        p[49::2] &= 15
        p[49::2] |= np.array([0, 0, 64, 32], np.uint8)
    else:
        offset = {"q2_k": 80, "q3_k": 108}.get(name, 0)
        p[offset:offset+2] = [0, 36]
        if name in ("q2_k", "q4_k", "q5_k"):
            p[offset+2:offset+4] = [0, 28]
    return p


def test_expert_inventory():
    summary = report()
    assert len(summary["profiles"]) == 10
    assert all(p["layers"] == 43 for p in summary["profiles"].values())
    assert inventory()["IQ2_XS"][0] == ("iq2_xs", "iq2_xs", "iq3_s")
    assert inventory()["IQ2_XS"][42] == ("iq3_s",)*3
    assert not summary["download_ready"]


@pytest.mark.parametrize("triple", TRIPLES, ids=["-".join(t) for t in TRIPLES])
def test_selected_expert(tmp_path, triple):
    graph, config, schema = expert_circuit(triple, 3, 256, 256)
    rows = json.loads(REFERENCE.read_text())
    weights = {key: np.tile(block(dtype.lower()), 256) for key, (_, dtype) in schema.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    x = np.random.default_rng(83).integers(-8, 9, 256).astype(np.float32)
    view("input")[:] = np.stack([x/128, 256*x, -256*x])
    assert run(arena, len(arena)) == 0
    for target, dtype in zip(("gate", "up", "output"), triple):
        source = view("activated" if target == "output" else "input")
        expected = np.sum(source.astype(np.float64)*np.array(rows[dtype]), axis=1, keepdims=True)
        np.testing.assert_array_equal(view(target), np.repeat(expected.astype(np.float32), 256, axis=1))
    gate = np.minimum(view("gate").astype(np.float64), 10)
    up = np.clip(view("up").astype(np.float64), -10, 10)
    assert gate.min() < -10 and gate.max() == 10 and up.min() == -10 and up.max() == 10
    with np.errstate(over="ignore"):
        np.testing.assert_allclose(view("activated"), gate / (1 + np.exp(-gate)) * up, rtol=3e-6, atol=5e-7)
