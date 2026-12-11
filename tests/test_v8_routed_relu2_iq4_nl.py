"""Generated IQ4_NL routed ReLU-squared expert checks."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


PROVIDER = "routed_relu2_experts_checked_iq4_nl"
CODEBOOK = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def build(folder, rows, width, inner, experts, top_k, packed, *, mode):
    graph = Graph("iq4_relu2_test", rows, width, 1, inner)
    graph.buffers["ids"] = {"shape": [rows, top_k]}
    graph.buffers["route_weights"] = {"shape": [rows, top_k]}
    shapes = {"up": [experts, inner, width], "down": [experts, width, inner]}
    scratch = rows * width + inner
    graph.op("expert_output", "routed_relu2_experts_checked", PROVIDER, {
        "hidden": "external:input", "ids": "external:ids", "route_weights": "external:route_weights",
    }, width, {
        "rows": rows, "width": width, "inner": inner, "experts": experts, "top_k": top_k,
        "hidden_elements": rows * width, "id_elements": rows * top_k,
        "route_elements": rows * top_k, "output_elements": rows * width,
        "up_bytes": packed["up"].nbytes, "down_bytes": packed["down"].nbytes,
        "work_elements": scratch,
    }, refs={"up": "up", "down": "down"}, R=rows, H=width, I=inner, E=experts, K=top_k, W=scratch)
    folder.mkdir()
    return compile_checked_weight_graph(folder, graph.finish().circuit, packed, {
        name: (shape, "IQ4_NL") for name, shape in shapes.items()
    }, mode=mode, source_config={
        "model": "iq4_relu2_test", "arch": "iq4_relu2_test", "num_layers": 1,
        "embed_dim": width, "intermediate_size": inner,
        "num_heads": 1, "num_kv_heads": 1, "head_dim": width,
        "context_length": rows, "max_seq_len": rows,
        "activation_buffer_dtypes": {"ids": "i32"},
    })


def unpack(storage, shape):
    blocks = storage.reshape(-1, 18)
    factor = blocks[:, :2].copy().view("<f2").astype(np.float64)
    nibble = blocks[:, 2:]
    indices = np.concatenate((nibble % 16, nibble // 16), axis=1)
    return (factor * np.take(CODEBOOK, indices)).reshape(shape)


def reference(hidden, ids, routes, packed, inner):
    width = hidden.shape[-1]
    up = unpack(packed["up"], (-1, inner, width))
    down = unpack(packed["down"], (-1, width, inner))
    output = np.zeros_like(hidden)
    for r, row in enumerate(hidden):
        for expert, weight in zip(ids[r], routes[r]):
            raised = (up[expert] @ row.astype(np.float64)).astype(np.float32)
            activation = np.square(np.maximum(raised, 0))
            value = (down[expert] @ activation.astype(np.float64)).astype(np.float32)
            output[r] += weight * value
    return output


@pytest.mark.parametrize(("mode", "rows"), [("prefill", 2), ("decode", 1)])
def test_generated_iq4_relu2_matches_reference_and_rejects_bad_route(tmp_path, mode, rows):
    rng = np.random.default_rng(82)
    width, inner, experts = 64, 32, 3
    packed = {}
    for key in ("up", "down"):
        blocks = rng.integers(0, 256, size=(experts * width * inner // 32, 18), dtype=np.uint8)
        blocks[:, :2] = np.array([0.00048828125], dtype="<f2").view(np.uint8)
        packed[key] = blocks.ravel()
    run, arena, view, _ = build(tmp_path / "generated", rows, width, inner, experts, 2, packed, mode=mode)
    x = rng.normal(size=(rows, width)).astype(np.float32)
    ids = np.array([[2, 0], [1, 2]], dtype=np.int32)[:rows]
    routes = np.array([[0.125, 0.875], [0.375, 0.625]], dtype=np.float32)[:rows]
    view("input")[:] = x
    view("ids", np.int32)[:] = ids
    view("route_weights")[:] = routes
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(view("expert_output"), reference(x, ids, routes, packed, inner), atol=1e-7, rtol=1e-6)
    retained = view("expert_output").copy()
    view("ids", np.int32)[-1, 1] = experts
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("expert_output"), retained)
    view("ids", np.int32)[:] = ids
    view("route_weights")[-1, 1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("expert_output"), retained)


def test_generated_iq4_relu2_released_expert_slices(tmp_path):
    directory = os.environ.get("CK_NEMOTRON35_IQ4_EXPERT_SLICES")
    if not directory:
        pytest.skip("CK_NEMOTRON35_IQ4_EXPERT_SLICES is not configured")
    expected = {
        "up": "f2e4ba5174cb435f796e0f08d9bd0496fb10178bf39521d69f7e989a584a1f38",
        "down": "0a10bfb9cd58ff2286bfde46786fb7c9ee055658b4c1eb1545555cdabcdb6b2d",
    }
    packed = {}
    for key, digest in expected.items():
        payload = (Path(directory) / f"iq4-{key}.bin").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == digest
        packed[key] = np.frombuffer(payload, dtype=np.uint8)
    width, inner = 2688, 1856
    run, arena, view, _ = build(tmp_path / "generated", 1, width, inner, 2, 2, packed, mode="decode")
    x = np.random.default_rng(83).normal(0, 0.1, size=(1, width)).astype(np.float32)
    ids = np.array([[1, 0]], dtype=np.int32)
    routes = np.array([[0.625, 0.375]], dtype=np.float32)
    view("input")[:] = x
    view("ids", np.int32)[:] = ids
    view("route_weights")[:] = routes
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(view("expert_output"), reference(x, ids, routes, packed, inner), atol=2e-6, rtol=2e-5)
