"""Run router, mixed expert bank and shared branch in one checked C entry."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_q3_k_projection import ggml_decode, packed_blocks, q5_1_blocks
from version.v8.scripts.build_intellect3_routed_mlp_v8 import build_circuit, connect_mlp
from version.v8.scripts.checked_circuit_authoring_v8 import sigmoid_router_graph
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

GATE = "blk.1.ffn_gate_inp.weight"
BIAS = "blk.1.exp_probs_b.bias"
ROUTERS = {
    GATE: ("gate.f32", "38334a3fb44aabd10d1890544470e536896b6a0b9d3e60e56dc16d35fb3c9f3c"),
    BIAS: ("bias.f32", "e03eadb879a3f29657de7ff0c26980d90dd46b7b6b18cb43c7f12bd635794af2"),
}
BANK = {
    "blk.1.ffn_gate_exps.weight": ("routed-gate.q3_k", "9c323b78b520c3f413e6ebd97d39c4346f92203356e635f3d8cb36208590d76e"),
    "blk.1.ffn_up_exps.weight": ("routed-up.q3_k", "88d657d6d51c394272b2847fd384a0f508495a41e7be259a9417b57c9df5705e"),
    "blk.1.ffn_down_exps.weight": ("routed-down.q5_1", "79dc421a05039bd945cbfaf923c2d830a39e475fc843089c461c8715e865bb15"),
    "blk.1.ffn_gate_shexp.weight": ("shared-gate.q8_0", "ad2a9db3caa1998947c96ffac1eedd80ff6d40bd4fc153cf136b4cc7ed5c0318"),
    "blk.1.ffn_up_shexp.weight": ("shared-up.q8_0", "05267315eb35724e0e22f9f394b4c463c07f02cc53d794f70e3eb03455221d06"),
    "blk.1.ffn_down_shexp.weight": ("shared-down.q8_0", "fb4f8a56a849c1a3ec1486a9112351cf833b06b4b38f29bce54150edd13c3e9c"),
}


def read_digest(directory, item, dtype):
    filename, digest = item
    contents = (Path(directory) / filename).read_bytes()
    assert hashlib.sha256(contents).hexdigest() == digest
    return np.frombuffer(contents, dtype=dtype)


def q8_0_blocks(rng, count):
    codes = rng.integers(-22, 24, (count, 32), dtype=np.int8)
    d = np.full(count, 0.00390625, dtype="<f2")
    raw = np.empty((count, 34), dtype=np.uint8)
    raw[:, :2] = d.view(np.uint8).reshape(count, 2)
    raw[:, 2:] = codes.view(np.uint8)
    return raw.ravel(), codes.astype(np.float32) * d[:, None]


def reference_mlp(x, gate, up, down):
    def linear(input, matrix):
        return (input.astype(np.float64) @ matrix.astype(np.float64).T).astype(np.float32)

    g = linear(x, gate).astype(np.float64)
    u = linear(x, up)
    return linear((g * u / (1 + np.exp(-g))).astype(np.float32), down)


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "checkpoint"])
def test_generated_intellect3_routed_mlp(tmp_path, released, request):
    rng = np.random.default_rng(821)
    if released:
        directory = os.environ.get("CK_INTELLECT3_MLP_SLICES")
        if not directory:
            pytest.skip("pinned INTELLECT-3 routed and shared expert slices are required")
        decode = request.getfixturevalue("ggml_decode")
        rows, width, experts = 1, 4096, 128
        slot_order = [93, 92, 87, 86, 74, 50, 46, 39]
        graph, config, schema = build_circuit(rows, slots=len(slot_order))
    else:
        rows, width, experts = 2, 256, 10
        slot_order = list(reversed(range(experts)))
        graph, config, schema = connect_mlp(
            *sigmoid_router_graph("test_router", rows, width, experts, 8, 1.0, GATE, BIAS),
            256, len(slot_order),
        )
    hidden = rng.normal(0.0, 0.4, (rows, width)).astype(np.float32)
    packed, dense = {}, {}
    for name, (shape, dtype) in schema.items():
        if dtype == "F32":
            if released:
                values = read_digest(directory, ROUTERS[name], "<f4").reshape(shape)
            else:
                values = rng.normal(0, 0.07, shape).astype(np.float32)
            packed[name] = dense[name] = values
        elif released:
            packed[name] = read_digest(directory, BANK[name], np.uint8)
        else:
            pack, block = {"Q3_K": (packed_blocks, 256), "Q5_1": (q5_1_blocks, 32),
                           "Q8_0": (q8_0_blocks, 32)}[dtype]
            packed[name], values = pack(rng, int(np.prod(shape)) // block)
            dense[name] = values.reshape(shape)

    def matrix(role, shared=False, slot=0):
        suffix = "shexp" if shared else "exps"
        name = f"blk.1.ffn_{role}_{suffix}.weight"
        if not released:
            return dense[name] if shared else dense[name][slot]
        shape, dtype = schema[name]
        shape = shape[-2:]
        source = packed[name]
        if not shared:
            span = len(source) // len(slot_order)
            source = source[slot * span:(slot + 1) * span]
        ggml_dtype = {"Q3_K": "q3_K", "Q5_1": "q5_1", "Q8_0": "q8_0"}[dtype]
        return decode(source, shape, ggml_dtype)

    scores = 1 / (1 + np.exp(-(hidden.astype(np.float64) @ dense[GATE].astype(np.float64).T)))
    ids = np.argsort(-(scores + dense[BIAS]), axis=1)[:, :8]
    selected = np.take_along_axis(scores, ids, axis=1)
    normalized = (selected / selected.sum(axis=1, keepdims=True)).astype(np.float32)
    slots = np.full(experts, -1, dtype=np.int32)
    slots[slot_order] = np.arange(len(slot_order), dtype=np.int32)
    assert (slots[ids] >= 0).all()
    mix = np.zeros((rows, width), dtype=np.float32)
    native_slots = np.empty((rows, 8, width), dtype=np.float32)
    for row in range(rows):
        for route in np.argsort(ids[row]):
            slot = slots[ids[row, route]]
            result = reference_mlp(hidden[row], *(matrix(role, slot=slot) for role in ("gate", "up", "down")))
            native_slots[row, route] = result
            mix[row] += result * normalized[row, route]
    shared = reference_mlp(hidden, *(matrix(role, shared=True) for role in ("gate", "up", "down")))
    expected = mix + shared

    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, packed, schema, source_config=config)
    view("hidden")[:] = hidden
    view("expert_slots", np.int32)[:] = slots
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("indices", np.int32), ids)
    np.testing.assert_allclose(view("route_weights"), normalized, rtol=3e-6, atol=5e-7)
    np.testing.assert_allclose(view("expert_output").reshape(rows, 8, width), native_slots, rtol=4e-6, atol=5e-6)
    np.testing.assert_allclose(view("routed"), mix, rtol=4e-6, atol=5e-6)
    np.testing.assert_allclose(view("shared_down"), shared, rtol=4e-6, atol=5e-6)
    np.testing.assert_allclose(view("output"), expected, rtol=4e-6, atol=5e-6)
    before = view("output").copy()
    view("expert_slots", np.int32)[ids[0, 0]] = -1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), before)
    view("expert_slots", np.int32)[:] = slots
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), before)
    print(f"released={released}, ids={ids.tolist()}, max output error={np.max(np.abs(before - expected)):.9g}")
