"""Exercise the generated INTELLECT-3 router on synthetic or pinned GGUF operands."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_intellect3_router_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("layer", [0, 46, True])
def test_router_rejects_non_routed_layer(layer):
    with pytest.raises(ValueError, match="blocks 1 through 45"):
        build_circuit(3, layer=layer)


@pytest.mark.parametrize("released", [False, True], ids=["synthetic", "checkpoint"])
def test_generated_intellect3_router(tmp_path, released):
    directory = os.environ.get("CK_INTELLECT3_ROUTER_SLICES")
    if released and not directory:
        pytest.skip("pinned INTELLECT-3 router gate and bias slices are required")
    graph, config, schema = build_circuit(3)
    rng = np.random.default_rng(821)
    hidden = rng.normal(0.0, 0.4, (3, 4096)).astype(np.float32)
    if released:
        values = []
        for filename, digest, shape in (
            ("gate.f32", "38334a3fb44aabd10d1890544470e536896b6a0b9d3e60e56dc16d35fb3c9f3c", (128, 4096)),
            ("bias.f32", "e03eadb879a3f29657de7ff0c26980d90dd46b7b6b18cb43c7f12bd635794af2", (128,)),
        ):
            data = (Path(directory) / filename).read_bytes()
            assert hashlib.sha256(data).hexdigest() == digest
            values.append(np.frombuffer(data, dtype="<f4").reshape(shape))
        gate, bias = values
    else:
        gate = rng.normal(0.0, 0.02, (128, 4096)).astype(np.float32)
        bias = np.linspace(0.35, -0.35, 128, dtype=np.float32)

    tensors = {"blk.1.ffn_gate_inp.weight": gate, "blk.1.exp_probs_b.bias": bias}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, tensors, schema, source_config=config)
    view("hidden")[:] = hidden
    assert run(arena, len(arena)) == 0

    # The pinned publisher ranks corrected sigmoid scores, but gathers the original scores.
    logits = hidden.astype(np.float64) @ gate.astype(np.float64).T
    scores = 1 / (1 + np.exp(-logits))
    selected = np.argsort(-(scores + bias), axis=1)[:, :8]
    gathered = np.take_along_axis(scores, selected, axis=1)
    expected = gathered / (gathered.sum(axis=1, keepdims=True) + 1e-20)
    np.testing.assert_allclose(view("logits"), logits, rtol=2e-5, atol=5e-6)
    np.testing.assert_array_equal(view("indices", np.int32), selected)
    np.testing.assert_allclose(view("route_weights"), expected, rtol=3e-6, atol=5e-7)
    if not released:
        uncorrected = np.argsort(-scores, axis=1)[:, :8]
        assert np.any(np.sort(uncorrected, axis=1) != np.sort(selected, axis=1))
        wrong_mix = np.take_along_axis(scores + bias, selected, axis=1)
        wrong_mix /= wrong_mix.sum(axis=1, keepdims=True)
        assert np.max(np.abs(wrong_mix - expected)) > 0.005
    before = view("route_weights").copy()
    view("hidden")[0, 0] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("route_weights"), before)
    view("hidden")[0, 0] = hidden[0, 0]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("route_weights"), before)
    print(f"released={released}, logit max error={np.max(np.abs(view('logits') - logits)):.9g}, "
          f"route weight max error={np.max(np.abs(before - expected)):.9g}")
