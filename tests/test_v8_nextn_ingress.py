"""Offline arithmetic and rejection tests for embedding-first NextN."""
import numpy as np
import pytest

from version.v8.scripts.checked_circuit_authoring_v8 import nextn_f32_ingress
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("rows", [1, 4])
def test_projection(tmp_path, rows):
    w = 32
    prefix = "model.layers.7."
    g = nextn_f32_ingress(rows, w, 1e-5, prefix)
    rng = np.random.default_rng(1604)
    weights = {k: rng.standard_normal(shape, dtype=np.float32) for k, (shape, _) in g.weights.items()}
    fn, arena, view, lib = compile_checked_weight_graph(tmp_path, g.circuit, weights, g.weights)
    parts = []
    for name, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        x = rng.standard_normal((rows, w), dtype=np.float32)
        if rows > 1 and name == "embedding":
            x[0] = 0  # caller supplies the masked first position
        view(name)[:] = x
        x = x.astype(np.float64)
        parts.append(x * weights[prefix + role + ".weight"] / np.sqrt((x*x).mean(1, keepdims=True) + 1e-5))
    assert fn(arena, len(arena)) == 0
    joined = np.concatenate(parts, axis=1)
    np.testing.assert_allclose(view("joined"), joined, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(view("projected"), joined @ weights[prefix + "eh_proj.weight"].T,
                               atol=1e-5, rtol=2e-6)
    for name in ("embedding", "hidden"):
        view(name)[0, 0] = np.nan
        assert fn(arena, len(arena)) != 0
        view(name)[0, 0] = 0
        assert fn(arena, len(arena)) == 0


@pytest.mark.parametrize("args", [(0, 32, 1e-5), (1, -1, 1e-5), (1, 32, float("nan"))])
def test_invalid(args):
    with pytest.raises(ValueError):
        nextn_f32_ingress(*args, "draft.")
