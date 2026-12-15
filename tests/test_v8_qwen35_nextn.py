from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tests.test_v8_inkling2_routed_moe import pack_quant
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.qwen35_nextn_v8 import nextn_ingress


def test_generated_ingress():
    rows, width, eps = 3, 32, 1e-6
    graph = nextn_ingress(rows, width, eps)
    rng = np.random.default_rng(1620)
    codes = rng.integers(-4, 5, (width, 2 * width), dtype=np.int8)
    weights = {"nextn.eh_proj": pack_quant(codes, "q8_0")}
    inputs = {}
    expected = []
    for name, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        x = inputs[name] = rng.standard_normal((rows, width), dtype=np.float32)
        gamma = weights["nextn." + role] = rng.standard_normal(width, dtype=np.float32)
        expected.append(x / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps) * gamma)
    with TemporaryDirectory() as tmp:
        fn, arena, view, lib = compile_checked_weight_graph(Path(tmp), graph.circuit, weights, graph.weights)
        for name, x in inputs.items():
            view(name)[:] = x
        assert fn(arena, len(arena)) == 0
        joined = np.concatenate(expected, axis=1)
        np.testing.assert_allclose(view("joined"), joined, atol=2e-6, rtol=2e-6)
        np.testing.assert_allclose(view("projected"), joined @ (codes.T * 0.125), atol=5e-6, rtol=2e-6)
        view("hidden")[0, 0] = np.nan
        assert fn(arena, len(arena)) != 0


@pytest.mark.parametrize("args", [(0, 32, 1e-6), (1, 17, 1e-6), (1, 32, float("nan"))])
def test_invalid_ingress(args):
    with pytest.raises(ValueError):
        nextn_ingress(*args)
