"""Four-stream transport orientation and 20 iterations of Sinkhorn scaling."""
import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.intellect4_preflight import stream_circuit


def test_generated_stream_mix(tmp_path):
    rows, width = 3, 4096
    rng = np.random.default_rng(24)
    graph, config, schema = stream_circuit(rows, width)
    scale = np.array([0.3, -0.7, 1.2], np.float32)
    base = rng.normal(size=24).astype(np.float32)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, dict(scale=scale, base=base), schema, source_config=config)
    for key in ("streams", "branch", "mix"):
        view(key)[:] = rng.normal(size=view(key).shape)
    view("mix")[1, 8:] *= 12
    assert run(arena, len(arena)) == 0
    affine = view("mix") * np.repeat(scale, [4, 4, 16]) + base
    pre = 1 / (1 + np.exp(-affine[:, :4])) + 1e-6
    post = 2 / (1 + np.exp(-affine[:, 4:8]))
    a = affine[:, 8:].reshape(rows, 4, 4)
    a = np.exp(a - a.max(axis=2, keepdims=True))
    a = a / a.sum(axis=2, keepdims=True) + 1e-6
    for i in range(20):
        if i:
            a /= a.sum(axis=2, keepdims=True) + 1e-6
        a /= a.sum(axis=1, keepdims=True) + 1e-6
    expected = np.concatenate((pre, post, a.reshape(rows, 16)), axis=1)
    np.testing.assert_allclose(view("coefficients"), expected, atol=2e-6, rtol=2e-6)
    x = view("streams")
    np.testing.assert_allclose(view("pre"), np.einsum("rs,rsj->rj", pre, x), atol=2e-6, rtol=2e-6)
    out = np.einsum("rsd,rsj->rdj", a, x) + post[:, :, None]*view("branch")[:, None, :]
    np.testing.assert_allclose(view("output"), out, atol=3e-6, rtol=2e-6)
    view("mix")[-1, -1] = np.nan
    assert run(arena, len(arena)) != 0
