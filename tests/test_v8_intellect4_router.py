"""DeepSeek V4 table routing and correction-biased selection."""
import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.intellect4_preflight import router_circuit


@pytest.mark.parametrize("mode", ["table", "topk"])
def test_generated_routes(tmp_path, mode):
    layer = 2 if mode == "table" else 3
    graph, config, schema = router_circuit(layer, rows=4, width=8, experts=8, top_k=6, vocab=3)
    gate, selection = schema
    table = np.array([[4, 3, 0, 2, 5, 7], [0, 1, 3, 4, 5, 6], [7, 5, 6, 2, 3, 0]], np.int32)
    bias = np.array([4, -2, 0, 0, 0, 0, 0, 0], np.float32)
    payload = {gate: np.eye(8, dtype=np.float32), selection: table if mode == "table" else bias}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, payload, schema, source_config=config)
    logits = np.array([[-9, 2, 1, 0, -1, -2, -3, 4], [0]*8, [-500]*8,
                       [500, 100, 90, 30, 10, 5, -4, -3]], np.float32)
    view("hidden")[:] = logits
    scores = np.sqrt(np.logaddexp(0, logits))
    if mode == "table":
        view("tokens").view(np.int32)[:] = [2, 0, 2, 1]
        expected = table[[2, 0, 2, 1]]
    else:
        expected = np.argsort(-(scores+bias), axis=1, kind="stable")[:, :6]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("indices").view(np.int32), expected)
    chosen = np.take_along_axis(scores, expected, axis=1)
    weights = chosen / np.maximum(chosen.sum(axis=1, keepdims=True), 2**-14) * 1.5
    np.testing.assert_allclose(view("route_weights"), weights, rtol=2e-6, atol=1e-7)
    if mode == "table":
        view("tokens").view(np.int32)[-1] = 3
    else:
        view("hidden")[-1, -1] = np.nan
    assert run(arena, len(arena)) != 0
