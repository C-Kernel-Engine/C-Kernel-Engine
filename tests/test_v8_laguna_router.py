"""Laguna-S 2.1 GGUF layer 3 routing from unnormalized synthetic residuals.

Use the same pinned file or SHA-named ranges and directory as test_v8_laguna_expert,
adding the three FP32 slices below. Routing does not evaluate the expert bank.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_laguna_expert import PIN, read_slice
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.laguna_router_v8 import router


META = {
    "laguna.embedding_length": PIN["tensors"]["gate"]["dimensions"][0],
    "laguna.expert_count": PIN["expert_count"], "laguna.expert_used_count": PIN["top_k"],
    "laguna.expert_weights_scale": 2.5, "laguna.expert_weights_norm": True,
    "laguna.expert_gating_func": 2, "laguna.attention.layer_norm_rms_epsilon": 9.999999974752427e-07,
}
GATE = "blk.3.ffn_gate_inp.weight"
BIAS = "blk.3.exp_probs_b.bias"
NORM = "blk.3.ffn_norm.weight"
SLICES = {
    GATE: (2548284256, "194f07a62b0a9a3d07c207d2d76f27c9afedd26392f994c2f27aec1cc62bb530"),
    BIAS: (2061260640, "5f70bf18a086007016e948b04aed3b82103a36bea41755b6cddfaf10ace3c6ef"),
    NORM: (2553592672, "b8c6449a16ea9723455f65009fc60092a285ba6bafd05fd5b5cca47e781ec283"),
}


@pytest.mark.parametrize("key,value", [
    ("expert_used_count", 257), ("expert_used_count", 0), ("expert_gating_func", 1),
    ("expert_weights_norm", False), ("expert_weights_scale", float("nan")),
])
def test_unsupported_routing(key, value):
    with pytest.raises(ValueError):
        router({**META, "laguna." + key: value}, 1, layer=3)


@pytest.mark.parametrize("checkpoint", [False, True], ids=["synthetic", "publisher"])
def test_generated_router(tmp_path, checkpoint):
    directory = os.getenv("CK_LAGUNA_ROUTER_DIR")
    if checkpoint and not directory:
        pytest.skip("set CK_LAGUNA_ROUTER_DIR to pinned GGUF or router slices")
    rows = 8
    graph, config, schema = router(META, rows, layer=PIN["layer"])
    rng = np.random.default_rng(530)
    hidden = rng.normal(0, .2, (rows, config["embed_dim"])).astype(np.float32)
    hidden[0] = 0  # Stable tie break for the publisher's zero correction bias.
    weights = {}
    for key, (shape, dtype) in schema.items():
        assert dtype == "F32"
        if checkpoint:
            offset, digest = SLICES[key]
            data = read_slice(Path(directory), dict(tensor=key, offset=offset,
                              sha256=digest, nbytes=int(np.prod(shape)) * 4))
            weights[key] = data.view("<f4").reshape(shape)
        else:
            weights[key] = rng.normal(0, .1, shape).astype(np.float32)

    fn, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, schema, source_config=config)
    view("hidden")[:] = hidden
    assert fn(arena, len(arena)) == 0
    eps = META["laguna.attention.layer_norm_rms_epsilon"]
    x = hidden.astype(np.float64)
    norm = x / np.sqrt((x*x).mean(axis=1, keepdims=True) + eps) * weights[NORM]
    logits = norm @ weights[GATE].T
    scores = 1 / (1 + np.exp(-logits))
    order = np.argsort(-(scores + weights[BIAS]), axis=1, kind="stable")[:, :PIN["top_k"]]
    selected = np.take_along_axis(scores, order, axis=1)
    mixing = selected / selected.sum(axis=1, keepdims=True) * META["laguna.expert_weights_scale"]
    np.testing.assert_allclose(view("normalized"), norm, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(view("logits"), logits, rtol=2e-6, atol=1e-6)
    np.testing.assert_array_equal(view("indices", np.int32), order)
    np.testing.assert_allclose(view("route_weights"), mixing, rtol=2e-6, atol=1e-7)
    print("route IDs", order.size, "max weight error", np.max(abs(view("route_weights") - mixing)))
    view("hidden")[1, 0] = np.nan
    assert fn(arena, len(arena)) != 0
