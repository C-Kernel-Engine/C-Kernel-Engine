"""Generated LingBot router with the RoboTwin release's layer-zero tensors."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_lingbot_action_router_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("released", [False, True])
def test_generated_lingbot_action_router(tmp_path, released):
    torch = pytest.importorskip("torch")
    directory = os.environ.get("CK_LINGBOT_ROUTER_SLICES")
    if released and not directory:
        pytest.skip("pinned RoboTwin router gate and correction-bias slices are required")
    graph, config, schema = build_circuit(9)
    rng = torch.Generator().manual_seed(271)
    hidden = torch.randn(9, 768, generator=rng) * 0.4
    if released:
        tensors = []
        for filename, digest, shape in (
            ("gate.f32", "43b50878f1dcfe098c7da6e6cd10686be89743d9397af6d9bf4f8852cbf1fce8", (32, 768)),
            ("bias.f32", "38723a2e5e8a17aa7950dc008209944e898f69a7bd10a23c839d341e935fd5ca", (32,)),
        ):
            contents = (Path(directory) / filename).read_bytes()
            assert hashlib.sha256(contents).hexdigest() == digest
            tensors.append(torch.from_numpy(np.frombuffer(contents, dtype="<f4").copy().reshape(shape)))
        weight, bias = tensors
    else:
        weight = torch.randn(32, 768, generator=rng) * 0.02
        bias = torch.linspace(0.15, -0.15, 32)
    tensors = dict(zip(schema, (weight.numpy(), bias.numpy()), strict=True))
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, tensors, schema, source_config=config)
    view("hidden")[:] = hidden.numpy()
    assert run(arena, len(arena)) == 0

    logits = torch.nn.functional.linear(hidden, weight)
    unbiased = logits.sigmoid()
    selected = (unbiased + bias).topk(4, dim=-1).indices
    gathered = unbiased.gather(-1, selected)
    reference = gathered * (4 / (gathered.sum(-1, keepdim=True) + 1e-20))
    np.testing.assert_allclose(view("logits"), logits.numpy(), rtol=2e-5, atol=2e-6)
    np.testing.assert_array_equal(view("indices", np.int32), selected.numpy())
    np.testing.assert_allclose(view("route_weights"), reference.numpy(), rtol=2e-6, atol=2e-7)
    if not released:
        assert (selected != unbiased.topk(4, dim=-1).indices).any()
    before = view("route_weights").copy()
    view("hidden")[0, 0] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("route_weights"), before)
    view("hidden")[0, 0] = hidden[0, 0]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("route_weights"), before)
    print(f"released={released}, max route weight error={np.max(np.abs(before - reference.numpy())):.9g}")
