"""Check the full generated RoboTwin FP32 routed and shared expert layer."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_lingbot_routed_mlp_v8 import EXPERT, build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


@pytest.mark.parametrize("released", [False, True])
def test_lingbot_routed_mlp(tmp_path, released):
    directory = os.environ.get("CK_LINGBOT_ROUTER_SLICES")
    if released and not directory:
        pytest.skip("pinned layer-zero RoboTwin MLP slice is required")
    torch = pytest.importorskip("torch")
    rows = 9
    graph, config, schema = build_circuit(rows)
    if released:
        source = Path(directory) / "layer0-mlp.f32"
        with source.open("rb") as handle:
            assert hashlib.file_digest(handle, "sha256").hexdigest() == (
                "96e58b5b623e6bef7b1c9e30926a7bd029e707a9d04217e3069e760c2ac68cf2")
        weights, offset = {}, 0
        for name, (shape, _) in sorted(schema.items()):
            weights[name] = np.memmap(source, mode="r", dtype="<f4", offset=offset, shape=tuple(shape))
            offset += weights[name].nbytes
        assert offset == source.stat().st_size
    else:
        rng = np.random.default_rng(205)
        weights = {name: rng.standard_normal(shape, dtype=np.float32) * 0.03
                   for name, (shape, _) in schema.items()}
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    rng = torch.Generator().manual_seed(271)
    hidden = torch.randn(rows, 768, generator=rng) * 0.4
    view("hidden")[:] = hidden.numpy()
    view("expert_slots", np.int32)[:] = np.arange(32)
    assert run(arena, len(arena)) == 0

    prefix = f"{EXPERT}.0.mlp."
    def tensor(name):
        return torch.from_numpy(weights[prefix + name].copy())

    from torch.nn import functional as F
    unbiased = F.linear(hidden, tensor("gate.weight")).sigmoid()
    selected = (unbiased + tensor("e_score_correction_bias")).topk(4, dim=-1).indices
    routes = unbiased.gather(-1, selected)
    routes = routes / (routes.sum(-1, keepdim=True) + 1e-20) * 4
    np.testing.assert_array_equal(view("indices", np.int32), selected.numpy())
    gate, up, down = (tensor(f"experts.{kind}_proj") for kind in ("gate", "up", "down"))
    reference = torch.zeros_like(hidden)
    for row in range(rows):
        for route in selected[row].argsort():
            expert = selected[row, route]
            x = hidden[row]
            output = F.linear(F.silu(F.linear(x, gate[expert])) * F.linear(x, up[expert]), down[expert])
            reference[row] += output * routes[row, route]
    shared = F.silu(F.linear(hidden, tensor("shared_expert.gate_proj.weight"))) * F.linear(
        hidden, tensor("shared_expert.up_proj.weight"))
    expected = reference + F.linear(shared, tensor("shared_expert.down_proj.weight"))
    actual = view("output").copy()
    print("routed max absolute error", np.max(np.abs(view("mixture") - reference.numpy())))
    print("complete MLP max absolute error", np.max(np.abs(actual - expected.numpy())))
    np.testing.assert_allclose(view("mixture"), reference.numpy(), rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(actual, expected.numpy(), rtol=3e-5, atol=3e-6)
    view("expert_slots", np.int32)[:] = -1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), actual)
    view("expert_slots", np.int32)[:] = np.arange(32)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), actual)
