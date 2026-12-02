"""Compare SmolVLA action conditioning in generated C and PyTorch."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_smolvla_action_ingress_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def check_ingress(tmp_path, torch, geometry, weights):
    from torch.nn import functional as F

    rows, action_width, hidden = geometry
    graph, config, schema = build_circuit(*geometry)
    periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0.0, 1.0, hidden // 2, dtype=torch.float64)
    frequencies = (1.0 / periods) * (2.0 * np.pi)
    raw = {name: value.numpy() for name, value in weights.items()}
    raw["time.frequencies"] = frequencies.float().numpy()
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, raw, schema, source_config=config)
    actions = torch.randn((rows, action_width), generator=torch.Generator().manual_seed(341)) * 0.3
    view("actions")[:] = actions.numpy()

    def project(x, name):
        prefix = f"model.{name}"
        return F.linear(x, weights[prefix + ".weight"], weights[prefix + ".bias"])

    errors = {}
    for time in (1., .9, .5, .1, 0.):
        view("timestep")[:] = time
        assert run(arena, len(arena)) == 0
        phase = torch.tensor(time, dtype=torch.float32) * frequencies
        embedded = torch.cat((phase.sin(), phase.cos())).float().reshape(1, hidden)
        action = project(actions, "action_in_proj")
        merged = torch.cat((action, embedded.expand(rows, -1)), dim=-1)
        intermediate = project(merged, "action_time_mlp_in")
        activated = F.silu(intermediate)
        output = project(activated, "action_time_mlp_out")
        errors[time] = float(np.abs(view("suffix") - output.numpy()).max())
        np.testing.assert_allclose(view("action_rows"), action.numpy(), atol=3e-5, rtol=2e-5)
        np.testing.assert_allclose(view("time_features"), embedded.numpy(), atol=1.4e-4, rtol=0)
        for name, ref in (("mlp_in", intermediate), ("activated", activated), ("suffix", output)):
            np.testing.assert_allclose(view(name), ref.numpy(), atol=3e-4, rtol=2e-4)
    baseline = view("suffix").copy()
    view("timestep")[:] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("suffix"), baseline)
    view("timestep")[:] = 0.0
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("suffix"), baseline)
    return errors


def test_generated_smolvla_action_ingress(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = (5, 7, 12)
    _, _, schema = build_circuit(*geometry)
    rng = torch.Generator().manual_seed(741)
    weights = {n: torch.randn(shape, generator=rng) * 0.1 for n, (shape, _) in schema.items()
               if n != "time.frequencies"}
    check_ingress(tmp_path, torch, geometry, weights)


def test_released_smolvla_action_ingress(tmp_path):
    artifact = os.environ.get("CK_SMOLVLA_BASE_WEIGHTS")
    if not artifact:
        pytest.skip("pinned SmolVLA base checkpoint is required")
    torch = pytest.importorskip("torch")
    safe_open = pytest.importorskip("safetensors").safe_open
    with Path(artifact).open("rb") as path:
        assert hashlib.file_digest(path, "sha256").hexdigest() == (
            "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb")
    geometry = (50, 32, 720)
    _, _, schema = build_circuit(*geometry)
    with safe_open(artifact, framework="pt", device="cpu") as shard:
        weights = {n: shard.get_tensor(n) for n in schema if n != "time.frequencies"}
    print(check_ingress(tmp_path, torch, geometry, weights), flush=True)
