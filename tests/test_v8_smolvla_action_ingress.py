"""Compare SmolVLA action conditioning in generated C and PyTorch."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_smolvla_action_ingress_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def load_released_weights(artifact, names):
    safe_open = pytest.importorskip("safetensors").safe_open
    with Path(artifact).open("rb") as path:
        assert hashlib.file_digest(path, "sha256").hexdigest() == (
            "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb")
    with safe_open(artifact, framework="pt", device="cpu") as shard:
        return {name: shard.get_tensor(name) for name in names}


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
    geometry = (50, 32, 720)
    _, _, schema = build_circuit(*geometry)
    weights = load_released_weights(artifact, (name for name in schema if name != "time.frequencies"))
    print(check_ingress(tmp_path, torch, geometry, weights), flush=True)


@pytest.mark.parametrize("released", [False, True])
def test_generated_smolvla_action_readout(tmp_path, released):
    from version.v8.scripts.build_smolvla_action_readout_v8 import build_circuit as readout

    artifact = os.environ.get("CK_SMOLVLA_BASE_WEIGHTS")
    if released and not artifact:
        pytest.skip("pinned SmolVLA base checkpoint is required")
    torch = pytest.importorskip("torch")
    rows, action_width, hidden = (50, 32, 720) if released else (5, 7, 12)
    graph, config, schema = readout(rows, action_width, hidden)
    generator = torch.Generator().manual_seed(220)
    if released:
        weights = load_released_weights(artifact, schema)
    else:
        weights = {name: torch.randn(shape, generator=generator) * 0.1 for name, (shape, _) in schema.items()}
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: value.numpy() for name, value in weights.items()}, schema,
        source_config=config,
    )
    current = torch.randn(rows, action_width, generator=generator) * 0.3
    native = current.numpy().copy()
    max_error = 0.0
    view("dt")[:] = -0.1
    for _ in range(10):
        suffix = torch.randn(rows, hidden, generator=generator).bfloat16().float()
        velocity = torch.nn.functional.linear(suffix, weights["model.action_out_proj.weight"],
                                               weights["model.action_out_proj.bias"])
        view("normalized_suffix")[:] = suffix.numpy()
        view("current_action")[:] = native
        assert run(arena, len(arena)) == 0
        current = current + (-0.1 * velocity)
        np.testing.assert_allclose(view("velocity"), velocity.numpy(), atol=2e-5, rtol=2e-5)
        native = view("next_action").copy()
        max_error = max(max_error, float(np.abs(native - current.numpy()).max()))
        np.testing.assert_allclose(native, current.numpy(), atol=2e-5, rtol=2e-5)
    print(f"SmolVLA prepared readout trajectory {released=}, {max_error=}", flush=True)
    baseline = view("next_action").copy()
    view("dt")[:] = np.inf
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("next_action"), baseline)
    view("dt")[:] = -0.1
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("next_action"), baseline)


@pytest.mark.parametrize("released", [False, True])
def test_generated_smolvla_cross_attention(tmp_path, released):
    from version.v8.scripts.build_smolvla_cross_attention_v8 import build_circuit as cross_attention

    artifact = os.environ.get("CK_SMOLVLA_BASE_WEIGHTS")
    if released and not artifact:
        pytest.skip("pinned SmolVLA base checkpoint is required")
    torch = pytest.importorskip("torch")
    rows, memory, heads, kv_heads, dim = (50, 64, 15, 5, 64) if released else (5, 7, 4, 2, 6)
    graph, config, schema = cross_attention(rows, memory, heads, kv_heads, dim)
    generator = torch.Generator().manual_seed(684)

    def values(shape):
        return (torch.randn(shape, generator=generator) * 0.2).bfloat16().float()

    if released:
        weights = load_released_weights(artifact, schema)
    else:
        weights = {name: values(shape) for name, (shape, _) in schema.items()}

    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {name: value.numpy() for name, value in weights.items()}, schema,
        source_config=config,
    )
    q = values((rows, heads * dim))
    cache = {name: values((memory, kv_heads * dim)) for name in ("key", "value")}
    for name, tensor in cache.items():
        view(f"prefix_{name}")[:] = tensor.numpy()
    view("query")[:] = q.numpy()
    mask = torch.zeros(rows, memory, dtype=torch.bool)
    mask[:, :2] = True
    mask[:, 4:memory-1] = True
    ranges = view("ranges", np.int32)
    ranges[:] = [0, 2, 4, memory - 1]
    assert run(arena, len(arena)) == 0

    expected = []
    for port in ("key", "value"):
        weight = weights[f"model.vlm_with_expert.lm_expert.layers.1.self_attn.{port[0]}_proj.weight"]
        projected = torch.nn.functional.linear(cache[port], weight)
        np.testing.assert_allclose(view(port), projected.numpy(), atol=3e-5, rtol=2e-5)
        expected.append(projected.reshape(memory, kv_heads, dim).repeat_interleave(heads // kv_heads, dim=1)
                        .transpose(0, 1))
    k, v = expected
    scores = q.reshape(rows, heads, dim).transpose(0, 1) @ k.transpose(1, 2)
    scores = (scores * dim ** -0.5).masked_fill(~mask, torch.finfo(scores.dtype).min)
    context = (scores.softmax(-1) @ v).transpose(0, 1).reshape(rows, heads * dim)
    np.testing.assert_allclose(view("context"), context.numpy(), atol=3e-5, rtol=2e-5)
    print(f"SmolVLA cross-attention {released=}, max_error={np.abs(view('context')-context.numpy()).max()}", flush=True)
    prior = view("context").copy()
    ranges[0] = [0, 4, 3, memory]
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("context"), prior)
    ranges[0] = [0, 2, 4, memory - 1]
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("context"), prior)
