"""Compare generated SmolVLA denoising from fixed prefix K/V and noise."""

import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_smolvla_action_ingress import load_released_weights
from version.v8.scripts.build_smolvla_action_expert_v8 import EXPERT, build_circuit
from version.v8.scripts.build_smolvla_visual_policy_v8 import (
    ACTION_AFFINE, MODEL, build_circuit as build_visual, pack_action_unnormalizer,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def reference(torch, weights, geometry, cache, positions, noise, times, dt, visible):
    from torch.nn import functional as F

    heads, kv_heads, dim = (geometry[k] for k in ("heads", "kv_heads", "dim"))

    def project(x, name):
        return F.linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(x, name):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weights[name + ".weight"]

    scale = 10_000 ** ((2.0 / dim) * torch.arange(dim // 2, dtype=torch.float32))

    def rotate(x, indices, nheads):
        phase = (indices[:, None] / scale)[:, None, :]
        left, right = x.reshape(-1, nheads, dim).chunk(2, dim=-1)
        return torch.cat((left * phase.cos() - right * phase.sin(),
                          right * phase.cos() + left * phase.sin()), dim=-1)

    x = noise
    for t in times:
        phase = t * weights["time.frequencies"]
        action = project(x, "model.action_in_proj")
        time = torch.cat((phase.sin(), phase.cos())).expand(len(x), -1)
        h = project(F.silu(project(torch.cat((action, time), dim=-1), "model.action_time_mlp_in")),
                    "model.action_time_mlp_out")
        for layer, (key, value) in enumerate(cache):
            namespace = f"{EXPERT}.layers.{layer}"
            att = namespace + ".self_attn."
            y = norm(h, namespace + ".input_layernorm")
            query = project(y, att + "q_proj")
            if layer % 2:
                query = rotate(query, positions - positions[0], heads)
                key = project(key[:visible], att + "k_proj").reshape(-1, kv_heads, dim)
                value = project(value[:visible], att + "v_proj").reshape(-1, kv_heads, dim)
            else:
                query = rotate(query, positions, heads)
                k = rotate(project(y, att + "k_proj"), positions, kv_heads)
                v = project(y, att + "v_proj").reshape(-1, kv_heads, dim)
                key = torch.cat((key[:visible].reshape(-1, kv_heads, dim), k))
                value = torch.cat((value[:visible].reshape(-1, kv_heads, dim), v))
            query = query.transpose(0, 1)
            key = key.transpose(0, 1).repeat_interleave(heads // kv_heads, dim=0)
            value = value.transpose(0, 1).repeat_interleave(heads // kv_heads, dim=0)
            logits = query @ key.transpose(-2, -1) * dim**-0.5
            if not layer % 2:
                index = torch.arange(len(x))
                logits[:, :, visible:] = logits[:, :, visible:].masked_fill(index[None, :] > index[:, None],
                                                                             -torch.inf)
            probs = logits.softmax(-1)
            h = h + project((probs @ value).transpose(0, 1).reshape(len(x), -1), att + "o_proj")
            y = norm(h, namespace + ".post_attention_layernorm")
            gate = F.silu(project(y, namespace + ".mlp.gate_proj"))
            h = h + project(gate * project(y, namespace + ".mlp.up_proj"), namespace + ".mlp.down_proj")
        velocity = project(norm(h, EXPERT + ".norm"), "model.action_out_proj")
        x = x + velocity * dt
    return x


@pytest.mark.parametrize("fixture", ["synthetic", "released", "recorded", "connected", "visual"])
def test_generated_smolvla_action_expert(tmp_path, fixture):
    torch = pytest.importorskip("torch")
    released = fixture != "synthetic"
    if released and not os.environ.get("CK_SMOLVLA_BASE_WEIGHTS"):
        pytest.skip("pinned SmolVLA weights are required")
    visual = fixture == "visual"
    connected = visual or fixture == "connected"
    capture = os.environ.get({
        "visual": "CK_SMOLVLA_VISUAL_CAPTURE", "connected": "CK_SMOLVLA_EMBEDDING_CAPTURE",
        "recorded": "CK_SMOLVLA_PREFIX_CAPTURE",
    }.get(fixture, "CK_SMOLVLA_PREFIX_CAPTURE"))
    if fixture in ("recorded", "connected", "visual") and not capture:
        pytest.skip("recorded publisher prefix capture is required")
    geometry = dict(rows=50, action_width=32, width=720, heads=15, kv_heads=5,
                    dim=64, inner=2048, depth=16, steps=10) if released else dict(
        rows=5, action_width=4, width=18, heads=4, kv_heads=2, dim=6, inner=27, depth=4, steps=3)
    memory, visible = (24, 21) if released else (8, 6)
    recorded = None
    if fixture in ("recorded", "connected", "visual"):
        expected_hash = {
            "visual": "c1669f1294229cd312a3563f2fd14f7baa96966af7700748dd3133737bcbb0e1",
            "connected": "c1ba17df220c07a0492eeb9e6248785005730ff6f2b25762274daced181388c9",
            "recorded": "4c231f17da239983748d5f340ebe87224a0321528f114242077a590f672b9038",
        }[fixture]
        with Path(capture).open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected_hash
        with np.load(capture, allow_pickle=False) as packet:
            recorded = {key: packet[key] for key in packet.files}
        mask = recorded["mask"]
        memory, visible = len(mask), int(mask.sum())
    action_stats = None
    if visual and os.environ.get("CK_SMOLVLA_ACTION_STATS"):
        from safetensors.numpy import load_file

        path = Path(os.environ["CK_SMOLVLA_ACTION_STATS"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == (
            "490ab239d96e263687c0b2e386a0afbc235a2eceb9857c36ed32f2f162a3e7c8"
        )
        stats = load_file(path)
        action_stats = tuple(stats[f"so100.buffer.action.{key}"] for key in ("mean", "std"))
    graph, config, schema = (build_visual(action_channels=6 if action_stats is not None else None) if visual else
                             build_circuit(memory, prefix_width=960 if connected else None, **geometry))
    rng = torch.Generator().manual_seed(271)
    if released:
        weights = {name: w.float() for name, w in load_released_weights(
            os.environ["CK_SMOLVLA_BASE_WEIGHTS"], schema.keys() - {"time.frequencies", ACTION_AFFINE + ".weight", ACTION_AFFINE + ".bias"}).items()}
    else:
        weights = {name: torch.randn(shape, generator=rng) * 0.12 for name, (shape, _) in schema.items()}
        for name, value in weights.items():
            if name.endswith(("layernorm.weight", ".norm.weight")):
                value.add_(1)
    if visual:
        patch = MODEL + ".vision_model.embeddings.patch_embedding.weight"
        weights[patch] = weights[patch].permute(0, 2, 3, 1).reshape(768, -1)
    if action_stats is not None:
        weights.update({name: torch.from_numpy(array) for name, array in pack_action_unnormalizer(*action_stats).items()})
    periods = 0.004 * (4.0 / 0.004) ** torch.linspace(0.0, 1.0, geometry["width"] // 2)
    weights["time.frequencies"] = 2 * torch.pi / periods
    rows, dim, kv_heads, steps = (geometry[k] for k in ("rows", "dim", "kv_heads", "steps"))
    cache = [(torch.randn(memory, kv_heads * dim, generator=rng) * 0.4,
              torch.randn(memory, kv_heads * dim, generator=rng) * 0.4) for _ in range(geometry["depth"])]
    noise = torch.randn(rows, geometry["action_width"], generator=rng)
    if recorded is not None:
        cache = [tuple(torch.from_numpy(recorded[f"prefix_{layer}.{kind}"]) for kind in ("key", "value"))
                 for layer in range(geometry["depth"])]
        noise = torch.from_numpy(recorded["noise"])
    positions = torch.arange(rows) + visible
    times = [1 - i / steps for i in range(steps)]
    dt = -1 / steps
    output = f"step_{steps - 1}.next_action"
    retain = [output]
    if action_stats is not None:
        retain.append("action_output")
    if visual:
        retain.append("prefix_embedding")
    if connected:
        retain.extend(f"prefix_{layer}.{kind}" for layer in range(geometry["depth"]) for kind in ("key", "value"))
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {k: v.contiguous().numpy() for k, v in weights.items()}, schema,
        source_config=config, preserve_activations=retain,
    )
    if connected:
        if visual:
            for camera in ("camera_0.pixels", "camera_1.pixels"):
                view(camera)[:] = recorded[camera]
            view("vision.position_ids", np.int32)[:] = np.arange(1024)
            view("language_ids", np.int32)[:] = recorded["token_ids"]
            view("state")[:] = recorded["state"]
            view("embedding_gain")[:] = 960 ** 0.5
        else:
            view("prefix_embedding")[:] = recorded["embedding"]
        # Masked query rows are never read by visible rows. Give them one key
        # so checked attention can execute them without an empty softmax.
        ranges = view("prefix_ranges", np.int32)
        for row, allowed in enumerate(recorded["attention_mask"]):
            starts = np.flatnonzero(allowed & ~np.r_[False, allowed[:-1]])
            ends = np.flatnonzero(allowed & ~np.r_[allowed[1:], False]) + 1
            if len(starts) == 0:
                assert not mask[row]
                ranges[row] = [0, 1, 1, 1]
            elif len(starts) == 1:
                ranges[row] = [starts[0], ends[0], ends[0], ends[0]]
            else:
                assert len(starts) == len(ends) == 2
                ranges[row] = [starts[0], ends[0], starts[1], ends[1]]
    else:
        for layer, (key, value) in enumerate(cache):
            view(f"prefix_{layer}.key")[:] = key.numpy()
            view(f"prefix_{layer}.value")[:] = value.numpy()
    scale = 10_000 ** ((2.0 / dim) * torch.arange(dim // 2, dtype=torch.float32))
    rotary = {"local": positions - positions[0], "absolute": positions}
    if connected:
        rotary["prefix"] = torch.from_numpy(recorded["position_ids"])
    for name, indices in rotary.items():
        phase = indices[:, None] / scale
        view(name + "_cos")[:] = phase.cos().numpy()
        view(name + "_sin")[:] = phase.sin().numpy()
    for step, timestep in enumerate(times):
        view(f"step_{step}.timestep")[:] = timestep
    view("dt")[:] = dt
    view("noise")[:] = noise.numpy()
    cross_ranges = [0, visible, visible, visible]
    self_ranges = [0, visible, memory, memory + rows]
    if recorded is not None:
        starts = np.flatnonzero(mask & ~np.r_[False, mask[:-1]])
        ends = np.flatnonzero(mask & ~np.r_[mask[1:], False]) + 1
        assert len(starts) == len(ends) == 2 and ends[-1] == memory
        cross_ranges = [starts[0], ends[0], starts[1], memory]
        self_ranges = [starts[0], ends[0], starts[1], memory + rows]
    view("self_ranges", np.int32)[:] = self_ranges
    view("self_ranges", np.int32)[:, 3] = memory + 1 + np.arange(rows)
    view("cross_ranges", np.int32)[:] = cross_ranges
    start = perf_counter()
    assert run(arena, len(arena)) == 0
    native_time = perf_counter() - start
    result = view(output).copy()
    start = perf_counter()
    expected = (reference(torch, weights, geometry, cache, positions, noise, times, dt, visible).numpy()
                if recorded is None else recorded["expected"])
    oracle_time = perf_counter() - start
    print({"fixture": fixture, "native_seconds": native_time,
           "torch_seconds": oracle_time if recorded is None else None,
           "max_abs": float(np.abs(result - expected).max())})
    np.testing.assert_allclose(result, expected, atol=3e-4, rtol=3e-4)
    if action_stats is not None:
        mean, std = (torch.from_numpy(row) for row in action_stats)
        oracle = (torch.from_numpy(expected[:, :6]) * std + mean).numpy()
        actual = view("action_output")
        assert actual.shape == (50, 6)
        print({"denormalized_max_abs": float(np.abs(actual - oracle).max())})
        np.testing.assert_allclose(actual, oracle, atol=1e-4, rtol=1e-6)
    if visual:
        # Check image features in the connector's units before the prefix gain.
        gain = 960 ** 0.5
        actual_prefix, reference_prefix = view("prefix_embedding"), recorded["embedding"]
        np.testing.assert_allclose(actual_prefix[:128] / gain, reference_prefix[:128] / gain, atol=5e-5, rtol=3e-4)
        np.testing.assert_allclose(actual_prefix[128:], reference_prefix[128:], atol=1e-4, rtol=3e-4)
    if not released:
        view("cross_ranges", np.int32)[0] = [0, memory + 1, memory + 1, memory + 1]
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view(output), result)
        view("cross_ranges", np.int32)[0] = [0, visible, visible, visible]
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view(output), result)
    for layer, (key, value) in enumerate(cache):
        for kind, expected_cache in (("key", key.numpy()), ("value", value.numpy())):
            actual = view(f"prefix_{layer}.{kind}")
            if connected:
                np.testing.assert_allclose(actual[mask], expected_cache[mask], atol=2e-4, rtol=2e-4)
            else:
                np.testing.assert_array_equal(actual, expected_cache)


def test_pack_action_unnormalizer():
    weights = pack_action_unnormalizer([1, -4], [3, 0.5], model_width=3)
    np.testing.assert_array_equal(weights[ACTION_AFFINE + ".weight"], [[3, 0, 0], [0, 0.5, 0]])
    np.testing.assert_array_equal(weights[ACTION_AFFINE + ".bias"], [1, -4])
    for mean, std in (([0], [0, 1]), ([0], [-1]), ([float("nan")], [1])):
        with pytest.raises(ValueError):
            pack_action_unnormalizer(mean, std)
