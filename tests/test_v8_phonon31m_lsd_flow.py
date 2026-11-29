"""Replay nonzero Phonon flow inputs against an independent PyTorch graph."""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_phonon31m_seanet_waveform import reference as torch_codec
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_lsd_flow import build_flow, build_flow_to_pcm
from version.v8.tts.run_phonon31m_codec import load_codec_weights
from version.v8.tts.run_phonon31m_lsd_flow import render_latent, render_waveform


def torch_flow(torch, weights, condition, noise, layers):
    import torch.nn.functional as F

    def linear(value, stem):
        return F.linear(value, weights[stem + ".weight"], weights[stem + ".bias"])

    def time(index, value):
        stem = f"time_embed.{index}"
        phase = value * weights[stem + ".freqs"]
        waves = torch.cat((phase.cos(), phase.sin()), dim=-1)
        hidden = linear(F.silu(linear(waves, stem + ".mlp.0")), stem + ".mlp.2")
        rms = (hidden.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        return hidden * rms * weights[stem + ".mlp.3.alpha"]

    ctx = F.silu(linear(condition, "cond_embed") + (time(0, 0.0) + time(1, 1.0)) / 2)
    hidden = linear(noise, "input_proj")
    shape = (hidden.shape[-1],)
    for i in range(layers):
        stem = f"res_blocks.{i}"
        shift, scale, gate = linear(ctx, stem + ".adaLN_modulation.1").chunk(3, dim=-1)
        normalized = F.layer_norm(hidden, shape, weights[stem + ".in_ln.weight"],
                                  weights[stem + ".in_ln.bias"], eps=1e-6)
        branch = linear(F.silu(linear(normalized * (1 + scale) + shift, stem + ".mlp.0")), stem + ".mlp.2")
        hidden = hidden + branch * gate
    shift, scale = linear(ctx, "final_layer.adaLN_modulation.1").chunk(2, dim=-1)
    return noise + linear(F.layer_norm(hidden, shape, eps=1e-6) * (1 + scale) + shift, "final_layer.linear")


def test_nonzero_synthetic_checked_flow(tmp_path):
    torch = pytest.importorskip("torch")
    geometry = dict(width=12, condition_width=7, latent_width=5, frequency_width=4, layers=2)
    rows = 3
    graph, config, schema = build_flow(rows, **geometry)
    rng = np.random.default_rng(19)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(0.24)
               for name, (shape, _) in schema.items()}
    weights["constant.final_norm.weight"].fill(1)
    weights["constant.final_norm.bias"].fill(0)
    direct = {name: torch.from_numpy(value.copy()) for name, value in weights.items()}
    for i in (0, 1):
        name = f"time_embed.{i}.mlp.0.weight"
        a, b = direct[name].chunk(2, dim=1)
        direct[name] = torch.cat((b, a), dim=1)
    for stem in ("res_blocks.0", "res_blocks.1", "final_layer"):
        parts = ("shift", "scale") if stem == "final_layer" else ("shift", "scale", "gate")
        for field in ("weight", "bias"):
            direct[f"{stem}.adaLN_modulation.1.{field}"] = torch.cat(
                [direct[f"{stem}.{part}.{field}"] for part in parts], dim=0)
    run, arena, view, _ = compile_checked_weight_graph(tmp_path, graph, weights, schema, source_config=config)
    view("noise")[:] = rng.standard_normal((rows, geometry["latent_width"]), dtype=np.float32)
    view("condition")[:] = rng.standard_normal((rows, geometry["condition_width"]), dtype=np.float32)
    view("start").fill(0)
    view("end").fill(1)
    want = torch_flow(torch, direct, torch.from_numpy(view("condition").copy()),
                      torch.from_numpy(view("noise").copy()), geometry["layers"])
    assert run(arena, len(arena)) == 0
    np.testing.assert_allclose(view("output"), want.numpy(), atol=1e-6, rtol=1e-6)
    initial = view("output").copy()
    old = view("condition")[-1, -1].item()
    view("condition")[-1, -1] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("output"), initial)
    view("condition")[-1, -1] = old
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("output"), initial)


def test_released_flow(tmp_path):
    checkpoint = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not checkpoint:
        pytest.skip("pinned Phonon checkpoint unavailable")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    prefix = "flow_lm.flow_net."
    with safe_open(Path(checkpoint) / "model.safetensors", framework="pt") as asset:
        weights = {name.removeprefix(prefix): asset.get_tensor(name).float()
                   for name in asset.keys() if name.startswith(prefix)}
    rng = np.random.default_rng(328)
    condition = rng.standard_normal((2, 512), dtype=np.float32) * 0.5
    noise = rng.standard_normal((2, 32), dtype=np.float32)
    actual = render_latent(Path(checkpoint), tmp_path, condition, noise)
    want = torch_flow(torch, weights, torch.from_numpy(condition), torch.from_numpy(noise), 6).numpy()
    print(f"released one-step latent max abs {np.max(np.abs(actual - want)):.9g}")
    np.testing.assert_allclose(actual, want, atol=5e-6, rtol=2e-6)
    stitched = tmp_path / "stitched"
    stitched.mkdir()
    pcm = render_waveform(Path(checkpoint), stitched, condition, noise)
    _, config, _, codec_schema = build_flow_to_pcm(len(noise))
    codec, mean = load_codec_weights(Path(checkpoint), codec_schema)
    denormalized = torch.from_numpy(want) * torch.from_numpy(codec["latent_std"]) + torch.from_numpy(mean)
    projected = denormalized @ torch.from_numpy(codec["mimi_output_projection.weight"]).T
    rows, dim = config["context_length"], config["head_dim"]
    phase = torch.arange(rows, dtype=torch.float32)[:, None] * 10000.0 ** (
        -torch.arange(0, dim, 2, dtype=torch.float32) / dim
    )
    want_pcm = torch_codec(
        torch, torch.nn.functional.pad(projected.T, (1, 0)).contiguous(), codec,
        stride=16, heads=8, rates=(6, 5, 4), cos=phase.cos(), sin=phase.sin(),
    ).reshape(-1)
    assert pcm.shape == want_pcm.shape == (3840,)
    print(f"stitched waveform max abs {np.max(np.abs(pcm - want_pcm)):.9g}")
    np.testing.assert_allclose(pcm, want_pcm, atol=8e-6, rtol=2e-6)
