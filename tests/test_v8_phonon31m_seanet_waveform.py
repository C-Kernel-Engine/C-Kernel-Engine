"""Verify a fresh generated Phonon latent-to-PCM request."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_phonon31m_mimi_transformer import torch_transformer
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_seanet_waveform import build_circuit, build_from_latents


def reference(torch, values, weights, *, stride, heads, rates, cos, sin, window=None):
    import torch.nn.functional as F

    width = values.shape[0]
    kernel = torch.from_numpy(weights["upsample.weight"])
    values = F.conv_transpose1d(values[None], kernel, stride=stride, groups=width)[0, :, stride:-stride]
    rows = values.shape[-1]
    indices = torch.arange(rows)
    distance = indices[:, None] - indices
    allowed = (distance >= 0) & (distance < (window or rows))
    layers = torch_transformer(torch, values.T.contiguous(), weights, heads, cos, sin, allowed)
    values = torch.from_numpy(layers[-1].T.copy())[None]

    def weights_for(stem):
        name = "mimi.decoder.model." + stem
        return [torch.from_numpy(weights[name + suffix]) for suffix in (".weight", ".bias")]

    def conv(x, stem):
        weight, bias = weights_for(stem)
        return F.conv1d(F.pad(x, (weight.shape[-1] - 1, 0)), weight, bias)

    values = conv(values, "0.conv")
    for layer, rate in enumerate(rates):
        weight, bias = weights_for(f"{2 + 3 * layer}.convtr")
        values = F.conv_transpose1d(F.elu(values), weight, bias, stride=rate)[..., :-rate]
        stem = f"{3 + 3 * layer}.block."
        residual = conv(F.elu(values), stem + "1.conv")
        values = values + conv(F.elu(residual), stem + "3.conv")
    return conv(F.elu(values), f"{2 + 3 * len(rates)}.conv")[0].numpy()


def check(torch, tmp_path, graph, config, declarations, weights, source, mean, *, stride, rates, avx2_conv=False):
    frames = source.shape[0] if mean is not None else source.shape[1] - 1
    rows, dim = frames * stride, config["head_dim"]
    phase = torch.arange(rows, dtype=torch.float32)[:, None] * (
        10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    cos, sin = phase.cos(), phase.sin()
    ends = np.arange(1, rows + 1, dtype=np.int32)
    ranges = np.column_stack((np.zeros(rows, np.int32), ends, ends, ends))
    if mean is None:
        projected = source
    else:
        denormalized = source * torch.from_numpy(weights["latent_std"]) + mean
        projected = (denormalized @ torch.from_numpy(weights["mimi_output_projection.weight"]).T).T
        projected = torch.nn.functional.pad(projected, (1, 0)).contiguous()
    expected = reference(torch, projected, weights, stride=stride, heads=config["num_heads"], rates=rates,
                         cos=cos, sin=sin)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, declarations, source_config=config,
    )
    ingress = view("chunk_with_history" if mean is None else "latents")
    ingress[:] = source.numpy()
    if mean is not None:
        view("latent_mean")[:] = mean.numpy()
    view("cosine")[:] = cos.numpy()
    view("sine")[:] = sin.numpy()
    view("ranges", np.int32)[:] = ranges
    pcm = view("pcm")
    pcm.fill(np.float32(-77))
    status = run(arena, len(arena))
    if avx2_conv and status == -5:
        np.testing.assert_array_equal(pcm, -77)
        pytest.skip("AVX2/FMA unavailable; generated codec preserved the output")
    assert status == 0
    assert pcm.shape == expected.shape == (1, graph["contract"]["runtime_invariants"]["pcm_samples"])
    error = np.abs(pcm - expected)
    print(f"{pcm.size} samples, maximum error {error.max():.8g}, RMSE {np.sqrt(np.mean(error ** 2)):.8g}")
    np.testing.assert_allclose(pcm, expected, atol=2e-4, rtol=8e-6)
    original = pcm.copy()
    ingress[0, 0] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(pcm, original)
    ingress[:] = source.numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(pcm, original)
    return original


def test_synthetic_seanet(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rates, stride = (3, 2), 3
    graph, config, tensors = build_circuit(2, width=16, heads=4, inner=22, filters=4, rates=rates, stride=stride)
    rng = np.random.default_rng(712)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(0.15)
               for name, (shape, _) in tensors.items()}
    weights["upsample.zero_bias"].fill(0)
    values = torch.randn((16, 3), generator=torch.Generator().manual_seed(63))
    check(torch, tmp_path, graph, config, tensors, weights, values, None, stride=stride, rates=rates)


def test_generated_seanet_avx2_matches_scalar(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    geometry = dict(width=16, heads=4, inner=22, filters=4, rates=(3, 2), stride=4)
    scalar, config, tensors = build_circuit(3, **geometry)
    accelerated, fast_config, fast_tensors = build_circuit(3, **geometry, avx2_conv=True)
    assert fast_tensors == tensors
    rng = np.random.default_rng(812)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(.15)
               for name, (shape, _) in tensors.items()}
    weights["upsample.zero_bias"].fill(0)
    values = torch.randn((16, 4), generator=torch.Generator().manual_seed(34))
    scalar_dir, fast_dir = tmp_path / "scalar", tmp_path / "avx2"
    scalar_dir.mkdir()
    fast_dir.mkdir()
    arguments = dict(stride=geometry["stride"], rates=geometry["rates"])
    expected = check(torch, scalar_dir, scalar, config, tensors, weights, values, None, **arguments)
    actual = check(torch, fast_dir, accelerated, fast_config, tensors, weights, values, None,
                   avx2_conv=True, **arguments)
    np.testing.assert_array_equal(actual, expected)


def test_released_latent_to_pcm(tmp_path):
    location = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not location:
        pytest.skip("set CK_PHONON31M_CHECKPOINT to the pinned Phonon checkpoint")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    torch.set_num_threads(1)
    asset = Path(location) / "model.safetensors"
    with asset.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == (
            "8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607"
        )
    graph, config, tensors = build_from_latents(2)
    weights = {}
    with safe_open(asset, framework="pt", device="cpu") as source:
        mean = source.get_tensor("flow_lm.emb_mean").float()
        for name in tensors:
            prefix, _, tail = name.rpartition("self_attn.")
            part = tail.removesuffix(".weight")
            if name == "upsample.weight":
                value = source.get_tensor("mimi.upsample.convtr.convtr.weight")
            elif name == "upsample.zero_bias":
                value = torch.zeros(512)
            elif name == "latent_std":
                value = source.get_tensor("flow_lm.emb_std").float()
            elif name == "mimi_output_projection.weight":
                value = source.get_tensor("mimi.quantizer.output_proj.weight")[:, :, 0]
            elif part in ("q", "k", "v"):
                fused = source.get_tensor(prefix + "self_attn.in_proj.weight")
                value = fused.chunk(3)[("q", "k", "v").index(part)]
            else:
                value = source.get_tensor(name)
            weights[name] = value.contiguous().numpy()
    latents = torch.randn((2, 32), generator=torch.Generator().manual_seed(1049))
    check(torch, tmp_path, graph, config, tensors, weights, latents, mean, stride=16, rates=(6, 5, 4))
