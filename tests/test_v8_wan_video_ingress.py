"""Check generated Wan-style space-to-depth followed by causal 3D convolution."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_wan_video_ingress_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def run_case(folder, torch, frames, height, width, out_channels, parameters):
    from torch.nn import functional as F

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    graph, config, schema = build_circuit(frames, height, width, out_channels=out_channels)
    run, arena, view, _ = compile_checked_weight_graph(folder, graph,
        {name: bits(val) for name, val in parameters.items()}, schema, source_config=config)
    rng = torch.Generator().manual_seed(913)
    pixels = torch.randint(0, 256, (3, frames, height, width), generator=rng, dtype=torch.uint8)
    video = (pixels.float() / 127.5 - 1).bfloat16()
    view("video", np.uint16)[:] = bits(video)
    assert run(arena, len(arena)) == 0
    packed = video.reshape(3, frames, height // 2, 2, width // 2, 2).permute(0, 5, 3, 1, 2, 4)
    packed = packed.reshape(12, frames, height // 2, width // 2).contiguous()
    np.testing.assert_array_equal(view("packed", np.uint16), bits(packed))
    w, b = parameters["encoder.conv_in.weight"], parameters["encoder.conv_in.bias"]
    inputs = F.pad(packed[None], (1, 1, 1, 1, 2, 0))
    exact = F.conv3d(inputs.double(), w.double(), b.double())[0].float().bfloat16()
    np.testing.assert_array_equal(view("output", np.uint16), bits(exact))
    normal = F.conv3d(inputs, w, b)[0].float().numpy()
    max_error = float(np.abs(exact.float().numpy() - normal).max())
    np.testing.assert_allclose(exact.float().numpy(), normal, rtol=0.008, atol=0.001)
    output = view("output", np.uint16)
    original = output.copy()
    view("video", np.uint16)[:, -1] = bits(torch.full((3, height, width), 0.75).bfloat16())
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output[:, :-1], original[:, :-1])
    assert np.any(output[:, -1] != original[:, -1])
    last_valid = output.copy()
    view("video", np.uint16)[-1, -1, -1, -1] = 0x7FC1
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(output, last_valid)
    view("video", np.uint16)[:] = bits(video)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, original)
    return max_error


def test_generated_video_ingress_and_causality(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(77)
    _, _, schema = build_circuit(3, 6, 8, out_channels=7)
    parameters = {name: (torch.randn(shape, generator=rng) * 0.1).bfloat16()
                  for name, (shape, _) in schema.items()}
    run_case(tmp_path, torch, 3, 6, 8, 7, parameters)


def test_generated_convolution_parallel_tile_tail(tmp_path, monkeypatch):
    monkeypatch.setenv("CK_NUM_THREADS", "2")
    monkeypatch.setenv("CK_THREADPOOL_CAPACITY", "2")
    torch = pytest.importorskip("torch")
    # Nineteen output columns force both a complete tile and a tail.
    frames, height, width, channels = 3, 4, 38, 103
    rng = torch.Generator().manual_seed(81)
    _, _, schema = build_circuit(frames, height, width, out_channels=channels)
    weights = {name: (torch.randn(shape, generator=rng) * 0.08).bfloat16()
               for name, (shape, _) in schema.items()}
    run_case(tmp_path, torch, frames, height, width, channels, weights)


@pytest.fixture(scope="session")
def wan_vae_oracle():
    artifact = os.environ.get("CK_COSMOS_WAN_VAE")
    if not artifact:
        pytest.skip("pinned Cosmos DROID Wan VAE shard is required")
    import torch
    from safetensors import safe_open
    with Path(artifact).open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == (
            "230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da")
    return artifact, torch, safe_open


def test_release_wan_encoder_ingress(tmp_path, wan_vae_oracle):
    artifact, torch, safe_open = wan_vae_oracle
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        parameters = {name: weights.get_tensor(name)
                      for name in ("encoder.conv_in.weight", "encoder.conv_in.bias")}
    print(dict(bf16_pytorch_max_abs=run_case(tmp_path, torch, 5, 16, 24, 160, parameters)), flush=True)


def run_residual_case(folder, torch, parameters, channels, width=16):
    import time
    from torch.nn import functional as F

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    graph, config, schema = build_circuit(5, 8, width, out_channels=channels, residual_blocks=2, spatial_downsample=True)
    run, arena, view, _ = compile_checked_weight_graph(folder, graph,
        {name: bits(val) for name, val in parameters.items()}, schema, source_config=config)

    def native(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def convolution(x, name, *, exact=False):
        weights = parameters[f"{name}.weight"]
        bias = parameters[f"{name}.bias"]
        if exact:
            x, weights, bias = x.double(), weights.double(), bias.double()
        return F.conv3d(F.pad(x[None], (1, 1, 1, 1, 2, 0)), weights, bias)[0].float().bfloat16()

    generator = torch.Generator().manual_seed(802)
    video = (torch.rand(3, 5, 8, width, generator=generator) * 2 - 1).bfloat16()
    video = video.contiguous()
    view("video", np.uint16)[:] = bits(video)
    start = time.perf_counter()
    assert run(arena, len(arena)) == 0
    native_elapsed = time.perf_counter() - start
    packed = video.reshape(3, 5, 4, 2, width // 2, 2).permute(0, 5, 3, 1, 2, 4)
    packed = packed.reshape(12, 5, 4, width // 2)
    ref = convolution(packed, "encoder.conv_in")
    torch.testing.assert_close(native("stem"), ref, atol=0.001, rtol=0.008)
    ref_stem = ref
    source = "stem"
    for block in range(2):
        name = f"encoder.down_blocks.0.resnets.{block}"
        shortcut = native(source)
        ref_shortcut = ref
        for layer in (1, 2):
            gamma = parameters[f"{name}.norm{layer}.gamma"]
            conv = f"{name}.conv{layer}"
            x = native(source)
            norm = (x.double().square().sum(dim=0, keepdim=True).float().sqrt().clamp_min(1e-12))
            exact_norm = ((x.float() / norm).bfloat16() * (channels**0.5)) * gamma
            norm_name, silu_name, conv_name = (f"res{block}_{op}{layer}" for op in ("norm", "silu", "conv"))
            np.testing.assert_array_equal(bits(native(norm_name)), bits(exact_norm))
            # Compare the BF16 SiLU store with independently evaluated FP32 SiLU.
            torch.testing.assert_close(native(silu_name), F.silu(native(norm_name).float()).bfloat16(),
                                       atol=0.00005, rtol=0.008)
            np.testing.assert_array_equal(bits(native(conv_name)), bits(convolution(native(silu_name), conv, exact=True)))
            ref = convolution(F.silu(F.normalize(ref.float(), dim=0).bfloat16() * (channels**0.5) * gamma), conv)
            source = conv_name
        out = f"res{block}_out"
        np.testing.assert_array_equal(bits(native(out)), bits(native(source) + shortcut))
        ref = ref + ref_shortcut
        source = out
    name = "encoder.down_blocks.0.downsampler.resample.1"
    weight, bias = parameters[f"{name}.weight"], parameters[f"{name}.bias"]
    stage_error = float((native(source).float() - ref.float()).abs().max())
    torch.testing.assert_close(native(source), ref, atol=0.015, rtol=0.02)

    def downsample(x, *, exact=False):
        padded = F.pad(x.transpose(0, 1), (0, 1, 0, 1))
        if exact:
            result = F.conv2d(padded.double(), weight.double(), bias.double(), stride=2)
        else:
            result = F.conv2d(padded, weight, bias, stride=2)
        return result.transpose(0, 1).float().bfloat16()

    np.testing.assert_array_equal(bits(native("spatial")), bits(downsample(native(source), exact=True)))
    shifted = F.pad(native(source).transpose(0, 1).double(), (1, 0, 0, 1))
    wrong = F.conv2d(shifted, weight.double(), bias.double(), stride=2).transpose(0, 1).bfloat16()
    assert not torch.equal(native("spatial"), wrong)

    def block_mean(x):
        cells = x.reshape(channels, 5, 2, 2, width // 4, 2)
        return cells.permute(0, 3, 5, 1, 2, 4).reshape(channels, 4, 5, 2, width // 4).mean(dim=1)

    np.testing.assert_array_equal(bits(native("averaged")), bits(block_mean(native("stem"))))
    np.testing.assert_array_equal(bits(native("output")), bits(native("spatial") + native("averaged")))
    ref = downsample(ref) + block_mean(ref_stem)
    output = view("output", np.uint16)
    original = output.copy()
    error = float((native("output").float() - ref.float()).abs().max())
    torch.testing.assert_close(native("output"), ref, atol=0.015, rtol=0.02)
    view("video", np.uint16)[:, -1] = bits(torch.full((3, 8, width), -0.75).bfloat16())
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output[:, :-1], original[:, :-1])
    assert np.any(output[:, -1] != original[:, -1])
    last_valid = output.copy()
    view("video", np.uint16)[0, 0, 0, 0] = 0x7FC1
    assert run(arena, len(arena)) == -3
    np.testing.assert_array_equal(output, last_valid)
    view("video", np.uint16)[:] = bits(video)
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, original)
    return dict(residual_max_abs=stage_error, downsample_max_abs=error, generated_run_seconds=native_elapsed)


@pytest.mark.parametrize("channels,width", [(7, 16), (64, 136)])
def test_generated_video_residuals(tmp_path, monkeypatch, channels, width):
    monkeypatch.setenv("CK_NUM_THREADS", "2")
    monkeypatch.setenv("CK_THREADPOOL_CAPACITY", "2")
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(851)
    _, _, schema = build_circuit(5, 8, width, out_channels=channels, residual_blocks=2, spatial_downsample=True)
    scale = 0.08 if channels == 7 else 0.02
    parameters = {name: (torch.randn(shape, generator=rng) * scale + ("gamma" in name)).bfloat16()
                  for name, (shape, _) in schema.items()}
    run_residual_case(tmp_path, torch, parameters, channels, width)


def test_release_wan_encoder_residuals(tmp_path, wan_vae_oracle):
    artifact, torch, safe_open = wan_vae_oracle
    _, _, schema = build_circuit(5, 8, 16, residual_blocks=2, spatial_downsample=True)
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        parameters = {name: weights.get_tensor(name) for name in schema}
    report = run_residual_case(tmp_path, torch, parameters, 160)
    print(report, flush=True)


def run_temporal_stage_case(folder, torch, parameters, channels, frames=5, *, full_stack=False, latent_channels=None):
    import time
    from torch.nn import functional as F

    def bits(tensor):
        return tensor.contiguous().view(torch.uint16).numpy()

    side = 32 if full_stack else 16
    final_channels = 4 * channels if full_stack else None
    graph, config, schema = build_circuit(frames, side, side, out_channels=channels, residual_blocks=2,
                                          spatial_downsample=True, second_stage_channels=2 * channels,
                                          final_stage_channels=final_channels, latent_channels=latent_channels)
    run, arena, view, _ = compile_checked_weight_graph(folder, graph,
        {name: bits(val) for name, val in parameters.items()}, schema, source_config=config)

    def native(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    video = (torch.rand(3, frames, side, side, generator=torch.Generator().manual_seed(802)) * 2 - 1).bfloat16()
    view("video", np.uint16)[:] = bits(video)
    start = time.perf_counter()
    assert run(arena, len(arena)) == 0
    elapsed = time.perf_counter() - start

    def convolution(x, name, *, stride=1, padding=(1, 1, 1, 1, 2, 0), exact=False):
        w, b = parameters[f"{name}.weight"], parameters[f"{name}.bias"]
        if w.ndim == 4:
            w = w.unsqueeze(2)
        if exact:
            x, w, b = x.double(), w.double(), b.double()
        return F.conv3d(F.pad(x[None], padding), w, b, stride=stride)[0].float().bfloat16()

    def spatial(x, name, *, exact=False):
        w, b = parameters[f"{name}.weight"], parameters[f"{name}.bias"]
        if exact:
            x, w, b = x.double(), w.double(), b.double()
        result = F.conv2d(F.pad(x.transpose(0, 1), (0, 1, 0, 1)), w, b, stride=2)
        return result.transpose(0, 1).float().bfloat16()

    def average(x, factor_t, channels_out):
        c, t, h, w = x.shape
        x = F.pad(x, (0, 0, 0, 0, (-t) % factor_t, 0))
        t = x.size(1) // factor_t
        return (x.reshape(c, t, factor_t, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5)
                .reshape(channels_out, -1, t, h // 2, w // 2).mean(dim=1))

    grid = side // 2
    packed = video.reshape(3, frames, grid, 2, grid, 2).permute(0, 5, 3, 1, 2, 4).reshape(12, frames, grid, grid)
    def normalize(x, gamma, *, exact):
        if exact:
            source = x.float().numpy()
            magnitude = np.sqrt(np.sum(source.astype(np.float64)**2, axis=0, keepdims=True).astype(np.float32))
            unit = torch.from_numpy(source / np.maximum(magnitude, np.float32(1e-12))).bfloat16()
        else:
            unit = F.normalize(x.float(), dim=0).bfloat16()
        return (unit * x.size(0)**0.5) * gamma.reshape(x.size(0), 1, 1, 1)

    def attention(qkv, *, exact):
        _, t, h, w = qkv.shape
        channels = qkv.size(0) // 3
        q, k, v = qkv.reshape(3, channels, t, h * w).permute(0, 2, 3, 1)
        if exact:
            scale = np.float32(1) / np.sqrt(np.float32(channels))
            scores = (q.double() @ k.double().transpose(-2, -1)).float() * float(scale)
            probs = (scores - scores.amax(dim=-1, keepdim=True)).exp().double()
            attended = (probs @ v.double() / probs.sum(dim=-1, keepdim=True)).float().bfloat16()
        else:
            attended = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return attended.permute(2, 0, 1).reshape(channels, t, h, w)

    def residual(x, name, output_channels, *, exact):
        identity = (x if x.size(0) == output_channels else
                    convolution(x, f"{name}.conv_shortcut", padding=(0,) * 6, exact=exact))
        for index in (1, 2):
            gamma = parameters[f"{name}.norm{index}.gamma"]
            x = convolution(F.silu(normalize(x, gamma, exact=exact)), f"{name}.conv{index}", exact=exact)
        return x + identity

    def reference(*, exact):
        x = convolution(packed, "encoder.conv_in", exact=exact)
        for stage in range(4 if full_stack else 2):
            prefix = f"encoder.down_blocks.{stage}"
            skip = x
            output_channels = channels << min(stage, 2)
            for layer in (0, 1):
                x = residual(x, f"{prefix}.resnets.{layer}", output_channels, exact=exact)
            if stage == 3:
                x = x + skip
                continue
            x = spatial(x, f"{prefix}.downsampler.resample.1", exact=exact)
            if stage and x.size(1) > 1:
                filtered = convolution(x, f"{prefix}.downsampler.time_conv",
                                       stride=(2, 1, 1), padding=(0,) * 6, exact=exact)
                x = torch.cat((x[:, :1], filtered), dim=1)
            x = x + average(skip, min(stage + 1, 2), output_channels)
        if latent_channels is not None:
            x = residual(x, "encoder.mid_block.resnets.0", final_channels, exact=exact)
            name = "encoder.mid_block.attentions.0"
            norm = normalize(x, parameters[f"{name}.norm.gamma"], exact=exact)
            qkv = convolution(norm, f"{name}.to_qkv", padding=(0,) * 6, exact=exact)
            x = x + convolution(attention(qkv, exact=exact), f"{name}.proj", padding=(0,) * 6, exact=exact)
            x = residual(x, "encoder.mid_block.resnets.1", final_channels, exact=exact)
            norm = normalize(x, parameters["encoder.norm_out.gamma"], exact=exact)
            moments = convolution(F.silu(norm), "encoder.conv_out", exact=exact)
            x = convolution(moments, "quant_conv", padding=(0,) * 6, exact=exact)
        return x

    x = reference(exact=False)
    def equal_bits(a, b):
        np.testing.assert_array_equal(bits(a), bits(b))

    same_input = native("stage1_spatial")
    selected = native("stage1_strided")
    equal_bits(selected[:, :1], same_input[:, :1])
    if frames > 1:
        exact = convolution(same_input, "encoder.down_blocks.1.downsampler.time_conv",
                            padding=(0,) * 6, stride=(2, 1, 1), exact=True)
        equal_bits(selected[:, 1:], exact)
        assert torch.any(selected[:, 1:] != native("stage1_time_conv")[:, 1::2])
    equal_bits(native("stage1_averaged"), average(native("stage0_out"), 2, channels * 2))
    if latent_channels is not None:
        torch.testing.assert_close(native("mid_attention"), attention(native("mid_qkv"), exact=True),
                                   atol=0.0005, rtol=0.008)
    native_output = native("output")
    error = float((native_output.float() - x.float()).abs().max())
    outside = int((~torch.isclose(native_output, x, atol=0.02, rtol=0.02)).sum())
    if full_stack:
        ordered = reference(exact=True)
        ordered_error = float((native_output.float() - ordered.float()).abs().max())
        print(dict(default_bf16="FAIL" if outside else "PASS", default_max_abs=error,
                   default_mismatches=outside, elements=native_output.numel(), ordered_max_abs=ordered_error),
              flush=True)
        torch.testing.assert_close(native_output, ordered, atol=0.002, rtol=0.008)
    if not full_stack or latent_channels is not None:
        torch.testing.assert_close(native_output, x, atol=0.02, rtol=0.02)
    original = native("output")
    view("video", np.uint16)[:, -1] = bits(torch.full((3, side, side), -0.75).bfloat16())
    assert run(arena, len(arena)) == 0
    equal_bits(native("output")[:, :-1], original[:, :-1])
    assert torch.any(native("output")[:, -1] != original[:, -1])
    return dict(max_abs=error, generated_run_seconds=elapsed)


@pytest.mark.parametrize("frames", [1, 5])
def test_generated_temporal_stage(tmp_path, frames):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(851)
    _, _, schema = build_circuit(frames, 16, 16, out_channels=7, residual_blocks=2,
                                  spatial_downsample=True, second_stage_channels=14)
    weights = {name: (torch.randn(shape, generator=rng) * 0.08 + ("gamma" in name)).bfloat16()
               for name, (shape, _) in schema.items()}
    run_temporal_stage_case(tmp_path, torch, weights, 7, frames)


def test_release_wan_encoder_temporal_stage(tmp_path, wan_vae_oracle):
    artifact, torch, safe_open = wan_vae_oracle
    _, _, schema = build_circuit(5, 16, 16, residual_blocks=2, spatial_downsample=True, second_stage_channels=320)
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        params = {name: weights.get_tensor(name) for name in schema}
    print(run_temporal_stage_case(tmp_path, torch, params, 160), flush=True)


def test_generated_wan_encoder_downstack(tmp_path):
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(851)
    _, _, schema = build_circuit(5, 32, 32, out_channels=7, residual_blocks=2, spatial_downsample=True,
                                  second_stage_channels=14, final_stage_channels=28)
    weights = {name: (torch.randn(shape, generator=rng) * 0.08 + ("gamma" in name)).bfloat16()
               for name, (shape, _) in schema.items()}
    run_temporal_stage_case(tmp_path, torch, weights, 7, full_stack=True)


def test_release_wan_encoder_downstack(tmp_path, wan_vae_oracle):
    artifact, torch, safe_open = wan_vae_oracle
    _, _, schema = build_circuit(5, 32, 32, residual_blocks=2, spatial_downsample=True, second_stage_channels=320,
                                  final_stage_channels=640)
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        params = {name: weights.get_tensor(name) for name in schema}
    print(run_temporal_stage_case(tmp_path, torch, params, 160, full_stack=True), flush=True)


def test_generated_wan_vae_encoder_moments(tmp_path):
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(851)
    _, _, schema = build_circuit(5, 32, 32, out_channels=7, residual_blocks=2, spatial_downsample=True,
                                  second_stage_channels=14, final_stage_channels=28, latent_channels=3)
    weights = {name: (torch.randn(shape, generator=generator) * 0.08 + ("gamma" in name)).bfloat16()
               for name, (shape, _) in schema.items()}
    run_temporal_stage_case(tmp_path, torch, weights, 7, full_stack=True, latent_channels=3)


def test_release_wan_vae_encoder_moments(tmp_path, wan_vae_oracle):
    artifact, torch, safe_open = wan_vae_oracle
    _, _, schema = build_circuit(5, 32, 32, residual_blocks=2, spatial_downsample=True, second_stage_channels=320,
                                  final_stage_channels=640, latent_channels=48)
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        params = {name: weights.get_tensor(name) for name in schema}
    print(run_temporal_stage_case(tmp_path, torch, params, 160, full_stack=True, latent_channels=48), flush=True)
