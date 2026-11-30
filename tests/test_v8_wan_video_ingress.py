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


def test_release_wan_encoder_ingress(tmp_path):
    artifact = os.environ.get("CK_COSMOS_WAN_VAE")
    if not artifact:
        pytest.skip("pinned Cosmos DROID Wan VAE shard is required")
    torch = pytest.importorskip("torch")
    safe_open = pytest.importorskip("safetensors").safe_open
    with Path(artifact).open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == (
            "230496cb59ff85bc9c040487737c4062480cb61c71e697b197b4c30142f2a0da")
    with safe_open(artifact, framework="pt", device="cpu") as weights:
        parameters = {name: weights.get_tensor(name)
                      for name in ("encoder.conv_in.weight", "encoder.conv_in.bias")}
    print(dict(bf16_pytorch_max_abs=run_case(tmp_path, torch, 5, 16, 24, 160, parameters)), flush=True)
