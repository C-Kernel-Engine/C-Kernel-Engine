"""Check generated streaming Mimi overlap on synthetic and released kernels."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_mimi_upsample import build_circuit


def check_stream(tmp_path, weight, *, stride, torch):
    channels = weight.shape[0]
    inputs = torch.randn((channels, 5), generator=torch.Generator().manual_seed(65))
    weights = {"upsample.weight": weight.numpy(), "upsample.zero_bias": np.zeros(channels, np.float32)}
    raw = torch.nn.functional.conv_transpose1d(inputs[None], weight, stride=stride, groups=channels)
    expected = raw[0, :, :5 * stride].numpy()
    data = inputs.numpy()
    zero = np.zeros((channels, 1), np.float32)

    def compile_chunk(frames):
        folder = tmp_path / f"frames-{frames}"
        folder.mkdir()
        graph, config, declarations = build_circuit(frames, channels=channels, stride=stride)
        return compile_checked_weight_graph(folder, graph, weights, declarations, source_config=config)[:3]

    def invoke(native, history, chunk):
        run, arena, view = native
        view("chunk_with_history")[:, :1] = history
        view("chunk_with_history")[:, 1:] = chunk
        assert run(arena, len(arena)) == 0
        return view("upsampled").copy()

    full, head, tail = (compile_chunk(frames) for frames in (5, 2, 3))
    whole = invoke(full, zero, data)
    print(f"Mimi upsample max PyTorch error: {np.max(np.abs(whole - expected)):.8g}")
    np.testing.assert_allclose(whole, expected, atol=2e-6, rtol=1e-6)
    left = invoke(head, zero, data[:, :2])
    right = invoke(tail, data[:, 1:2], data[:, 2:])
    np.testing.assert_array_equal(np.concatenate((left, right), axis=1), whole)
    no_history = invoke(tail, zero, data[:, 2:])
    assert np.any(no_history[:, :stride] != right[:, :stride])
    np.testing.assert_array_equal(no_history[:, stride:], right[:, stride:])
    run, arena, view = tail
    view("chunk_with_history")[0, 0] = np.nan
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("upsampled"), no_history)
    np.testing.assert_array_equal(invoke(tail, data[:, 1:2], data[:, 2:]), right)


def test_mimi_upsample_split_synthetic(tmp_path):
    torch = pytest.importorskip("torch")
    weight = torch.randn((7, 1, 8), generator=torch.Generator().manual_seed(17))
    check_stream(tmp_path, weight, stride=4, torch=torch)


def test_mimi_released_upsample(tmp_path):
    checkpoint = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_PHONON31M_CHECKPOINT to the pinned Phonon 31M release")
    torch = pytest.importorskip("torch")
    from safetensors import safe_open

    asset = Path(checkpoint) / "model.safetensors"
    with asset.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == (
            "8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607"
        )
    with safe_open(asset, framework="pt", device="cpu") as source:
        weight = source.get_tensor("mimi.upsample.convtr.convtr.weight")
        assert tuple(weight.shape) == (512, 1, 32) and weight.dtype == torch.float32
        check_stream(tmp_path, weight, stride=16, torch=torch)
