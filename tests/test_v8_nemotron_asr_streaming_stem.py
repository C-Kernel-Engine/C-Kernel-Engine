"""Generated convolution and ReLU at the first streaming subsampling boundary."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_nemotron_asr_streaming_stem import build_circuit, build_subsampling
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def replay(tmp_path, weights, first_chunk, following_chunk, expected):
    bins, channels = first_chunk.shape[1], len(weights["bias"])
    for index, chunk in enumerate((first_chunk, following_chunk)):
        first = index == 0
        graph, config, declarations = build_circuit(len(chunk), bins=bins, channels=channels, first=first)
        folder = tmp_path / str(index)
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            folder, graph, weights, declarations, source_config=config,
        )
        padded = view("padded")
        offset = 2 if first else 1
        padded.fill(0)
        padded[0, offset:, 2:-1] = chunk
        if not first:
            padded[0, 0, 2:-1] = first_chunk[-1]
        assert run(arena, len(arena)) == 0
        output = view("output")
        print(f"{len(chunk)} mel rows max abs error {np.max(np.abs(output - expected[index])):.8g}")
        np.testing.assert_allclose(output, expected[index], atol=3e-5, rtol=2e-6)
        initial = output.copy()
        if not first:
            padded[0, 0, 2:-1] = 0
            assert run(arena, len(arena)) == 0
            assert not np.array_equal(output[:, 0], initial[:, 0])
            np.testing.assert_array_equal(output[:, 1:], initial[:, 1:])
            padded[0, 0, 2:-1] = first_chunk[-1]
            assert run(arena, len(arena)) == 0
            np.testing.assert_array_equal(output, initial)
        padded[0, offset, 2] = np.nan
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(output, initial)


def test_synthetic_causal_stem(tmp_path):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(311)
    channels, bins = 8, 12
    weights = {"weight": rng.standard_normal((channels, 1, 3, 3), dtype=np.float32),
               "bias": rng.standard_normal(channels, dtype=np.float32)}
    chunks = [rng.standard_normal((rows, bins), dtype=np.float32) for rows in (9, 8)]
    joined = np.concatenate(chunks, axis=0)
    padded = torch.nn.functional.pad(torch.from_numpy(joined)[None, None], (2, 1, 2, 0))
    expected = torch.nn.functional.conv2d(padded, torch.from_numpy(weights["weight"]),
                                          torch.from_numpy(weights["bias"]), stride=2)[0].relu().numpy()
    split = (len(chunks[0]) + 1) // 2
    replay(tmp_path, weights, *chunks, (expected[:, :split], expected[:, split:]))


@pytest.mark.parametrize("lookahead", [1, 6])
def test_released_causal_stem(tmp_path, lookahead):
    asset = os.environ.get("CK_NEMOTRON_ASR_STEM_REFERENCE")
    if not asset:
        pytest.skip("set CK_NEMOTRON_ASR_STEM_REFERENCE to the pinned stem capture")
    with Path(asset).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "ea84038d055f0b70fdfc837cc617b810a4a69190359a1f55513e9ae97a27d3a3"
        )
    key = f"lk{lookahead}"
    with np.load(asset, allow_pickle=False) as data:
        replay(tmp_path, {name: data[name] for name in ("weight", "bias")},
               data[key + "_x0"], data[key + "_x1"], (data[key + "_y0"], data[key + "_y1"]))


def check_subsampling(tmp_path, weights, chunks, references):
    bins = chunks[0].shape[1]
    channels, hidden = len(weights["conv_in.bias"]), len(weights["linear.bias"])
    history = None
    for index, (chunk, reference) in enumerate(zip(chunks, references, strict=True)):
        graph, config, declarations = build_subsampling(
            len(chunk), bins=bins, channels=channels, hidden=hidden, first=index == 0,
        )
        folder = tmp_path / f"chunk{index}"
        folder.mkdir()
        run, arena, view, _ = compile_checked_weight_graph(
            folder, graph, weights, declarations, source_config=config,
        )
        view("mel")[0] = chunk
        for level in range(3):
            if history is None:
                view(f"history{level}").fill(0)
            else:
                view(f"history{level}")[:] = history[level]
        assert run(arena, len(arena)) == 0
        names = ("stage0", "stage1", "stage2", "output")
        for name, wanted in zip(names, reference, strict=True):
            observed = view(name)
            print(f"{len(chunk)} mel rows {name} max abs error {np.max(np.abs(observed-wanted)):.8g}")
            np.testing.assert_allclose(observed, wanted, atol=3e-4, rtol=3e-5)
        history = [view(name)[:, -1:].copy() for name in ("mel", "stage0", "stage1")]
        original = view("output").copy()
        deepest = view("history2")
        value = deepest[0, 0, 0]
        deepest[0, 0, 0] = np.nan
        assert run(arena, len(arena)) != 0
        np.testing.assert_array_equal(view("output"), original)
        deepest[0, 0, 0] = value
        assert run(arena, len(arena)) == 0
        np.testing.assert_array_equal(view("output"), original)


def test_synthetic_complete_subsampling(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    _, _, declarations = build_subsampling(9, bins=12, channels=8, hidden=17, first=True)
    rng = np.random.default_rng(504)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(.15)
               for name, (shape, _) in declarations.items()}
    chunks = [rng.standard_normal((rows, 12), dtype=np.float32) for rows in (9, 8)]
    value = torch.from_numpy(np.concatenate(chunks))[None, None]
    split, left_frames, right_frames = [], 9, 8
    for level in range(3):
        stem = "conv_in" if level == 0 else f"layers.{level - 1}.depthwise_conv"
        value = F.conv2d(F.pad(value, (2, 1, 2, 0)), torch.from_numpy(weights[stem + ".weight"]),
                         torch.from_numpy(weights[stem + ".bias"]), stride=2, groups=1 if level == 0 else 8)
        if level:
            stem = f"layers.{level - 1}.pointwise_conv"
            value = F.conv2d(value, torch.from_numpy(weights[stem + ".weight"]),
                             torch.from_numpy(weights[stem + ".bias"]))
        value = value.relu()
        left_frames, right_frames = (left_frames + 1) // 2, right_frames // 2
        split.append((value[0, :, :left_frames].numpy(),
                      value[0, :, left_frames:left_frames + right_frames].numpy()))
    projected = F.linear(value[0].transpose(0, 1).flatten(1),
                         torch.from_numpy(weights["linear.weight"]), torch.from_numpy(weights["linear.bias"]))
    split.append((projected[:left_frames].numpy(), projected[left_frames:].numpy()))
    check_subsampling(tmp_path, weights, chunks, list(zip(*split, strict=True)))


@pytest.mark.parametrize("lookahead", [1, 6])
def test_released_complete_subsampling(tmp_path, lookahead):
    asset = os.environ.get("CK_NEMOTRON_SUBSAMPLING_REFERENCE")
    if not asset:
        pytest.skip("set CK_NEMOTRON_SUBSAMPLING_REFERENCE to the pinned chunk capture")
    with Path(asset).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == (
            "57f1a6556fe6cdeef7846749d64c0d4c95a42efb705f475e7ef2dadac00b4e88"
        )
    with np.load(asset, allow_pickle=False) as data:
        chunks = [data[f"lk{lookahead}_{i}_input"] for i in range(2)]
        references = [
            [data[f"lk{lookahead}_{i}_stage{level}"] for level in range(3)] + [data[f"lk{lookahead}_{i}_projected"]]
            for i in range(2)
        ]
        _, _, declarations = build_subsampling(len(chunks[0]), first=True)
        check_subsampling(tmp_path, {name: data[name] for name in declarations}, chunks, references)
