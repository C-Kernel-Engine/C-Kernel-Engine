"""Compare Phonon's generated Mimi transformer to an independent CPU oracle."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.tts.build_phonon31m_mimi_transformer import build_circuit, build_connected


def torch_transformer(torch, source, weights, heads, cos, sin, allowed, *,
                      weight_prefix="mimi.decoder_transformer.transformer.layers.", layer_scale=True):
    rows, width = source.shape
    dim = width // heads
    def rotate(x):
        pairs = x.reshape(rows, heads, dim // 2, 2)
        even, odd = pairs.unbind(dim=-1)
        return torch.stack((even * cos[:, None] - odd * sin[:, None],
                            even * sin[:, None] + odd * cos[:, None]), dim=-1).flatten(-2)

    def data(name):
        return torch.from_numpy(weights[name])

    layers = []
    current = source
    for index in range(sum(name.endswith("norm1.weight") for name in weights)):
        stem = f"{weight_prefix}{index}."

        def norm(row, name):
            return torch.nn.functional.layer_norm(
                row, (width,), data(stem + name + ".weight"), data(stem + name + ".bias"), 1e-5,
            )

        def linear(row, name):
            return torch.nn.functional.linear(row, data(stem + name + ".weight"))

        normalized = norm(current, "norm1")
        q, k, v = (linear(normalized, "self_attn." + name) for name in ("q", "k", "v"))
        q, k = rotate(q).transpose(0, 1), rotate(k).transpose(0, 1)
        v = v.view(rows, heads, dim).transpose(0, 1)
        scores = ((q @ k.transpose(-1, -2)) * (dim ** -0.5)).masked_fill(~allowed, -torch.inf)
        context = (scores.softmax(dim=-1) @ v).transpose(0, 1).reshape(rows, width)
        projected = linear(context, "self_attn.out_proj")
        current = current + (projected * data(stem + "layer_scale_1.scale") if layer_scale else projected)
        hidden = torch.nn.functional.gelu(linear(norm(current, "norm2"), "linear1"))
        projected = linear(hidden, "linear2")
        current = current + (projected * data(stem + "layer_scale_2.scale") if layer_scale else projected)
        layers.append(current.numpy())
    return layers


def assert_replay(tmp_path, graph, config, declarations, weights, *, window, stride=None):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rows = config["context_length"]
    width, heads, dim = (config[name] for name in ("embed_dim", "num_heads", "head_dim"))
    rng = torch.Generator().manual_seed(140)
    if stride is None:
        supplied = source = torch.randn(rows, width, generator=rng)
        input_name = "input"
    else:
        supplied = torch.randn(width, rows // stride + 1, generator=rng)
        convolution = torch.nn.functional.conv_transpose1d(
            supplied[None], torch.from_numpy(weights["upsample.weight"]), stride=stride, groups=width,
        )
        source = convolution[0, :, stride:stride + rows].T.contiguous()
        input_name = "chunk_with_history"
    positions = torch.arange(rows, dtype=torch.float32) + 9
    frequencies = 10000.0 ** (-torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    phase = positions[:, None] * frequencies
    cos, sin = phase.cos(), phase.sin()
    ends = torch.arange(1, rows + 1, dtype=torch.int32)
    ranges = torch.stack(((ends - window).clamp(min=0), ends, ends, ends), dim=-1)
    query_pos = ends.view(-1, 1)
    key_pos = ends.view(1, -1)
    allowed = (query_pos >= key_pos) & (query_pos - key_pos < window)

    layers = torch_transformer(torch, source, weights, heads, cos, sin, allowed)

    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, weights, declarations, source_config=config,
    )
    view(input_name)[:] = supplied.numpy()
    view("cosine")[:] = cos.numpy()
    view("sine")[:] = sin.numpy()
    view("ranges", np.int32)[:] = ranges.numpy()
    assert run(arena, len(arena)) == 0
    output = view("output")
    for index, reference in enumerate(layers):
        actual = output if index + 1 == len(layers) else view(f"l{index}_output")
        print(f"layer {index} maximum absolute error {np.max(np.abs(actual - reference)):.8g}")
        np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=3e-6)
    initial = output.copy()

    if stride is None:
        view(input_name)[-1] += 0.4 * source[0].numpy()
    else:
        view(input_name)[:, -1] += 0.4 * source[0].numpy()
    assert run(arena, len(arena)) == 0
    affected = stride or 1
    np.testing.assert_array_equal(output[:-affected], initial[:-affected])
    assert not np.array_equal(output[-1], initial[-1])
    previous = output.copy()
    view("ranges", np.int32)[0, 1] = rows + 1
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(output, previous)
    view(input_name)[:] = supplied.numpy()
    view("ranges", np.int32)[:] = ranges.numpy()
    assert run(arena, len(arena)) == 0
    np.testing.assert_array_equal(output, initial)


@pytest.mark.parametrize("stride", [None, 3], ids=["transformer", "connected"])
def test_synthetic_windowed_transformer(tmp_path, stride):
    geometry = dict(width=16, heads=4, inner=21)
    if stride is None:
        graph, config, declarations = build_circuit(7, **geometry)
    else:
        graph, config, declarations = build_connected(3, stride=stride, **geometry)
    rng = np.random.default_rng(4512)
    weights = {name: rng.standard_normal(shape, dtype=np.float32) * np.float32(0.2)
               for name, (shape, _) in declarations.items()}
    if stride is not None:
        weights["upsample.zero_bias"].fill(0)
    assert_replay(tmp_path, graph, config, declarations, weights, window=3, stride=stride)


def test_released_phonon_mimi_transformer(tmp_path):
    location = os.environ.get("CK_PHONON31M_CHECKPOINT")
    if not location:
        pytest.skip("set CK_PHONON31M_CHECKPOINT to the pinned checkpoint directory")
    from safetensors.numpy import safe_open

    path = Path(location) / "model.safetensors"
    with path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == (
            "8a04cf833cfe69b67c2ec968b2d31244655b9accc84ade9c0ebcc176f2074607"
        )
    graph, config, declarations = build_connected(2)
    weights = {}
    with safe_open(path, framework="numpy") as reader:
        for name in declarations:
            prefix, _, tail = name.rpartition("self_attn.")
            part = tail.removesuffix(".weight")
            if name == "upsample.weight":
                weights[name] = reader.get_tensor("mimi.upsample.convtr.convtr.weight")
            elif name == "upsample.zero_bias":
                weights[name] = np.zeros(512, dtype=np.float32)
            elif part in ("q", "k", "v"):
                fused = reader.get_tensor(prefix + "self_attn.in_proj.weight")
                weights[name] = np.split(fused, 3)[("q", "k", "v").index(part)]
            else:
                weights[name] = reader.get_tensor(name)
    assert_replay(tmp_path, graph, config, declarations, weights, window=250, stride=16)
