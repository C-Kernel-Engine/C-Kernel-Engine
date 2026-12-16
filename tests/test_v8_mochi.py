"""Small FP32 oracles for every new video provider, including checked bounds."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.build_mochi_v8 import decoder, denoiser, text_encoder
from tests.replay_mochi_v8 import buckets, schedule, time_features


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    lib = tmp_path_factory.mktemp("video") / "provider.so"
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c11",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            str(root / "src/kernels/video_rows_checked.c"),
            "-lm",
            "-o",
            str(lib),
        ],
        check=True,
    )
    return ct.CDLL(str(lib))


def check(lib, name, inputs, dims, expected):
    fn = getattr(lib, "ck_" + name + "_f32_checked")
    arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in inputs]
    out = np.full(np.shape(expected), -2345, dtype=np.float32)
    args = []
    for a in [*arrays, out]:
        args.extend((ct.c_void_p(a.ctypes.data), ct.c_size_t(a.size)))
    sizes = [ct.c_size_t(d) for d in dims]
    assert fn(*args[:-1], ct.c_size_t(out.size - 1), *sizes) != 0
    assert fn(*args, ct.c_size_t(-1), *sizes[1:]) != 0
    assert np.all(out == -2345)
    assert fn(*args, *sizes) == 0
    np.testing.assert_allclose(out, expected, atol=2e-6, rtol=2e-6)


def video_examples():
    x = np.arange(4 * 4 * 6 * 2, dtype=np.float32).reshape(4, 4, 6, 2)
    packed = x.reshape(2, 2, 2, 2, 3, 2, 2).transpose(0, 2, 4, 6, 1, 3, 5)
    yield ("video_space_to_depth", [x], [2, 2, 3, 2, 2, 2], packed)
    yield ("video_depth_to_space", [packed], [2, 2, 3, 2, 2, 2], x)
    padded = np.pad(x, ((2, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    expected = np.lib.stride_tricks.sliding_window_view(
        padded, (3, 3, 3), axis=(0, 1, 2)
    )
    yield ("causal_replicate_volume_columns", [x], [4, 4, 6, 2, 3], expected)
    rng = np.random.default_rng(42)
    gamma, beta = rng.normal(size=(2, 2))
    h = x.reshape(4, 24, 2, 1)
    norm = (h - h.mean((1, 3), keepdims=True)) / np.sqrt(
        h.var((1, 3), keepdims=True) + 1e-5
    )
    yield (
        "frame_group_norm",
        [x, gamma, beta],
        [4, 24, 2, 1],
        norm.reshape(x.shape) * gamma + beta,
    )


def conditioning_examples():
    rng = np.random.default_rng(701)
    x, y, z = rng.normal(size=(3, 4, 6))
    scale, shift = rng.normal(size=(2, 6))
    yield ("mean_rows", [x], [4, 6], x.mean(0))
    yield ("column_slice", [x], [4, 6, 2, 3], x[:, 3:5])
    yield ("concat_flat", [x, scale], [24, 6, 30], np.vstack([x, scale]))
    yield ("silu_flat", [x], [24], x / (1 + np.exp(-x)))
    approx = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    yield ("gelu_tanh_mul", [x, y], [24], approx * y)
    yield ("scale_shift_rows", [x, scale, shift], [4, 6], x * scale + shift)
    yield ("adaptive_scale_rows", [x, scale], [4, 6], x * (1 + scale))
    yield ("adaptive_residual_rows", [x, scale, y], [4, 6], x * np.tanh(scale) + y)
    yield ("euler_update", [x, y, [0.025]], [24, 1], x + 0.025 * y)
    ph = np.exp(1j * y[:, ::2])
    yield (
        "rotary_pairs",
        [x, ph.view(np.float64)],
        [24],
        (x.view(np.complex128) * ph).view(np.float64),
    )
    bias = rng.normal(size=(4, 4, 2))
    q, k, v = (a.reshape(4, 2, 3) for a in (x, y, z))
    logits = np.einsum("ihd,jhd->ijh", q, k) + bias
    p = np.exp(logits - logits.max(1, keepdims=True))
    yield (
        "attention_additive_bias",
        [q, k, v, bias],
        [4, 2, 3],
        np.einsum("ijh,jhd->ihd", p / p.sum(1, keepdims=True), v),
    )


def test_complete_circuits_and_schedule():
    t = text_encoder(3)
    d = denoiser(2, 2, 4, 3, guided=True)
    v = decoder(2, 2, 4)
    assert t.sizes[t.output] == 3 * 4096
    assert d.sizes[d.output] == 2 * 2 * 4 * 12
    assert v.sizes[v.output] == 7 * 16 * 32 * 3
    assert "encoder.block.23.layer.1.DenseReluDense.wo.weight" in t.weights
    assert "transformer_blocks.47.norm1_context.linear_1.weight" in d.weights
    assert "transformer_blocks.47.ff_context.net.2.weight" not in d.weights
    assert any(row["kernel"] == "diffusion_guidance_f32_checked" for row in d.ops)
    assert np.all(np.diff(schedule(50)) > 0)
    np.testing.assert_allclose(schedule(2), [0, 0.025, 1], atol=1e-7)
    np.testing.assert_array_equal(time_features(0), np.repeat([1, 0], 128))
    np.testing.assert_array_equal(buckets(3), [[0, 17, 18], [1, 0, 17], [2, 1, 0]])
    for shape in [(0, 2, 2), (1, 3, 2), (True, 4, 4), (100, 64, 64)]:
        with pytest.raises(ValueError):
            decoder(*shape)


@pytest.mark.parametrize(
    "case",
    [*video_examples(), *conditioning_examples()],
    ids=lambda example: example[0],
)
def test_providers_and_rejection(kernels, case):
    check(kernels, *case)


def test_generated_video_providers(tmp_path):
    import json

    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    graph = Circuit("video_oracles", 16, 1, 16, 4)
    feeds = {}
    values = {}
    outputs = {}
    for name, arrays, dims, expected in [*video_examples(), *conditioning_examples()]:
        key = name + "_f32_checked"
        spec = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "version/v8/kernel_maps"
                / (key + ".json")
            ).read_text()
        )
        sizes = dict(zip(spec["dims"], dims, strict=True))
        constants = {d.lower(): v for d, v in sizes.items()}
        refs = {}
        ins = {}
        for slot, x in zip(spec["inputs"] + spec["weights"], arrays, strict=True):
            port = slot["name"]
            arg = name + "_" + port
            val = np.asarray(x, dtype=np.float32).ravel()
            constants[port + "_elements"] = val.size
            if slot["storage_class"] == "weight":
                refs[port] = graph.weight(arg, val.size)
                values[arg] = val
            else:
                ins[port] = graph.input(arg, val.size)
                feeds[arg] = val
        constants["output_elements"] = expected.size
        output = graph.emit(key, ins, expected.size, sizes, constants, refs)
        outputs[output] = expected
    graph.finish(output)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.graph, values, graph.weights, source_config=graph.config()
    )
    for name, data in feeds.items():
        view(name)[:] = data
    assert run(arena, len(arena)) == 0
    for name, expected in outputs.items():
        np.testing.assert_allclose(view(name), expected.ravel(), atol=2e-6, rtol=2e-6)
    view("column_slice_input")[0] = np.nan
    assert run(arena, len(arena)) != 0


def test_generated_projection_workspace(tmp_path, monkeypatch):
    import os
    from ctypes.util import find_library

    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.checked_circuit_authoring_v8 import select_contiguous_sgemm
    from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena
    from version.v8.scripts.run_mochi_v8 import Entry

    blas = os.environ.get("CK_BLAS_LIBRARY") or find_library("blas")
    if not blas or not hasattr(ct.CDLL(blas), "cblas_sgemm"):
        # Exercise the real generated staging allocation and LP64 call even
        # when the runner has no system BLAS. Never use this outside the test.
        blas = str(tmp_path / "reference.so")
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-O2", "-x", "c", "-", "-o", blas],
            input="""
            #include <stdlib.h>
            void cblas_sgemm(int layout, int ta, int tb, int m, int n, int k,
                float alpha, const float *a, int lda, const float *b, int ldb,
                float beta, float *c, int ldc) {
                if (layout != 101 || ta != 111 || tb != 112 ||
                    alpha != 1 || beta != 0 || lda != k || ldb != k || ldc != n)
                    abort();
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < n; ++j) {
                        float sum = 0;
                        for (int l = 0; l < k; ++l)
                            sum += a[i*lda+l] * b[j*ldb+l];
                        c[i*ldc+j] = sum;
                    }
            }
            """,
            text=True,
            check=True,
        )
    monkeypatch.setenv("CK_BLAS_LIBRARY", blas)
    # A video expansion can exceed the default transformer scratch reservation.
    graph = Circuit("wide_projection", 4, 1, 4, 1)
    x = graph.input("pixels", 512 * 4)
    graph.finish(graph.linear(x, "expand", 512, 256))
    rng = np.random.default_rng(23)
    values = {
        k: rng.normal(size=shape).astype(np.float32)
        for k, (shape, _) in graph.weights.items()
    }
    pixels = rng.normal(size=(512, 4)).astype(np.float32)
    expected = pixels @ values["expand.weight"].T + values["expand.bias"]

    class Weights:
        def tensor(self, key, shape):
            assert list(values[key].shape) == shape
            return values[key]

    for mode in ("native", "sgemm"):
        if mode == "sgemm":
            select_contiguous_sgemm(graph.ops[0])
        entry = Entry(tmp_path / mode, graph, Weights(), SharedWeightArena(directory=tmp_path))
        with pytest.raises(ValueError, match="wrong dtype"):
            entry(pixels=pixels.astype(np.float64))
        with pytest.raises(ValueError, match="wrong length"):
            entry(pixels=pixels[:-1])
        np.testing.assert_allclose(
            entry(pixels=pixels), expected.ravel(), rtol=2e-6, atol=2e-6
        )


def test_guided_checkpoint_trajectory(tmp_path):
    """Opt in on a host with the checkpoint and reference environment."""
    import os
    import sys

    checkpoint = os.environ.get("CK_MOCHI_CHECKPOINT")
    if not checkpoint:
        pytest.skip(
            "set CK_MOCHI_CHECKPOINT for full CPU inference and reference comparison"
        )
    out = tmp_path / "clip"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.replay_mochi_v8",
            checkpoint,
            str(out),
            "--prompt",
            "A red ball rolls.",
            "--frames",
            "7",
            "--height",
            "32",
            "--width",
            "48",
            "--steps",
            "4",
            "--guidance",
            "4.5",
            "--seed",
            "27",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.verify_mochi_v8",
            checkpoint,
            str(out),
        ],
        check=True,
    )


def test_rectangular_rotary_grid():
    """Exercise the one-ULP edge difference on a non-square patch grid."""
    from tests.replay_mochi_v8 import rope

    # Unit frequency per axis isolates coordinates from dot-product rounding.
    table = rope(np.eye(3, dtype=np.float32), 2, 4, 6)
    y = np.float32(39.191837)
    x = np.float32(78.38367)
    positions = np.array(
        [(t, i, j) for t in (0, 1) for i in (-y, y) for j in (-x, 0, x)],
        dtype=np.float32,
    )
    expected = np.stack([np.cos(positions), np.sin(positions)], axis=-1)
    np.testing.assert_allclose(table, expected, rtol=0, atol=1e-7)


def test_wide_rms_preserves_small_squares(tmp_path):
    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    # A serial FP32 sum loses the entire tail when a large feature comes first.
    width = 4096
    x = np.ones((2, width), dtype=np.float32)
    x[0, 0] = x[1, -1] = 8192
    g = Circuit("wide_rms", width, 1, width, 2)
    out = g.rms(g.input("features", x.size), width)
    g.finish(out)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path,
        g.graph,
        {f"ones_{width}": np.ones(width, np.float32)},
        g.weights,
        source_config=g.config(),
    )
    view("features")[:] = x.ravel()
    assert run(arena, len(arena)) == 0
    actual = view(out).reshape(x.shape)
    expected = x / np.sqrt(
        np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-6
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=0)
    np.testing.assert_array_equal(actual[0], actual[1, ::-1])
