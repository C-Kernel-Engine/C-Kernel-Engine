"""Small FP32 oracles for every new video provider, including checked bounds."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.mochi_attention_reference import additive_attention, scaled_attention
from tests.replay_mochi_v8 import buckets, schedule, time_features
from version.v8.scripts.build_mochi_v8 import decoder, denoiser, text_encoder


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
    yield (
        "attention_additive_bias",
        [q, k, v, bias],
        [4, 2, 3],
        additive_attention(q, k, v, bias),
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


@pytest.fixture
def lp64_blas(tmp_path, monkeypatch):
    import os
    from ctypes.util import find_library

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
                if (layout != 101 || ta != 111 || (tb != 112 && tb != 111) ||
                    beta != 0 || lda < k || ldb < (tb == 112 ? k : n) || ldc < n)
                    abort();
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < n; ++j) {
                        float sum = 0;
                        for (int l = 0; l < k; ++l)
                            sum += a[i*lda+l] * b[tb == 112 ? j*ldb+l : l*ldb+j];
                        c[i*ldc+j] = alpha * sum;
                    }
            }
            """,
            text=True,
            check=True,
        )
    monkeypatch.setenv("CK_BLAS_LIBRARY", blas)


def test_generated_projection_workspace(tmp_path, lp64_blas):
    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.checked_circuit_authoring_v8 import select_contiguous_sgemm
    from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena
    from version.v8.scripts.run_mochi_v8 import Entry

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


def test_compact_projection(tmp_path):
    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    rng = np.random.default_rng(73)
    x = rng.normal(size=(5, 63)).astype(np.float32)
    bias = rng.normal(size=71).astype(np.float32)
    weight = rng.normal(size=(71, 63)).astype(np.float32)
    packed = (weight.view(np.uint32) >> 16).astype(np.uint16)
    expanded = (packed.astype(np.uint32) << 16).view(np.float32)
    # Distinguish ascending FP64 accumulation from FP32 and from a
    # reassociated FP64 sum. Both rows use exactly representable BF16 weights.
    x[0, :], x[1, :] = 0, 0
    x[0, :3] = [2**25, 1, -(2**25)]
    x[1, :3] = [2**55, 1, -(2**55)]
    expanded[0, :3] = 1
    packed[0, :3] = 0x3f80
    bias[0] = 0
    reference = np.broadcast_to(bias, (5, 71)).astype(np.float64)
    for k in range(x.shape[1]):
        reference += x[:, k, None].astype(np.float64) * expanded[None, :, k].astype(np.float64)
    np.testing.assert_array_equal(reference[:2, 0], [1, 0])
    results = []
    for compact in (False, True):
        g = Circuit("projection", 63, 1, 63, 5)
        g.compact = compact
        g.finish(g.linear(g.input("x", x.size), "test", 5, 71))
        folder = tmp_path / str(compact)
        folder.mkdir()
        weights = {"test.weight": packed if compact else expanded, "test.bias": bias}
        run, arena, view, _ = compile_checked_weight_graph(
            folder, g.graph, weights, g.weights, source_config=g.config()
        )
        view("x").reshape(-1)[:] = x.ravel()
        assert run(arena, len(arena)) == 0
        results.append(view(g.output).flatten())
    np.testing.assert_array_equal(*results)
    np.testing.assert_array_equal(results[1], reference.astype("f4").ravel())
    np.testing.assert_allclose(
        results[1].reshape(5, 71)[2:], x[2:] @ expanded.T + bias, atol=1e-5, rtol=2e-6
    )


def test_compact_projection_bounds(tmp_path):
    root = Path(__file__).resolve().parents[1]
    lib = tmp_path / "linear.so"
    subprocess.run(
        [
            "cc",
            "-std=gnu11",
            "-shared",
            "-fPIC",
            "-I",
            str(root / "include"),
            str(root / "src/kernels/linear_rows_bf16_weight_checked.c"),
            str(root / "src/kernels/linear_rows_checked.c"),
            str(root / "src/ck_threadpool.c"),
            str(root / "src/ckernel_strict.c"),
            "-lm",
            "-ldl",
            "-pthread",
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ct.CDLL(str(lib)).ck_linear_rows_bf16_weight_checked
    fn.argtypes = [ct.c_void_p, ct.c_size_t] * 5 + [ct.c_size_t] * 3
    x, w, b, y, s = [np.ones(n, np.float32) for n in (3, 3, 2, 2, 8)]
    args = [
        x.ctypes.data,
        3,
        w.ctypes.data,
        6,
        b.ctypes.data,
        2,
        y.ctypes.data,
        2,
        s.ctypes.data,
        8,
        1,
        3,
        2,
    ]
    for index, value in [
        (9, 7),
        (3, 5),
        (8, w.ctypes.data),
        (8, y.ctypes.data),
        (2, w.ctypes.data + 1),
        (12, 2**63),
    ]:
        bad = args.copy()
        bad[index] = value
        assert fn(*bad) < 0
        assert np.all(y == 1)


def test_native_video_host(tmp_path):
    """Use tiny entry fixtures to exercise the actual C scheduler and APNG writer."""
    import struct

    from tests.package_mochi_v8 import compile_host, digest, stage
    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena

    if not Path("/proc/self/exe").exists():
        pytest.skip("Linux host required")
    vocab = ["<pad>", "</s>", "<unk>", "▁a", "▁b"]
    (tmp_path / "vocab.bin").write_bytes(
        b"".join(struct.pack("=If", len(t.encode()), -1.0) + t.encode() for t in vocab)
    )
    for file in ["flow", "text", "constants"]:
        (tmp_path / (file + ".bin")).write_bytes(bytes(4096))
    (tmp_path / "fake.c").write_text("""
#include <stdint.h>
#include <stddef.h>
int fixture_encode(uint8_t *a,size_t n) {*(float*)(a+16)=*(int32_t*)a;return n!=4096;}
int negative(uint8_t *a,size_t n) {*(float*)(a+24)=*(float*)(a+4);return 0;}
int step(uint8_t *a,size_t n) {
    *(float*)(a+28)=*(float*)a+*(float*)(a+4)-*(float*)(a+8);
    return 0;
}
""")

    class Weights:
        def tensor(self, name, shape, dtype="F32"):
            if dtype == "BF16":
                return np.full(shape, 0x3E00, dtype=np.uint16)  # 1/8
            return np.zeros(shape, dtype=np.float32)

    graph = Circuit("decoder", 1, 1, 6, 1)
    graph.compact = True
    latent = graph.add(graph.input("latent", 1), graph.input("mean", 1))
    latent = graph.add(latent, graph.input("std", 1))
    graph.finish(graph.linear(latent, "projection", 1, 6))
    shared = SharedWeightArena(backing_path=tmp_path / "decoder.bin")
    sources = {tmp_path / "fake.c"}
    desc = stage(tmp_path, "decoder0", graph, Weights(), shared, sources)
    shared.backing.close()
    header = [
        "enum { WIDTH=1, HEIGHT=1, FRAMES=2, STEPS=2, TOKENS=2, VOCAB=5 };",
        "extern int ck_video_decoder0(uint8_t *, size_t);",
        f"static const Stage decoder0={desc};",
    ]
    for file in tmp_path.glob("*.bin"):
        header.append(
            f'static const Asset {file.stem}_file={{"{file.name}",{file.stat().st_size},"{digest(file)}"}};'
        )
    header.append("""static const Span c_noise={0,4}, c_positions={4,4}, c_guidance={8,4},
        c_buckets={12,16}, c_mean={28,4}, c_std={32,4}, c_times={40,2048}, c_deltas={2100,8};""")
    for name, symbol, fields in (
        ("text0", "fixture_encode", ".ids={0,8},.buckets={24,16},.output={16,4}"),
        ("text1", "fixture_encode", ".ids={0,4},.buckets={24,4},.output={16,4}"),
        (
            "flow1",
            "negative",
            ".latent={0,4},.text={4,4},.delta={12,4},.angles={16,4},.unit={20,4},.time_features={64,1024},.velocity={24,4}",
        ),
        (
            "flow0",
            "step",
            ".latent={0,4},.text={4,4},.negative={8,4},.delta={12,4},.angles={16,4},.unit={20,4},.guidance={32,4},.time_features={64,1024},.output={28,4}",
        ),
    ):
        header.append(f"extern int {symbol}(uint8_t *, size_t);")
        header.append(
            f'static const Stage {name}={{.symbol="{symbol}",.run={symbol},.size=4096,{fields}}};'
        )
    (tmp_path / "bindings.h").write_text("\n".join(header))
    compile_host(tmp_path, sources)
    exe = tmp_path / "ck-video"
    env = {"PATH": ""}
    assert subprocess.check_output([exe, "--tokens", "a"], env=env).split() == [
        b"3",
        b"1",
    ]
    for prompt, expected in [("a", 0.5), ("b", 0.75)]:
        image = tmp_path / (prompt + ".png")
        raw = tmp_path / (prompt + ".rgb")
        subprocess.run([exe, prompt, image, raw], env=env, check=True)
        np.testing.assert_array_equal(
            np.fromfile(raw, np.float32), np.full(6, expected)
        )
        assert b"acTL" in image.read_bytes() and b"fdAT" in image.read_bytes()
    failed = tmp_path / "failed.png"
    assert subprocess.run([exe, "a b", failed], env=env, check=False).returncode == 2
    (tmp_path / "flow.bin").write_bytes(b"wrong")
    assert subprocess.run([exe, "a", failed], env=env, check=False).returncode != 0
    assert not failed.exists()


def test_video_sgemm_attention(tmp_path, lp64_blas):
    from version.v8.scripts.build_mochi_v8 import Circuit
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    g = Circuit("pooled_attention", 32, 2, 32, 7)
    from tests.replay_mochi_v8 import select_video_sgemm_attention
    rng = np.random.default_rng(81)
    q, k, v = [rng.normal(size=(n, 2, 16)).astype(np.float32) for n in (7, 11, 11)]
    g.finish(
        g.attend(
            g.input("q", q.size), g.input("k", k.size), g.input("v", v.size), 2, 16
        )
    )
    select_video_sgemm_attention(g)
    run, arena, view, _ = compile_checked_weight_graph(
        tmp_path, g.graph, {}, g.weights, source_config=g.config()
    )
    for name, value in zip("qkv", (q, k, v), strict=True):
        view(name)[:] = value.ravel()
    assert run(arena, len(arena)) == 0
    expected = scaled_attention(q, k, v)
    np.testing.assert_allclose(view(g.output), expected.ravel(), atol=1e-6, rtol=1e-6)


def test_video_terminal_dispatch(tmp_path):
    """Both CLI modes pass prompts verbatim and propagate child failures."""
    cli = Path(__file__).resolve().parents[1] / "build/ck-cli-v8"
    if not cli.exists():
        pytest.skip("make ck-cli-v8 to exercise native package dispatch")
    runner = tmp_path / "ck-video"
    runner.write_text(
        '#!/bin/sh\n[ "$1" != reject ] || exit 2\nprintf "%s" "$1" > "$2"\n'
    )
    runner.chmod(0o700)
    prompt = 'a "blue" ball $HOME'
    dest = tmp_path / "file with space.png"
    args = [cli, "--video", tmp_path]
    subprocess.run([*args, "--prompt", prompt, "--output", dest], check=True)
    assert dest.read_text() == prompt
    p = subprocess.run(
        [*args, "--output-dir", tmp_path],
        input=f"reject\n{prompt}\n/exit\n",
        text=True,
        check=False,
    )
    assert p.returncode != 0
    assert (tmp_path / "clip-0002.png").read_text() == prompt
