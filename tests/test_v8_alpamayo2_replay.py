"""Offline guards for the full Edge replay and an optional published checkpoint run."""

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.replay_v8_alpamayo2 import evaluate, inputs
from version.v8.alpamayo2.generate import HERE, load, lower


def test_bad_shard_fails_before_parsing(tmp_path):
    (tmp_path / "00000.safetensors").write_bytes(b"wrong model")
    with pytest.raises(ValueError, match="wrong checkpoint"):
        load(tmp_path)


def test_bad_geometry_rejected_before_emission():
    with pytest.raises(ValueError, match="patch_embedding"):
        lower({"vlm.model.visual.embeddings.patch_embedding.weight": ((768, 1152), "bad")})


def test_truncated_frame_rejected(tmp_path):
    sample = tmp_path / "inputs.npz"
    np.savez(sample, rgb=np.zeros((1,), dtype=np.uint8))
    with pytest.raises(ValueError, match="rgb"):
        inputs(sample)


def test_comparison_includes_all_steps_and_poses():
    oracle = {
        "ids": np.array([42, 135084]),
        "velocity": np.zeros((10, 64, 2)),
        "xyz": np.zeros((64, 3)),
        "rot": np.tile(np.eye(3), (64, 1, 1)),
    }
    assert evaluate(oracle, oracle)["max_distance_m"] == 0
    for key in oracle:
        broken = {k: v.copy() for k, v in oracle.items()}
        broken[key].flat[-1] += 1
        with pytest.raises(ValueError):
            evaluate(broken, oracle)
    with pytest.raises(ValueError, match="velocity"):
        evaluate(dict(oracle, velocity=oracle["velocity"] * np.nan), oracle)
    with pytest.raises(ValueError, match="anchor"):
        evaluate(oracle, dict(oracle, ids=np.array([42])))


def test_resize_matches_torchvision(tmp_path):
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms")
    so = tmp_path / "resize.so"
    subprocess.run(
        ["cc", "-O3", "-march=native", "-fPIC", "-shared", "-I", HERE, "-x", "c", "-", "-lm", "-o", so],
        check=True,
        text=True,
        input="""
    #include "resize.h"
    int run(const uint8_t *src, float *tmp, uint8_t *dst, int h,int w){
        return resize_rgb(src,tmp,dst,h,w);
    }
    """,
    )
    fn = ctypes.CDLL(str(so)).run
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
    rgb = np.random.default_rng(42).integers(0, 256, (900, 1600, 3), dtype=np.uint8)
    tmp = np.empty((900, 576, 3), np.float32)
    for h, w in ((224, 416), (320, 576)):
        dst = np.empty((h, w, 3), np.uint8)
        assert fn(rgb.ctypes.data, tmp.ctypes.data, dst.ctypes.data, h, w) == 0
        reference = transforms.functional.resize(
            torch.from_numpy(rgb).permute(2, 0, 1).contiguous(),
            [h, w],
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
        delta = np.abs(reference.permute(1, 2, 0).numpy().astype(int) - dst)
        assert delta.max() <= 1 and np.mean(delta != 0) < 0.001
    assert fn(None, None, None, 320, 578) != 0


def test_published_end_to_end(tmp_path):
    model, fixture = os.getenv("CK_EDGE_MODEL"), os.getenv("CK_EDGE_FIXTURE")
    if not model or not fixture:
        pytest.skip("set CK_EDGE_MODEL and CK_EDGE_FIXTURE")
    for name in ("inputs.npz", "oracle.npz"):
        (tmp_path / name).symlink_to(Path(fixture).resolve() / name)
    subprocess.run([sys.executable, "-m", "tests.replay_v8_alpamayo2", model, tmp_path,
                    "--runs", "2", "--reuse-vision"], check=True)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["vision_cache_hits"] == [False, True]
    assert report["vision_cache_bytes"] == 22 * 192 * 2048 * 4
    assert len(report["checks"]) == 2


def test_reuse_requires_repetitions():
    proc = subprocess.run(
        [sys.executable, "-m", "tests.replay_v8_alpamayo2", "model", "fixture", "--reuse-vision"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2 and "requires at least two runs" in proc.stderr


def test_packed_panel_padding_and_bf16_widening(tmp_path):
    from tests.replay_v8_alpamayo2 import pack

    path = tmp_path / "sample"
    matrix = np.arange(48, dtype=np.float32).reshape(16, 3) - 10
    bits = (matrix.view(np.uint32) >> 16).astype("<u2")
    path.write_bytes(b"prefix" + bits.tobytes() + bits[0].tobytes())
    layout = [(0, (16, 3), (32, 3), True), (48, (3,), (3,), False)]
    result = pack((path, 6, 99, layout))
    np.testing.assert_array_equal(result[:48].reshape(3, 16), matrix.T)
    assert np.count_nonzero(result[48:96]) == 0
    np.testing.assert_array_equal(result[96:], matrix[0])


@pytest.fixture(scope="module")
def cpu_kernels(tmp_path_factory):
    root = HERE.parents[2]
    library = tmp_path_factory.mktemp("cpu") / "kernels.so"
    subprocess.run(
        [
            "cc",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            "-I",
            HERE,
            "-I",
            root / "include",
            root / "src/kernels/linear_rows_panel32_checked.c",
            root / "src/ck_threadpool.c",
            root / "src/ckernel_strict.c",
            "-x",
            "c",
            "-",
            "-lm",
            "-pthread",
            "-o",
            library,
        ],
        check=True,
        text=True,
        input="""
    enum { MAX_PROMPT = 64, CAP = 64 };
    #include "attention.h"
    void run(float *q, float *k, float *v, float *out, float *scratch,
             int rows, int prefix, int d, int heads, int causal) {
        attention(q,k,v,out,scratch,rows,prefix,d,heads,causal);
    }
    """,
    )
    return ctypes.CDLL(str(library))


@pytest.mark.parametrize(
    "rows,prefix,d,heads,causal",
    [(13, 0, 72, 16, 0), (17, 0, 128, 8, 1), (7, 57, 128, 8, 0), (1, 31, 128, 8, 1)],
)
def test_attention_tails_and_prefix(cpu_kernels, rows, prefix, d, heads, causal):
    rng = np.random.default_rng(25)
    q = rng.standard_normal((rows, 16, d), dtype=np.float32)
    k, v = rng.standard_normal((2, rows + prefix, heads, d), dtype=np.float32)
    out = np.full_like(q, np.nan)
    scratch = np.full(64 * 9216, np.nan, np.float32)
    fn = cpu_kernels.run
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5
    fn.restype = None
    fn(
        *(x.ctypes.data for x in (q, k, v, out, scratch)),
        rows,
        prefix,
        d,
        heads,
        causal,
    )
    for h in range(16):
        index = h * heads // 16
        scores = q[:, h].astype(float) @ k[:, index].T / np.sqrt(d)
        if causal:
            scores[
                np.triu_indices(rows, 1)[0], np.triu_indices(rows, 1)[1] + prefix
            ] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        expected = (weights / weights.sum(axis=1, keepdims=True)) @ v[:, index]
        np.testing.assert_allclose(out[:, h], expected, rtol=2e-5, atol=2e-6)


def test_windowed_projection_publication(cpu_kernels):
    fn = cpu_kernels.ck_linear_rows_panel32_checked
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t] * 5 + [ctypes.c_size_t] * 3
    m, k, n = 293, 37, 928
    rng = np.random.default_rng(6)
    x = rng.standard_normal((m, k), dtype=np.float32)
    w = rng.standard_normal((n, k), dtype=np.float32)
    packed = w.reshape(-1, 16, k).transpose(0, 2, 1).copy()
    bias = rng.standard_normal(n, dtype=np.float32)
    out = np.empty((m, n), np.float32)
    stage = np.empty_like(out)
    args = [
        val
        for arr in (x, packed, bias, out, stage)
        for val in (arr.ctypes.data, arr.size)
    ]
    assert fn(*args, m, k, n) == 0
    np.testing.assert_allclose(out, x.astype(float) @ w.T + bias, rtol=1e-5, atol=1e-5)
    saved = out.copy()
    x[-1, -1] = np.nan
    assert fn(*args, m, k, n) == -1
    np.testing.assert_array_equal(out, saved)
