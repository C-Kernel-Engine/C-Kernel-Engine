"""Offline guards for the full Edge replay and an optional published checkpoint run."""

import ctypes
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
    subprocess.run([sys.executable, "-m", "tests.replay_v8_alpamayo2", model, tmp_path], check=True)
    assert (tmp_path / "report.json").is_file()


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
