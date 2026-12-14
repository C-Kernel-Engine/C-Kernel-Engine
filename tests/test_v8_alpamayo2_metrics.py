"""Independent analytical and finite-difference checks for the generated diagnostics."""

import ctypes
import subprocess

import numpy as np
import pytest

from version.v8.alpamayo2.generate import HERE
from tests.replay_v8_alpamayo2 import measure, straight_review


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = tmp_path_factory.mktemp("metrics") / "metrics.so"
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-O3",
            "-x",
            "c",
            HERE / "trajectory.h",
            "-lm",
            "-o",
            path,
        ],
        check=True,
    )
    return ctypes.CDLL(str(path))


def poses(x, y, yaw):
    xyz = np.zeros((64, 3), np.float32)
    xyz[:, 0] = x
    xyz[:, 1] = y
    matrix = np.tile(np.eye(3, dtype=np.float32), (64, 1, 1))
    matrix[:, 0, 0] = matrix[:, 1, 1] = np.cos(yaw)
    matrix[:, 1, 0] = np.sin(yaw)
    matrix[:, 0, 1] = -np.sin(yaw)
    return dict(xyz=xyz, rot=matrix)


@pytest.mark.parametrize("step", [0, 0.25])
def test_uniform(library, step):
    result = measure(library, poses(step * np.arange(1, 65), 0, 0))
    assert result.pop("peak_speed_m_s") == step * 10
    assert result.pop("path_m") == step * 64
    assert set(result.values()) == {0}


def test_wrapped_turn(library):
    yaw = np.arange(1, 65) * 0.1
    result = measure(library, poses(np.sin(yaw), 1 - np.cos(yaw), yaw))
    assert result["net_yaw_rad"] == pytest.approx(6.4)
    assert result["peak_yaw_rate_rad_s"] == pytest.approx(1, abs=1e-6)
    assert result["max_course_heading_gap_rad"] < 2e-6
    assert straight_review(result, "Continue straight")["review"]
    assert straight_review(result, "Turn left") is None
    with pytest.raises(ValueError):
        straight_review(result, "Continue straight", 0)


def test_independent_derivatives(library):
    sample = poses(*np.random.default_rng(12).normal(size=(2, 64)), 0)
    result = measure(library, sample)
    rows = np.vstack((np.zeros((1, 2)), sample["xyz"][:, :2]))
    for key in ("peak_speed_m_s", "peak_acceleration_m_s2", "peak_jerk_m_s3"):
        rows = np.diff(rows, axis=0) * 10
        assert result[key] == pytest.approx(np.linalg.norm(rows, axis=1).max())


def test_invalid(library):
    sample = poses(0, 0, 0)
    sample["rot"][-1, 0, 0] = 0
    with pytest.raises(ValueError, match="status -3"):
        measure(library, sample)
    sample["xyz"][0, 1] = np.nan
    with pytest.raises(ValueError, match="status -2"):
        measure(library, sample)
