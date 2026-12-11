"""Exercise released PEE weight ingress and the generated projection boundary."""

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from version.v8.scripts.convert_gguf_to_bump_v8 import GGUFError
from version.v8.scripts.replay_nemotron35_transcribe_preencode_v8 import read_projection, run_projection


def write_fixture(path, matrix, *, architecture="pee"):
    def string(value):
        data = value.encode("ascii")
        return struct.pack("<Q", len(data)) + data

    def u32_field(key, value):
        return string(key) + struct.pack("<II", 4, value)

    storage = {"<f2": 1, "<f4": 0}[matrix.dtype.str]
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, 1, 4)
        + string("general.architecture") + struct.pack("<I", 8) + string(architecture)
        + u32_field("pee.asr.feat_in", 3)
        + u32_field("pee.asr.subsampling_factor", 2)
        + u32_field("pee.asr.d_model", 2)
        + string("asr.pre_encode.proj.weight")
        + struct.pack("<IQQIQ", 2, matrix.shape[1], matrix.shape[0], storage, 0)
    )
    path.write_bytes(header + b"\0" * (-len(header) % 32) + matrix.tobytes())


def reference(features, factor, weights):
    result = np.zeros(((len(features) + factor - 1) // factor, len(weights)), np.float64)
    for frame, values in enumerate(features):
        row, offset = divmod(frame, factor)
        section = slice(offset * features.shape[1], (offset + 1) * features.shape[1])
        result[row] += weights[:, section].astype(np.float64) @ values.astype(np.float64)
    return result


@pytest.mark.parametrize("dtype", ["<f2", "<f4"])
def test_generated_projection_preserves_frame_order_and_zero_tail(tmp_path, dtype):
    matrix = np.array([[1, -2, 3, 4, -5, 6], [7, -8, 9, 10, 11, -12]], dtype=dtype)
    matrix[0, 0] += 2**(-16 if dtype == "<f4" else -8)
    encoder = tmp_path / "encoder.gguf"
    write_fixture(encoder, matrix)
    channels, factor, weights, storage = read_projection(encoder, "asr")
    assert (channels, factor, storage) == (3, 2, "F16" if dtype == "<f2" else "F32")
    features = np.array([[1, 2, 3], [4, 5, 6], [-7, 8, 9]], dtype=np.float32)
    actual = run_projection(tmp_path / "build", features, factor, weights)
    expected = reference(features, factor, matrix)
    np.testing.assert_array_equal(actual, expected)
    assert not np.array_equal(actual[0], reference(features[[1, 0, 2]], factor, matrix)[0])


def test_rejects_wrong_artifact_geometry_and_truncated_payload(tmp_path):
    encoder = tmp_path / "encoder.gguf"
    matrix = np.ones((2, 6), dtype="<f2")
    write_fixture(encoder, matrix, architecture="nemotron_h_moe")
    with pytest.raises(GGUFError, match="not a decoder"):
        read_projection(encoder, "asr")
    write_fixture(encoder, matrix[:, :-1])
    with pytest.raises(GGUFError, match="incompatible projection"):
        read_projection(encoder, "asr")
    write_fixture(encoder, matrix)
    with encoder.open("r+b") as stream:
        stream.truncate(encoder.stat().st_size - 1)
    with pytest.raises(GGUFError, match="truncated GGUF payload"):
        read_projection(encoder, "asr")


@pytest.mark.parametrize(("branch", "width"), [("asr", 1280), ("diar", 512)])
def test_released_encoder_projection(tmp_path, branch, width):
    path = os.environ.get("CK_NEMOTRON35_TRANSCRIBE_ENCODER")
    if not path:
        pytest.skip("CK_NEMOTRON35_TRANSCRIBE_ENCODER is not configured")
    channels, factor, weights, storage = read_projection(Path(path), branch)
    assert (channels, factor, storage) == (128, 8, "F16")
    features = np.random.default_rng(501).normal(0, 0.25, (11, channels)).astype(np.float32)
    actual = run_projection(tmp_path / "build", features, factor, weights)
    assert actual.shape == (2, width)
    np.testing.assert_allclose(actual, reference(features, factor, weights), atol=2e-5, rtol=2e-5)
