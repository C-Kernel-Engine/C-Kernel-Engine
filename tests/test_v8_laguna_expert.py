"""One unweighted Laguna-S expert using three verified GGUF ranges.

Set CK_LAGUNA_EXPERT_DIR to a directory containing the pinned GGUF or
the three slices named by their SHA-256. No network access during tests.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_q3_k_projection import PACKED_TYPES, check_mixed_expert, ggml_decode as ggml_decode
from version.v8.scripts.convert_gguf_to_bump_v8 import ggml_row_bytes


REPORT = Path(__file__).parents[1] / "version/v8/reports/laguna-s-mixed-expert.json"
PIN = json.loads(REPORT.read_bytes())


def test_expert_spans():
    """GGUF dimensions are [input, output, expert] with contiguous expert slabs."""
    assert PIN["expert"] == 0 and PIN["layer"] == 3
    assert set(PIN["tensors"]) == {"gate", "up", "down"}
    ranges = []
    for role, item in PIN["tensors"].items():
        assert item["tensor"] == f"blk.{PIN['layer']}.ffn_{role}_exps.weight"
        width, channels, count = item["dimensions"]
        assert count == PIN["expert_count"] == 256
        assert [width, channels] == ([1024, 3072] if role == "down" else [3072, 1024])
        assert item["ggml_type"] == PACKED_TYPES["iq3_xxs" if role == "down" else "iq1_m"]
        assert item["nbytes"] == channels * ggml_row_bytes(item["ggml_type"], width)
        start = item["offset"]
        end = start + count * item["nbytes"]
        assert 0 <= start < end <= PIN["size"]
        assert all(end <= low or high <= start for low, high in ranges)
        ranges.append((start, end))


def read_slice(directory, item):
    cached = directory / item["sha256"]
    if cached.is_file():
        with cached.open("rb") as f:
            data = f.read(item["nbytes"] + 1)
    else:
        path = directory / PIN["file"]
        assert path.stat().st_size == PIN["size"]
        with path.open("rb") as f:
            f.seek(item["offset"])
            data = f.read(item["nbytes"])
    if len(data) != item["nbytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError(f"invalid weight slice for {item['tensor']}")
    return np.frombuffer(data, dtype=np.uint8)


@pytest.mark.parametrize("data", [b"ab", b"xyz", b"abcd"])
def test_reject_invalid_slice(tmp_path, data):
    digest = hashlib.sha256(b"abc").hexdigest()
    (tmp_path / digest).write_bytes(data)
    with pytest.raises(ValueError, match="invalid weight slice"):
        read_slice(tmp_path, {"tensor": "test", "nbytes": 3, "sha256": digest})


@pytest.mark.skipif(not os.getenv("CK_LAGUNA_EXPERT_DIR"), reason="provide pinned Laguna-S expert ranges")
def test_laguna_mixed_expert(tmp_path, request):
    if not os.environ.get("CK_Q3_K_GGML_BASE"):
        pytest.fail("CK_LAGUNA_EXPERT_DIR replay requires CK_Q3_K_GGML_BASE")
    decode = request.getfixturevalue("ggml_decode")
    directory = Path(os.environ["CK_LAGUNA_EXPERT_DIR"])
    packed, dense, schema = {}, {}, {}
    for role, item in PIN["tensors"].items():
        key = "expert." + role
        width, channels, _ = item["dimensions"]
        dtype = "iq3_xxs" if role == "down" else "iq1_m"
        assert item["ggml_type"] == PACKED_TYPES[dtype]
        shape = [channels, width]
        assert item["nbytes"] == channels * ggml_row_bytes(item["ggml_type"], width)
        packed[key] = read_slice(directory, item)
        schema[key] = (shape, dtype.upper())
        dense[key] = decode(packed[key], shape, dtype)
        assert np.isfinite(dense[key]).all()
    inputs = np.random.default_rng(408).normal(0, 0.25, (3, 3072)).astype(np.float32)
    check_mixed_expert(tmp_path, inputs, schema, packed, dense)
