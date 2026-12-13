"""Compact vocabulary IDs must address exactly the original lexical rows."""

import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.package_clef_head import compact_output_rows


@pytest.mark.parametrize("ids", [[], [0.5], ["1"], [True]])
def test_invalid_token_types(tmp_path, ids):
    with pytest.raises(ValueError, match="integer"):
        compact_output_rows(tmp_path, ids)


def test_unpinned_index(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(ValueError, match="index mismatch"):
        compact_output_rows(tmp_path, [0])


def test_compact_release(tmp_path):
    from safetensors import safe_open

    path = os.environ.get("CKE_CLEF2_CHECKPOINT")
    if not path:
        pytest.skip("set CKE_CLEF2_CHECKPOINT for pinned output rows")
    root = Path(path)
    ids = np.array([[15, 4, 0], [4, 2, 15]], dtype="i8")
    rows, local = compact_output_rows(root, ids)
    assert rows.shape == (4, 2048) and rows.dtype == np.float32
    assert local.dtype == np.int32
    np.testing.assert_array_equal(local, [[3, 2, 0], [2, 1, 3]])
    shard = root / "model-00032-of-00033.safetensors"
    with safe_open(shard, framework="pt") as src:
        expected = src.get_slice("lm_head.weight")[:16].float().numpy()
    np.testing.assert_array_equal(rows[local], expected[ids])
    for invalid in ([-1], [248320], np.arange(65537)):
        with pytest.raises(ValueError, match="vocabulary"):
            compact_output_rows(root, invalid)
    name = "model.safetensors.index.json"
    (tmp_path / name).write_bytes((root / name).read_bytes())
    with shard.open("rb") as stream:
        size = stream.read(8)
        header = stream.read(int.from_bytes(size, "little"))
    partial = tmp_path / shard.name
    partial.write_bytes(size + header)
    with pytest.raises(ValueError, match="truncated"):
        compact_output_rows(tmp_path, [0])
    partial.write_bytes(size + header[:-1] + b"x")
    with pytest.raises(ValueError, match="header mismatch"):
        compact_output_rows(tmp_path, [0])
    partial.write_bytes(size + header + b"\x80\x7f" * 2048)
    with pytest.raises(ValueError, match="nonfinite"):
        compact_output_rows(tmp_path, [0])
