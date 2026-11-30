"""Check the Strands BF16 fold and generated trained-backbone readout."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.prepare_strands_bf16_backbone import digest, merge_tensor
from version.v8.decision.run_strands_adapted_replay import replay, unpack_requests


def test_lora_fold_bf16_rounding_and_geometry():
    base = np.array([[0x3F80, 0x4000], [0xBF80, 0x0000]], dtype=np.uint16)
    a = np.array([[0.125, 0.25]], dtype=np.float32)
    b = np.array([[0.5], [-1]], dtype=np.float32)
    result = merge_tensor(base, a, b, scale=2.0)
    widened = (result.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_array_equal(widened, [[1.125, 2.25], [-1.25, -0.5]])
    tie = merge_tensor(np.array([[0x3F80]], dtype=np.uint16),
                       np.array([[2 ** -8]], dtype=np.float32),
                       np.ones((1, 1), dtype=np.float32), scale=1.0)
    np.testing.assert_array_equal(tie, [[0x3F80]])
    with pytest.raises(ValueError, match="dimensions|incompatible"):
        merge_tensor(base, a.T, b, scale=2.0)
    with pytest.raises(ValueError, match="nonfinite"):
        merge_tensor(base, a * np.inf, b, scale=2.0)


def test_encoded_questions_reject_invalid_padding_and_positions():
    tokens = np.array([[12, 13, 14, 0], [19, 40, 0, 0]])
    levels = np.array([[1, 1, 1, 0], [1, 1, 0, 0]])
    options = np.array([[0, 1], [1, -1]])
    counts = np.array([2, 1])
    result = list(unpack_requests(tokens, levels, options, counts, context=3))
    np.testing.assert_array_equal(result[0][0], [12, 13, 14])
    np.testing.assert_array_equal(result[1][1], [1])
    with pytest.raises(ValueError, match="capacity"):
        list(unpack_requests(tokens, levels, options, counts, context=2))
    levels[0] = [1, 0, 1, 0]
    with pytest.raises(ValueError, match="padding"):
        list(unpack_requests(tokens, levels, options, counts, context=3))
    levels[0] = [1, 1, 1, 0]
    options[0, 1] = 3
    with pytest.raises(ValueError, match="positions"):
        list(unpack_requests(tokens, levels, options, counts, context=3))


def test_pinned_adapted_backbone_pointer_replay(tmp_path):
    spec = os.environ.get("CK_STRANDS_ADAPTED_REPLAY")
    if not spec:
        pytest.skip("pinned Strands model, generated build and two oracle captures unavailable")
    assets = {name: Path(value) for name, value in json.loads(Path(spec).read_text()).items()}
    references = {
        "peft": "92220421516ba08e2b33ccf29043022b6ecdb899e4bddf660cd85d17c89bf94c",
        "merged": "6ca02b1b304f80d3491de108161654301ec391bf74f1d78898d70dbc467de4eb",
    }
    with np.load(assets["peft"], allow_pickle=False) as encoded:
        native = replay(assets["bundle"], assets["weights"], assets["head"], tmp_path / "native", encoded)
        repeated = replay(assets["bundle"], assets["weights"], assets["head"], tmp_path / "repeated", encoded)
    np.testing.assert_array_equal(native["scores"], repeated["scores"])
    assert native["counts"] == [2, 3]
    starts = np.cumsum([0, *native["counts"]])
    for name, identity in references.items():
        assert digest(assets[name]) == identity
        with np.load(assets[name], allow_pickle=False) as packet:
            expected = np.concatenate([row[:count] for row, count in zip(packet["scores"], native["counts"])])
        error = np.max(np.abs(native["scores"] - expected))
        print(f"{name} raw-score max abs {error:.9g}")
        np.testing.assert_allclose(native["scores"], expected, atol=0.03, rtol=0)
        for first, end in zip(starts, starts[1:]):
            assert native["scores"][first:end].argmax() == expected[first:end].argmax()
