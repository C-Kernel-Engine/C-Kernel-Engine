"""Opt-in released fixed-pass decision acceptance at full checkpoint scale."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from version.v8.decision.run_inkling_decision_bf16_request import compare_scores, run


@pytest.mark.parametrize(("passes", "question_id", "count", "digest"), [
    (1, "eligible", 2, "f70c8af5112ff18e27a97b3b9ccf4502590301dba96954329c9b6d097accad84"),
    (2, "action", 3, "a842c0cd8ef2acddfd0ec16b8fdc653fccff6615402e061819cf5dcec1aea49b"),
])
def test_released_full_request(tmp_path, passes, question_id, count, digest):
    if os.environ.get("CK_INKLING_DECISION_FULL_REQUEST") != "1":
        pytest.skip("set CK_INKLING_DECISION_FULL_REQUEST=1 for the full checkpoint lane")
    checkpoint = Path(os.environ["CK_INKLING_DECISION_CHECKPOINT"])
    oracle = Path(os.environ["CK_INKLING_DECISION_BACKBONE_CAPTURE"])
    data = json.loads((oracle / f"loop-{passes}.json").read_text())
    assert list(data["questions"]) == [question_id], "expected a matching single-question publisher capture"
    with (oracle / f"loop-{passes}.npz").open("rb") as archive:
        assert hashlib.file_digest(archive, "sha256").hexdigest() == digest
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as expected:
            matching = [expected[name] for name in expected.files
                        if name.startswith("joint.") and name.endswith(".out") and expected[name].shape == (count,)]
            assert len(matching) == 1
            scores = matching[0]
    result = run(checkpoint, data["state"], data["questions"][question_id], tmp_path, passes=passes, trace=True)
    expected_keys = list(data["result"][question_id]["probabilities"])
    assert result["option_keys"] == expected_keys
    result["comparison"] = compare_scores(result["raw_scores"], scores)
    (tmp_path / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["comparison"]["status"] == "PASS", result


def test_score_comparison_rejects_matching_winner_with_wrong_logits():
    assert compare_scores([0.1, -0.2], [0.105, -0.205])["status"] == "PASS"
    mismatched = compare_scores([0.1, -0.2], [0.13, -0.205])
    assert mismatched["winner_matches"] and mismatched["status"] == "FAIL"
    assert compare_scores([0.1, 0.11], [0.11, 0.1])["status"] == "FAIL"
    with pytest.raises(ValueError, match="finite"):
        compare_scores([np.nan, 0.0], [0.1, 0.0])


def test_trace_comparison_localizes_the_first_difference():
    from version.v8.decision.compare_inkling_decision_trace import compare

    native = {"embedded": np.array([[0x3f80]], dtype=np.uint16), "first_layer_output": np.array([[0x4000]], dtype=np.uint16)}
    expected = {"embedded": np.array([[1.0]], dtype=np.float32), "first_layer_output": np.array([[1.5]], dtype=np.float32)}
    report = compare(native, expected)
    assert report["first_difference"] == "first_layer_output"
    assert report["layers"]["first_layer_output"]["max_abs"] == 0.5
    with pytest.raises(ValueError, match="missing first_layer_output"):
        compare({"embedded": native["embedded"]}, expected)
