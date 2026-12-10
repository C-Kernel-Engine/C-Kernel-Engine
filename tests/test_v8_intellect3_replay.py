"""Reject mismatched evidence and don't compare logits after free-running divergence."""

import numpy as np
import pytest

from version.v8.scripts.compare_intellect3_replay_v8 import metrics


def fixture():
    cke = np.array([[0, 3, 1], [0, 3, 2], [0, 4, 1], [0, 1, 9]], dtype=np.float32)
    oracle = np.array([[0, 3, 2], [0, 4, 5], [5, 2, 1]], dtype=np.float32)
    cke_rows = [{"position": i, "token_id": token, "argmax": int(row.argmax())}
                for i, (token, row) in enumerate(zip([0, 2, 1, 1], cke, strict=True))]
    note = {"ok": True, "tokens": [0, 2], "greedy_generated": [1, 2, 0],
            "tokens_before": [], "tokens_after": [0, 2], "prefix_token_count": 0,
            "prefix_text_pos": 0, "n_vocab": 3}
    return cke_rows, cke, note, oracle


def test_compares_first_diverging_prediction_then_stops():
    report = metrics(*fixture())
    assert [row["position"] for row in report["compared_rows"]] == [1, 2]
    assert report["first_sampling_divergence"] == {"position": 2, "cke": 1, "oracle": 2}
    assert report["different_history_positions"] == [3]


def test_rejects_different_forced_inputs_and_missing_rows():
    rows, logits, note, reference = fixture()
    with pytest.raises(ValueError, match="incomplete"):
        metrics(rows, logits, note, reference[:-1])
    rows[1]["token_id"] = 0
    with pytest.raises(ValueError, match="forced token"):
        metrics(rows, logits, note, reference)
