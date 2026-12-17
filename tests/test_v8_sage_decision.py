"""Generated Sage decision readout and optional full publisher comparisons."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.replay_sage_decision import export_inputs, predict, publisher
from version.v8.decision.run_sage_decision import ROOT, load_inputs, readout


def test_candidate_boundaries(tmp_path):
    # Two different pre-marker rows. Padded score 100 must not enter the first softmax.
    hidden = np.array([[0x3F80, 0], [0, 0], [0, 0x3F80], [0, 0]], np.uint16)
    weights = np.array([[0x3F80, 0], [0, 0x3F80], [0x42C8, 0x4000]], np.uint16)
    scores, probs = readout(tmp_path, hidden, weights, [0, 2], [2, 3])
    np.testing.assert_array_equal(scores, [[1, 0, 100], [0, 1, 2]])
    for i, n in enumerate([2, 3]):
        expected = np.exp(scores[i, :n].astype(np.float64))
        np.testing.assert_allclose(probs[i, :n], expected / expected.sum(), atol=1e-7)
    assert probs[0, 2] == 0
    for positions, counts in [
        ([-1], [1]),
        ([3], [2]),
        ([2, 0], [1, 2]),
        ([0, 0], [1, 2]),
        ([0], [4]),
        ([0], [0]),
    ]:
        with pytest.raises(ValueError, match="marker contract"):
            readout(tmp_path, hidden, weights, positions, counts)


def test_unnamed_variant_rejected(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("another checkpoint")
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        publisher(tmp_path)


@pytest.mark.skipif(
    not os.getenv("CKE_SAGE_08B"), reason="local pinned Sage checkpoint required"
)
def test_published_requests(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    checkpoint = Path(os.environ["CKE_SAGE_08B"])
    api = publisher(checkpoint)
    engine = api.DecisionEngine(checkpoint=checkpoint, device="cpu")
    requests = [
        json.loads((ROOT / "tests/fixtures/sage_decision" / name).read_text())
        for name in ("support.json", "receipt.json")
    ]
    requests.append(
        {
            "state": "The alert is tagged bucket 62.",
            "questions": {
                "bucket": {
                    "type": "choice",
                    "instructions": "Select the matching bucket.",
                    "criteria": {str(i): "bucket " + str(i) for i in range(63)},
                },
                "fixed": {
                    "type": "choice",
                    "instructions": "Select only.",
                    "criteria": {"only": "Only allowed value"},
                },
            },
        }
    )
    for i, row in enumerate(requests):
        folder = tmp_path / str(i)
        folder.mkdir()
        packet = tmp_path / f"packet-{i}"
        result = predict(api, engine, row, folder, True, export=packet)
        hidden, weights, positions, counts = load_inputs(packet)
        assert hidden.shape == (result["input_tokens"], 1024)
        assert weights.shape == (max(counts), 1024)
        assert positions == result["positions"]
        assert list(result["answers"]) == list(row["questions"])
        assert result["verification"]["exact_candidate_logits"]
        assert result["verification"]["max_probability_error"] <= 1e-6
        if i == 2:
            assert result["answers"]["fixed"]["probabilities"] == {"only": 1.0}
    engine.backend.noncausal_layers = 0
    with pytest.raises(ValueError, match="noncausal"):
        predict(api, engine, requests[0], tmp_path, False)


def test_offline_readout_cli(tmp_path):
    import subprocess
    import sys

    hidden = np.zeros((4, 1024), np.uint16)
    weights = np.zeros((3, 1024), np.uint16)
    hidden[0, 0] = hidden[2, 1] = 0x3F80
    weights[:, :2] = [[0x3F80, 0], [0, 0x3F80], [0x42C8, 0x4000]]
    packet = tmp_path / "packet"
    export_inputs(packet, hidden, weights, [0, 2], [2, 3])
    run = subprocess.run(
        [sys.executable, str(ROOT / "version/v8/decision/run_sage_decision.py"), str(packet)],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    data = json.loads(run.stdout)
    assert data["calibrated"] is False
    assert [f["logits"] for f in data["fields"]] == [[1, 0], [0, 1, 2]]
    for f in data["fields"]:
        expected = np.exp(f["logits"])
        np.testing.assert_allclose(f["probabilities"], expected / expected.sum(), atol=1e-7)
    (packet / "weights.bf16").write_bytes(bytes(weights.nbytes))
    with pytest.raises(ValueError, match="weights.bf16"):
        load_inputs(packet)
