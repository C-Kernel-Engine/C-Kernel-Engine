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
    from tests.replay_sage_native import Frontend

    front = Frontend(checkpoint)
    for i, row in enumerate(requests):
        _, batch, expected = engine.backend.encode(api.validate_request(row))
        _, ids, pos, markers, _ = front.prepare(
            row, (16, 16) if row.get("images") else None
        )
        np.testing.assert_array_equal(ids, batch.input_ids[0].numpy())
        np.testing.assert_array_equal(markers, expected.numpy())
        np.testing.assert_array_equal(front.codes, engine.backend.code_ids)
        if row.get("images"):
            expected_positions, _ = engine.backend.model.model.get_rope_index(**batch)
            np.testing.assert_array_equal(pos[:3], expected_positions[:, 0].numpy())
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
        [
            sys.executable,
            str(ROOT / "version/v8/decision/run_sage_decision.py"),
            str(packet),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    data = json.loads(run.stdout)
    assert data["calibrated"] is False
    assert [f["logits"] for f in data["fields"]] == [[1, 0], [0, 1, 2]]
    for f in data["fields"]:
        expected = np.exp(f["logits"])
        np.testing.assert_allclose(
            f["probabilities"], expected / expected.sum(), atol=1e-7
        )
    (packet / "weights.bf16").write_bytes(bytes(weights.nbytes))
    with pytest.raises(ValueError, match="weights.bf16"):
        load_inputs(packet)


def test_generated_calibration(tmp_path):
    hidden = np.array([[0x3F80], [0], [0x3F80], [0]], np.uint16)
    weights = np.array([[0], [0x4000], [0xC37A], [0x42C8]], np.uint16)
    _, p = readout(tmp_path, hidden, weights, [0, 2], [3, 1], temperature=2)
    np.testing.assert_allclose(
        p, [[1 / (1 + np.e), np.e / (1 + np.e), 0, 0], [1, 0, 0, 0]], atol=1e-7
    )


def test_sage_positions():
    from tests.replay_sage_native import IMAGE, positions

    tokens = np.array([1] + [IMAGE] * 6 + [2, 3])
    np.testing.assert_array_equal(
        positions(tokens, (2, 3)),
        [
            [0, 1, 1, 1, 1, 1, 1, 4, 5],
            [0, 1, 1, 1, 2, 2, 2, 4, 5],
            [0, 1, 2, 3, 1, 2, 3, 4, 5],
            [0] * 9,
        ],
    )
    for grid in (None, (2, 4)):
        with pytest.raises(ValueError):
            positions(tokens, grid)
    with pytest.raises(ValueError):
        positions(np.array([IMAGE, 1, IMAGE]), (1, 2))


def test_sage_profile_preserves_recurrence():
    from version.v8.decision.build_sage_backbone import prefill_manifest

    template = json.loads((ROOT / "version/v8/circuits/qwen35.json").read_text())
    cfg = {
        "embed_dim": 1024,
        "num_layers": 24,
        "recurrent_qkv_weight_dtype": "bf16",
        "hybrid_block_pattern": (["recurrent"] * 3 + ["full_attention"]) * 6,
    }
    result = prefill_manifest({"config": cfg, "template": template})["template"]
    assert result["contract"]["attention_contract"]["causal"] is False
    assert (
        result["required_numerical_contracts"]
        == template["required_numerical_contracts"]
    )
    assert "prefill" in template["required_contracts"]["decoder.attention"]["phases"]
    assert "prefill" not in result["required_contracts"]["decoder.attention"]["phases"]
    cfg["hybrid_block_pattern"].reverse()
    with pytest.raises(ValueError):
        prefill_manifest({"config": cfg, "template": template})


def test_reject_conversion_drift(tmp_path):
    from types import SimpleNamespace as NS

    from tests.replay_sage_native import verify_decay_parameters

    torch = pytest.importorskip("torch")
    layer = NS(linear_attn=NS(A_log=torch.zeros(2)))
    model = NS(language_model=NS(layers=[layer]))
    oracle = NS(backend=NS(model=NS(model=model)))
    entries = [{"name": "layer.0.ssm_a", "shape": [2], "file_offset": 0}]
    bump = tmp_path / "weights.bump"
    values = -np.ones(2, np.float32)
    values.tofile(bump)
    verify_decay_parameters(entries, bump, oracle)
    values[1] = np.nextafter(values[1], np.float32(0))
    values.tofile(bump)
    with pytest.raises(ValueError, match="layer 0 decay conversion"):
        verify_decay_parameters(entries, bump, oracle)
