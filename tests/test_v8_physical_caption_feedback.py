"""Test the offline critic, selection boundaries and Cosmos handoff."""

import json
from pathlib import Path

import pytest

from tests.benchmark_cosmos_physics import NEGATIVE, POSITIVE
from version.v8.scripts.physical_caption_feedback_v8 import evolve, render, critique


@pytest.fixture
def data():
    path = (
        Path(__file__).resolve().parents[1]
        / "version/v8/test_assets/physical_captions.json"
    )
    return json.loads(path.read_text())


def test_missing_unsupported_and_rejected(data):
    report = evolve(data)
    assert report["policy"] == {"grasp": True, "sliding": False}
    assert report["training_remaining"]["missing"] == [("t3", "bounce")]
    assert report["test_after"]["micro_f1"] == pytest.approx(2 / 3)
    assert [r["validation_f1"] for r in report["history"]] == [2 / 3, 1]
    assert render(data["rules"], report["policy"], ["blue_block_pickup"]) == {
        "positive": POSITIVE[1],
        "negative": NEGATIVE[1],
    }
    with pytest.raises(ValueError, match="no supported"):
        render(data["rules"], report["policy"], ["fall"])


def test_held_out_cannot_change_selection(data):
    before = evolve(data)
    for row in data["test"]:
        row["claims"] = ["sliding"]
    after = evolve(data)
    assert before["history"] == after["history"]
    assert before["test_after"] != after["test_after"]


def test_split_overlap_and_unknown_claim(data):
    data["test"][0]["recording"] = "t1"
    with pytest.raises(ValueError, match="duplicate"):
        evolve(data)
    data["test"][0]["recording"] = "new"
    data["test"][0]["claims"] = ["fabricated"]
    with pytest.raises(ValueError, match="unknown"):
        evolve(data)


def test_no_claims_or_training_errors(data):
    for split in ("train", "validation", "test"):
        for row in data[split]:
            row["claims"] = row["baseline"] = []
    assert critique(data["train"], data["rules"], {})["micro_f1"] == 1.0
    assert evolve(data)["history"] == []
