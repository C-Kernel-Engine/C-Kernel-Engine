"""Released text render, native decision, and repeat/rejection acceptance."""

import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from version.v8.decision.run_karpo_text_harness import Frontend, Session


@pytest.fixture
def assets():
    path = os.environ.get("CK_KARPO_HARNESS_ASSETS")
    if not path:
        pytest.skip("set CK_KARPO_HARNESS_ASSETS to the asset specification for the real release")
    return {key: Path(value) for key, value in json.loads(Path(path).read_text()).items()}


def cases(assets):
    directory = assets["reference"]
    for i in range(2):
        capture = directory / f"request-{i}"
        yield (json.loads((capture / "report.json").read_text())["request"], capture / "markers.npz")


def test_publisher_token_ids_and_marker_escape(assets):
    frontend = Frontend(assets["checkpoint"], assets["publisher"])
    for request, packet in cases(assets):
        tokens, markers, options = frontend.prepare(request, context=512, max_questions=8)
        with np.load(packet, allow_pickle=False) as reference:
            np.testing.assert_array_equal(tokens, reference["ids"])
            np.testing.assert_array_equal(markers, reference["markers"])
            np.testing.assert_array_equal([len(group) for group in options], reference["counts"])
        literal = copy.deepcopy(request)
        literal["state"] += " This is literal text: <|fim_suffix|>."
        _, escaped, _ = frontend.prepare(literal, context=512, max_questions=8)
        assert len(escaped) == len(markers)


def test_generated_native_text_against_publisher(assets, tmp_path):
    before = set(sys.modules)
    inputs = list(cases(assets))
    with Session(assets["checkpoint"], assets["publisher"], assets["bundle"],
                 assets["weights"], tmp_path / "head", max_questions=8) as session:
        outputs = []
        for request, packet in inputs:
            result = session.decide(request)
            outputs.append(result)
            assert list(result["questions"]) == list(request["questions"])
            with np.load(packet, allow_pickle=False) as reference:
                np.testing.assert_array_equal(result["token_ids"], reference["ids"])
                np.testing.assert_array_equal(result["marker_positions"], reference["markers"])
                for i, (key, observed) in enumerate(result["questions"].items()):
                    count = int(reference["counts"][i])
                    scores = reference["scores"][i, :count]
                    probs = reference["probabilities"][i, :count]
                    actual_scores = np.array([option["score"] for option in observed["options"]])
                    actual_probs = np.array([option["probability"] for option in observed["options"]])
                    ids = [option["id"] for option in observed["options"]]
                    assert ids == session.frontend.protocol.options(request["questions"][key])[0]
                    print(key, "max raw/prob error",
                          np.max(np.abs(actual_scores - scores)), np.max(np.abs(actual_probs - probs)))
                    np.testing.assert_allclose(actual_scores, scores, rtol=0, atol=0.06)
                    np.testing.assert_allclose(actual_probs, probs, rtol=0, atol=0.001)
                    assert observed["selected"] == ids[int(probs.argmax())]
        first = inputs[0][0]
        oversized = {**first, "state": "bounded " * (session.context + 1)}
        with pytest.raises(ValueError, match="bundle capacity"):
            session.decide(oversized)
        with pytest.raises(ValueError, match="text requests only"):
            session.decide({**first, "images": ["example.jpg"]})
        assert session.decide(first) == outputs[0]
    assert {"transformers", "torch"}.isdisjoint(set(sys.modules) - before)
