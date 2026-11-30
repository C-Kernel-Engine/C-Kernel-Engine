"""Exercise fresh requests through the pinned text protocol and generated Strands."""

import importlib.abc
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from version.v8.decision.run_strands_adapted_replay import Session
from version.v8.decision.run_strands_text_harness import decide, load_protocol, prepare


FIXTURE = Path(__file__).parent / "fixtures/decision/strands_fresh_requests.json"


class NoReferenceRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "peft"}:
            raise AssertionError(f"unexpected reference dependency: {fullname}")


def test_fresh_text_and_recovery(tmp_path, monkeypatch):
    spec = os.environ.get("CK_STRANDS_FRESH_REQUEST_ASSETS")
    if not spec:
        pytest.skip("released Strands text harness assets unavailable")
    assets = {key: Path(path) for key, path in json.loads(Path(spec).read_text()).items()}
    source = json.loads(FIXTURE.read_text())
    monkeypatch.setattr(sys, "meta_path", [NoReferenceRuntime(), *sys.meta_path])
    tokenizer, config = load_protocol(assets["checkpoint"])
    with Session(assets["bundle"], assets["weights"], assets["checkpoint"] / "head.safetensors",
                 tmp_path / "head") as session:
        initial = None
        for request, key in zip([*source, source[0]], ("a", "b", "a"), strict=True):
            oracle = assets[key]
            _, rendered, packet = prepare(request, tokenizer, session.context)
            actual = decide(session, request, tokenizer, config)
            with np.load(oracle / "head-0.npz", allow_pickle=False) as ref:
                mask = ref["attention_mask"].astype(bool)
                np.testing.assert_array_equal(packet["attention_mask"], mask)
                np.testing.assert_array_equal(packet["input_ids"][mask], ref["input_ids"][mask])
                np.testing.assert_array_equal(packet["opt_idx"], ref["opt_idx"])
                np.testing.assert_array_equal(packet["n_slots"], ref["n_slots"])
                for row, (name, question) in enumerate(zip(request["questions"], rendered, strict=True)):
                    trace = actual["trace"][name]
                    assert [option["id"] for option in trace["options"]] == list(question.slot_labels)
                    scores = ref["scores"][row, :question.n_slots]
                    observed_scores = [option["score"] for option in trace["options"]]
                    print(f"{key}.{name} raw-score max abs {np.max(np.abs(observed_scores - scores)):.9g}")
                    np.testing.assert_allclose(observed_scores, scores, atol=0.03, rtol=0)
                    assert trace["selected"] == question.slot_labels[int(scores.argmax())]
            answer = json.loads((oracle / "report.json").read_text())
            assert actual["usage"] == answer["usage"]
            for name, response in answer["answers"].items():
                if response["type"] == "choice":
                    assert actual["answers"][name]["choice"] == response["choice"]
                    for option in response["probabilities"]:
                        assert abs(actual["answers"][name]["probabilities"][option]
                                   - response["probabilities"][option]) < 0.015
                else:
                    assert abs(actual["answers"][name]["noul"] - response["noul"]) < 0.015
            if initial is None:
                initial = actual
                with pytest.raises(ValueError, match="text requests only"):
                    decide(session, {**request, "images": ["unsupported"]}, tokenizer, config)
                with pytest.raises(ValueError, match="exceeds the context window"):
                    decide(session, {**request, "state": "Large " * session.context}, tokenizer, config)
            elif key == "a":
                assert actual == initial
