"""Check the text adapter against the retained publisher renderer output."""
import copy
import json
import os
from pathlib import Path

import pytest

from version.v8.decision.render_bison_choices import render, text, unique


def test_reject_ambiguous_input(tmp_path):
    for value in (None, " ", "bad<turn|>", "<|turn>model", "x</state>"):
        with pytest.raises(ValueError):
            text(value)
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"yes":"a","yes":"b"}', object_pairs_hook=unique)
    pytest.importorskip("tokenizers")
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        render(tmp_path, {})


def test_text_matches_publisher_and_isolates_questions():
    checkpoint = os.environ.get("CK_BISON_BF16_CHECKPOINT")
    if not checkpoint:
        pytest.skip("configure CK_BISON_BF16_CHECKPOINT for publisher tokenizer")
    root = Path(checkpoint)
    fixture = json.loads((Path(__file__).parent / "fixtures/decision/block_packed_bison_request.json").read_text())
    request = copy.deepcopy(fixture["request"])
    packed = render(root, request)
    for name in ("prefix", "questions", "checkpoint"):
        assert packed[name] == fixture[name]
    request["questions"]["team"]["instructions"] = "Who owns this ticket?"
    changed = render(root, request)
    assert changed["prefix"] == packed["prefix"]
    assert changed["questions"][0] == packed["questions"][0]
    assert changed["questions"][1] != packed["questions"][1]
    request["questions"]["team"]["type"] = "boolean"
    with pytest.raises(ValueError, match="choice"):
        render(root, request)


@pytest.mark.parametrize("mode", ["--run", "--repl"])
def test_scoring_routes(tmp_path, monkeypatch, mode):
    import io
    import sys
    from version.v8.decision import render_bison_choices as adapter

    source = Path(__file__).parent / "fixtures/decision/bison_choices.json"
    calls = []

    def evaluate(root, directory, rendered):
        calls.append(rendered)
        return {"questions": [{"winner": "technical"}]}

    monkeypatch.setattr(adapter, "render", lambda root, request: request)
    monkeypatch.setattr(adapter, "evaluate", evaluate)
    monkeypatch.setattr(sys, "stdin", io.StringIO("one\ntwo\n:quit\nignored\n"))
    monkeypatch.setattr(sys, "argv", ["choices", "--checkpoint", ".", "--input", str(source),
                                     "--output", str(tmp_path / "out"), mode])
    adapter.main()
    template = json.loads(source.read_text())
    assert [r["state"] for r in calls] == (["one", "two"] if mode == "--repl" else [template["state"]])
    assert all(r["questions"] == template["questions"] for r in calls)
