"""Check accounting and matched cold inputs without model weights."""
import pytest

from benchmarks.replay_repo_workflow import fit, summarize, workflow


def test_token_budget():
    assert len(fit(len, "x" * 2000, 1024)) == 1024
    with pytest.raises(ValueError):
        fit(len, "x", 10000)


def test_workflow(monkeypatch):
    inputs, reports = [], []

    def measure(client, stage, owner, prompt, budget, count, capacity):
        inputs.append(prompt)
        reused = 1025 if stage == "tool" and owner == "resident" else 0
        state = dict(request_id=len(inputs), previous_request_id=len(inputs)-1,
                     committed_tokens=len(prompt)+1, reused_tokens=reused, suffix_tokens=len(prompt)-reused,
                     decode_prompt_rows=0)
        return dict(state=state, output_sha256="same", prompt_sha256=prompt, stage=stage,
                    wall_ms=1 if reused else 3, prefill_ms=0 if reused else 2,
                    decode_ms=1, input_tokens=len(prompt), output_tokens=1), owner

    monkeypatch.setattr("benchmarks.replay_repo_workflow.measure", measure)
    workflow(None, len, "x" * 2048, 1024, 1, 8192, reports.append)
    assert inputs[:3] == inputs[3:]
    assert "resident" in inputs[1]
    result = summarize(reports)
    assert result["speedup"] == 9/7
    assert result["resident"]["reused_tokens"] == 1025
    assert result["cold"]["reused_tokens"] == 0
    reports[1]["state"]["reused_tokens"] += 1
    with pytest.raises(ValueError, match="committed boundary"):
        summarize(reports)
    reports[1]["state"]["reused_tokens"] -= 1
    reports[4]["output_sha256"] = "different"
    assert summarize(reports)["speedup"] is None
    reports[3]["state"]["reused_tokens"] = 1
    with pytest.raises(ValueError):
        summarize(reports)
    with pytest.raises(ValueError):
        summarize(reports[:-1])
