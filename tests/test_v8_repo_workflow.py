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


def test_long_gate(monkeypatch, tmp_path):
    import json
    import sqlite3
    from version.v8.scripts import bringup_checklist_v8 as gate

    assert gate.run_workflow("qwen2", None, tmp_path, 8)["status"] == "blocked"
    assert "future_decoder" in gate.workflow_scope(["future_decoder"])
    (tmp_path / "weights_manifest.json").write_text('{"model":"other"}')
    with pytest.raises(ValueError, match="model mismatch"):
        gate.run_workflow("qwen2", tmp_path, tmp_path, 8)
    (tmp_path / "weights_manifest.json").write_text('{"model":"qwen2"}')
    (tmp_path / "layout_decode.json").write_text('{"config":{"context_length":32768}}')
    for name in ("libmodel.so", "libckernel_engine.so", "weights.bump"):
        (tmp_path / name).write_bytes(b"fixture")

    original = gate.subprocess.run

    def execute(cmd, **kwargs):
        if "--prompt" not in cmd:
            return original(cmd, **kwargs)
        target = int(cmd[cmd.index("--prompt") + 1])
        budget = int(cmd[cmd.index("--output-tokens") + 1])
        with open(cmd[-1], "x") as f:
            for i in range(6):
                count = (target, target+50, 100)[i % 3]
                reused = target+1 if i == 1 else 0
                state = dict(request_id=i, previous_request_id=i-1, committed_tokens=count+1,
                             committed_generated_tokens=1, reused_tokens=reused,
                             suffix_tokens=count-reused, decode_prompt_rows=0)
                print(json.dumps(dict(mode="resident" if i < 3 else "cold",
                                      stage=("scan", "tool", "compact")[i % 3],
                                      input_tokens=count, output_tokens=2, state=state,
                                      target=target, budget=budget, capacity=32768,
                                      prompt_sha256=str(count), output_sha256="same",
                                      wall_ms=3, prefill_ms=1, decode_ms=1)), file=f)
        return gate.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(gate.subprocess, "run", execute)
    db = tmp_path / "history.sqlite3"
    report = gate.run_workflow("qwen2", tmp_path, tmp_path, 8, db)
    assert report["status"] == "pass"
    assert report["cases"]["32768"]["status"] == "outside_capacity"
    assert report["cases"]["100000"]["status"] == "outside_capacity"
    with sqlite3.connect(db) as con:
        rows = json.loads(con.execute("SELECT traces FROM repo_workflows_v1").fetchone()[0])["10000"]
    rows[0]["wall_ms"] = 4
    assert gate.validate_workflow(rows, 10000, 128, 32768)["status"] == "fail"
    rows[0]["wall_ms"] = -1
    with pytest.raises(ValueError, match="timing"):
        gate.validate_workflow(rows, 10000, 128, 32768)
    with pytest.raises(ValueError, match="complete"):
        gate.validate_workflow(rows[:-1], 10000, 128, 32768)
