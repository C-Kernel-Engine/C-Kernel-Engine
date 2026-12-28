"""Discovery must work in a source checkout without building CKE."""
import json
import subprocess
import sys

from version.v8.scripts.discover_performance_planner_v8 import DRIVER, ROOT, inventory


def test_inventory():
    report = inventory()
    assert report["advisory_only"]
    assert "automatic compiler selection" in report["unavailable"]
    assert any("Preserve valid reductions" in p for p in report["policy"])
    assert (ROOT / report["guide"]).is_file()
    assert {"--profile", "--calibrate", "--from-lowered"} <= set(report["flags"])
    assert {e["kind"] for e in report["entries"]} == {"related", "planner"}
    for entry in report["entries"]:
        assert entry["source_available"], entry


def test_missing_targets_and_flags(tmp_path):
    (tmp_path / "Makefile").write_text("")
    driver = tmp_path / DRIVER
    driver.parent.mkdir()
    driver.write_text("raise RuntimeError('must not execute')")
    entry, = inventory(tmp_path, "cache roofline")["entries"]
    assert not entry["source_available"]
    assert {"performance-plan-q6", "--profile"} <= set(entry["missing"])


def discover(query, fmt="json", target="performance-planner-discovery"):
    return subprocess.run(["make", "--no-print-directory", target, "PYTHON=" + sys.executable,
                           "PLAN_FORMAT=" + fmt, "PLAN_QUERY=" + query],
                          cwd=ROOT, text=True, capture_output=True)


def test_machine_readable():
    result = discover("Cache ROOFLINE")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["schema"] == "cke.performance.discovery.v1"
    assert [entry["id"] for entry in report["entries"]] == ["hierarchy"]
    empty = discover("unknown-no-match")
    assert empty.returncode != 0
    assert json.loads(empty.stdout)["entries"] == []


def test_text_alias():
    result = discover("reduction", "text", "performance-planner-discover")
    assert result.returncode == 0, result.stderr
    assert "routing-exact" in result.stdout and "Advisory only" in result.stdout


def test_quantized_oracle_is_discoverable():
    entry, = inventory(query="llama.cpp Q5_0")["entries"]
    assert entry["source_available"] and entry["kind"] == "related"
    assert "make performance-plan-gemv" in entry["command"]
    assert "nonzero" in entry["summary"]


def test_cpu_placement_has_a_runnable_target():
    entry, = inventory(query="heterogeneous ARM")["entries"]
    assert entry["source_available"] and entry["id"] == "placement"
    assert "make performance-plan-placement" in entry["command"]


def test_ledger_shared_evidence_replays(monkeypatch, tmp_path):
    from version.v8.scripts import performance_ledger_v8 as ledger
    from version.v8.scripts.performance_planner_v8 import verified_tile_route
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(tmp_path / "absent.sqlite3"))
    entries = list(ledger.read())
    assert entries and not ledger.database().exists()
    for _, entry in entries:
        for run in entry["runs"]:
            tile = {"vision-tiles": "4x4", "q4-segments": "x16_4m", "q6-slab": "slab_m4"}[run["key"]["planner"]]
            if not run["decision"]["exact"]:
                assert run["decision"]["selected"] == "rejected"
                continue
            assert verified_tile_route(run["baseline_ms"], run["candidate_ms"],
                                       exact=True, tile=tile) == run["decision"]
    report = discover("q8 default", target="performance-ledger")
    assert report.returncode == 0, report.stderr
    assert any("holdout_gain" in row["reasons"] for row in json.loads(report.stdout))


def test_ledger_concurrency_and_preflight(monkeypatch, tmp_path, capsys):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    import sqlite3
    import pytest
    from version.v8.scripts import performance_ledger_v8 as ledger

    db = tmp_path / "ledger.sqlite3"
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(db))
    monkeypatch.setattr(ledger, "SHARED", tmp_path / "shared")
    identity = dict(cpu={"model name": "fixture"}, affinity=[2, 3], engine="a")
    route = ([4, 32], 4096, 4096, 2)
    spec = ledger.key("q4-segments", route, 2, 12)
    run = dict(key=spec, decision=dict(selected="rejected", exact=False, failed_pair=0))
    entries = [ledger.record(identity, [run], revision=str(i)) for i in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda entry: ledger.save(entry, db), entries * 2))
    assert len(list(ledger.read())) == 8
    args = SimpleNamespace(history_only=True, uses=2, iters=12)
    monkeypatch.setattr(ledger, "context", lambda *_: identity)
    assert ledger.preflight("q4-segments", [route], args, None) is None
    matches = json.loads(capsys.readouterr().out)
    assert len(matches) == 8 and all(not row["differences"] for row in matches)
    assert all(row["reasons"] == ["numerical mismatch"] for row in matches)
    args.uses = 1
    changed = ledger.history("q4-segments", [route], args, dict(identity, engine="b"))
    assert all(set(row["differences"]) == {"uses", "engine"} for row in changed)
    assert not ledger.history("q4-segments", [([4], 128, 4096, 2)], args, identity)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE experiments_v1 SET payload = '{}'")
    with pytest.raises(ValueError, match="invalid ledger record"):
        list(ledger.read())


def test_workload_history_is_advisory(tmp_path, monkeypatch, capsys):
    import pytest
    from version.v8.scripts import performance_ledger_v8 as ledger

    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(tmp_path / "local.sqlite3"))
    entries = [(i, e) for i, e in ledger.read() if "workload" in e and
               e["workload"]["model"].startswith("Muse Glimmer 1.5")]
    assert entries
    identifier, entry = entries[0]
    workload = entry["workload"]
    summary = ledger.workload_summary(workload)
    assert summary["advisory_only"]
    workers = entry["runs"][0]["key"]["workers"]
    assert summary["observed_ratio"]["warm_pp"] == pytest.approx(
        {8: 0.779, 16: 0.974}[workers], abs=0.001)
    path = tmp_path / "comparison.json"
    workload = dict(workload, model="test model")
    path.write_text(json.dumps(workload))
    monkeypatch.setattr(sys, "argv", ["ledger", "--export", identifier,
                        "--attach-workload", str(path), "--directory", str(tmp_path)])
    ledger.main()
    saved = json.loads(ledger.Path(capsys.readouterr().out.strip()).read_text())
    assert saved["workload"] == workload
    assert saved["runs"] == entry["runs"]
    sample = workload["samples"]["segment"][0][0]
    sample["ids"] = [1]
    with pytest.raises(ValueError, match="token mismatch"):
        ledger.workload_summary(workload)
    sample.update(ids=workload["expected_ids"], pp=float("inf"))
    with pytest.raises(ValueError, match="throughput"):
        ledger.workload_summary(workload)
