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
