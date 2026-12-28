import sqlite3

import numpy as np
import pytest

from benchmarks import runtime_ledger as ledger
from benchmarks.compare_runtime_gqa import compare


def samples(cke=1.05):
    return {"cke": [cke]*6, "llama.cpp": [2.0]*6, "ik_llama.cpp": [1.0]*6}


def test_faster_reference_and_threshold():
    assert ledger.summarize(samples(), True)["verdict"] == "within_5pct"
    assert ledger.summarize(samples(1.051), True)["verdict"] == "gap"
    assert ledger.summarize(samples(0.55), True)["verdict"] == "within_5pct"
    assert ledger.summarize(samples(), False)["verdict"] == "unscored"
    trials = samples()
    trials["ik_llama.cpp"].pop()
    assert ledger.summarize(trials, True)["verdict"] == "unscored"
    trials.pop("ik_llama.cpp")
    assert ledger.summarize(trials, True)["verdict"] == "unscored"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 0, True])
def test_invalid_seconds(value):
    with pytest.raises(ValueError):
        ledger.summarize(samples(value), True)


def test_preserve_existing_and_idempotent(tmp_path, monkeypatch):
    path = tmp_path / "history.sqlite3"
    monkeypatch.setenv("CK_PERFORMANCE_LEDGER", str(path))
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE experiments_v1(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO experiments_v1 VALUES ('old')")
    args = ("family", "append", dict(cpu="fixture", affinity=[0]), samples(), {"seed": 4})
    key = ledger.save(*args, verified=True)
    assert key == ledger.save(*args, verified=True)
    assert key != ledger.save(*args)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id FROM experiments_v1").fetchall() == [("old",)]
        assert db.execute("SELECT verdict, ratio FROM runtime_trials_v1 ORDER BY rowid").fetchall() == [
            ("within_5pct", 1.05), ("unscored", None)]


def test_drift_and_nonfinite():
    data = np.zeros((2, 3, 4), dtype=np.float32)
    assert compare(data, data)["exact"]
    assert not compare(data, data + 0.003)["close"]
    with pytest.raises(ValueError):
        compare(data, data + np.nan)
