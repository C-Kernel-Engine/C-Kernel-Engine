"""Regression tests for the candidate boundary and offline comparison."""

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

from check_replay import compare


def test_isolated_runner():
    root = Path(__file__).resolve().parents[2]
    runner = "benchmarks/lingsante/run.py"
    subprocess.run([sys.executable, "-I", "-S", runner, "--help"], cwd=root, check=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/audit_model_runtime_dependencies.py",
            "--candidate",
            runner,
        ],
        cwd=root,
        check=True,
    )


def test_replay_rejects_drift(tmp_path):
    scores = np.zeros(157184, dtype="<f4")
    scores[2] = 1
    for name in ("fp8-0", "continuation", "0", "1"):
        scores.tofile(tmp_path / f"{name}.f32")
    ids = list(range(8))
    reference = [dict(tokens=[1])]
    for i in range(72):
        reference.append(dict(layer=i, ids=[ids] if i >= 4 else []))
    (tmp_path / "fp8.log").write_text("\n".join(map(json.dumps, reference)))
    rows = []
    for step in range(2):
        rows.extend(
            dict(step=step, layer=i, ids=ids if i >= 4 else []) for i in range(72)
        )
        rows.append(dict(step=step, token=step + 1, next_id=2))
    log = tmp_path / "native.log"

    def run():
        log.write_text("\n".join(map(json.dumps, rows)))
        return compare(tmp_path, tmp_path, log)

    assert run()["first_step_routes_matched"] == 544
    rows[4]["ids"] = ids[::-1]
    with pytest.raises(ValueError, match="routing mismatch"):
        run()
    rows[4]["ids"] = ids
    scores[7] = 0.01
    scores.tofile(tmp_path / "1.f32")
    with pytest.raises(ValueError):
        run()
