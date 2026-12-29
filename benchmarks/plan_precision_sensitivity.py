"""Queue single-boundary precision trials using X-Ray probe evidence only."""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from version.v8.scripts.performance_ledger_v8 import canonical, database, digest


def metric(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid MSE or scale")
    return value


def plan(report):
    if report["schema"] != "cke.xray.activation_qdq.v1":
        raise ValueError("unsupported sensitivity report")
    for key in ("checkpoint", "images", "labels"):
        if not re.fullmatch("[a-f0-9]{64}", report[key + "_sha256"]):
            raise ValueError("invalid identity")
    a, b = report["split"]
    if type(a) is not int or type(b) is not int or not 0 < a < b:
        raise ValueError("invalid calibration and probe split")
    for scale, zero in report["scales"].values():
        if not metric(scale) or type(zero) is not int or not 0 <= zero <= 255:
            raise ValueError("invalid U8 calibration")
    base = metric(report["probe_baseline_mse"])
    ranking = report["ranking"]
    if not ranking or not ranking.keys() <= report["scales"].keys():
        raise ValueError("missing calibrated intervention")
    rows = []
    for site, record in ranking.items():
        restored = metric(record["restored_logit_mse"])
        rows.append(dict(site=site, probe_mse_reduction=base-restored,
                         activation_mse=metric(record["activation_mse"])))
    rows.sort(key=lambda row: (-row["probe_mse_reduction"], row["site"]))
    best = rows[0]["probe_mse_reduction"]
    local = max(row["activation_mse"] for row in rows)
    if (not any(r["site"] == report["best_logits"] and r["probe_mse_reduction"] == best for r in rows)
            or metric(ranking[report["largest_local"]]["activation_mse"]) != local):
        raise ValueError("inconsistent ranking")
    return dict(report_sha256=digest(canonical(report)), evidence="simulated_u8", ranking=rows,
                queue=[r["site"] for r in rows if r["probe_mse_reduction"] > 0],
                control=report["largest_local"], advisory=True)


def record(path, report, native=None):
    proposal = plan(report)
    if native is not None and native["report_sha256"] != proposal["report_sha256"]:
        raise ValueError("native trial belongs to another report")
    payload = canonical(dict(report=report, proposal=proposal, native=native))
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS precision_trials_v1(
            id TEXT PRIMARY KEY, checkpoint TEXT, report TEXT, evidence TEXT, payload TEXT)""")
        db.execute("INSERT OR IGNORE INTO precision_trials_v1 VALUES (?,?,?,?,?)",
                   (digest(payload), report["checkpoint_sha256"], proposal["report_sha256"],
                    "native_mixed" if native else proposal["evidence"], payload.decode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    result = plan(report)
    path = database()
    if args.record:
        record(path, report)
    if args.history:
        result["history"] = []
        if path.exists():
            with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='precision_trials_v1'").fetchone():
                    result["history"] = [json.loads(row[0])["native"] for row in db.execute(
                        "SELECT payload FROM precision_trials_v1 WHERE report=? AND evidence='native_mixed'",
                        (result["report_sha256"],))]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
