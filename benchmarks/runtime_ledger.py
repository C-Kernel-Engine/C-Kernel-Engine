"""Append immutable measurements to the CKE performance ledger outside timed regions."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RIVALS = ("cke", "llama.cpp", "ik_llama.cpp")


def database():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(os.environ.get("CK_PERFORMANCE_LEDGER") or cache / "ck-engine/performance-ledger.sqlite3")


def fingerprint(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def host():
    cpu = next((line.partition(":")[2].strip() for line in
                Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return dict(cpu=cpu, affinity=sorted(os.sched_getaffinity(0)),
                measured_utc=datetime.now(timezone.utc).isoformat(),
                revision=revision.stdout.strip() if not revision.returncode else None)


def require_trial_metadata(trial, **expected):
    """Check the recorded benchmark cohort before comparing selected trials."""
    for field, value in expected.items():
        if field not in trial or trial[field] != value:
            raise ValueError(f"incompatible trial metadata: {field}")


def read_trial(db, key, phase, excluded):
    """Validate the shared ledger envelope without importing any calibration code."""
    row = db.execute("SELECT payload FROM runtime_trials_v1 WHERE id=?", (key,)).fetchone()
    if key in excluded or not row or hashlib.sha256(row[0].encode()).hexdigest() != key:
        raise ValueError('missing, superseded or corrupt trial')
    trial = json.loads(row[0])
    if trial['phase'] != phase:
        raise ValueError('unexpected trial type')
    return trial


def summarize(samples, verified):
    medians = {}
    for name, values in samples.items():
        if not values or not all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"invalid seconds for {name}")
        medians[name] = statistics.median(values)
    result = dict(median_seconds=medians, verdict="unscored")
    if verified is not True or not all(name in samples for name in RIVALS):
        return result
    lengths = {len(samples[name]) for name in RIVALS}
    if len(lengths) != 1 or min(lengths) < 5:
        return result
    ratios = {name: medians["cke"] / medians[name] for name in RIVALS[1:]}
    ratio = max(ratios.values())
    return dict(result, latency_ratios=ratios, ratio_to_fastest=ratio,
                verdict="within_5pct" if ratio <= 1.05 else "gap")


def save(family, phase, context, samples, evidence, *, verified=False, path=None):
    if not family or not phase or not context.get("cpu") or not context.get("affinity"):
        raise ValueError("family, phase, CPU and affinity are required")
    result = summarize(samples, verified)
    raw = json.dumps(dict(family=family, phase=phase, context=context, samples_seconds=samples,
                          evidence=evidence, verified=verified, summary=result),
                     allow_nan=False, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(raw.encode()).hexdigest()
    path = path or database()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS runtime_trials_v1(
            id TEXT PRIMARY KEY, recorded_utc TEXT DEFAULT CURRENT_TIMESTAMP,
            family TEXT NOT NULL, phase TEXT NOT NULL, cpu TEXT NOT NULL,
            verdict TEXT NOT NULL, ratio REAL, payload TEXT NOT NULL)""")
        db.execute("""INSERT OR IGNORE INTO runtime_trials_v1
            (id,family,phase,cpu,verdict,ratio,payload) VALUES (?,?,?,?,?,?,?)""",
                   (key, family, phase, context["cpu"], result["verdict"],
                    result.get("ratio_to_fastest"), raw))
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family")
    parser.add_argument("--export", metavar="ID")
    parser.add_argument("--database", type=Path, default=database())
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if args.export:
            row = db.execute("SELECT payload FROM runtime_trials_v1 WHERE id=?", (args.export,)).fetchone()
            if not row or hashlib.sha256(row[0].encode()).hexdigest() != args.export:
                parser.error("missing or corrupt trial")
            print(row[0])
            return
        excluded = ""
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_trial_corrections_v1'").fetchone():
            excluded = "AND id NOT IN (SELECT invalid_id FROM runtime_trial_corrections_v1 WHERE invalid_id IS NOT NULL)"
        for row in db.execute(f"""SELECT id,family,phase,cpu,verdict,ratio FROM runtime_trials_v1
                                WHERE (? IS NULL OR family=?) {excluded} ORDER BY recorded_utc DESC,id""",
                              (args.family, args.family)):
            print(*row, sep="\t")


if __name__ == "__main__":
    main()
