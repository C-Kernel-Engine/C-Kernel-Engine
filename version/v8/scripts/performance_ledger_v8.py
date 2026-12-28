"""Append-only projection evidence. Historical records never authorize dispatch."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import math
from statistics import median
from pathlib import Path
import subprocess
import sys
import sqlite3
from contextlib import closing

ROOT = Path(__file__).resolve().parents[3]
SHARED = ROOT / "docs/notes/artifacts/performance-ledger"
SCHEMA = "cke.projection-experiment.v1"
RECIPES = {
    "q6-slab": ("plan_q6_slab", ("q6k_q8k",)),
    "vision-tiles": ("plan_vision_tiles", ("f16", "q8_0", "q8_0_q8_0_contract")),
    "q4-segments": ("plan_q4_segments", ()),
}


def database():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(os.environ.get("CK_PERFORMANCE_LEDGER") or cache / "ck-engine/performance-ledger.sqlite3")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def target():
    affinity = sorted(os.sched_getaffinity(0))
    info = Path("/proc/cpuinfo").read_text().split("\n\n")
    cpu_info = next((row for row in info if row and row.splitlines()[0].split(":")[-1].strip()
                     == str(affinity[0])), info[0])
    fields = dict(line.strip().split(":", 1) for line in cpu_info.splitlines() if ":" in line)
    caches = {}
    for cpu in affinity:
        for folder in sorted(Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*")):
            cache = {k: (folder / k).read_text().strip()
                     for k in ("type", "level", "size", "shared_cpu_list")}
            caches[tuple(cache.values())] = cache
    return dict(cpu={k.strip(): v.strip() for k, v in fields.items() if k.strip() in
                     ("model name", "stepping", "microcode", "flags", "Features")},
                affinity=affinity, caches=list(caches.values()),
                overrides={k: v for k, v in os.environ.items() if k.startswith(
                    ("CK_PREFILL_TILE_", "CK_Q6K_Q8K_", "CK_GEMM_", "CK_THREAD_",
                     "CK_ENABLE_Q6K_", "CK_DISABLE_Q6K_", "CK_FORCE_Q6K_", "CK_GEMV_"))})


def context(kind, engine):
    script, kernels = RECIPES[kind]
    paths = [ROOT / f"benchmarks/{script}.py", ROOT / "version/v8/src/ck_parallel_prefill_v8.c",
             ROOT / "version/v8/scripts/performance_planner_v8.py"]
    paths.extend(ROOT / f"src/kernels/gemm_kernels_{name}.c" for name in kernels)
    host = target()
    # Retain only a digest of execution overrides, never arbitrary environment values.
    overrides = host.pop("overrides")
    overrides.update({k: v for k, v in os.environ.items() if k.startswith(
        ("OMP_", "CK_Q4", "CK_ENABLE_", "CK_DISABLE_", "CK_FORCE_", "CK_DEBUG_", "CK_STRICT_"))})
    return dict(host, engine=digest(engine.read_bytes()),
                compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
                overrides_sha256=digest(canonical(overrides)),
                sources={p.name: digest(p.read_bytes()) for p in paths})


def key(kind, route, uses, pairs):
    if kind == "q6-slab":
        m, n, k, workers = route
        dtype, rows = "q6_slab", [m]
    elif kind == "vision-tiles":
        dtype, m, n, k, workers = route
        rows = [m]
    else:
        rows, n, k, workers = route
        dtype = "q4_k"
    return dict(planner=kind, dtype=dtype, rows=rows, n=n, k=k, workers=workers,
                uses=uses, pairs=pairs)


def record(identity, runs, *, revision=None):
    if revision is None:
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                               stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
    return dict(schema=SCHEMA, measured_utc=datetime.now(timezone.utc).isoformat(),
                revision=revision, context=identity, runs=runs)


def save(entry, path):
    """A single transaction per completed probe, outside the timed region."""
    raw = canonical(entry)
    identifier = digest(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS experiments_v1 (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS routes_v1 (
            dtype TEXT, n INTEGER, k INTEGER, id TEXT, PRIMARY KEY(dtype,n,k,id))""")
        db.execute("INSERT OR IGNORE INTO experiments_v1 VALUES (?, ?)", (identifier, raw.decode()))
        for run in entry["runs"]:
            spec = run["key"]
            db.execute("INSERT OR IGNORE INTO routes_v1 VALUES (?, ?, ?, ?)",
                       (spec["dtype"], spec["n"], spec["k"], identifier))
    return identifier


def stored(path, shapes):
    if not path.exists():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='experiments_v1'").fetchone():
            return
        if shapes is None:
            yield from db.execute("SELECT id,payload FROM experiments_v1")
        else:
            for shape in shapes:
                yield from db.execute("""SELECT id,payload FROM experiments_v1 JOIN routes_v1 USING(id)
                    WHERE dtype=? AND n=? AND k=?""", shape)


def read(shapes=None):
    from itertools import chain
    shared = ((p.stem, p.read_text()) for p in sorted(SHARED.glob("*.json")))
    seen = set()
    for identifier, raw in chain(shared, stored(database(), shapes)):
        entry = json.loads(raw)
        if not isinstance(entry, dict) or entry.get("schema") != SCHEMA or digest(canonical(entry)) != identifier:
            raise ValueError(f"invalid ledger record {identifier}")
        if identifier not in seen:
            yield identifier, entry
            seen.add(identifier)


def reasons(decision):
    if not decision["exact"]:
        return ["numerical mismatch"]
    if decision["selected"] != "default":
        return ["passed paired gates"]
    failed = [k for k in ("training_gain", "holdout_gain", "median_gain") if decision[k] < 1.05]
    if decision["holdout_wins"] * 5 < decision["holdout_count"] * 4:
        failed.append("holdout_wins")
    return failed or ["retained default"]


def workload_summary(workload):
    """Compare complete requests separately from the paired projection gate."""
    ids = workload["expected_ids"]
    if not ids or not all(type(token) is int and token >= 0 for token in ids):
        raise ValueError("invalid expected tokens")
    rates = {}
    for name, processes in workload["samples"].items():
        if not processes or any(len(process) < 2 for process in processes):
            raise ValueError("need first and repeated prompts for each process")
        for process in processes:
            for sample in process:
                if sample["ids"] != ids:
                    raise ValueError("workload token mismatch")
                if any(not math.isfinite(sample[k]) or sample[k] <= 0 for k in ("pp", "tg")):
                    raise ValueError("invalid workload throughput")
        rates[name] = dict(
            processes=len(processes),
            first_pp=median(process[0]["pp"] for process in processes),
            warm_pp=median(sample["pp"] for process in processes for sample in process[1:]),
            warm_tg=median(sample["tg"] for process in processes for sample in process[1:]))
    baseline, candidate = workload["comparison"]
    gain = {k: rates[candidate][k] / rates[baseline][k]
            for k in ("first_pp", "warm_pp", "warm_tg")}
    return dict(model=workload["model"], comparison=[baseline, candidate],
                tokens_per_second=rates, observed_ratio=gain, advisory_only=True)


def describe(identifier, entry, run):
    spec = run["key"]
    d = run["decision"]
    cpu = entry["context"]["cpu"].get("model name", "unknown")
    cmd = "taskset -c " + ",".join(map(str, entry["context"]["affinity"]))
    rows = " ".join(map(str, spec["rows"]))
    shape = (f"--shape {spec['dtype']} {rows}" if spec["planner"] == "vision-tiles"
             else f"--rows {rows} --uses {spec['uses']} --shape")
    if spec["planner"] == "q6-slab":
        shape = f"--shape {rows}"
    replay = (f"{cmd} make performance-plan-{spec['planner']} PLAN_ARGS=\"{shape} "
              f"{spec['n']} {spec['k']} --workers {spec['workers']} --iters {spec['pairs']}\"")
    baseline = {"q6_slab": "slab_m1", "q4_k": "eager x8", "q8": "2x4", "f16": "single row"}[spec["dtype"]]
    item = dict(id=identifier, baseline=baseline, revision=entry["revision"], measured_utc=entry["measured_utc"],
                cpu=cpu, candidate={"q6_slab": "slab_m4", "q4_k": "x16_4m"}.get(spec["dtype"], "4x4"),
                **spec, **d, reasons=reasons(d), replay=replay)
    if "workload" in entry:
        item["workload"] = workload_summary(entry["workload"])
    return item


def workload_note(summary):
    baseline, candidate = summary["comparison"]
    gains = summary["observed_ratio"]
    return (f"{summary['model']} {candidate} vs {baseline} (whole model, advisory only) "
            f"first prefill {gains['first_pp']:.3f}x, warm prefill {gains['warm_pp']:.3f}x, "
            f"warm decode {gains['warm_tg']:.3f}x")


def history(kind, routes, args, identity):
    requested = [key(kind, r, getattr(args, "uses", 1), args.iters) for r in routes]
    results = []
    shapes = {(r["dtype"], r["n"], r["k"]) for r in requested}
    for identifier, entry in read(shapes):
        for run in entry["runs"]:
            old = run["key"]
            for new in requested:
                if any(old[k] != new[k] for k in ("planner", "dtype", "n", "k")):
                    continue
                changed = [k for k in new if old[k] != new[k]]
                changed.extend(k for k, v in identity.items() if entry["context"].get(k) != v)
                results.append(dict(describe(identifier, entry, run), requested=new,
                                    differences=changed))
    return results


def preflight(kind, routes, args, engine):
    identity = context(kind, engine)
    prior = history(kind, routes, args, identity)
    notes = {workload_note(r["workload"]) for r in prior if "workload" in r
             and r["workers"] == r["requested"]["workers"] and r["rows"] == r["requested"]["rows"]}
    for note in sorted(notes):
        print(note, file=sys.stderr)
    if args.history_only:
        print(json.dumps(prior, indent=2))
        return None
    if prior:
        matched = sum(not r["differences"] for r in prior)
        print(f"Ledger: {matched} matching, {len(prior)-matched} related. "
              "Running explicit verification. Use --history-only to inspect without probing.", file=sys.stderr)
    return identity


def mismatch(kind, identity, route, uses, pairs, rep):
    """Record the failed pair without inventing a timing or relaxing the gate."""
    failure = dict(key=key(kind, route, uses, pairs),
                   decision=dict(selected="rejected", exact=False, failed_pair=rep))
    save(record(identity, [failure]), database())


def archive(kind, identity, runs):
    evidence = []
    for r in runs:
        if kind in ("vision-tiles", "q6-slab"):
            a, b = r["baseline"], r["tile"]
        else:
            a, b = r["samples"]["default"], r["samples"]["x16"]
        evidence.append(dict(key=key(kind, r["route"], r.get("uses", 1), len(a)),
                             decision=r["decision"], baseline_ms=[x["wall_ms"] for x in a],
                             candidate_ms=[x["wall_ms"] for x in b]))
    identifier = save(record(identity, evidence), database())
    print(f"Ledger: {identifier} in {database()}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default=os.getenv("PLAN_QUERY", ""))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--attach-workload", type=Path,
                        help="attach a whole-model comparison to a new copy of the exported trial")
    parser.add_argument("--export", help="write one full run by unique ID prefix")
    parser.add_argument("--directory", type=Path, default=Path("build"))
    args = parser.parse_args()
    if args.attach_workload and not args.export:
        parser.error("--attach-workload requires --export ID")
    if args.export:
        matches = [(i, e) for i, e in read() if i.startswith(args.export)]
        if len(matches) != 1:
            parser.error("need one unambiguous experiment ID")
        identifier, entry = matches[0]
        if args.attach_workload:
            workload = json.loads(args.attach_workload.read_text())
            workload_summary(workload)
            entry = dict(entry, workload=workload)
            identifier = save(entry, database())
        args.directory.mkdir(parents=True, exist_ok=True)
        path = args.directory / f"{identifier}.json"
        with path.open("x") as out:
            print(json.dumps(entry, indent=2, allow_nan=False), file=out)
        print(path)
        return
    rows = []
    for identifier, entry in read():
        for run in entry["runs"]:
            item = describe(identifier, entry, run)
            if all(term in json.dumps(item).lower() for term in args.query.lower().split()):
                rows.append(item)
    rows.sort(key=lambda r: r["measured_utc"], reverse=True)
    if args.json or os.getenv("PLAN_FORMAT") == "json":
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            gain = f"{r['holdout_gain']:.3f}x" if "holdout_gain" in r else "unavailable"
            print(f"{r['id'][:12]} {r['measured_utc']} {r['cpu']} {r['dtype']} "
                  f"{r['rows']} x {r['n']} x {r['k']} uses={r['uses']} "
                  f"{r['candidate']} -> {r['selected']} holdout={gain} ({', '.join(r['reasons'])})")
            print("  " + r["replay"])
            if "workload" in r:
                print("  " + workload_note(r["workload"]))
        if not rows:
            print("No recorded trials matched.")


if __name__ == "__main__":
    main()
