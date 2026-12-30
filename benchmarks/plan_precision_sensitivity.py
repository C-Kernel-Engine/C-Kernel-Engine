"""Queue single-boundary precision trials using X-Ray probe evidence only."""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from statistics import median

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.precision_qualification import decoder_summary, execution_identity, groups, index_builds, performance
from version.v8.scripts.performance_ledger_v8 import canonical, database, digest


def metric(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid MSE or scale")
    return value


def plan(report):
    if report["schema"] == "cke.precision.decoder.v1":
        return decoder_summary(report)
    text = report["schema"] == "cke.xray.text_qdq.v1"
    if not text and report["schema"] != "cke.xray.activation_qdq.v1":
        raise ValueError("unsupported sensitivity report")
    identities = ("checkpoint", "tokens", "library") if text else ("checkpoint", "images", "labels")
    for key in identities:
        if not re.fullmatch("[a-f0-9]{64}", report[key + "_sha256"]):
            raise ValueError("invalid identity")
    a, b = report["split"]
    if type(a) is not int or type(b) is not int or not 0 < a < b:
        raise ValueError("invalid calibration and probe split")
    for scale, zero in report["scales"].values():
        if not metric(scale) or type(zero) is not int or not 0 <= zero <= 255:
            raise ValueError("invalid U8 calibration")

    ranking = report["ranking"]
    if not ranking or not ranking.keys() <= report["scales"].keys():
        raise ValueError("missing calibrated intervention")
    if text:
        tokens = report["tokens"]
        if (any(not isinstance(ids, list) or not ids or
                any(type(i) is not int or i < 0 for i in ids) for ids in tokens)
                or digest(canonical(tokens)) != report["tokens_sha256"] or report["n"] != len(tokens)
                or len(tokens) <= b or len(set(map(tuple, tokens))) != len(tokens)):
            raise ValueError("invalid token corpus")
        rows = []
        for site, row in ranking.items():
            matches = row["top1_matches"]
            if type(matches) is not int or not 0 <= matches <= len(tokens)-b:
                raise ValueError("invalid agreement")
            rows.append(dict(site=site, activation_mse=metric(row["activation_mse"]),
                             probe_logit_mse=metric(row["probe_logit_mse"]),
                             held_out_logit_mse=metric(row["held_out_logit_mse"]),
                             top1_matches=matches))
        rows.sort(key=lambda r: (-r["probe_logit_mse"], r["site"]))
        return dict(report_sha256=digest(canonical(report)), evidence="isolated_text_u8",
                    model=report["model"], ranking=rows, held_out_n=len(tokens)-b,
                    queue=[r["site"] for r in rows if r["probe_logit_mse"] > 0], advisory=True)
    base = metric(report["probe_baseline_mse"])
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


def frontier(report, trial, max_loss_pp=0., max_bytes=None):
    """Compare only variants evaluated together, with the same inputs and target."""
    if (trial.get("schema") != "cke.precision.native.v1"
            or report["schema"] != "cke.xray.activation_qdq.v1"
            or trial["report_sha256"] != digest(canonical(report))):
        raise ValueError("native trial belongs to another report or protocol")
    if metric(max_loss_pp) > 100 or (max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0)):
        raise ValueError("invalid budget")
    results = trial["results"]
    if not {"fp32", "both", "transpose"} <= results.keys():
        raise ValueError("missing precision controls")
    ref = results["fp32"]
    n = report["held_out"]["fp32"]["n"]
    if type(n) is not int or n <= 0:
        raise ValueError("invalid evaluation count")
    rows = []
    for name, row in results.items():
        ns = row["ns"]
        if (row["n"] != n or len(ns) != n or any(type(t) is not int or t <= 0 for t in ns)
                or type(row["arena_bytes"]) is not int or row["arena_bytes"] <= 0
                or any(type(row[k]) is not int or not 0 <= row[k] <= n for k in ("correct", "top1_matches"))
                or not math.isclose(median(ns)/1e6, metric(row["median_ms"]), rel_tol=1e-12)
                or not all(re.fullmatch("[a-f0-9]{64}", row[k]) for k in ("logits_sha256", "library_sha256"))):
            raise ValueError("invalid native measurement")
        loss = 100 * (ref["correct"] - row["correct"]) / n
        savings = [baseline - candidate for baseline, candidate in zip(ref["ns"], ns)]
        rows.append(dict(name=name, median_ms=row["median_ms"], arena_bytes=row["arena_bytes"],
                         faster_than_fp32=sum(t > 0 for t in savings),
                         median_saving_ms=median(savings)/1e6,
                         loss_pp=loss, correct=row["correct"], n=n,
                         eligible=loss <= max_loss_pp and (max_bytes is None or row["arena_bytes"] <= max_bytes)))
    if (any(results["both"][k] != results["transpose"][k]
            for k in ("logits_sha256", "correct", "top1_matches"))
            or ref["top1_matches"] != n):
        raise ValueError("failed numerical control")
    gates = performance(trial)
    for row in rows:
        gate = gates[row["name"]]
        if "builds" in trial:
            row["identity"] = execution_identity(report, trial, row["name"])
        row.update(precision_qualified=row["loss_pp"] <= max_loss_pp,
                   memory_qualified=max_bytes is None or row["arena_bytes"] <= max_bytes,
                   performance=gate, qualified=row["eligible"] and gate["qualified"])
    # Keep the original single-pass observations visible, never promote them.
    for flag, admission, repeated in (("observed_frontier", "eligible", False),
                                      ("frontier", "qualified", True)):
        def cost(r):
            return r["performance"]["repeated_ms"] if repeated else r["median_ms"]

        feasible = [r for r in rows if r[admission]]
        for row in rows:
            row[flag] = row[admission] and not any(
                cost(r) <= cost(row) and r["arena_bytes"] <= row["arena_bytes"]
                and (cost(r), r["arena_bytes"]) != (cost(row), row["arena_bytes"])
                for r in feasible)
    return dict(target=trial["target"], affinity=trial["host"]["affinity"],
                trial_sha256=digest(canonical(trial)), transitions=groups(trial),
                max_loss_pp=max_loss_pp, max_arena_bytes=max_bytes,
                variants=sorted(rows, key=lambda row: row["median_ms"]))


def record(path, report, native=None):
    proposal = plan(report)
    if native is not None:
        frontier(report, native)
    payload = canonical(dict(report=report, proposal=proposal, native=native))
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("""CREATE TABLE IF NOT EXISTS precision_trials_v1(
            id TEXT PRIMARY KEY, checkpoint TEXT, report TEXT, evidence TEXT, payload TEXT)""")
        db.execute("INSERT OR IGNORE INTO precision_trials_v1 VALUES (?,?,?,?,?)",
                   (digest(payload), report["checkpoint_sha256"], proposal["report_sha256"],
                    "native_mixed" if native else proposal["evidence"], payload.decode()))
        if proposal["evidence"] in ("isolated_text_u8", "decoder_sequence"):
            db.execute("""CREATE TABLE IF NOT EXISTS precision_decoder_v1(
                trial_id TEXT PRIMARY KEY REFERENCES precision_trials_v1(id),
                checkpoint TEXT, binary TEXT, corpus TEXT, evidence TEXT)""")
            db.execute("INSERT OR IGNORE INTO precision_decoder_v1 VALUES (?,?,?,?,?)",
                       (digest(payload), report["checkpoint_sha256"], report["library_sha256"],
                        report.get("corpus_sha256", report.get("tokens_sha256")), proposal["evidence"]))
        if native is not None:
            index_builds(db, digest(payload), report, native)


def history(path, report):
    if not path.exists():
        return []
    from contextlib import closing
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='precision_trials_v1'").fetchone():
            return []
        rows = db.execute("SELECT id, payload FROM precision_trials_v1 WHERE checkpoint=? ORDER BY id",
                          (report["checkpoint_sha256"],))
        matches = []
        for key, raw in rows:
            if digest(raw.encode()) != key:
                raise ValueError("precision ledger identity mismatch")
            entry = json.loads(raw)
            source = entry["report"]
            if "library_sha256" in report:
                if source.get("library_sha256") == report["library_sha256"]:
                    matches.append(dict(id=key, proposal=plan(source)))
            elif source == report and entry["native"] is not None:
                matches.append(entry["native"])
        return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--max-loss-pp", type=float, default=0.)
    parser.add_argument("--max-arena-bytes", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--require", metavar="VARIANT", help="Fail unless the requested variant passes all gates")
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    result = plan(report)
    result["schema"] = "cke.precision.plan.v1"
    native = json.loads(args.native.read_text()) if args.native else None
    if args.require is not None and native is None:
        parser.error("--require needs --native")
    if native is not None:
        result["native"] = frontier(report, native, args.max_loss_pp, args.max_arena_bytes)
    elif args.max_loss_pp or args.max_arena_bytes is not None:
        parser.error("budgets require --native")
    path = database()
    if args.record:
        record(path, report, native)
    if args.history:
        result["history"] = history(path, report)
    if args.out:
        args.out.write_bytes(canonical(result)+b"\n")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))

    if args.require is not None and not any(v["name"] == args.require and v["qualified"]
                                for v in result["native"]["variants"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
