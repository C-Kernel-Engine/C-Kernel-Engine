"""Replay precision performance evidence without changing dispatch."""
import math
import re
from statistics import median

from version.v8.scripts import scheduler_cost_v8 as scheduler
from version.v8.scripts.performance_ledger_v8 import canonical, digest
from version.v8.scripts.performance_planner_v8 import runtime_gate


def fingerprint(obj):
    return digest(canonical(obj))


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def performance(trial):
    results = trial["results"]
    q = trial.get("qualification")
    if q is None:
        return {k: dict(status="unmeasured", qualified=False) for k in results}
    host = trial["host"]
    builds = trial["builds"]
    if (set(results) != {"fp32", "both", "transpose", "restore_local", "restore_best"}
            or results["fp32"]["n"] < 36 or not host["cpu"] or not valid_hash(host["environment_sha256"])
            or q["policy"] != scheduler.POLICY or len(q["windows"]) != 3
            or len(host["affinity"]) != 1 or host["workers"] != "1"
            or set(builds) != set(results) or set(q["forecast_ns"]) != set(results)):
        raise ValueError("invalid qualification scope")
    for name, build in builds.items():
        if (not valid_hash(build["circuit_sha256"]) or not valid_hash(build["build_sha256"])
                or not build["providers"] or not all(map(valid_hash, build["providers"].values()))
                or q["forecast_ns"][name] != median(results[name]["ns"])):
            raise ValueError("invalid build or forecast")
    gates = {k: [] for k in results}
    for index, window in enumerate(q["windows"]):
        if window.keys() != results.keys():
            raise ValueError("incomplete paired window")
        loads, samples = {}, {}
        for name, rows in window.items():
            if ([r["index"] for r in rows] != list(range(index*12, index*12+12))
                    or any(not valid_hash(r["logits_sha256"]) for r in rows)):
                raise ValueError("invalid repeat observations")
            samples[name] = [r["ns"] for r in rows]
            if any(type(v) is not int or v <= 0 for v in samples[name]):
                raise ValueError("invalid timing")
            loads[name] = scheduler.assess([r["scheduler"] for r in rows])
        if [r["logits_sha256"] for r in window["both"]] != [
                r["logits_sha256"] for r in window["transpose"]]:
            raise ValueError("repeat changed control logits")
        for name, values in samples.items():
            gate = runtime_gate(dict(cke=values, fp32=samples["fp32"]), True, ("fp32",))
            load = scheduler.guard([loads[name], loads["fp32"]])
            gates[name].append(dict(latency=gate["status"], scheduler=load,
                                    median_ns=median(values), ratio=gate["ratios"]["fp32"]["overall"]))
    out = {}
    for name, windows in gates.items():
        load = scheduler.guard([dict(status=w["scheduler"]) for w in windows])
        status = next((w["latency"] for w in windows if w["latency"] != "within_5pct"), "within_5pct")
        if load != "clear":
            status = "scheduler_" + load
        measured = median(w["median_ns"] for w in windows)
        out[name] = dict(status=status, qualified=status == "within_5pct", windows=windows,
                         repeated_ms=measured/1e6, forecast_ms=q["forecast_ns"][name]/1e6,
                         forecast_error_pct=100*(q["forecast_ns"][name]/measured-1))
    return out


def groups(trial):
    """Account for materialized edges and measure interactions using complete graph trials."""
    if "builds" not in trial:
        return None
    results = trial["results"]
    groups = {k: v["transitions"] for k, v in trial["builds"].items()}
    costs = {}
    for name, edges in groups.items():
        projections = [p for edge in edges for p in edge["projections"]]
        if (len(set(projections)) != len(projections)
                or sorted(projections) != sorted(results[name]["projections"])):
            raise ValueError("projection group mismatch")
        for edge in edges:
            if (edge["input_quantizations"] != 1 or not edge["projections"]
                    or edge["output_dequantizations"] != len(edge["projections"])
                    or edge["transposes"] != (len(edge["projections"]) if name == "transpose" else 0)
                    or type(edge["conversion_bytes"]) is not int or edge["conversion_bytes"] <= 0):
                raise ValueError("invalid transition")
        costs[name] = dict(edges=edges, conversion_bytes=sum(e["conversion_bytes"] for e in edges))
    if (groups["fp32"] or len(groups["both"]) != 2
            or groups["both"] != groups["restore_local"] + groups["restore_best"]
            or results["both"]["projections"] != results["transpose"]["projections"]):
        raise ValueError("inconsistent group controls")

    def differences(left, right):
        return [a-b for a, b in zip(results[left]["ns"], results[right]["ns"], strict=True)]
    joint = differences("both", "fp32")
    first = differences("restore_local", "fp32")
    second = differences("restore_best", "fp32")
    return dict(variants=costs, joint_delta_ms=median(joint)/1e6,
                transpose_saving_ms=median(differences("transpose", "both"))/1e6,
                interaction_ms=median(x-y-z for x, y, z in zip(joint, first, second))/1e6)


def execution_identity(report, trial, name):
    build = trial["builds"][name]
    identity = dict(checkpoint=report["checkpoint_sha256"], circuit=build["circuit_sha256"],
                    providers=fingerprint(build["providers"]), build=build["build_sha256"],
                    binary=trial["results"][name]["library_sha256"], cpu=fingerprint(trial["host"]),
                    target=trial["target"])
    execution = fingerprint(identity)
    forecast = trial.get("qualification", {}).get("forecast_ns", {}).get(name)
    return dict(identity, execution_id=execution,
                forecast=fingerprint([execution, trial["report_sha256"], "first_pass_median_ns", forecast])
                if forecast is not None else None)


def index_builds(db, key, report, trial):
    """Link immutable trial payloads to build, machine and forecast identities."""
    db.execute("""CREATE TABLE IF NOT EXISTS precision_execution_v1(
        trial_id TEXT REFERENCES precision_trials_v1(id), variant TEXT, execution_id TEXT,
        checkpoint TEXT, circuit TEXT, providers TEXT, build TEXT, binary TEXT, cpu TEXT,
        forecast TEXT, target TEXT, PRIMARY KEY(trial_id,variant))""")
    db.execute("CREATE INDEX IF NOT EXISTS precision_execution_idx ON precision_execution_v1(execution_id)")
    for name in trial.get("builds", {}):
        db.execute("""INSERT OR IGNORE INTO precision_execution_v1 VALUES (
            :trial_id,:variant,:execution_id,:checkpoint,:circuit,:providers,:build,:binary,:cpu,:forecast,:target)""",
                   dict(execution_identity(report, trial, name), trial_id=key, variant=name))


def decoder_summary(report):
    """Recompute aggregate decoder metrics from token observations."""
    n = report["tokens"]
    if (type(n) is not int or n != sum(report["passage_lengths"]) or n <= 0
            or len(report["passage_lengths"]) != 8 or any(type(k) is not int or k <= 0 for k in report["passage_lengths"])
            or type(report["steps"]) is not int or not 1 <= report["steps"] <= 64
            or report["site"] != "layer_000_layer_input"
            or not all(valid_hash(report[k+"_sha256"]) for k in ("checkpoint", "library", "corpus"))):
        raise ValueError("invalid decoder identity or token count")
    for row in (report["baseline"], report["trial"]):
        if (len(row["losses"]) != n or len(row["predictions"]) != n
                or any(not math.isfinite(x) or x < 0 for x in row["losses"])
                or not math.isclose(math.log(row["perplexity"]), math.fsum(row["losses"])/n)
                or len(row["answers"]) != 12 or not all(type(x) is bool for x in row["answers"])
                or sum(row["answers"]) != row["correct"] or len(row["generations"]) != 2
                or any(len(seq) != report["steps"] for seq in row["generations"])):
            raise ValueError("inconsistent decoder metrics")
    base, trial = report["baseline"], report["trial"]
    total = 0.
    for a, b, delta in zip(base["losses"], trial["losses"], report["cumulative_delta_nll"], strict=True):
        total += b-a
        if not math.isclose(total, delta, abs_tol=1e-10):
            raise ValueError("inconsistent cumulative loss")
    divergences = [next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), None)
                   for x, y in zip(base["generations"], trial["generations"])]
    if divergences != report["first_divergence"]:
        raise ValueError("invalid divergence position")
    return dict(evidence="decoder_sequence", advisory=True, model=report["model"],
                report_sha256=fingerprint(report), perplexity_ratio=trial["perplexity"]/base["perplexity"],
                task_delta=trial["correct"]-base["correct"], first_divergence=divergences,
                delta_nll=total, tokens=n)
