"""Join v8 gradient declarations with reviewed execution and timing evidence."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import audit_kernel_oracles as oracles
else:
    import audit_kernel_oracles as oracles

from version.v8.scripts import build_training_capability_ledger_v8 as ledger

ROOT = ledger.ROOT
ALIASES = {"F32": "FP32", "F16": "FP16", "I8": "INT8", "U8": "UINT8",
           "I32": "INT32", "I64": "INT64"}
PORTS = {"weight": "weights", "activation": "inputs", "output": "outputs"}


def formats(kernel):
    """Keep each role visible, including formats sharing a single provider."""
    result = {}
    for role, ports in PORTS.items():
        tag = (kernel.get("quant") or {}).get(role)
        tags = [tag] if tag else [p.get("dtype") for p in kernel.get(ports, []) if isinstance(p, dict)]
        names = {part.strip().upper() for value in tags if value for part in value.split("|")}
        result[role] = sorted({ALIASES.get(n, n) for n in names - {"NONE", ""}})
    return result


def binding(provider, rules):
    name = provider["id"]
    direct = provider.get("direct_gradient_rule") or rules["training_provider_rules"].get(name)
    if direct:
        return "bound", direct if isinstance(direct, list) else [direct]
    for field in ("pointwise_training_rewrites", "bf16_training_rewrites",
                  "bf16_projection_rewrites", "broadcast_training_rewrites"):
        if name in rules.get(field, {}):
            return "bound", [field]
    if name in rules["non_differentiable_providers"]:
        return "excluded", [rules["non_differentiable_providers"][name]]
    return "review", []


def timings(row, report):
    """Count only measurements tied to the reviewed case and native symbol."""
    contract = row["oracle"]
    if row["evidence"] != "pass" or not contract or not row["symbol"]:
        return []
    kind = "python" if "python" in contract else "make"
    suite = oracles.runner.TEST_SUITES.get(contract[kind]) if kind == "python" else None
    expected = list(suite.unittest_targets if suite else ())
    samples = []
    for run in report.get("results", []):
        if (run["execution_kind"], run["execution_id"], run["status"]) != (kind, contract[kind], "pass"):
            continue
        if run.get("execution_args", []) != expected:
            continue
        for case in run.get("sub_tests", []):
            value = case.get("c_time_us")
            meta = case.get("metadata") or {}
            if (contract.get("make") == "test-provider-matrix"
                    and meta.get("oracle") != contract["oracle"]):
                continue
            if (case.get("status") == "pass" and case.get("case_id") in contract.get("cases", [])
                    and case.get("evidence_kind") in ("numerical", "numerical_and_performance")
                    and case.get("tolerance") is not None
                    and not oracles.runner.invalid_measurement(case.get("max_diff"), case["tolerance"])
                    and meta.get("symbol") == row["symbol"]
                    and type(value) in (float, int) and math.isfinite(value) and value > 0):
                samples.append({"case": case["case_id"], "us": value})
    return samples


def collect(report):
    inventory = ledger.inventory()
    rules = json.loads((ledger.MAPS.parent / "scripts/grad_rules_v8.json").read_text())
    audit = oracles.audit(report)
    reviewed = {k["id"]: k for k in audit["kernels"]}
    if set(reviewed) != {k["id"] for k in inventory["providers"]}:
        raise ValueError("registry and ledger disagree, run make v8-regenerate-provider-inventories")
    rows = []
    for p in inventory["providers"]:
        name = p["id"]
        k = reviewed[name]
        state, paths = binding(p, rules)
        document = json.loads((ROOT / p["map"]).read_text())
        infer = (document.get("modes") or {}).get("inference") is True
        dtype = formats(document)
        samples = timings(k, report)
        actions = []
        if infer and state == "review":
            actions.append("review")
        if p["declared_training_forward"] and state == "review":
            actions.append("bind")
        if p["declared_backward"]:
            if not k["oracle"]:
                actions.append("register")
            if k["evidence"] != "pass":
                actions.append("verify")
            elif not samples:
                actions.append("benchmark")
            else:
                actions.append("profile")
        rows.append(dict(id=name, op=p["op"], family=p["family"], map=p["map"], symbol=k["symbol"],
                         **dtype, inference=infer, train=p["declared_training_forward"],
                         backward=p["declared_backward"], binding=state if infer else "",
                         training_binding=state if p["declared_training_forward"] else "",
                         rules=paths, unsupported=name in rules["unsupported_training_providers"],
                         oracle=k["oracle"], reviewed=bool(k["oracle"]), evidence=k["evidence"],
                         benchmark=k["declared_benchmark"], samples=samples, actions=actions))
    # Same-op siblings are leads for review, never evidence of compatibility.
    # Index before filtering so a weight-only view can find a mixed sibling.
    peers = defaultdict(list)
    for row in rows:
        if row["binding"] == "bound" or row["training_binding"] == "bound":
            peers[row["op"]].append(row["id"])
    for row in rows:
        row["review_peers"] = sorted(peers[row["op"]]) if row["binding"] == "review" else []
    return audit["registry_commit"], inventory["source_sha256"], rows


def counts(rows):
    bwd = [r for r in rows if r["backward"]]
    status = Counter(r["binding"] for r in rows)
    return dict(maps=len(rows), infer=sum(r["inference"] for r in rows),
                bound=status["bound"], review=status["review"], excl=status["excluded"],
                train=sum(r["train"] for r in rows), bwd=len(bwd),
                oracle=sum(r["reviewed"] for r in bwd), passed=sum(r["evidence"] == "pass" for r in bwd),
                verify=sum("verify" in r["actions"] for r in bwd),
                bench=sum(r["benchmark"] for r in bwd),
                need_t=sum("benchmark" in r["actions"] for r in bwd), timed=sum(bool(r["samples"]) for r in bwd))


def training_goal(rows):
    states = Counter(row["training_binding"] for row in rows if row["train"])
    eligible = sum(states.values()) - states["excluded"]
    return dict(eligible=eligible, bound=states["bound"], excluded=states["excluded"],
                missing=eligible - states["bound"],
                percent=round(100 * states["bound"] / eligible, 2) if eligible else None)


def roadmap(rows, family_groups):
    training = training_goal(rows)
    by_family = {name: training_goal(group) for name, group in family_groups.items()}
    missing = [r for r in rows if "bind" in r["actions"]]
    review = [r for r in rows if r["binding"] == "review"]
    measured = [r for r in rows if r["backward"] and r["samples"]]
    waiting = [r for r in rows if "benchmark" in r["actions"]]
    print("\nTraining gradient bindings (target 100%, explicit exclusions removed)")
    for name, values in [*by_family.items(), ("Total", training)]:
        pct = "n/a" if values["percent"] is None else f"{values['percent']:.2f}%"
        print(f"  {name:14} {values['bound']:3}/{values['eligible']:<3} {pct:>7}"
              f"  missing {values['missing']}  excluded {values['excluded']}")
    if missing:
        print("Bind first:", ", ".join(r["id"] for r in missing))
    print("Inference review:", len(review), "maps,",
          sum(bool(r["review_peers"]) for r in review), "with a bound same-operation peer")
    print("Backward timing:", len(measured), "measured,", len(waiting), "verified awaiting timing,",
          sum("verify" in r["actions"] for r in rows), "awaiting verification")
    return dict(training_target_percent=100, training=training, training_families=by_family,
                training_gaps=[r["id"] for r in missing],
                shared_rule_review={r["id"]: r["review_peers"] for r in review if r["review_peers"]},
                benchmark=[r["id"] for r in waiting], profile=[r["id"] for r in measured])


def export_rows(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            record = {}
            for key in fields:
                value = row[key]
                if key in ("samples", "oracle"):
                    value = json.dumps(value)
                elif isinstance(value, list):
                    value = "|".join(value)
                record[key] = value
            writer.writerow(record)


def group(rows, role):
    result = defaultdict(list)
    for row in rows:
        if role == "family":
            names = [row["family"]]
        elif role == "any":
            names = {name for field in PORTS for name in row[field]} or {"UNSPECIFIED"}
        else:
            names = row[role] or ["NONE"]
        for name in names:
            result[name].append(row)
    return dict(sorted(result.items()))


def table(title, summary):
    width = max([len(title), *map(len, summary)])
    print(f"\n{title:<{width}}", *(f"{key:>6}" for key in counts([])))
    for name, values in summary.items():
        print(f"{name:<{width}}", *(f"{n:6d}" for n in values.values()))


def verify(rows, out):
    providers = [r["id"] for r in rows if r["backward"] and r["reviewed"]]
    if not providers:
        raise SystemExit("selection contains no reviewed backward providers")
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "run.json"
        result = subprocess.run([sys.executable, "scripts/nightly_runner.py", "--oracle-providers",
                                 *providers, "--json", str(path)], cwd=ROOT)
        if not path.is_file():
            raise SystemExit(result.returncode or "nightly runner produced no report")
        report = json.loads(path.read_text())
        path.replace(out / "run.json")
        return report, result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/backprop")
    parser.add_argument("--role", choices=["any", *PORTS], default="any")
    parser.add_argument("--dtype", type=str.upper)
    parser.add_argument("--family", type=str.lower, help="Ledger family, e.g. bf16-tagged")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--require-training-coverage", action="store_true",
                        help="Fail if any eligible training map lacks a binding, or none are selected")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--report", type=Path)
    source.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text()) if args.report else {}
    code = 0
    for phase in range(2 if args.verify else 1):
        rev, digest, rows = collect(report)
        if args.family:
            families = group(rows, "family")
            if args.family not in families:
                parser.error(f"unknown family: {args.family}. Choose from {', '.join(families)}")
            rows = families[args.family]
        groups = group(rows, args.role)
        if args.dtype:
            name = ALIASES.get(args.dtype, args.dtype)
            if name not in groups:
                parser.error(f"unknown dtype for {args.role}: {name}. Choose from {', '.join(groups)}")
            rows = groups[name]
            groups = {name: rows}
        if args.verify and phase == 0:
            report, code = verify(rows, out)

    total = counts(rows)
    family_groups = group(rows, "family")
    family = {k: counts(v) for k, v in family_groups.items()}
    by_type = {k: counts(v) for k, v in groups.items()}
    execution = (report.get("run_identity") or {}).get("repository_commit")
    evidence = ("current" if rev and execution == rev else "stale") if report else "no report"
    print(f"v8 backpropagation | {rev[:12]} | {evidence} | dtype role: {args.role}")
    plan = roadmap(rows, family_groups)
    table("Family", {**family, "Unique maps": total})
    table("Dtype", by_type)
    print("\nInfer = bound + review + excl. Review includes specializations and stateful ops.")
    print("Train = training forward. Bwd = backward declarations. Dtype rows can overlap.")
    print("Oracle = reviewed backward route. Verify = backward without current passing evidence.")
    print("Bench = declared benchmark. Need_t = passed, awaiting timing. Timed = measured native case.")
    actions = Counter(a for r in rows for a in r["actions"])
    print("Next steps:", ", ".join(f"{a} {actions[a]}" for a in
          ("bind", "review", "register", "verify", "benchmark", "profile")))
    if args.details:
        for row in rows:
            if row["actions"]:
                print(",".join(row["actions"]), row["id"], row["evidence"])
    data = dict(schema="cke.backprop_audit.v1", commit=rev, source_sha256=digest,
                report_commit=execution, report_status=evidence, role=args.role, dtype=args.dtype, family=args.family,
                roadmap=plan, totals=total, families=family, dtypes=by_type, providers=rows)
    (out / "audit.json").write_text(json.dumps(data, indent=2) + "\n")
    common = ["id", "op", "family", "weight", "activation", "output", "map", "symbol"]
    export_rows(out / "providers.csv", rows, list(rows[0]))
    export_rows(out / "training-gaps.csv", (r for r in rows if "bind" in r["actions"]),
                common + ["unsupported", "review_peers"])
    export_rows(out / "inference-review.csv", (r for r in rows if r["binding"] == "review"),
                common + ["review_peers", "training_binding"])
    export_rows(out / "backward-performance.csv", (r for r in rows if r["backward"]),
                common + ["evidence", "benchmark", "samples", "actions", "oracle"])
    print(f"Saved audit.json and CSV reports under {out}")
    if args.require_training_coverage:
        if not plan["training"]["eligible"] or plan["training"]["missing"]:
            return code or 1
    if args.verify and total["verify"]:
        return code or 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
