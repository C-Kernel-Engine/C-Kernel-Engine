"""Inventory v8 provider maps. Only reviewed, executed comparisons earn parity evidence.

Usage: python scripts/audit_kernel_oracles.py --report build/nightly_report.json
Makefile routes are static candidates. Recipe guards and shared test files can
prevent a particular provider from running even when the suite succeeds.
"""

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

if __package__:
    from . import provider_coverage
    from . import nightly_runner as runner
else:
    import provider_coverage
    import nightly_runner as runner

ROOT = runner.ROOT
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from version.v8.dsl_compiler.reduction_preflight import component_references

REGISTRY = ROOT / "version/v8/kernel_maps/KERNEL_REGISTRY.json"
CONTRACTS = ROOT / "version/v8/testing/kernel_oracles.json"


def routes():
    direct = defaultdict(set)
    for key, suite in runner.TEST_SUITES.items():
        if not suite.explicit_only:
            if not suite.unittest_targets or suite.pytest:
                direct[suite.test_file.resolve()].add(key)
            for module in suite.unittest_targets:
                path = ROOT.joinpath(*module.split("."))
                while path != ROOT:
                    if path.with_suffix(".py").is_file():
                        direct[path.with_suffix(".py").resolve()].add(key)
                        break
                    path = path.parent
    # Resolve literal prerequisites and nested make invocations without
    # executing arbitrary commands from kernel metadata.
    recipes = defaultdict(str)
    targets = []
    makefile = (ROOT / "Makefile").read_text().replace("\\\n", " ")
    # Literal command variables, including PROVIDER_MATRIX_RUN.
    variables = dict(re.findall(r"^(\w+)\s*:?=\s*(.*)$", makefile, re.M))
    # Follow literal binary prerequisites such as $(RMSNORM_LLAMA_PRODUCTION_BIN)
    # through the recipe compiling their C++ source. Keep symbolic names intact.

    def expand(line):
        return re.sub(r"\$\((\w+)\)", lambda m: variables.get(m[1], m[0]), line)

    for line in makefile.splitlines():
        if line.startswith("\t"):
            for key in targets:
                recipes[key] += "\n" + line
        elif line.strip() and not line.startswith("#"):
            match = re.match(r"^([\w. $()-]+):(?!=)(.*)", line)
            targets = match[1].split() if match else []
            for key in targets:
                recipes[key] += "\n" + match[2]
    via_make = defaultdict(set)
    scheduled = {
        runner.MAKE_TARGETS[k]["target"] for k in runner._select_make_targets()
    }
    scheduled.update(t["target"] for t in runner.BENCH_TARGETS.values())
    for root in scheduled:
        pending, seen = [root], set()
        while pending:
            target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            recipe = recipes.get(target, "")
            body = expand(recipe)
            for path in re.findall(
                r"(?:tests|unittest)/[\w/.-]+\.(?:py|cpp|c)\b", body
            ):
                via_make[path].add(root)
            for module in re.findall(r"\btests\.(test_\w+)", body):
                via_make[f"tests/{module}.py"].add(root)
            for line in (recipe + "\n" + body).splitlines():
                if not line.startswith("\t") or "$(MAKE)" in line:
                    pending.extend(set(line.split()).intersection(recipes))
    return direct, via_make, scheduled


def evidence(contract, executions, symbol=None):
    kind = "python" if "python" in contract else "make"
    rows = executions.get((kind, contract[kind]), [])
    if len(rows) != 1:
        return "ambiguous" if rows else "not_run"
    row = rows[0]
    # Only a named hardware case with an explicit pytest skip is conditional.
    # Missing suites, duplicate cases, xfails and unrelated skips still block.
    if contract.get("requires") and row["status"] in ("pass", "skip"):
        cases = contract.get("cases", [])
        matches = [s for s in row.get("sub_tests", []) if s.get("case_id") in cases]
        if (len(cases) == len(matches) == 1
                and matches[0].get("status") == "not_tested"
                and matches[0].get("evidence_kind") == "test_execution"
                and (matches[0].get("metadata") or {}).get("outcome") == "SKIPPED"):
            return "unavailable"
    if row["status"] != "pass":
        return row["status"]
    if kind == "python" or "cases" in contract:
        cases = defaultdict(list)
        for sub in row.get("sub_tests", []):
            if contract.get("make") == "test-provider-matrix":
                meta = sub.get("metadata") or {}
                if (
                    meta.get("symbol") != symbol
                    or meta.get("oracle") != contract["oracle"]
                    or sub.get("tolerance") is None
                ):
                    continue
            if sub.get("evidence_kind") == "test_execution" or (
                sub.get("evidence_kind") in ("numerical", "numerical_and_performance")
                and sub.get("tolerance") is not None
                and not runner.invalid_measurement(
                    sub.get("max_diff"), sub["tolerance"]
                )
            ):
                cases[sub["case_id"]].append(sub["status"])
        if not contract["cases"] or any(
            cases[c] != ["pass"] for c in contract["cases"]
        ):
            return "missing_case"
    return "pass"


def bridge_providers(doc, providers):
    """Read explicit stitch and speculative kernel bindings, excluding child internals."""
    bindings = set()
    for stitch in doc.get("stitch", []):
        contract = stitch["required_contract"]
        for ref in contract["providers"].values():
            key = ref["kernel_id"]
            provider = providers.get(key, {})
            if (ref["op"], ref["operation_interface"]) != (
                provider.get("op"), provider.get("operation_interface")
            ):
                raise ValueError(f"{doc['name']}: incompatible bridge provider {key}")
            bindings.add(key)
        injection = contract.get("prefill_schedule", {}).get("deepstack_injection")
        if contract.get("deepstack_injections", 0) and not injection:
            raise ValueError(f"{doc['name']}: missing deepstack injection")
        if injection:
            key = injection["kernel_id"]
            if not any(cap["contract_id"] == injection["contract_id"]
                       for cap in providers.get(key, {}).get("numerical_capabilities", [])):
                raise ValueError(f"{doc['name']}: incompatible injection arithmetic {key}")
            bindings.add(key)

    steps = set()
    for block in doc.get("block_types", {}).values():
        if block.get("type") == "composite_sequence":
            for step in block["ops"]:
                if "kernel" in step:
                    steps.add((step["op"], step["kernel"]))
    for ref in doc.get("contract", {}).values():
        if isinstance(ref, dict) and "kernel" in ref:
            key = ref["kernel"]
            if (ref["op"], key) not in steps or providers.get(key, {}).get("op") != ref["op"]:
                raise ValueError(f"{doc['name']}: unmatched composite operation {key}")
    bindings.update(key for _, key in steps)
    if not bindings or bindings - providers.keys():
        raise ValueError(f"{doc['name']}: missing or unknown bridge providers {bindings}")
    return sorted(bindings)


def composite_inventory(documents, direct, providers, rows):
    """Report inherited candidates separately from explicit bridge operations."""
    result = {}

    def visit(name, ancestors):
        if name in ancestors:
            raise ValueError(f"composite circuit cycle at {name}")
        if name not in documents:
            raise ValueError(f"unknown component circuit {name}")
        if name in result:
            return set(result[name]["providers"])
        children = component_references(documents[name])
        if not children:
            if not direct.get(name):
                raise ValueError(f"{name}: no declared providers or components")
            return set(direct[name])
        links = bridge_providers(documents[name], providers)
        ids = set(links).union(direct.get(name, ()))
        for child in children:
            ids.update(visit(child, ancestors | {name}))
        result[name] = dict(
            components=children,
            bridge_providers=links,
            bridge_evidence={k: rows[k]["evidence"] for k in links},
            providers=sorted(ids),
            unreviewed=sorted(k for k in ids if not rows[k]["oracle"]),
            evidence=dict(Counter(rows[k]["evidence"] for k in sorted(ids))),
        )
        return ids

    for name in sorted(documents):
        visit(name, set())
    return result


def platform_evidence(reports, commit, contracts):
    """Accept complete platform replays only. Keep the provenance of each pass."""
    suite = "v8_platform_oracles"
    sources = []
    for path, report in reports:
        identity = report.get("run_identity") or {}
        if not commit or identity.get("repository_commit") != commit:
            raise ValueError(f"{path}: platform report and registry commits differ")
        rows = [r for r in report["results"] if r["execution_kind"] == "python"
                and r["execution_id"] == suite]
        if len(rows) != 1 or rows[0].get("execution_args") != []:
            raise ValueError(f"{path}: expected one complete platform suite")
        passed = []
        for key, contract in contracts.items():
            if contract.get("requires"):
                state = evidence(contract, {("python", suite): rows})
                if state == "pass":
                    passed.append(key)
                elif state != "unavailable":
                    raise ValueError(f"{path}: invalid platform evidence for {key}: {state}")
        sources.append(dict(path=str(path), run=identity, timestamp=report.get("timestamp"),
                            hardware=report.get("runner_hardware"), passed=passed))
    return sources


def validate_registration(name, contract):
    """An oracle label alone cannot establish a runnable comparison."""
    if not isinstance(contract, dict):
        raise ValueError(f"{name}: expected a numerical comparison record")
    keys = {"python", "make"}.intersection(contract)
    if len(keys) != 1 or not isinstance(contract.get("oracle"), str) or not contract["oracle"].strip():
        raise ValueError(f"{name}: one numerical comparison route and label required")
    cases = contract.get("cases")
    if "whole_target" in contract and ("make" not in keys or "cases" in contract or contract["whole_target"] is not True):
        raise ValueError(f"{name}: invalid whole-target declaration")
    if "cases" not in contract and contract.get("make") and contract.get("whole_target") is True:
        # Some native comparisons report a single verdict for the whole target.
        return
    if (not isinstance(cases, list) or not cases
            or any(not isinstance(case, str) or not case.strip() for case in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError(f"{name}: named, unique numerical cases required")


def audit(report, platform_reports=()):
    kernels = json.loads(REGISTRY.read_text())["kernels"]
    contracts = json.loads(CONTRACTS.read_text())
    direct, via_make, scheduled = routes()
    executions = defaultdict(list)
    timings = []
    commit = runner._repository_commit()
    sources = platform_evidence(platform_reports, commit, contracts)
    supplemental = {key for source in sources for key in source["passed"]}
    stale = report and (
        not commit
        or (report.get("run_identity") or {}).get("repository_commit") != commit
    )
    for r in ([] if stale else report.get("results", [])):
        kind, key = r["execution_kind"], r["execution_id"]
        suite = runner.TEST_SUITES.get(key) if kind == "python" else None
        if list(suite.unittest_targets if suite else ()) == r.get("execution_args", []):
            executions[kind, key].append(r)
        if r["status"] == "pass":
            for case in r.get("sub_tests", []):
                if case.get("c_time_us") and case["status"] == "pass":
                    timings.append(
                        dict(suite=key, case=case["case_id"], us=case["c_time_us"])
                    )
            if r.get("perf_metric"):
                timings.append(
                    dict(suite=key, value=r["perf_metric"], unit=r["perf_unit"])
                )
    ids = {k["id"] for k in kernels}
    if not contracts or contracts.keys() - ids or len(ids) != len(kernels):
        raise ValueError("Empty contracts, orphaned oracle or duplicate kernel ID")
    # Keep independent NumPy matrix checks in addition to the mapped PyTorch cases.
    adjoints = {}
    for dtype in ("q4_k", "q5_0", "q8_0"):
        symbol = f"gemv_{dtype}_backward"
        contract = dict(make="test-provider-matrix", oracle="numpy", cases=[symbol])
        adjoints[symbol] = "stale" if stale else evidence(contract, executions, symbol)
    rows = []
    for kernel in kernels:
        name = kernel["id"]
        tests = kernel.get("tests") or {}
        paths = {x.split("::")[0] for x in tests.get("unit", [])}
        make = set()
        for case in tests.get("parity", []):
            if not isinstance(case, dict):
                continue
            cmd = case.get("command", "")
            paths.update(re.findall(r"(?:tests|unittest)/[\w/.-]+\.py\b", cmd))
            make.update(set(re.findall(r"\bmake\s+([\w-]+)", cmd)) & scheduled)
        suites = set()
        for path in paths:
            suites.update(direct.get((ROOT / path).resolve(), ()))
            make.update(via_make.get(path, ()))
        contract = contracts.get(name)
        if name in contracts:
            validate_registration(name, contract)
            if "requires" in contract and (
                contract.get("python") != "v8_platform_oracles" or not contract["requires"]
                or len(contract.get("cases", [])) != 1
            ):
                raise ValueError(f"{name}: invalid platform comparison")
            if (
                contract.get("make") == "test-provider-matrix"
                and contract["make"] in scheduled
            ):
                make.add(contract["make"])
            if "python" in contract and contract["python"] not in suites:
                raise ValueError(f"{name}: oracle suite not registered for map")
            if "make" in contract and contract["make"] not in make:
                raise ValueError(f"{name}: oracle target not registered for map")
        status = (
            (
                "stale"
                if stale
                else evidence(
                    contract, executions, kernel.get("impl", {}).get("function")
                )
            )
            if contract
            else "unreviewed"
        )
        # Never replace an absent, ambiguous, stale or failed primary case.
        if status == "unavailable" and name in supplemental:
            status = "pass"
        route = (
            "direct_python" if suites else "make_candidate" if make else "unresolved"
        )
        rows.append(
            dict(
                id=name,
                operation=kernel["op"],
                source=kernel["_source_file"],
                symbol=kernel.get("impl", {}).get("function"),
                quant=kernel.get("quant"),
                backward=bool(
                    (kernel.get("modes") or {}).get("backward") or "backward" in name
                ),
                declared_reference=bool(
                    tests.get("oracle")
                    or tests.get("parity")
                    or tests.get("production_oracle")
                ),
                declared_benchmark=bool(tests.get("bench") or tests.get("performance")),
                files=sorted(paths),
                missing_files=sorted(x for x in paths if not (ROOT / x).is_file()),
                route=route,
                python=sorted(suites),
                make_candidates=sorted(make),
                oracle=contract,
                evidence=status,
            )
        )

    # These are the resolver snapshots checked by test_v8_numerical_contract_coverage.
    # They cover declared operations only. Provider evidence never certifies a circuit.
    by_id = {row["id"]: row for row in rows}
    circuits = defaultdict(set)
    undeclared = []
    with (ROOT / "tests/fixtures/v8_numerical_coverage.tsv").open() as file:
        for binding in csv.DictReader(file, delimiter="\t"):
            if binding["mode"] == "undeclared":
                undeclared.append(binding["circuit"])
            else:
                circuits[binding["circuit"]].add(binding["provider"])

    documents = {p.stem: json.loads(p.read_bytes())
                 for p in (ROOT / "version/v8/circuits").glob("*.json")}
    if set(documents) != set(circuits).union(undeclared):
        raise ValueError("circuit coverage snapshot disagrees with built-in circuit files")
    composites = composite_inventory(documents, circuits, {k["id"]: k for k in kernels}, by_id)

    def counts(group):
        return dict(
            total=len(group),
            routes=dict(Counter(r["route"] for r in group)),
            declared_reference=sum(r["declared_reference"] for r in group),
            declared_benchmark=sum(r["declared_benchmark"] for r in group),
            missing_files=sum(bool(r["missing_files"]) for r in group),
            no_test_path=sum(not r["files"] for r in group),
            evidence=dict(Counter(r["evidence"] for r in group)),
        )

    return dict(
        schema="cke.kernel_oracle_audit.v1",
        registry_commit=commit,
        platform_reports=sources,
        run=report.get("run_identity"),
        hardware=report.get("runner_hardware"),
        summary=counts(rows),
        declared_circuit_providers={
            name: dict(
                providers=sorted(names),
                unresolved=sorted(k for k in names if by_id[k]["route"] == "unresolved"),
                unreviewed=sorted(k for k in names if not by_id[k]["oracle"]),
                evidence=dict(Counter(by_id[k]["evidence"] for k in sorted(names))),
            )
            for name, names in sorted(circuits.items())
        },
        composite_circuit_providers=composites,
        circuits_without_direct_contracts=sorted(undeclared),
        backward=counts([r for r in rows if r["backward"]]),
        packed_adjoints=adjoints,
        timing_samples=timings,
        kernels=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--platform-report", action="append", type=Path, default=[])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "build/kernel-oracle-audit.json"
    )
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--coverage-dir", type=Path)
    parser.add_argument("--scope", choices=("reviewed", "direct", "all"), default="reviewed")
    args = parser.parse_args()
    if args.scope != "reviewed" and not (args.coverage_dir and args.require_reviewed):
        parser.error("--scope requires --coverage-dir and --require-reviewed")
    if args.platform_report and not args.report:
        parser.error("--platform-report requires a primary --report")
    result = audit(json.loads(args.report.read_text()) if args.report else {},
                   [(path, json.loads(path.read_text())) for path in args.platform_report])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["summary"], result["backward"])
    missing = []
    if args.coverage_dir:
        missing = provider_coverage.render(result, args.coverage_dir, runner, args.scope)
    if args.require_reviewed:
        if (
            not result["run"]
            or result["run"].get("repository_commit") != result["registry_commit"]
        ):
            parser.error("report and kernel registry commits differ")
        gaps = [
            r["id"]
            for r in result["kernels"]
            if r["oracle"] and r["evidence"] not in ("pass", "unavailable")
        ]
        gaps.extend(k for k, v in result["packed_adjoints"].items() if v != "pass")
        gaps.extend(sorted(set(missing) - set(gaps)))
        if gaps:
            parser.error("Missing required kernel comparisons: " + ", ".join(gaps))


if __name__ == "__main__":
    main()
