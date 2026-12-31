"""Report v8 declaration gaps using the compiler and the existing coverage inventories."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
V8 = ROOT / "version/v8"
FIXTURES = ROOT / "tests/fixtures"
BASELINE = V8 / "contracts/declaration_gaps.tsv"
sys.path[:0] = [str(ROOT), str(V8), str(V8 / "scripts")]

from scripts import audit_kernel_oracles as oracles
from scripts import contract_replays
from version.v8.scripts import audit_kernel_map_interfaces_v8 as interfaces
from version.v8.scripts.audit_template_circuit_v8 import audit_template_explicit_edges
from version.v8.scripts.ck_run_v8 import build_kernel_registry
from version.v8.scripts.contract_inventory_v8 import coverage, reduction_maps
from version.v8.scripts.strict_json_v8 import load_unique_json
from dsl_compiler.configuration import _expand_numerical_operations, _load_builtin_template_doc
from dsl_compiler.ir_lower_2 import load_kernel_call_abis
from dsl_compiler.reduction_preflight import check_circuit_reductions, missing_reductions


def snapshot(lines, filename, errors):
    actual = list(lines)
    if actual != (FIXTURES / filename).read_text().splitlines():
        errors.append(f"Live inventory differs from {filename}")
    return list(csv.DictReader(actual, delimiter="\t"))


def map_row(doc, oracle, reduction, validator):
    name = doc["id"]
    abi = doc.get("call_abi")
    if abi is not None:
        for error in validator.iter_errors(abi):
            raise ValueError(f"{name} call_abi{error.json_path}: {error.message}")
    interface = bool(doc.get("operation_interface"))
    if interface and not interfaces._has_complete_interface_abi(doc):
        raise ValueError(f"{name}: interface ports and ABI disagree")
    impl = doc.get("impl", {})
    modes = doc.get("modes", {})
    if not isinstance(modes, dict) or any(type(flag) is not bool for flag in modes.values()):
        raise ValueError(f"{name}: execution modes must be boolean flags")
    enabled = [key for key in ("inference", "training", "backward") if modes.get(key)]
    if impl.get("linkage") == "internal":
        if (modes or doc.get("selection") or doc.get("execution_mode") != "replay_only"
                or impl.get("replay_phase") not in ("prefill", "decode", "init", "training", "backward")):
            raise ValueError(f"{name}: private helpers require an explicit replay-only phase")
        enabled = ["replay_only"]
    elif "execution_mode" in doc:
        raise ValueError(f"{name}: replay-only mode is reserved for private helpers")
    return dict(id=name, operation=doc["op"], source=doc["_source_file"],
                modes=",".join(enabled),
                owned_abi=bool(abi), parameters=len((abi or {}).get("params", [])),
                interface=interface, reduction=reduction,
                oracle=(oracle or {}).get("oracle", ""), requires=(oracle or {}).get("requires", []))


def scan(errors):
    for folder in ("kernel_maps", "circuits"):
        for path in sorted((V8 / folder).glob("*.json")):
            load_unique_json(path)
    registry = build_kernel_registry()
    if registry != load_unique_json(oracles.REGISTRY):
        raise ValueError("KERNEL_REGISTRY.json differs from the live kernel maps")
    interfaces.validate_ratchet(interfaces.build_report(), load_unique_json(interfaces.BASELINE))
    load_kernel_call_abis()
    load_unique_json(oracles.CONTRACTS)
    audit = oracles.audit({})
    evidence = {row["id"]: row["oracle"] for row in audit["kernels"]}
    for row in audit["kernels"]:
        if row["missing_files"]:
            errors.append(f"{row['id']} missing test files {row['missing_files']}")
    reductions = snapshot(reduction_maps(), "v8_reduction_maps.tsv", errors)
    rules = {r["provider"]: r["contract/phase/status"] for r in reductions}
    validator = Draft202012Validator(load_unique_json(V8 / "schemas/kernel_call_abi.schema.json"))
    providers = registry["kernels"]
    maps = [map_row(d, evidence[d["id"]], rules.get(d["id"], "outside inventory"), validator)
            for d in providers]
    consumers = load_unique_json(V8 / "regression/provider_consumers.json")
    registered = {source for sources in consumers.values() for source in sources}
    for row in maps:
        row["replay"] = row["source"] in registered
    bindings = snapshot(coverage(), "v8_numerical_coverage.tsv", errors)
    gradient_cases = contract_replays.check_gradients(ROOT, providers, consumers)
    required = contract_replays.requirements(ROOT)
    contract_replays.check_inventory(required, providers, consumers, reductions, bindings)
    for row in maps:
        spec = required.get(("reduction", row["id"]))
        row["reduction_replay"] = spec["test"] if spec else ""
        row["reduction_replay_phase"] = spec["phase"] if spec else ""
    circuits = []
    for path in sorted((V8 / "circuits").glob("*.json")):
        name = path.stem
        doc = _expand_numerical_operations(_load_builtin_template_doc(name))
        edges = audit_template_explicit_edges(doc)
        sites = missing_reductions(doc, providers)
        try:
            check_circuit_reductions(doc, providers)
        except (ValueError, RuntimeError) as exc:
            errors.append(f"{name}: {exc}")
        modes = Counter(r["mode"] for r in bindings if r["circuit"] == name)
        composite = audit["composite_circuit_providers"].get(name, {})
        selected = (composite or audit["declared_circuit_providers"][name])["providers"]
        circuits.append(dict(id=name, components=composite.get("components", []),
                             providers=selected, unreviewed=[k for k in selected if not evidence[k]],
                             production=modes["production"], bringup=modes["bringup"],
                             explicit=edges["explicit_count"], missing_edges=edges["missing"],
                             missing_reductions=sites))
    contracts = load_unique_json(V8 / "contracts/numerical_execution.json")["contracts"]
    statuses = {name: spec["status"] for name, spec in contracts.items()}
    return dict(maps=maps, circuits=circuits, bindings=bindings, numerical_contracts=statuses, gradients=[
        dict(forward=fwd, rule=rule, backward=bwd, test=None if test == "-" else test)
        for (fwd, rule, bwd), test in gradient_cases.items()
    ])


def gaps(report):
    """Preserve identity and multiplicity. Reductions and modes already have exact fixtures."""
    for row in report["maps"]:
        for field in ("owned_abi", "interface", "oracle", "modes"):
            if not row[field]:
                yield f"map\t{row['id']}\t{field}"
    for row in report["circuits"]:
        for port in row["missing_edges"]:
            yield f"edge\t{row['id']}\t{port}"


def check(report, baseline, strict=False):
    found = Counter(gaps(report))
    known = Counter(baseline)
    errors = [f"New gap {key}" for key in (found - known).elements()]
    errors.extend(f"Remove resolved baseline entry {key}" for key in (known - found).elements())
    for circuit in report["circuits"]:
        if circuit["bringup"]:
            errors.append(f"{circuit['id']}: {circuit['bringup']} bring-up selections require production evidence")
        if circuit["missing_edges"]:
            errors.append(f"{circuit['id']}: explicit circuit edges required {circuit['missing_edges']}")
    for row in report["maps"]:
        if row["reduction"] == "undeclared":
            errors.append(f"{row['id']}: missing reduction declaration")
        if not row["modes"]:
            errors.append(f"{row['id']}: explicit execution mode required")
        if not row["interface"]:
            errors.append(f"{row['id']}: interface with ABI port owners required")
        if not row["oracle"]:
            errors.append(f"{row['id']}: registered numerical comparison required")
        if not row["replay"]:
            errors.append(f"{row['id']}: indexed generated replay required")
        if not row["owned_abi"]:
            errors.append(f"{row['id']}: map-owned call ABI required even on the baseline")
    pending = [name for name, status in report.get("numerical_contracts", {}).items()
               if status != "validated"]
    if strict and pending:
        errors.append(f"Strict mode requires validation of {len(pending)} numerical contracts: {sorted(pending)}")
    if strict and any(not edge["test"] for edge in report.get("gradients", [])):
        errors.append("Strict mode requires connected training replays")
    if strict and (found or any(m["reduction"] == "undeclared" or
                               m["reduction"].startswith("logical_only:") for m in report["maps"])
                   or any(c["missing_reductions"] for c in report["circuits"])):
        errors.append("Strict mode requires closing all tracked gaps")
    return errors


def markdown(report, errors):
    lines = ["## CKE v8 declaration standards", "",
             "**Gate failed**" if errors else "**No new gaps**", ""]
    if errors:
        lines.extend(["<pre>", *[escape(e[:500]) for e in errors[:20]], "</pre>", ""])
    if not report:
        return "\n".join(lines)
    maps, circuits = report["maps"], report["circuits"]
    governed = [m for m in maps if m["reduction"] != "outside inventory"]
    lines.extend([
        f"Scanned {len(maps)} kernel maps and {len(circuits)} built-in circuits. "
        "Static declarations only. Numerical execution and model parity are separate gates.", "",
        "| Map requirement | Covered | Gap | Total |", "|---|---:|---:|---:|"])
    for label, rows, key in [
        ("Explicit execution modes", maps, "modes"),
        ("Map-owned call ABI", maps, "owned_abi"), ("Interface with matching ABI ports", maps, "interface"),
        ("Declared reduction or explicit none in tracked families", governed, "reduction"),
        ("Indexed generated replay", maps, "replay"),
        ("Numerical comparison registered", maps, "oracle")]:
        n = sum(bool(r[key]) and r[key] != "undeclared" for r in rows)
        lines.append(f"| {label} | {n} | {len(rows)-n} | {len(rows)} |")
    statuses = report.get("numerical_contracts", {})
    validated = sum(s == "validated" for s in statuses.values())
    lines.append(f"| Validated numerical execution contracts | {validated} | {len(statuses)-validated} | {len(statuses)} |")
    gradients = report.get("gradients", [])
    paired = sum(bool(edge["test"]) for edge in gradients)
    lines.append(f"| Registered forward and backward pairs in one training build | {paired} | {len(gradients)-paired} | {len(gradients)} |")
    logical = sum(r["reduction"].startswith("logical_only:") for r in governed)
    tracked = [r for r in governed if r["reduction"].startswith("logical_only:")]
    bound = sum(bool(r.get("reduction_replay")) for r in tracked)
    lines.append(f"| Phase-specific replay registered for logical reductions | {bound} | {logical-bound} | {logical} |")
    lines.extend(["", f"{logical} declarations describe logical sites only. "
                  "These grant no numerical execution capability.", "", "Selections count operation and phase pairs. Composite (*) provider counts include "
                  "components and bridges. Selection counts are local to each circuit. "
                  "Edges cover ports checked by the template audit.", "",
                  "| Circuit | Providers | Unreviewed | Production | Bring-up | Explicit edges | Missing edges | Missing reductions |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    totals = Counter()
    for c in circuits:
        counts = [len(c["providers"]), len(c["unreviewed"]), c["production"], c["bringup"],
                  c["explicit"], len(c["missing_edges"]), sum(c["missing_reductions"].values())]
        totals.update(dict(enumerate(counts)))
        name = c["id"] + (" (*)" if c["components"] else "")
        lines.append(f"| `{name}` | " + " | ".join(map(str, counts)) + " |")
    lines.append("| Total across circuits | " + " | ".join(str(totals[i]) for i in range(7)) + " |")
    if gradients:
        lines.extend(["", "### Declared training provider pairs", "",
                      "| Forward | Gradient rule | Backward | Registered training case |",
                      "|---|---|---|---|"])
        for edge in gradients:
            case = edge["test"] or "Outstanding"
            lines.append(f"| {edge['forward']} | {edge['rule']} | {edge['backward']} | {case} |")
    lines.extend(["", "See maps.csv and standards.json for individual maps, bindings, ports and reduction sites.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    errors = []
    report = {}
    csv_path = args.out / "maps.csv"
    csv_path.unlink(missing_ok=True)
    try:
        report = scan(errors)
        errors.extend(check(report, BASELINE.read_text().splitlines(), args.strict))
    except (ValueError, RuntimeError, KeyError, TypeError, OSError, AssertionError) as exc:
        errors.append(f"{type(exc).__name__} {exc}")
    if report:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["maps"][0]))
            writer.writeheader()
            writer.writerows(report["maps"])
    (args.out / "standards.json").write_text(json.dumps(dict(errors=errors, **report), indent=2) + "\n")
    summary = markdown(report, errors)
    (args.out / "summary.md").write_text(summary)
    print(summary)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
