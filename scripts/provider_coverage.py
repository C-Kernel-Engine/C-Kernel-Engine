"""Render a single inventory or nightly audit, never a union of old results."""

import csv
import json
from collections import Counter, defaultdict


def _csv(path, columns, items):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(items)


def render(result, directory, runner, require="reviewed"):
    from version.v8.scripts.ck_run_v8 import build_kernel_registry

    registry = runner.ROOT / "version/v8/kernel_maps/KERNEL_REGISTRY.json"
    if json.loads(registry.read_bytes()) != build_kernel_registry():
        raise ValueError("Stale kernel registry. Run make v8-regenerate-kernel-registry")
    directory.mkdir(parents=True, exist_ok=True)
    maps = {row["id"]: row for row in result["kernels"]}
    direct = result["declared_circuit_providers"]
    composite = result["composite_circuit_providers"]
    references = defaultdict(list)
    parents = defaultdict(list)
    bridges = set()
    families = set()
    serving = 0
    circuits = []
    for name, circuit in sorted({**direct, **composite}.items()):
        doc = json.loads((runner.ROOT / "version/v8/circuits" / (name + ".json")).read_bytes())
        families.add(doc["family"])
        serving += int("serving" in doc)
        ids = circuit["providers"]
        for key in ids:
            (references if name in direct else parents)[key].append(name)
        links = circuit.get("bridge_providers", [])
        bridges.update(links)
        circuits.append([name, doc["family"], "direct" if name in direct else "composite",
                         len(ids), sum(maps[k]["evidence"] == "pass" for k in ids),
                         " ".join(circuit["unreviewed"]), " ".join(links),
                         "serving" in doc, json.dumps(doc.get("flags", {}), sort_keys=True)])
    _csv(directory / "circuits.csv", ["circuit", "family", "scope", "providers", "passed",
          "unreviewed", "bridges", "serving", "declared_flags"], circuits)

    errors = []
    groups = defaultdict(list)
    inventory = []
    suites, targets = set(), set()
    for key, row in maps.items():
        groups[row["operation"]].append(key)
        source = "version/v8/kernel_maps/" + row["source"]
        try:
            py, native = runner.select_kernel_map_tests([source])
        except (OSError, ValueError) as exc:
            errors.append(f"{key} {exc}")
            py, native = [], []
        if not (py or native) or row["missing_files"]:
            errors.append(f"{key} missing route or file {row['missing_files']}")
        suites.update(py)
        targets.update(native)
        inventory.append([key, row["evidence"], row["operation"], row["symbol"],
                          len(references.get(key, [])), " ".join(references.get(key, [])),
                          " ".join(parents.get(key, [])), key in bridges,
                          json.dumps(row["quant"], sort_keys=True), " ".join(py),
                          " ".join(native), json.dumps(row["oracle"], sort_keys=True), source])
    inventory.sort(key=lambda r: (r[1] == "pass", -r[4], r[0]))
    columns = ["map", "evidence", "operation", "symbol", "direct_count", "direct_circuits",
               "composites", "bridge", "quant", "python", "make_keys", "contract", "source"]
    _csv(directory / "maps.csv", columns, inventory)
    _csv(directory / "gaps.csv", columns, (r for r in inventory if r[1] != "pass"))

    def metrics(ids):
        counts = Counter(maps[k]["evidence"] for k in ids)
        return [len(ids), len(ids) - counts["unreviewed"], counts["pass"]]

    _csv(directory / "operations.csv", ["operation", "maps", "reviewed", "passed"],
         ([op, *metrics(ids)] for op, ids in sorted(groups.items())))
    sections = {
        "All maps": maps, "Direct providers": references, "Bridges": bridges,
        "Direct or bridge": set(references) | bridges,
        "Backward": [k for k, r in maps.items() if r["backward"]],
    }
    required = {"reviewed": {k for k, r in maps.items() if r["oracle"] and r["evidence"] != "unavailable"},
                "direct": set(references) | bridges, "all": set(maps)}[require]
    failures = sorted(k for k in required if maps[k]["evidence"] != "pass")
    unavailable = {k: r["oracle"]["requires"] for k, r in maps.items()
                   if r["evidence"] == "unavailable"}
    summary = dict(platform_reports=result.get("platform_reports", []),
                   unavailable=unavailable, commit=result["registry_commit"], run=result["run"],
                   scopes={name: dict(zip(("total", "reviewed", "passed"), metrics(ids)))
                           for name, ids in sections.items()},
                   evidence=result["summary"]["evidence"], packed_adjoints=result["packed_adjoints"],
                   families=len(families), circuits=len(circuits), serving_profiles=serving,
                   direct_complete=sum(bool(r["providers"]) and
                                       all(maps[k]["evidence"] == "pass" for k in r["providers"])
                                       for r in direct.values()),
                   direct_circuits=len(direct), selection_errors=errors, python_suites=len(suites),
                   make_targets=len(targets), required_scope=require, missing_required=failures)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Provider coverage {result['registry_commit']}  ({directory})")
    print(f"{'Scope':22} {'Total':>7} {'Reviewed':>10} {'Passed':>8}")
    for name, ids in sections.items():
        total, reviewed, passed = metrics(ids)
        print(f"{name:22} {total:7} {reviewed:10} {passed:8}")
    print(f"{summary['direct_complete']}/{len(direct)} complete direct provider sets, "
          f"{serving}/{len(circuits)} serving profiles, {len(families)} families")
    for key, requirement in unavailable.items():
        print(f"Unavailable {key} ({requirement})")
    print(f"See {directory / 'gaps.csv'} for outstanding checks in circuit usage order.")
    if errors:
        raise ValueError("Invalid map selection: " + ", ".join(errors))
    return failures
