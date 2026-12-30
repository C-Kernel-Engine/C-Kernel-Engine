"""Join tracked reductions and circuit requests to passing generated calls.

The compiler's audit events prove provider and phase. Numerical assertions live
in the indexed tests. Neither a successful build nor a passing leaf comparison
proves a reduction tree, an entire model or a deployment target.
"""

import csv
import json

from version.v8.scripts.lowered_consumers_v8 import records


def requirements(root):
    folder = root / "version/v8/regression"
    result = {}
    for kind, width in (("reduction", 3), ("selection", 6)):
        with (folder / f"{kind}_replays.tsv").open() as stream:
            for row in csv.reader(stream, delimiter="\t"):
                if len(row) != width or not all(field.strip() for field in row):
                    raise ValueError(f"invalid {kind} replay {row}")
                if kind == "selection":
                    circuit, operation, phase, contract, provider, test = row
                    key = (kind, circuit, operation, phase)
                else:
                    provider, phase, test = row
                    contract = None
                    key = (kind, provider)
                if key in result or phase not in {"prefill", "decode", "training", "backward"}:
                    raise ValueError(f"duplicate or invalid replay {row}")
                result[key] = dict(provider=provider, phase=phase, test=test, contract=contract)
    return result


def check_inventory(required, providers, index, reductions, selections):
    sources = {row["id"]: row["_source_file"] for row in providers}
    bindings = {("selection", row["circuit"], row["operation"], row["phase"]): row
                for row in selections if row["mode"] != "undeclared"}
    needed = {("reduction", row["provider"]) for row in reductions
              if row["contract/phase/status"].startswith("logical_only:")}
    needed.update(k for k, row in bindings.items() if row["mode"] == "bringup")
    if needed - required.keys():
        raise ValueError(f"uncovered contract replays {sorted(needed - required.keys())}")
    for key, spec in required.items():
        if sources.get(spec["provider"]) not in index.get(spec["test"], []):
            raise ValueError(f"{key}: unindexed replay {spec}")
        if key[0] == "selection":
            row = bindings.get(key)
            if not row or any(row[k] != spec[k] for k in ("contract", "provider")):
                raise ValueError(f"{key}: stale selection replay {spec}")


def verify(required, nodes, observations, revision, output):
    """Require the declared provider in the exact test and phase for this run."""
    seen = {}
    for row in observations:
        if row["revision"] != revision:
            continue
        for build in row["builds"]:
            for name, provider in build["providers"].items():
                if provider["calls"] > 0 and build["build"]:
                    seen[row["test"], name, build["phase"]] = build["build"]
    verdicts = []
    for key, spec in required.items():
        if spec["test"] not in nodes:
            continue
        digest = seen.get((spec["test"], spec["provider"], spec["phase"]))
        verdicts.append(dict(scope=key, **spec, build=digest, passed=bool(digest)))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(revision=revision, results=verdicts), indent=2) + "\n")
    missing = [row["scope"] for row in verdicts if not row["passed"]]
    if missing:
        raise ValueError(f"missing passing generated phase replays {missing}")
    return verdicts


def verify_run(root, nodes, directory, revision):
    return verify(requirements(root), set(nodes), records(directory, revision), revision,
                  root / "build/coverage/contract-replays.json")
