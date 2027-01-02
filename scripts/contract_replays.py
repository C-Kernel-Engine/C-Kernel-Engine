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


def verify(required, nodes, observations, revision, output, *, gradients=None):
    """Require the declared provider in the exact test and phase for this run."""
    observations = list(observations)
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
    verdicts.extend(verify_gradients(gradients or {}, nodes, observations, revision))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(revision=revision, results=verdicts), indent=2) + "\n")
    missing = [row["scope"] for row in verdicts if not row["passed"]]
    if missing:
        raise ValueError(f"missing passing generated phase replays {missing}")
    return verdicts


def verify_run(root, nodes, directory, revision):
    return verify(requirements(root), set(nodes), records(directory, revision), revision,
                  root / "build/coverage/contract-replays.json", gradients=gradient_cases(root))


def gradient_cases(root):
    """Keys are the actual lowered forward provider, rule and backward provider."""
    result = {}
    path = root / "version/v8/regression/gradient_replays.tsv"
    for line in path.read_text().splitlines():
        fwd, rule, bwd, test = line.split("\t")
        key = (fwd, rule, bwd)
        if key in result or not all(key) or not test or test == "-":
            raise ValueError(f"invalid gradient replay {line}")
        result[key] = test
    return result


def check_gradients(root, providers, index):
    doc = json.loads((root / "version/v8/scripts/grad_rules_v8.json").read_text())
    expected = set()
    sources = {row["id"]: row["_source_file"] for row in providers}
    for provider in providers:
        fwd = provider["id"]
        direct = provider.get("training_contract", {}).get("differentiation", {})
        rules = direct.get("gradient_rule") or doc["training_provider_rules"].get(fwd, [])
        for rule in rules if isinstance(rules, list) else [rules]:
            definition = doc["rules"][rule]
            if definition["status"] == "ready":
                for op in definition["backward_ops"]:
                    expected.add((fwd, rule, op["kernel_id"]))
    cases = gradient_cases(root)
    if expected != cases.keys():
        raise ValueError(f"gradient replay inventory mismatch {expected ^ cases.keys()}")
    for (fwd, rule, bwd), test in cases.items():
        if not {sources[fwd], sources[bwd]} <= set(index.get(test, [])):
            raise ValueError(f"unindexed training pair {fwd} -> {rule} -> {bwd}")
    return cases


def verify_gradients(cases, nodes, observations, revision):
    """The VJP and its forward reference must belong to one certified library."""
    seen = {}
    for row in observations:
        if row["revision"] != revision:
            continue
        for build in row["builds"]:
            if build["phase"] != "training" or not build.get("build"):
                continue
            for fwd, rule, bwd in build.get("gradient_edges", []):
                if all(build["providers"].get(p, {}).get("calls", 0) > 0 for p in (fwd, bwd)):
                    seen[row["test"], (fwd, rule, bwd)] = build["build"]
    results = []
    for edge, test in cases.items():
        if test not in nodes:
            continue
        digest = seen.get((test, edge))
        if not digest:
            raise ValueError(f"no connected native gradient replay for {edge} in {test}")
        results.append(dict(scope=["gradient", *edge], test=test, build=digest, passed=True))
    return results


def check_changes(old_cases, new_cases, old_bindings, new_bindings, required, *,
                  old_requests=(), retained_reductions=()):
    """Keep historical gaps visible. Every new binding needs evidence immediately."""
    for edge, test in new_cases.items():
        if test == "-":
            raise ValueError(f"new training pair requires a generated gradient replay {edge}")
    for fwd, rule, bwd in old_cases:
        if not any(edge[0] == fwd and edge[2] == bwd for edge in new_cases):
            raise ValueError(f"lost training provider pair {fwd} -> {bwd}")
    for provider in retained_reductions:
        if ("reduction", provider) not in required:
            raise ValueError(f"lost reduction replay for {provider}")
    tracked = {tuple(row[:3]) for row in old_requests}
    previous = {tuple(row[:3]): tuple(row[3:]) for row in old_bindings}
    for row in new_bindings:
        if row[-1] == "undeclared":
            continue
        key = tuple(row[:3])
        if ("selection", *key) in required:
            continue
        if key in tracked:
            raise ValueError(f"lost selection replay for {key}")
        if previous.get(key) != tuple(row[3:]):
            raise ValueError(f"changed numerical selection requires a generated replay {key}")
