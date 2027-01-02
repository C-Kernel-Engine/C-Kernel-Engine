"""Select checked-bundle replay tests by the provider maps observed in successful runs."""

import argparse
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_kernel_representation import implementation
from scripts.contract_replays import check_changes, gradient_cases, requirements, verify_run
from version.v8.scripts.lowered_consumers_v8 import observed_maps

MAPS = Path("version/v8/kernel_maps")
METADATA = {"KERNEL_REGISTRY.json", "KERNEL_SOURCES.json",
            "kernel_bindings.json", "kernel_bindings.overlay.json"}
INDEX = Path("version/v8/regression/provider_consumers.json")
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


@lru_cache(maxsize=None)
def local_includes(source):
    path = ROOT / source
    if not path.is_file():
        return ()
    found = []
    for name in INCLUDE.findall(path.read_text(errors="replace")):
        for directory in (path.parent, ROOT / "include"):
            header = (directory / name).resolve()
            # Keep missing candidates so a deleted or shadowed header still
            # matches the diff. Stop at the first existing include.
            if header.is_relative_to(ROOT):
                found.append(str(header.relative_to(ROOT)))
                if header.is_file():
                    break
    return found


def touches_sources(sources, paths):
    pending = list(sources)
    visited = set()
    while pending:
        source = pending.pop()
        if source in paths:
            return True
        if source not in visited:
            visited.add(source)
            pending.extend(local_includes(source))
    return False


def affected_maps(paths):
    affected = set()
    for path in (ROOT / MAPS).glob("*.json"):
        if path.name in METADATA:
            continue
        data = json.loads(path.read_text())
        if str(MAPS / path.name) in paths or touches_sources((data.get("impl") or implementation(data) or {}).get("sources", []), paths):
            affected.add(path.name)
    return affected


# These modules invoke make against shared build/ outputs. Drain readers before
# each writer. Keep chunks of the same module on a single worker.
SHARED_BUILD = {
    "tests/test_v8_causal_fp32_attention.py",
    "tests/test_v8_intellect4_precision.py",
    "tests/test_v8_muon_training.py",
    "tests/test_v8_nemotron_decision.py",
}


def replay_module(cases, directory, stop):
    for start in range(0, len(cases), 48):
        if stop.is_set():
            return
        chunk = cases[start:start + 48]
        with TemporaryDirectory(dir=directory) as tmp:
            subprocess.run(
                [sys.executable, "-m", "pytest", "-v", "-rs", "-o", f"cache_dir={tmp}/pytest-cache", "--", *chunk],
                cwd=ROOT, env=dict(os.environ, CK_LOWERED_CONSUMER_DIR=directory, TMPDIR=tmp),
                stdout=sys.stderr, check=True,
            )


def observed_replays(nodes, jobs=1):
    """Run separate pytest processes. Only read fresh evidence once all succeed."""
    modules = {}
    for node in nodes:
        modules.setdefault(node.partition("::")[0], []).append(node)
    stop = Event()
    with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=jobs) as pool:
        def run(cases):
            if not stop.is_set():
                try:
                    replay_module(cases, directory, stop)
                except Exception:
                    stop.set()
                    raise

        pending = []
        for module, cases in modules.items():
            if module in SHARED_BUILD:
                for task in pending:
                    task.result()
                pending.clear()
                run(cases)
            else:
                pending.append(pool.submit(run, cases))
        for task in pending:
            task.result()
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        verify_run(ROOT, nodes, Path(directory), head)
        return {test: {Path(path).name for path in maps}
                for test, maps in observed_maps(Path(directory), head).items()}


def changed_paths(base, staged, *flags):
    target = ["--cached", base] if staged else [base, "HEAD"]
    output = subprocess.check_output(["git", "diff", "--no-renames", "--name-only", "-z", *flags, *target, "--"], cwd=ROOT)
    return {os.fsdecode(path) for path in output.split(b"\0") if path}


def check_numerical_debt(old_contracts, new_contracts, old_sites, new_sites):
    """Compare identities so closing one gap cannot conceal another."""
    def pending(contracts):
        return {name for name, spec in contracts.items() if spec["status"] != "validated"}

    observed = pending(new_contracts) - pending(old_contracts)
    logical = set(new_sites) - set(old_sites)
    if logical or observed:
        raise ValueError(f"New numerical debt: logical sites={sorted(logical)}, contracts={sorted(observed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--changed-since", metavar="BASE")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--record", nargs="+", metavar="PYTEST_NODE",
                        help="run named tests and print their observed index entries as JSON")
    parser.add_argument("--jobs", type=int, default=os.environ.get("CKE_REPLAY_JOBS", "1"), metavar="N",
                        help="concurrent pytest modules (default CKE_REPLAY_JOBS or 1, maximum 16)")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("--jobs must be between 1 and 16")
    if args.record:
        if args.paths or args.changed_since or args.staged or args.list:
            parser.error("--record takes only pytest node IDs")
        observed = observed_replays(args.record, args.jobs)
        missing = set(args.record) - observed.keys()
        if missing:
            parser.exit(1, f"No passing checked-bundle observation for {sorted(missing)}\n")
        print(json.dumps({t: sorted(m) for t, m in observed.items()}, indent=2, sort_keys=True))
        return 0
    if args.staged and not args.changed_since:
        parser.error("--staged requires --changed-since")
    if not args.paths and not args.changed_since:
        parser.error("provide a source or map path, or --changed-since BASE")
    paths = {str(p.resolve(strict=True).relative_to(ROOT)) for p in args.paths}
    if args.changed_since:
        base = subprocess.check_output(["git", "rev-parse", "--verify", args.changed_since + "^{commit}"],
                                       cwd=ROOT, text=True).strip()
        paths.update(changed_paths(base, args.staged))

    contract_path = "version/v8/contracts/numerical_execution.json"
    sites_path = "version/v8/contracts/logical_reductions.tsv"
    if args.changed_since and paths.intersection({contract_path, sites_path}):
        def original(path):
            return subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=ROOT, text=True)

        check_numerical_debt(json.loads(original(contract_path))["contracts"],
                             json.loads((ROOT / contract_path).read_text())["contracts"],
                             original(sites_path).splitlines(), (ROOT / sites_path).read_text().splitlines())

    gradient_path = "version/v8/regression/gradient_replays.tsv"
    selection_path = "tests/fixtures/v8_numerical_coverage.tsv"
    phase_path = "version/v8/regression/selection_replays.tsv"
    reduction_path = "version/v8/regression/reduction_replays.tsv"
    if args.changed_since and paths.intersection({gradient_path, selection_path, phase_path, reduction_path}):
        def previous(path):
            if not subprocess.check_output(["git", "ls-tree", base, "--", path], cwd=ROOT):
                return None
            content = subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=ROOT, text=True)
            return [line.split("\t") for line in content.splitlines()]

        old = previous(gradient_path)
        cases = gradient_cases(ROOT)
        before = {tuple(row[:3]): row[3] for row in old} if old is not None else cases
        current = (ROOT / selection_path).read_text().splitlines()[1:]
        check_changes(before, cases, (previous(selection_path) or [])[1:],
                      [line.split("\t") for line in current], requirements(ROOT),
                      old_requests=previous(phase_path) or (),
                      retained_reductions={row[0] for row in previous(reduction_path) or ()
                                           if (ROOT / MAPS / (row[0] + ".json")).is_file()})

    index = json.loads((ROOT / INDEX).read_text())
    if not isinstance(index, dict) or not index:
        parser.error("empty generated consumer index")
    for node, providers in index.items():
        if ("::" not in node or not isinstance(providers, list) or not providers or
                not all(isinstance(name, str) and Path(name).name == name and
                        name.endswith(".json") and (ROOT / MAPS / name).is_file()
                        for name in providers) or len(providers) != len(set(providers))):
            parser.error(f"invalid generated provider registration for {node}")
    if args.changed_since and str(INDEX) in paths:
        before = json.loads(subprocess.check_output(["git", "show", f"{base}:{INDEX}"], cwd=ROOT))
        retained = {name for names in before.values() for name in names if (ROOT / MAPS / name).is_file()}
        lost = retained.difference(*index.values())
        if lost:
            parser.exit(1, f"Lost last generated replay for {sorted(lost)}. Record a replacement.\n")
    affected = affected_maps(paths)
    hits = {}
    recheck_index = bool(paths.intersection({
        "tests/v8_causal_attention_reference.py", "tests/test_v8_circuit_providers.py",
        "tests/v8_training_oracles.py", "tests/deltanet_mail_v8.py", "version/v8/scripts/xray_train_activations_v8.py",
        "version/v8/scripts/map_training_binding_v8.py", "version/v8/training/bf16_projection.py",
        gradient_path, "version/v8/scripts/grad_rules_v8.json", "tests/v8_training_test_helpers.py",
        "version/v8/scripts/lower_circuit_training_v8.py", "version/v8/scripts/lower_ir2_backward_v8.py",
        str(INDEX), "scripts/check_provider_consumers.py", "scripts/contract_replays.py",
        reduction_path, phase_path,
        "tests/fixtures/v8_numerical_coverage.tsv", "tests/fixtures/v8_reduction_maps.tsv", "tests/conftest.py",
        "version/v8/scripts/lowered_consumers_v8.py",
    })) or any(p.startswith(("version/v8/scripts/build_", "version/v8/scripts/codegen_",
                         "version/v8/dsl_compiler/", "version/v8/circuits/", "version/v8/contracts/")) or p in {
        "version/v8/dsl_policy.json", "version/v8/scripts/memory_planner_v8.py",
        "version/v8/scripts/codegen_v8.py", "version/v8/scripts/compile_checked_bundle_v8.py"
    } for p in paths)
    for test, maps in index.items():
        if not maps:
            parser.error(f"empty provider registration for {test}")
        relevant = set(maps) & affected
        if recheck_index or test.split("::")[0] in paths:
            relevant = set(maps)
        if relevant:
            hits[test] = relevant

    # Registration covers the entire inventory, even on unrelated diffs.
    # Fresh execution remains scoped to touched providers and compiler changes.
    inventory = {path.name for path in (ROOT / MAPS).glob("*.json")
                 if path.name not in METADATA}
    gaps = inventory.difference(*index.values()) | affected.difference(*hits.values())
    for name in sorted(gaps):
        print(f"No registered generated consumer: {MAPS / name}")
    if gaps:
        parser.exit(1, "All provider maps require a passing generated consumer. Record it with --record.\n")
    if not hits:
        if not affected:
            print("No affected provider maps or registered tests.")
        return 0 if args.changed_since else 2
    for test, maps in hits.items():
        print(test, ", ".join(sorted(maps)), flush=True)
    if args.list:
        return 0
    observed = observed_replays(list(hits), args.jobs)
    ok = True
    for test in hits:
        actual = observed.get(test, set())
        missing = set(index[test]) - actual
        extra = actual - set(index[test])
        if extra:
            print(f"Record newly observed providers for {test}: {', '.join(sorted(extra))}", file=sys.stderr)
            ok = False
        if missing:
            print(f"No passing replay observed for {test}: {', '.join(sorted(missing))}", file=sys.stderr)
            ok = False
        elif not extra:
            print(f"Consumer passed: {test}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
