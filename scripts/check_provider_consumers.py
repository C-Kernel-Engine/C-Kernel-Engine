"""Select checked-bundle replay tests by the provider maps observed in successful runs."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from version.v8.scripts.lowered_consumers_v8 import observed_maps

MAPS = Path("version/v8/kernel_maps")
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
            if header.is_relative_to(ROOT) and header.is_file():
                found.append(str(header.relative_to(ROOT)))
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
        if path.name.upper().startswith("KERNEL_"):
            continue
        data = json.loads(path.read_text())
        if str(MAPS / path.name) in paths or touches_sources(data.get("impl", {}).get("sources", []), paths):
            affected.add(path.name)
    return affected


def observed_replays(nodes):
    """Use the existing passing-test audit hook and fresh evidence for this invocation."""
    with TemporaryDirectory() as directory:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "--", *nodes], cwd=ROOT,
                       env=dict(os.environ, CK_LOWERED_CONSUMER_DIR=directory), stdout=sys.stderr, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        return {test: {Path(path).name for path in maps}
                for test, maps in observed_maps(Path(directory), head).items()}


def changed_paths(base, staged, *flags):
    target = ["--cached", base] if staged else [base, "HEAD"]
    output = subprocess.check_output(["git", "diff", "--name-only", "-z", *flags, *target, "--"], cwd=ROOT)
    return {os.fsdecode(path) for path in output.split(b"\0") if path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--changed-since", metavar="BASE")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--record", nargs="+", metavar="PYTEST_NODE",
                        help="run named tests and print their observed index entries as JSON")
    args = parser.parse_args()
    if args.record:
        if args.paths or args.changed_since or args.staged or args.list:
            parser.error("--record takes only pytest node IDs")
        observed = observed_replays(args.record)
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
    added = set()
    if args.changed_since:
        base = subprocess.check_output(["git", "rev-parse", "--verify", args.changed_since + "^{commit}"],
                                       cwd=ROOT, text=True).strip()
        paths.update(changed_paths(base, args.staged))
        added = changed_paths(base, args.staged, "--diff-filter=A", "--no-renames")

    index = json.loads((ROOT / INDEX).read_text())
    affected = affected_maps(paths)
    hits = {}
    recheck_index = bool(paths.intersection({
        str(INDEX), "scripts/check_provider_consumers.py", "tests/conftest.py",
        "version/v8/scripts/lowered_consumers_v8.py",
    })) or any(p.startswith("version/v8/scripts/build_") or p in {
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

    gaps = affected.difference(*hits.values())
    for name in sorted(gaps):
        print(f"No registered generated consumer: {MAPS / name}")
    if any(str(MAPS / name) in added for name in gaps):
        parser.exit(1, "New provider maps require a passing generated consumer. Record it with --record.\n")
    if not hits:
        if not affected:
            print("No affected provider maps or registered tests.")
        return 0 if args.changed_since else 2
    for test, maps in hits.items():
        print(test, ", ".join(sorted(maps)), flush=True)
    if args.list:
        return 0
    observed = observed_replays(list(hits))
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
