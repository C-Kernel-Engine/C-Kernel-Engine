"""Index observed checked builds and query passing test consumers by provider map or C source."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path


def summarize(graph, plan, providers, identity):
    used = {}
    for op in plan["operations"]:
        name = op["call_abi"]["kernel_id"]
        if name not in used:
            used[name] = {"map": "version/v8/kernel_maps/" + op["call_abi"]["source_file"],
                          "sources": sorted(providers[name]["impl"]["sources"]), "calls": 0, "scalar_bindings": set()}
        used[name]["calls"] += 1
        scalars = tuple((a["name"], a["expr"]) for a in op["args"]
                        if a["source"].partition(":")[0] in ("runtime", "dim", "const", "resolved"))
        used[name]["scalar_bindings"].add(scalars)
    for provider in used.values():
        provider["scalar_bindings"] = sorted(provider["scalar_bindings"])
    return {"circuit": graph["name"], "entry": plan["entry"]["function"], "phase": plan["mode"],
            "build": identity, "providers": used}


def records(directory, revision, clean_only=False):
    for path in directory.glob("run-*/*.json"):
        record = json.loads(path.read_text())
        if record["revision"] != revision or (clean_only and not record["clean_checkout"]):
            continue
        if record["format"] != "cke.lowered-consumers.v1":
            raise ValueError(f"{path}: unsupported consumer evidence")
        yield record


def observed_maps(directory, revision, paths=None, clean_only=False):
    observed = {}
    for record in records(directory, revision, clean_only):
        for build in record["builds"]:
            for provider in build["providers"].values():
                if paths is None or paths.intersection([provider["map"], *provider["sources"]]):
                    observed.setdefault(record["test"], set()).add(provider["map"])
    return observed


def matching_tests(directory, revision, paths, representatives=False, clean_only=False):
    matches = set()
    best = {}
    valid = 0
    for record in records(directory, revision, clean_only):
        valid += 1
        for build in record["builds"]:
            for name, provider in build["providers"].items():
                if not paths.intersection([provider["map"], *provider["sources"]]):
                    continue
                matches.add(record["test"])
                if representatives:
                    for scalars in provider["scalar_bindings"]:
                        kind = (name, build["phase"], tuple(tuple(item) for item in scalars))
                        candidate = (record["seconds"], record["test"])
                        if kind not in best or candidate < best[kind]:
                            best[kind] = candidate
    if not valid:
        raise ValueError(f"no recorded passing consumers for revision {revision}")
    return sorted({test for _, test in best.values()} if representatives else matches)


def save(directory, revision, node, builds, seconds, clean_checkout):
    from tempfile import NamedTemporaryFile
    key = hashlib.sha256((revision + "\0" + node).encode()).hexdigest()
    record = {"format": "cke.lowered-consumers.v1", "revision": revision, "test": node, "seconds": seconds, "clean_checkout": clean_checkout,
              "builds": list(builds.values())}
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, mode="w", delete=False) as tmp:
        json.dump(record, tmp, sort_keys=True)
    Path(tmp.name).replace(directory / (key + ".json"))


def training_observation(ir, events, library, emitted, *, registry=None, rules=None):
    """Join one completed native X-Ray step to its exact forward references."""
    if not events or events[-1] != (2, 0) or events.count((2, 0)) != 1:
        raise ValueError("expected one completed training step")
    positions = {event: index for index, event in enumerate(events)}
    forward = {op["op_id"]: op["kernel_id"] for op in ir["forward"]}
    edges = []
    providers = dict(emitted)
    if registry is not None:
        # Older training lowerings call linked engine symbols directly. Require
        # both the executed operation IDs and imports of the mapped functions.
        kernels = {item["id"]: item for item in registry["kernels"]}
        symbols = subprocess.check_output(["nm", "-D", "-u", str(library)], text=True)
        imports = {line.split()[-1] for line in symbols.splitlines() if line.strip()}
        linked = set()
    for op in ir["backward"]:
        rule = op.get("grad_rule")
        if not rule or op["op"] == "grad_accumulate":
            continue
        ref = op["forward_ref"]
        first = positions.get((0, ref))
        last = positions.get((1, op["op_id"]))
        if first is None or last is None or first >= last:
            continue
        fwd, bwd = forward[ref], op["kernel_id"]
        managed = rules["training_provider_rules"].get(fwd, []) if registry is not None else []
        if rule in ([managed] if isinstance(managed, str) else managed):
            for kid, event in ((fwd, (0, ref)), (bwd, (1, op["op_id"]))):
                if kid in emitted or event in linked:
                    continue
                item = kernels[kid]
                if item["impl"]["function"] not in imports:
                    raise ValueError(f"missing native training symbol for {kid}")
                entry = providers.setdefault(kid, dict(
                    map="version/v8/kernel_maps/" + item["_source_file"],
                    sources=sorted(item["impl"]["sources"]), calls=0, scalar_bindings=[]))
                entry["calls"] += 1
                linked.add(event)
        if fwd in providers and bwd in providers:
            edges.append((fwd, rule, bwd))
    return providers, hashlib.sha256(library.read_bytes()).hexdigest(), edges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--revision", required=True, help="exact commit of the baseline run")
    parser.add_argument("paths", nargs="*", help="repository-relative map or implementation paths")
    parser.add_argument("--representatives", action="store_true",
                        help="fastest observed test per provider, phase and lowered scalar signature")
    parser.add_argument("--test-merge", action="store_true",
                        help="replay matching tests for staged changes against the exact baseline revision")
    args = parser.parse_args()
    if args.test_merge:
        if args.paths:
            parser.error("--test-merge determines paths from the proposed merge")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if head != args.revision:
            parser.error("the disposable checkout must be at the indexed base commit")
        changed = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z", head, "--"])
        args.paths = [name.decode() for name in changed.split(b"\0") if name]
    elif not args.paths:
        parser.error("provide a repository-relative source or map path")
    hits = matching_tests(args.directory, args.revision, set(args.paths), args.representatives, clean_only=args.test_merge)
    if not hits:
        parser.exit(0 if args.test_merge else 2,
                    "No observed consumer for these paths; broader gates remain necessary.\n")
    print("\n".join(hits), flush=True)
    if args.test_merge:
        for node in hits:
            path, sep, _ = node.partition("::")
            target = Path(path)
            if not sep or target.is_absolute() or ".." in target.parts or target.parts[:1] != ("tests",):
                parser.error("invalid consumer test path in baseline inventory")
        with TemporaryDirectory() as rerun:
            subprocess.run([sys.executable, "-m", "pytest", "-q", "--", *hits], check=True,
                           env=dict(os.environ, CK_LOWERED_CONSUMER_DIR=rerun))
            expected = observed_maps(args.directory, args.revision, set(args.paths), clean_only=True)
            actual = observed_maps(Path(rerun), head)
            for test in hits:
                missing = expected[test] - actual.get(test, set())
                if missing:
                    parser.exit(1, f"No passing replay observed for {test}: {', '.join(sorted(missing))}\n")
