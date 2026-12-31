"""Validate generated-C completion claims without running contributor-supplied commands."""

import argparse
import hashlib
import os
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from version.v8.scripts.generated_composition_contract_v8 import require_generated_e2e
from version.v8.scripts.audit_dsl_policy_v8 import (
    execution_changes,
    offline_reference,
    execution_findings,
)

if __package__:
    from .audit_model_runtime_dependencies import candidate_imports, provider_dependencies
    from .check_external_runtime_evidence import signals
else:
    from audit_model_runtime_dependencies import candidate_imports, provider_dependencies
    from check_external_runtime_evidence import signals

DIRECTORY = "version/v8/testing/execution/"
REGISTRY = "version/v8/kernel_maps/KERNEL_REGISTRY.json"
SLUG = r"[a-z0-9][a-z0-9_-]{0,79}"
SHA = r"[0-9a-f]{64}"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def git(*args):
    return subprocess.check_output(["git", *args])


def read(rev, path):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), f"duplicate field in {path}")
        return result

    return json.loads(git("show", f"{rev}:{path}"), object_pairs_hook=unique)


def native_providers(registry):
    """Provider registration alone does not guarantee native execution."""
    kernels = registry["kernels"]
    require(len({item["id"] for item in kernels}) == len(kernels), "duplicate provider IDs")
    return {item["id"] for item in kernels if not provider_dependencies(item)}


def verify_candidates(head, candidates):
    require(
        isinstance(candidates, list)
        and candidates
        and all(
            isinstance(p, str) and Path(p).suffix in {".py", ".c", ".cc", ".cpp", ".cxx"}
            for p in candidates
        ),
        "declare candidate_sources for every native execution harness",
    )
    paths = set(git("ls-tree", "-r", "--name-only", "-z", head).decode().split("\0"))

    def candidate_source(path):
        require(not offline_reference(path), f"reference dependency {path}")
        require(git("ls-tree", head, "--", path).startswith(b"100"), f"non-regular source {path}")
        source = git("show", f"{head}:{path}").decode()
        issues = execution_findings(source, path=path)
        require(not issues, f"candidate ownership violations: {issues}")
        return source

    pending = list(candidates)
    visited = set()
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        require(not offline_reference(path), f"reference cannot be a candidate: {path}")
        require(
            path in paths and git("ls-tree", head, "--", path).startswith(b"100"),
            f"missing regular candidate source {path}",
        )
        if not path.endswith(".py"):
            source = candidate_source(path)
            for include in re.findall(r'(?m)^\s*#\s*include\s*[<"]([^">]+)[">]', source):
                for root in (Path(path).parent, Path("."), Path("include"), Path("version/v8/src")):
                    local = os.path.normpath(root / include)
                    if local in paths:
                        pending.append(local)
            found = signals(path, source, candidate=True)
            require(not found, f"{path}: external native candidate signals {sorted(found)}")
    imports = candidate_imports(candidates, paths, candidate_source)
    require(
        not imports,
        f"external candidate imports {imports}. Isolate the oracle or declare partial execution",
    )


def verify_request(head, evidence):
    request = evidence["request"]
    path = request["circuit"]
    require(git("ls-tree", head, "--", path).startswith(b"100644 blob "), "missing request circuit")
    source = git("show", f"{head}:{path}")
    require(
        hashlib.sha256(source).hexdigest() == request["circuit_sha256"], "request circuit digest mismatch"
    )
    circuit = json.loads(source)
    require(isinstance(circuit, dict) and bool(circuit), "empty request circuit")
    verify_candidates(head, evidence.get("candidate_sources"))


def audit_records(head):
    providers = native_providers(read(head, REGISTRY))
    paths = git("ls-tree", "-r", "--name-only", "-z", head, "--", DIRECTORY).decode().split("\0")
    for path in paths:
        if not path.endswith(".json"):
            continue
        record = read(head, path)
        check_record(record, None, providers)
        if record["status"] == "generated-e2e":
            verify_request(head, record["evidence"])
        print(path, record["status"])


def check_record(record, previous, providers):
    for field in ("model", "capability"):
        require(isinstance(record[field], str) and record[field].strip(), f"missing {field}")
    stages = record["stages"]
    require(
        isinstance(stages, list)
        and stages
        and all(isinstance(k, str) and re.fullmatch(SLUG, k) for k in stages)
        and len(stages) == len(set(stages)),
        "expected distinct named stages",
    )
    if previous and previous["status"] != "generated-e2e":
        require(
            all(previous[k] == record[k] for k in ("model", "capability")),
            "finish the active model and capability before switching",
        )
        require(set(previous["stages"]) <= set(stages), "cannot drop unfinished stages")
    if record["status"] == "partial":
        require(
            isinstance(record.get("remaining"), str) and len(record["remaining"].strip()) >= 12,
            "partial work must identify the remaining execution gap",
        )
        require("evidence" not in record, "remove stale completion evidence")
        return
    require(record["status"] == "generated-e2e" and "remaining" not in record, "invalid completion state")
    e = record["evidence"]
    require(re.fullmatch(r"[0-9a-f]{40}", e["source_commit"]), "expected full source commit")
    require(re.fullmatch(SHA, e["artifact_sha256"]), "missing real artifact digest")
    require(
        e["artifact_kind"] == "real_model" and e["oracle_only"] is True,
        "need a real model and an independent reference outside the candidate path",
    )
    for name in ("precision", "oracle", "reproduce", "output_boundary"):
        require(isinstance(e[name], str) and e[name].strip(), f"missing {name}")
    require(
        type(e["compared"]) is int and e["compared"] > 0 and e["parity_passed"] is True,
        "missing successful output comparison",
    )
    require(
        e["host_math"] == [] and e["fallbacks"] == [] and e["skipped_ops"] == [],
        "host math, fallback or skipped operations prevent completion",
    )
    require(
        isinstance(e["execution"], dict) and set(e["execution"]) == set(stages),
        "need execution evidence for every declared stage",
    )
    request = e.get("request")
    require(
        isinstance(request, dict)
        and re.fullmatch(
            r"version/v8/circuits/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_.-]+\.json", request.get("circuit", "")
        ),
        "need the full request circuit",
    )
    for field in ("circuit_sha256", "generated_c_sha256", "library_sha256"):
        require(re.fullmatch(SHA, request.get(field, "")), f"missing request {field}")
    require(
        re.fullmatch(r"[a-zA-Z_]\w*", request.get("entry", ""))
        and type(request.get("calls")) is int
        and request["calls"] > 0
        and request.get("failure_propagated") is True,
        "generated request entry must execute and propagate errors",
    )
    proof = request.get("composition")
    require(isinstance(proof, dict), "missing generated composition")
    require_generated_e2e(
        proof,
        ir=proof.get("ir"),
        boundaries=proof.get("boundaries"),
        output=proof.get("output"),
        codegen_report=proof.get("codegen_report"),
    )
    calls = request.get("stage_calls")
    require(isinstance(calls, dict) and set(calls) == set(stages), "request must cover every stage")
    for name in stages:
        stage = e["execution"][name]
        require(
            type(calls[name]) is int and calls[name] == stage["calls"],
            f"{name}: request stage count mismatch",
        )
        require(re.fullmatch(r"[a-zA-Z_]\w*", stage["entry"]), f"{name}: invalid generated entry")
        require(re.fullmatch(SHA, stage["generated_c_sha256"]), f"{name}: missing generated C hash")
        require(type(stage["calls"]) is int and stage["calls"] > 0, f"{name}: entry never executed")
        require(stage["failure_propagated"] is True, f"{name}: missing forced failure check")
        native = stage.get("native")
        require(
            isinstance(native, dict)
            and native.get("status") == "pass"
            and native.get("entry") == stage["entry"]
            and native.get("isolated") is True
            and native.get("failure_propagated") is True
            and native.get("generated_c_sha256") == stage["generated_c_sha256"]
            and re.fullmatch(SHA, native.get("library_sha256", "")),
            f"{name}: missing or mismatched isolated native replay",
        )
        planned, observed = stage["planned"], stage["observed"]
        for counts in (planned, observed):
            require(
                isinstance(counts, dict)
                and counts
                and counts.keys() <= providers
                and all(type(v) is int and v > 0 for v in counts.values()),
                f"{name}: missing or invalid registered provider counts",
            )
        require(
            native.get("providers") == sorted(planned), f"{name}: isolated provider set differs from plan"
        )
        require(planned == observed, f"{name}: planned and executed provider counts differ")


def check(body, base, head):
    paths = set(
        git("diff", "--no-renames", "--name-only", "-z", f"{base}...{head}").decode().split("\0")
    ) - {""}
    issues = execution_changes(git, git("merge-base", base, head).decode().strip(), head)
    require(not issues, f"execution ownership violations: {issues}")
    records = {p for p in paths if p.startswith(DIRECTORY)}
    visible = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    lines = re.findall(r"^Execution:[ \t]*(.*)$", visible, re.MULTILINE)
    if not lines and not records and all(p.startswith("docs/") or p.endswith(".md") for p in paths):
        return "Documentation only"
    if len(lines) > 1:
        # A stack can introduce independent partial streams in one comparison.
        # No updates, removals, infrastructure claims or completion evidence here.
        claims = [re.fullmatch(rf"partial ({SLUG})", line.strip()) for line in lines]
        require(all(claims), "multiple execution records must all be partial")
        streams = [match[1] for match in claims]
        declared = {DIRECTORY + stream + ".json" for stream in streams}
        require(len(declared) == len(lines) and declared == records,
                "declare each changed partial record exactly once")
        require(not any(git("ls-tree", base, "--", path) for path in declared),
                "multiple execution declarations require new records")
        capabilities = set()
        results = []
        for stream in streams:
            result, capability = check_stream(base, head, "partial", stream, records)
            require(capability not in capabilities, "duplicate partial capability")
            capabilities.add(capability)
            results.append(result)
        return "\n".join(results)
    require(lines, "declare an Execution line as described in CONTRIBUTING.md")
    line = lines[0].strip()
    if re.fullmatch(r"infrastructure .{12,}", line):
        # Permit a one-way migration of pre-ownership partial records. Never
        # permit a change to an existing link, capability, status or evidence.
        for path in records:
            for revision in (base, head):
                require(path.endswith(".json") and git("ls-tree", revision, "--", path).startswith(b"100644 blob "),
                        "infrastructure cannot create or delete execution records")
            before, after = read(base, path), read(head, path)
            require(before.get("status") == "partial" and "circuit" not in before
                    and "related_circuits" not in before and isinstance(after.get("circuit"), str)
                    and after["circuit"] and before == {k: v for k, v in after.items()
                                                        if k not in {"circuit", "related_circuits"}},
                    "infrastructure can only link existing unbound partial records")
            check_record(after, before, set())
        require(
            not any(
                p.startswith(("version/v8/circuits/", "version/v8/model_maps/")) and p.endswith(".json")
                for p in paths
            ),
            "circuit and model map changes require a capability record",
        )
        # Benchmark runners used to sit outside both production and execution gates.
        runners = [
            p
            for p in paths
            if p.startswith("benchmarks/")
            and not offline_reference(p)
            and Path(p).suffix in {".py", ".c", ".cc", ".cpp", ".cxx"}
            and git("ls-tree", head, "--", p)
        ]
        if runners:
            verify_candidates(head, runners)
        return line
    match = re.fullmatch(rf"(partial|generated-e2e) ({SLUG})", line)
    require(match, "expected Execution: partial <stream> or generated-e2e <stream>")
    status, stream = match.groups()
    path = DIRECTORY + stream + ".json"
    require(records <= {path}, "cannot delete, rename or switch a different execution record")
    return check_stream(base, head, status, stream, records)[0]


def check_stream(base, head, status, stream, records):
    path = DIRECTORY + stream + ".json"
    require(status == "partial" or path in records, "completion needs fresh evidence")
    require(
        git("ls-tree", head, "--", path).startswith(b"100644 blob "),
        f"expected regular execution record {path}",
    )
    record = read(head, path)
    require(record["status"] == status, "PR and execution record disagree")
    previous = read(base, path) if git("ls-tree", base, "--", path) else None
    for other in git("ls-tree", "-r", "--name-only", "-z", base, "--", DIRECTORY).decode().split("\0"):
        if other and other != path and other.endswith(".json"):
            active = read(base, other)
            require(
                active["status"] != "partial"
                or active["capability"].strip().casefold() != record["capability"].strip().casefold(),
                f"continue unfinished capability in {other}",
            )
    providers = native_providers(read(head, REGISTRY)) if status == "generated-e2e" else set()
    check_record(record, previous, providers)
    if status == "generated-e2e":
        verify_request(head, record["evidence"])
        source = record["evidence"]["source_commit"]
        git("merge-base", "--is-ancestor", source, head)
        changed = git("diff", "--name-only", "-z", source, head).decode().split("\0")
        require(
            all(not p or p == path or p.startswith("docs/") or p.endswith(".md") for p in changed),
            "code changed after execution evidence was collected",
        )
    return f"{stream} / {record['model']} / {status}", record["capability"].strip().casefold()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    parser.add_argument("--body-file", type=Path)
    parser.add_argument("--audit-records", metavar="REV")
    args = parser.parse_args()
    try:
        if args.audit_records:
            audit_records(args.audit_records)
            sys.exit(0)
        if not (args.base and args.head and args.body_file):
            parser.error("expected base, head and --body-file")
        print(check(args.body_file.read_text(), args.base, args.head))
    except (KeyError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Execution boundary check failed: {exc}") from exc
