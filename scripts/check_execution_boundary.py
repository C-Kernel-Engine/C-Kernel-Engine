"""Validate generated-C completion claims without running contributor-supplied commands."""

import argparse
import json
import re
import subprocess
from pathlib import Path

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
    require(
        record["status"] == "generated-e2e" and "remaining" not in record, "invalid completion state"
    )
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
    for name in stages:
        stage = e["execution"][name]
        require(re.fullmatch(r"[a-zA-Z_]\w*", stage["entry"]), f"{name}: invalid generated entry")
        require(re.fullmatch(SHA, stage["generated_c_sha256"]), f"{name}: missing generated C hash")
        require(type(stage["calls"]) is int and stage["calls"] > 0, f"{name}: entry never executed")
        require(stage["failure_propagated"] is True, f"{name}: missing forced failure check")
        planned, observed = stage["planned"], stage["observed"]
        for counts in (planned, observed):
            require(
                isinstance(counts, dict)
                and counts
                and counts.keys() <= providers
                and all(type(v) is int and v > 0 for v in counts.values()),
                f"{name}: missing or invalid registered provider counts",
            )
        require(planned == observed, f"{name}: planned and executed provider counts differ")


def check(body, base, head):
    paths = set(
        git("diff", "--no-renames", "--name-only", "-z", f"{base}...{head}").decode().split("\0")
    ) - {""}
    records = {p for p in paths if p.startswith(DIRECTORY)}
    visible = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    lines = re.findall(r"^Execution:[ \t]*(.*)$", visible, re.MULTILINE)
    if not lines and not records and all(p.startswith("docs/") or p.endswith(".md") for p in paths):
        return "Documentation only"
    require(len(lines) == 1, "declare one Execution line as described in CONTRIBUTING.md")
    line = lines[0].strip()
    if re.fullmatch(r"infrastructure .{12,}", line):
        require(not records, "infrastructure cannot change model completion records")
        require(
            not any(
                p.startswith(("version/v8/circuits/", "version/v8/model_maps/")) and p.endswith(".json")
                for p in paths
            ),
            "circuit and model map changes require a capability record",
        )
        return line
    match = re.fullmatch(rf"(partial|generated-e2e) ({SLUG})", line)
    require(match, "expected Execution: partial <stream> or generated-e2e <stream>")
    status, stream = match.groups()
    path = DIRECTORY + stream + ".json"
    require(records <= {path}, "cannot delete, rename or switch a different execution record")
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
    providers = (
        {k["id"] for k in read(head, REGISTRY)["kernels"]} if status == "generated-e2e" else set()
    )
    check_record(record, previous, providers)
    if status == "generated-e2e":
        source = record["evidence"]["source_commit"]
        git("merge-base", "--is-ancestor", source, head)
        changed = git("diff", "--name-only", "-z", source, head).decode().split("\0")
        require(
            all(not p or p == path or p.startswith("docs/") or p.endswith(".md") for p in changed),
            "code changed after execution evidence was collected",
        )
    return f"{stream} / {record['model']} / {status}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--body-file", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(check(args.body_file.read_text(), args.base, args.head))
    except (KeyError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Execution boundary check failed: {exc}") from exc
