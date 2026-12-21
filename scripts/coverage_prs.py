"""Snapshot open GitHub PRs and fail for conflicts and unsuccessful checks."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


def check_state(check):
    result = check.get("conclusion") or check.get("state")
    if result in {"FAILURE", "CANCELLED", "ERROR", "TIMED_OUT", "ACTION_REQUIRED",
                  "STALE", "STARTUP_FAILURE"}:
        return "failed"
    if result == "SUCCESS":
        return "passed"
    if result in {"SKIPPED", "NEUTRAL"}:
        return "excluded"
    if result in {"EXPECTED", "PENDING"} or check.get("status") in {
            "IN_PROGRESS", "QUEUED", "WAITING", "REQUESTED", "PENDING"}:
        return "pending"
    return "unknown"


def summarize(pr):
    checks = pr.get("statusCheckRollup") or []
    counts = Counter(map(check_state, checks))
    flags = []
    merge = pr["mergeStateStatus"]
    if pr["mergeable"] == "CONFLICTING" or merge == "DIRTY":
        flags.append("conflict")
    elif pr["mergeable"] != "MERGEABLE" or merge == "UNKNOWN":
        flags.append("unknown-merge")
    if merge in {"BLOCKED", "BEHIND", "DRAFT", "UNSTABLE"}:
        flags.append(merge.lower())
    if not checks:
        flags.append("missing")
    flags.extend(key for key in ("failed", "pending", "unknown", "excluded") if counts[key])
    return dict(pr, flags=flags, counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    fields = "number,title,url,headRefName,headRefOid,baseRefName,mergeable,mergeStateStatus,statusCheckRollup"
    data = json.loads(subprocess.check_output(
        ["gh", "pr", "list", "--state", "open", "--limit", "1000", "--json", fields],
        text=True, timeout=180))
    if len(data) >= 1000:
        parser.error("PR limit reached, refusing a potentially partial audit")
    rows = [summarize(pr) for pr in data]
    flags = Counter(flag for row in rows for flag in row["flags"])
    report = dict(at=datetime.now(timezone.utc).isoformat(), total=len(rows),
                  by_flag=flags, pull_requests=rows)
    path.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(row["url"], row["baseRefName"], ", ".join(row["flags"]) or "clear")
        for check in row.get("statusCheckRollup") or []:
            if check_state(check) == "failed":
                print("  ", check.get("name") or check.get("context"),
                      check.get("detailsUrl") or check.get("targetUrl"))
    print(f"{len(rows)} open PRs", dict(flags), path)
    return int(bool(flags["failed"] or flags["conflict"]))


if __name__ == "__main__":
    raise SystemExit(main())
