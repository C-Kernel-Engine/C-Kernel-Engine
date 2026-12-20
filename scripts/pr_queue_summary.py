"""Render the existing coverage-prs snapshot without evaluating PR content."""

from collections import Counter
import json
from pathlib import Path
import sys

from scripts.coverage_prs import check_state


def render(report):
    rows = report["pull_requests"]
    parents = {row["headRefName"]: int(row["number"]) for row in rows}
    lines = [
        f"## {len(rows)} open pull requests at {report['at']}",
        "Checks belong to each PR's current head. Stacked PRs need a main nightly "
        "after retargeting. This snapshot does not authorize a merge.",
        "",
        "| PR | Head | Base | Merge | Required nightly verdict | Other flags |",
        "|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: r["number"]):
        main = row["baseRefName"] == "main"
        parent = parents.get(row["baseRefName"])
        base = "main" if main else (f"#{parent}" if parent else "stacked")
        nightly = Counter(check_state(c) for c in row.get("statusCheckRollup") or []
                          if c.get("workflowName") == "Nightly Tests"
                          and c.get("name") == "Required nightly verdict")
        verdict = ", ".join(f"{k} ×{v}" for k, v in sorted(nightly.items())) or "missing"
        if not main:
            verdict = "needs main run"
        # Keep user-supplied refs and titles out of Markdown.
        number = int(row["number"])
        flags = ", ".join(row["flags"]) or "—"
        lines.append(f"| [#{number}]({row['url']}/checks) | {row['headRefOid'][:8]} "
                     f"| {base} | {row['mergeStateStatus']} "
                     f"| {verdict} | {flags} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())))
