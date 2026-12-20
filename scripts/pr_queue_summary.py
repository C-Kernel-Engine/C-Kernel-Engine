"""Render the existing coverage-prs snapshot without evaluating PR content."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from scripts.coverage_prs import check_state


def forecast(report, repo="."):
    """Replay reachable heads in PR order, leaving the index and refs untouched."""
    def git(*args, check=True):
        return subprocess.run(
            ["git", "-c", "user.name=Queue forecast", "-c", "user.email=queue@localhost",
             *args], cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            check=check, timeout=30,
        )

    tip = git("rev-parse", "--verify", "refs/remotes/origin/main").stdout.decode().strip()
    report["forecast_base"] = tip
    tree = git("rev-parse", tip + "^{tree}").stdout.decode().strip()
    waiting = sorted(report["pull_requests"], key=lambda r: r["number"])
    names = Counter(row["headRefName"] for row in waiting)
    integrated = {"main"}
    while waiting:
        row = next((r for r in waiting if r["baseRefName"] in integrated), None)
        if row is None:
            for child in waiting:
                child["forecast"] = "base unavailable"
            break
        waiting.remove(row)
        name, head = row["headRefName"], row["headRefOid"]
        # Never guess a fork's identity or use a ref updated since the snapshot.
        ref = git("rev-parse", "--verify", "refs/remotes/origin/" + name, check=False)
        if names[name] != 1 or ref.returncode or ref.stdout.decode().strip() != head:
            row["forecast"] = "head unavailable"
            continue
        merge = git("merge-tree", "--write-tree", "--name-only", "-z", tip, head, check=False)
        if merge.returncode == 1:
            row["forecast"] = "conflict"
            row["conflict_paths"] = merge.stdout.partition(b"\0\0")[0].decode(
                errors="replace").split("\0")[1:]
            continue
        merge.check_returncode()
        new_tree = merge.stdout.split(b"\0", 1)[0].decode().strip()
        row["forecast"] = "no changes" if new_tree == tree else "applies"
        tip = git("commit-tree", new_tree, "-p", tip, "-p", head,
                  "-m", "Temporary PR merge forecast").stdout.decode().strip()
        tree = new_tree
        integrated.add(name)


def render(report):
    rows = report["pull_requests"]
    parents = {row["headRefName"]: int(row["number"]) for row in rows}
    lines = [
        f"## {len(rows)} open pull requests at {report['at']}",
        "Checks belong to each PR's current head. Stacked PRs need a main nightly "
        "after retargeting. This snapshot does not authorize a merge.",
        "",
        "Forecast uses the lowest numbered eligible PR first, starting from "
        f"main `{report.get('forecast_base', 'unknown')[:8]}`. It skips conflicting heads "
        "and their dependents. See the JSON for conflicting paths. This checks Git merges only.",
        "",
        "| PR | Head | Base | Merge | Forecast | Required nightly verdict | Other flags |",
        "|---|---|---|---|---|---|---|",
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
                     f"| {row.get('forecast', 'unchecked')} | {verdict} | {flags} |")
    return "\n".join(lines)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    forecast(data)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(render(data))
