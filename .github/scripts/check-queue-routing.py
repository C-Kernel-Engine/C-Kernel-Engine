"""Check the routing contract for the seven required merge-group jobs."""
from pathlib import Path
import yaml

workflows = Path(__file__).resolve().parents[1] / "workflows"
expected = {
    "change-metadata": {"validate", "dsl-ad-hoc"},
    "graph-ownership": {"ownership"},
    "kernel-representation": {"kernel-coverage"},
    "provider-integration": {"provider-integration", "generated-consumers", "provider-verdict"},
}
for name, jobs in expected.items():
    workflow = yaml.safe_load((workflows / (name + ".yml")).read_text())
    events = workflow.get("on", workflow.get(True))
    assert {"pull_request", "merge_group"} <= events.keys(), name
    for job in jobs:
        record = workflow["jobs"][job]
        route = record["runs-on"]
        for fragment in ("github.event_name == 'pull_request'", "vars.CKE_RYZEN_PRS",
                         "github.event_name == 'merge_group'", "base_ref == 'refs/heads/main'",
                         "fromJSON(vars.CKE_RYZEN_QUEUE || '{}')[github.event.merge_group.head_ref]",
                         "github.run_id", "'-queue'", "|| 'ubuntu-"):
            assert fragment in route, (job, fragment)
        if job in {"kernel-coverage", "provider-integration", "generated-consumers"}:
            verify, = [step for step in record["steps"]
                       if "verify-ryzen-tools.sh" in step.get("run", "")]
            assert "merge_group.base_sha" in verify["env"]["PR_BASE"]
            assert "vars.CKE_RYZEN_QUEUE" in verify["env"]["PR_HEAD"]
print("Verified seven queue and PR routing declarations")

# PR cancellation must never displace main, scheduled, or merge-group runs.
for path in sorted(workflows.glob("*.yml")):
    workflow = yaml.safe_load(path.read_text())
    events = workflow.get("on", workflow.get(True))
    if "pull_request" not in events:
        continue
    fallback = "'pages'" if path.stem == "docs" else "format('run-{0}', github.run_id)"
    # Reusable workflows share the caller's run_id. Each needs a distinct group.
    if "workflow_call" in events:
        fallback = "format('" + path.stem + "-run-{0}', github.run_id)"
    expected_group = (
        "${{ github.event_name == 'pull_request' && format('"
        + path.stem + "-pr-{0}', github.event.pull_request.number) || " + fallback + " }}"
    )
    assert workflow["concurrency"] == {
        "group": expected_group,
        "cancel-in-progress": "${{ github.event_name == 'pull_request' }}",
    }, path
print("Verified workflow-specific PR cancellation and isolated non-PR runs")
