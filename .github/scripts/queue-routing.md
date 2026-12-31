# Ryzen merge queue routing

The queue has one PR per build, with MERGE commits. For each reviewed PR
the operator pins both main and the PR head outside the checkout. The repository
variable CKE_RYZEN_QUEUE mirrors these approvals as a JSON object.

    {"refs/heads/gh-readonly-queue/main/pr-123-<main SHA>":"<PR head SHA>"}

Use full commit IDs. Set the variable before enqueueing. A missing variable or
unlisted ref selects the regular GitHub-hosted jobs. Remove stale entries before
requeueing revised PRs. Changing a variable cannot change an existing job label.

The trusted dispatcher independently checks the live first queue entry, PR,
actor, workflow, run attempt, exact base and both parents of the queue commit.
Only then may it register a disposable runner with the matching
`cke-ryzen-<run ID>-queue` label. The runner must check the event, ref, SHA,
job and run identity before checkout. Never register an Ubuntu or generic
self-hosted label. Provide gh and jq for read-only PR metadata lookup.
Keep the seven required contexts unchanged. Run the static routing test with
`python3 .github/scripts/check-queue-routing.py` using PyYAML.
