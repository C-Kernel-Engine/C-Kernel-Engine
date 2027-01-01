#!/usr/bin/env bash
# Resolve the PR from GitHub's queue ref and bind its declaration to the merge.
set -euo pipefail
[[ "$GROUP_REF" =~ ^refs/heads/gh-readonly-queue/main/pr-([0-9]+)- ]]
number=${BASH_REMATCH[1]}
test "$(git rev-parse HEAD)" = "$GROUP_HEAD"
test "$(git rev-parse HEAD^1)" = "$EVENT_BASE"
pr_head=$(git rev-parse HEAD^2)
gh api "repos/$GITHUB_REPOSITORY/pulls/$number" |
  jq -er --arg sha "$pr_head" --argjson number "$number" '
    select(.number == $number and .state == "open" and .base.ref == "main"
           and .head.sha == $sha) | .body | strings | select(length > 0)'
