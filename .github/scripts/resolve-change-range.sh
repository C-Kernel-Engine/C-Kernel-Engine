#!/usr/bin/env bash
# Resolve the exact comparison for metadata and DSL checks.
set -euo pipefail
case "$GITHUB_EVENT_NAME" in
  pull_request)
    # The event base can predate main commits already merged into the PR.
    test "$(git rev-parse HEAD^2)" = "$PR_HEAD"
    git merge-base --is-ancestor "$EVENT_BASE" HEAD^1
    base=$(git merge-base --all HEAD^1 "$PR_HEAD")
    test "$base" = "$(git rev-parse --verify "$base^{commit}")"
    head=$PR_HEAD
    ;;
  merge_group)
    # One PR per build, MERGE strategy. Compare the actual integrated tree.
    test "$(git rev-parse HEAD)" = "$GROUP_HEAD"
    test "$(git rev-parse HEAD^1)" = "$EVENT_BASE"
    git rev-parse --verify HEAD^2 >/dev/null
    base=$EVENT_BASE
    head=$GROUP_HEAD
    ;;
  *) exit 1 ;;
esac
printf 'BASE_SHA=%s\nHEAD_SHA=%s\n' "$base" "$head" >> "$GITHUB_ENV"
