#!/usr/bin/env bash
# Check committed changes on their proposed base without touching the working copy.
set -euo pipefail
if (( $# > 2 )); then
    echo "usage: $0 [base-ref [head-ref]]" >&2
    exit 2
fi
base=$(git rev-parse --verify "${1:-origin/main}^{commit}")
head=$(git rev-parse --verify "${2:-HEAD}^{commit}")
root=$(git rev-parse --show-toplevel)
python_bin=$(command -v "${PYTHON:-python3}")
python_bin=$(cd "$(dirname "$python_bin")" && pwd)/$(basename "$python_bin")
cke_baseline_inventory=""
if [[ -n "${CK_BASE_CONSUMER_DIR:-}" ]]; then
    cke_baseline_inventory=$(cd "$CK_BASE_CONSUMER_DIR" && pwd)
fi
scratch=$(mktemp -d)
tree="$scratch/merge"
cleanup() {
    if [[ -d "$tree" ]]; then
        git -C "$root" worktree remove --force "$tree"
    fi
    rmdir "$scratch"
}
trap cleanup EXIT
git -C "$root" -c core.hooksPath=/dev/null worktree add --quiet --detach "$tree" "$base"
git -C "$tree" -c core.hooksPath=/dev/null -c rerere.enabled=false -c user.name=Preflight \
    -c user.email=preflight@localhost merge --no-ff --no-commit "$head"
echo "Checking provider integration for base $base and head $head"
make -C "$tree" -k PYTHON="$python_bin" v8-provider-integration
if [[ -n "${cke_baseline_inventory:-}" ]]; then
    (cd "$tree" && "$python_bin" version/v8/scripts/lowered_consumers_v8.py \
        "$cke_baseline_inventory" --revision "$base" --test-merge --representatives)
fi
