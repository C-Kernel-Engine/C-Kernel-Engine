#!/usr/bin/env bash
# Match both sides of renames and the complete PR, including large migrations.
set -euo pipefail
range="${1:?base commit}...${2:?head commit}"
select_check() {
    local name=$1 status
    shift
    if git diff --quiet --no-renames "$range" -- "$@"; then
        echo "$name=skipped"
    else
        status=$?
        if (( status != 1 )); then exit "$status"; fi
        echo "$name=success"
    fi
}

# Each output is the exact job result required by the validate verdict.
select_check documentation docs/ .github/workflows/docs.yml .github/actions/build-docs/
select_check node server/control/ .github/workflows/node-control.yml
select_check gradients .github/workflows/v8-training-gradients.yml Makefile include/ src/ version/v8/ tests/
select_check platform .github/workflows/platform-oracles.yml scripts/setup_flash_oracle.sh \
    tests/test_v8_platform_oracles.py unittest/bf16/test_gelu_pytorch_erf_sleef_storage_bf16.py \
    unittest/bf16/pytorch28_flash_reference.py unittest/bf16/test_patch_projection_pytorch_onednn_bf16.py
