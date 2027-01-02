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

# Shared math, ABI and lowering changes can affect gradients even when the
# changed provider is a forward kernel. Keep those inputs conservative.
training_paths=()
for root in src include tests unittest version/v8 scripts; do
    for term in train grad backward backprop lora optimizer; do
        training_paths+=(":(glob)$root/**/${term}*" ":(glob)$root/**/*_${term}*")
    done
done
select_check gradients \
    .github/workflows/v8-training-gradients.yml .github/workflows/change-metadata.yml \
    scripts/select_pr_checks.sh Makefile \
    'include/ckernel*' 'include/*bf16*' 'include/*threadpool*' 'include/checked*' \
    src/kernels/ src/runtime/ 'src/ckernel*' src/backend_native.c src/ck_threadpool.c \
    version/v8/training/ version/v8/kernel_maps/ version/v8/contracts/ \
    version/v8/dsl_compiler/ version/v8/ckernel_engine/ version/v8/schemas/ \
    version/v8/scripts/build_ir_v8.py version/v8/scripts/codegen_core_v8.py \
    version/v8/scripts/codegen_checked_calls_v8.py version/v8/scripts/codegen_v8.py \
    tests/test_v8_activation_xray.py tests/test_v8_deltanet_mail.py \
    "${training_paths[@]}"

select_check platform .github/workflows/platform-oracles.yml scripts/setup_flash_oracle.sh \
    tests/test_v8_platform_oracles.py unittest/bf16/test_gelu_pytorch_erf_sleef_storage_bf16.py \
    unittest/bf16/pytorch28_flash_reference.py unittest/bf16/test_patch_projection_pytorch_onednn_bf16.py
