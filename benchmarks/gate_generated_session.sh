#!/usr/bin/env bash
# Dedicated Linux CPU runner. Pin both the source and its converted bundle.
set -euo pipefail
: "${CK_SESSION_BUNDLE:?}" "${CK_SESSION_GGUF:?}" "${CK_SESSION_LLAMA:?}" "${CK_SESSION_IK:?}"
: "${CK_SESSION_GGUF_SHA:?}" "${CK_SESSION_BUMP_SHA:?}" "${CK_SESSION_CPU:?}"
out=${CK_SESSION_OUTPUT:-build/session-gate}
mkdir -p "$out"
out=$(realpath "$out")
bundle=$(mktemp -d "$out/model.XXXXXX")
trap 'rm -f "$bundle"/*; rmdir "$bundle"' EXIT
for file in libmodel.so libckernel_tokenizer.so weights_manifest.map lowered_prefill_call.json; do
    cp "$CK_SESSION_BUNDLE/$file" "$bundle/"
done
ln -s "$(realpath "$CK_SESSION_BUNDLE/weights.bump")" "$bundle/weights.bump"
cp build/q8-block16/libckernel_engine.so "$bundle/"
export CK_Q8_BLOCK16=1 OPENBLAS_NUM_THREADS=1 CK_PERFORMANCE_LEDGER="$out/planner.sqlite3"
taskset -c "$CK_SESSION_CPU" python benchmarks/plan_generated_session.py \
    --bundle "$bundle" --family qwen3-0.6b-q8-block16 --prompt 128 > "$out/forecast.json"
id=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "$out/forecast.json")
taskset -c "$CK_SESSION_CPU" python benchmarks/compare_generated_session.py \
    --bundle "$bundle" --gguf "$CK_SESSION_GGUF" --llama "$CK_SESSION_LLAMA" --ik "$CK_SESSION_IK" \
    --gguf-sha "$CK_SESSION_GGUF_SHA" --bump-sha "$CK_SESSION_BUMP_SHA" \
    --validation "$id" --require-qualified | tee "$out/comparison.json"
