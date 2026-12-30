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
export OPENBLAS_NUM_THREADS=1 CK_PERFORMANCE_LEDGER="$out/planner.sqlite3"
case "${CK_SESSION_CONTRACT:-block16}" in
  ordered)
    unset CK_Q8_BLOCK16
    # Include all four anchor lengths. An omitted length would silently time x4.
    prompts=(32 64 96 128 160 192)
    family=qwen3-0.6b-q8-ordered
    calibrate() {
        taskset -c "$CK_SESSION_CPU" python benchmarks/calibrate_ordered_q8.py \
            --bundle "$bundle" --family "$family" --prompts "${prompts[@]}"
    }
    make Q8_PROFILE_HEADER= build/q8-ordered/libckernel_engine.so
    export CK_Q8_PANEL_LIB="$PWD/build/q8-ordered/libckernel_engine.so"
    CK_REQUIRE_Q8_PANEL=1 python -m pytest -q tests/test_q8_serial_panel.py
    cp "$CK_Q8_PANEL_LIB" "$bundle/libckernel_engine.so"
    cp "$CK_Q8_PANEL_LIB" "$bundle/calibration.so"
    calibrate > "$out/calibration.ids"
    mapfile -t ids < "$out/calibration.ids"
    profile=(python benchmarks/q8_serial_profile.py --database "$CK_PERFORMANCE_LEDGER"
             --library "$bundle/calibration.so")
    "${profile[@]}" --output "$out/ordered.h" "${ids[@]}"
    make Q8_PROFILE_HEADER="$out/ordered.h" build/q8-ordered/libckernel_engine.so
    cp "$CK_Q8_PANEL_LIB" "$bundle/libckernel_engine.so"
    calibrate > "$out/compiled.ids"
    "${profile[@]}" --compiled-library "$bundle/libckernel_engine.so" \
        --compiled-ids "$out/compiled.ids" "${ids[@]}"
    ;;
  block16)
    family=qwen3-0.6b-q8-block16
    export CK_Q8_BLOCK16=1
    cp build/q8-block16/libckernel_engine.so "$bundle/"
    ;;
  *) echo "Unknown CK_SESSION_CONTRACT" >&2; exit 2 ;;
esac
taskset -c "$CK_SESSION_CPU" python benchmarks/plan_generated_session.py \
    --bundle "$bundle" --family "$family" --prompt 128 > "$out/forecast.json"
id=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["id"])' "$out/forecast.json")
taskset -c "$CK_SESSION_CPU" python benchmarks/compare_generated_session.py \
    --bundle "$bundle" --gguf "$CK_SESSION_GGUF" --llama "$CK_SESSION_LLAMA" --ik "$CK_SESSION_IK" \
    --gguf-sha "$CK_SESSION_GGUF_SHA" --bump-sha "$CK_SESSION_BUMP_SHA" \
    --validation "$id" --require-qualified | tee "$out/comparison.json"
