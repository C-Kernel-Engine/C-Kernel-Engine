#!/usr/bin/env bash
# Pin the caller to the desired CPUs. Forward library, adapter and database paths.
set -eu
export OPENBLAS_NUM_THREADS=1
driver="$(dirname "$0")/compare_runtime_gqa.py"
paths=("$@")
status=0
run() {
    # Keep measuring after a gap, numerical failure or adapter error.
    python "$driver" "${paths[@]}" --require-qualified "$@" || status=1
}
for rows in 128 512; do
    run --rounds 12 --seed 73 --family muse-glimmer-1.5-geometry \
        --heads 32 --kv-heads 2 --dim 128 --rows "$rows"
done
for rows in 512 1024; do
    run --rounds 12 --seed 73 --family qwen3.8 --rows "$rows"
done
run --rounds 12 --seed 73 --family qwen3.8 --rows 128 --past 4096
run --rounds 12 --seed 73 --family qwen3.8 --rows 471 --past 4097 --kv-alignment 128
run --rounds 12 --seed 73 --family qwen4-exp-flash --rows 4096
for past in 16384 32768; do
    run --rounds 12 --seed 76 --family qwen3.8 --rows 128 --past "$past"
done
exit "$status"
