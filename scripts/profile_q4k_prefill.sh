#!/usr/bin/env bash
# Measure exact production graph regions with Linux perf stat.
set -euo pipefail
binary=$1
out=$2
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export CK_PERF_CTL=$tmp/control CK_PERF_ACK=$tmp/ack
mkfifo "$CK_PERF_CTL" "$CK_PERF_ACK"
export CK_NUM_THREADS=${CK_Q4K_PERF_THREADS:-4} OMP_NUM_THREADS=1
export CK_THREADPOOL_CAPACITY=$CK_NUM_THREADS CK_Q4K_LLAMA_THREADS=$CK_NUM_THREADS
export CK_Q4K_PERF_M=${CK_Q4K_PERF_M:-1028} CK_Q4K_PERF_REPEATS=${CK_Q4K_PERF_REPEATS:-40}
export CK_Q4K_PERF_N=${CK_Q4K_PERF_N:-2048} CK_Q4K_PERF_K=${CK_Q4K_PERF_K:-2048}
export CK_Q4K_PROFILE=1 LC_ALL=C
events=${CK_PERF_EVENTS:-cycles,instructions,cache-references,cache-misses,context-switches}
for region in ck ggml; do
    echo "Measuring $region at $CK_NUM_THREADS threads"
    CK_Q4K_PERF_REGION=$region timeout 180 perf stat -x, -o "$tmp/$region.csv" \
        -D -1 --control "fifo:$CK_PERF_CTL,$CK_PERF_ACK" -e "$events" \
        -- "$binary" --perf | tee "$tmp/$region.log"
    grep -q 'performance-gate output .*bit_exact' "$tmp/$region.log"
    if ! grep -Eq '^[1-9][0-9]*,' "$tmp/$region.csv" || grep -q '<not ' "$tmp/$region.csv"; then
        cat "$tmp/$region.csv" >&2
        exit 1
    fi
done
cp "$tmp"/*.csv "$tmp"/*.log "$out/"
