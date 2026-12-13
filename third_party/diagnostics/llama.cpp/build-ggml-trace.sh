#!/usr/bin/env bash
# Apply only to a fresh snapshot of the selected commit.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
out=$("${PYTHON:-python3}" "$root/scripts/oracle_diagnostics.py" llama.cpp --stage)
cmake -S "$out" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$out/build" -j "${JOBS:-4}" --target ggml ggml-cpu
echo "Trace checkout: $out"

if [[ ${1:-} == --test ]]; then
    log="$out/trace.log"
    echo "Trace log: $log"
    CK_GGML_TRACE=1 CK_QUANT_ORACLE_THREADS="${CK_QUANT_ORACLE_THREADS:-4}" \
        make -C "$root" Q4Q6_LLAMA_CPP_DIR="$out" Q4Q6_LLAMA_CPP_BIN_DIR="$out/build/bin" \
        Q4K_Q8K_LLAMA_PACKED_BIN="$out/q4-test" Q6K_Q8K_LLAMA_PRODUCTION_BIN="$out/q6-test" \
        test-q4q6-llama-production-native 2>"$log" || { tail "$log" >&2; exit 1; }
    for type in q4_K q6_K; do
        grep -qi "^CK_GGML .*op=MUL_MAT .*src0=$type .*us=" "$log" || {
            echo "Missing $type trace in $log" >&2
            exit 1
        }
    done
fi
