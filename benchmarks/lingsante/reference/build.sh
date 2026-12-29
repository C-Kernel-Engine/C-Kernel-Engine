#!/bin/sh
set -eu
# Run from repository root. Export only the checked providers needed by this probe.
map=$(mktemp)
trap 'rm -f "$map"' EXIT
echo '{ global: embedding_forward_bf16_fp32; grouped_sigmoid_router_checked_f32; linear_rows_iq1_s_checked_f32; linear_rows_iq2_xxs_checked_f32; linear_rows_iq3_xxs_checked_f32; local: *; };' > "$map"
cc -O3 -fPIC -ffunction-sections -fdata-sections -shared -Wl,-z,defs,--gc-sections,--version-script="$map" \
    -Iinclude -Isrc/kernels src/kernels/linear_rows_packed_k_checked.c src/kernels/topk_kernels.c \
    src/kernels/embedding_kernels_bf16.c src/ck_threadpool.c src/ckernel_strict.c \
    -lm -pthread -o "$1"
# A linker version script can silently ignore an unavailable provider.
for symbol in embedding_forward_bf16_fp32 grouped_sigmoid_router_checked_f32 \
    linear_rows_iq1_s_checked_f32 linear_rows_iq2_xxs_checked_f32 linear_rows_iq3_xxs_checked_f32
do
    nm -D --defined-only "$1" | grep -q " T $symbol$" || {
        echo "missing provider: $symbol" >&2
        exit 1
    }
done
