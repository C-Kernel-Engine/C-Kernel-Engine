/* Benchmark-only interposer for a trusted AVX512-VNNI+VL model replay.
 * Keep the x8 GEMV per-block integer sums and the two separate FMA chains.
 * No packed copy of the weight matrix is created. Never link into the runtime. */
#include "ck_direct_q4_gemv.h"

void gemv_q4_k_q8_k_repacked_parallel_dispatch(
        float *output, const void *weights, const void *input, int rows, int width)
{
    if (!output || !weights || !input || rows <= 0 || width <= 0 || width % QK_K) return;
    ck_direct_q4_job job = {output, weights, input, rows, width / QK_K};
    ck_threadpool_dispatch(ck_threadpool_global(), ck_direct_q4_rows, &job);
}
