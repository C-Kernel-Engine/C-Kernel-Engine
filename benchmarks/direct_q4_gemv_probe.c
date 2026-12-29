/* Benchmark-only interposer for a trusted AVX512-VNNI+VL model replay.
 * Keep the x8 GEMV per-block integer sums and the two separate FMA chains.
 * No packed copy of the weight matrix is created. Never link into the runtime. */
#include "ckernel_engine.h"
#include "ck_threadpool.h"
#include "ckernel_quant.h"
#include <immintrin.h>
#include <math.h>

typedef struct {
    float *output;
    const block_q4_K *weights;
    const block_q8_K *input;
    int rows, blocks;
} direct_job;

static void direct_rows(int worker, int workers, void *opaque)
{
    const direct_job *job = opaque;
    const int begin = (int)((int64_t)job->rows * worker / workers);
    const int end = (int)((int64_t)job->rows * (worker + 1) / workers);
    for (int r = begin; r < end; ++r) {
        float acc = 0, minimum = 0;
        for (int b = 0; b < job->blocks; ++b) {
            const block_q4_K *w = job->weights + (size_t)r * job->blocks + b;
            const block_q8_K *x = job->input + b;
            uint8_t scales[8], mins[8];
            unpack_q4_k_scales(w->scales, scales, mins);
            __m256i sum = _mm256_setzero_si256();
            int correction = 0;
            for (int j = 0; j < 8; ++j) {
                __m256i q = _mm256_loadu_si256((const __m256i *)(w->qs + 32 * (j / 2)));
                if (j % 2) q = _mm256_srli_epi16(q, 4);
                q = _mm256_and_si256(q, _mm256_set1_epi8(15));
                const __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q,
                        _mm256_loadu_si256((const __m256i *)(x->qs + 32 * j)));
                sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(dot, _mm256_set1_epi32(scales[j])));
                correction += mins[j] * (x->bsums[2*j] + x->bsums[2*j + 1]);
            }
            const int value = _mm512_reduce_add_epi32(_mm512_zextsi256_si512(sum));
            acc = fmaf((float)value, CK_FP16_TO_FP32(w->d) * x->d, acc);
            minimum = fmaf((float)correction, CK_FP16_TO_FP32(w->dmin) * x->d, minimum);
        }
        job->output[r] = acc - minimum;
    }
}

void gemv_q4_k_q8_k_repacked_parallel_dispatch(
        float *output, const void *weights, const void *input, int rows, int width)
{
    if (!output || !weights || !input || rows <= 0 || width <= 0 || width % QK_K) return;
    direct_job job = {output, weights, input, rows, width / QK_K};
    ck_threadpool_dispatch(ck_threadpool_global(), direct_rows, &job);
}
