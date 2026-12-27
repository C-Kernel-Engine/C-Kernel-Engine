/* Dense counterparts to the packed expert dots. Callers may reuse a Q8_K
 * activation matrix across projections with different weight types. */
#include "checked_parallel.h"
#include "packed_iq2_s_dot.h"
#include "packed_iq3_s_dot.h"
#include "packed_iq3_xxs_dot.h"
#include "packed_low_bit_ordered.h"
#include "packed_q3_k_dot.h"
#include <string.h>

typedef struct {
    ck_half d;
    uint8_t groups[8][8];
} ck_block_iq2_xxs;

_Static_assert(sizeof(ck_block_iq2_xxs) == 66, "IQ2_XXS GGUF layout");

static float ck_dot_iq2_xxs_q8_k(size_t blocks, const ck_block_iq2_xxs *w,
                                 const block_q8_K *x)
{
    float result = 0;
    for (size_t b = 0; b < blocks; ++b) {
        int32_t total = 0;
        for (int g = 0; g < 8; ++g) {
            const uint8_t *group = w[b].groups[g];
            uint32_t meta;
            memcpy(&meta, group + 4, sizeof(meta));
            int sum = 0;
            for (int i = 0; i < 4; ++i) {
                const uint64_t grid = ck_iq2_xxs_codebook[group[i]];
                const unsigned signs = ck_iq2_xs_signs((meta >> (7*i)) & 127);
                for (int j = 0; j < 8; ++j) {
                    const int mag = (grid >> (8*j)) & 255;
                    sum += x[b].qs[32*g + 8*i + j] * ((signs >> j) & 1 ? -mag : mag);
                }
            }
            total += sum * (1 + 2*(int)(meta >> 28));
        }
        result += CK_FP16_TO_FP32(w[b].d) * x[b].d * (0.125f * total);
    }
    return result;
}

struct dense_gguf {
    const void *x, *w;
    float *y;
    int n, k;
};

/* The packed ABI matches gemm_nt_q4_k_q8_k_parallel_dispatch. */
#define DEFINE_IQ_GEMM(type) \
static void rows_##type(size_t begin, size_t end, void *opaque) \
{ \
    const struct dense_gguf *p = opaque; \
    const size_t blocks = p->k / QK_K; \
    for (size_t i = begin; i < end; ++i) { \
        const block_q8_K *x = (const block_q8_K *)p->x + (i / p->n) * blocks; \
        const ck_block_##type *w = (const ck_block_##type *)p->w + (i % p->n) * blocks; \
        p->y[i] = ck_dot_##type##_q8_k(blocks, w, x); \
    } \
} \
void gemm_nt_##type##_q8_k_parallel_dispatch(const void *x, const void *w, const float *bias, \
                                             float *y, int m, int n, int k) \
{ \
    if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0 || k % QK_K) return; \
    struct dense_gguf task = { x, w, y, n, k }; \
    ck_checked_parallel_for((size_t)m*n, 32, rows_##type, &task); \
    if (bias) for (size_t i = 0; i < (size_t)m*n; ++i) y[i] += bias[i % n]; \
}

DEFINE_IQ_GEMM(q3_k)
DEFINE_IQ_GEMM(iq2_xs)
DEFINE_IQ_GEMM(iq2_xxs)
DEFINE_IQ_GEMM(iq2_s)
DEFINE_IQ_GEMM(iq3_xxs)
DEFINE_IQ_GEMM(iq3_s)

static void rows_nvfp4(size_t begin, size_t end, void *opaque)
{
    const struct dense_gguf *p = opaque;
    while (begin < end) {
        const size_t row = begin / p->n, channel = begin % p->n;
        const size_t left = p->n - channel;
        const size_t count = left < end - begin ? left : end - begin;
        const block_q8_0 *x = (const block_q8_0 *)p->x + row * (p->k / QK8_0);
        const block_nvfp4 *w = (const block_nvfp4 *)p->w + channel * (p->k / QK_NVFP4);
        gemv_nvfp4_q8_0(p->y + begin, w, NULL, x, (int)count, p->k);
        begin += count;
    }
}

void gemm_nt_nvfp4_q8_0_parallel_dispatch(const void *x, const void *w, const float *bias,
                                          float *y, int m, int n, int k)
{
    if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0 || k % QK_NVFP4) return;
    struct dense_gguf task = { x, w, y, n, k };
    ck_checked_parallel_for((size_t)m*n, 128, rows_nvfp4, &task);
    if (bias) for (size_t i = 0; i < (size_t)m*n; ++i) y[i] += bias[i % n];
}

/* Correctness path for formats without a packed activation kernel. Keep
 * the existing ordered accumulation and expand only one block at a time. */
#define DEFINE_ORDERED_GEMM(type, fmt, bytes) \
static void rows_##type(size_t begin, size_t end, void *opaque) \
{ \
    const struct dense_gguf *p = opaque; \
    const size_t stride = (size_t)(p->k / QK_K) * bytes; \
    for (size_t i = begin; i < end; ++i) { \
        const float *x = (const float *)p->x + (i / p->n) * p->k; \
        const unsigned char *w = (const unsigned char *)p->w + (i % p->n) * stride; \
        p->y[i] = low_dot(x, w, p->k, bytes, fmt); \
    } \
} \
void gemm_nt_##type##_ordered_parallel_dispatch(const void *x, const void *w, const float *bias, \
                                               float *y, int m, int n, int k) \
{ \
    if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0 || k % QK_K) return; \
    struct dense_gguf task = { x, w, y, n, k }; \
    ck_checked_parallel_for((size_t)m*n, 32, rows_##type, &task); \
    if (bias) for (size_t i = 0; i < (size_t)m*n; ++i) y[i] += bias[i % n]; \
}
DEFINE_ORDERED_GEMM(iq1_s, IQ1_S, 50)
DEFINE_ORDERED_GEMM(iq1_m, IQ1_M, 56)
DEFINE_ORDERED_GEMM(q2_k, Q2_K, 84)
DEFINE_ORDERED_GEMM(iq4_xs, IQ4_XS, 136)
