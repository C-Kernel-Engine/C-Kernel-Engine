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
    int n, k, m;
};

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>

static inline uint32_t expand_signs(uint32_t meta)
{
    uint32_t signs = 0;
    for (unsigned i = 0; i < 4; ++i)
        signs |= (uint32_t)ck_iq2_xs_signs((meta >> (7*i)) & 127) << (8*i);
    return signs;
}

static inline __m512i scaled_grid(__m256i grid, uint32_t signs, int lo, int hi)
{
    const __m256i values = _mm256_mask_sub_epi8(grid, signs, _mm256_setzero_si256(), grid);
    const __m512i scales = _mm512_mask_set1_epi16(_mm512_set1_epi16(lo), 0xffff0000u, hi);
    return _mm512_mullo_epi16(_mm512_cvtepi8_epi16(values), scales);
}

static inline __m512i unpack_iq2_xxs(const ck_block_iq2_xxs *w, int g)
{
    const uint8_t *p = w->groups[g];
    uint32_t meta;
    memcpy(&meta, p+4, 4);
    const int scale = 1 + 2*(meta >> 28);
    return scaled_grid(_mm256_set_epi64x(ck_iq2_xxs_codebook[p[3]], ck_iq2_xxs_codebook[p[2]],
                                         ck_iq2_xxs_codebook[p[1]], ck_iq2_xxs_codebook[p[0]]),
                       expand_signs(meta), scale, scale);
}

static inline __m512i unpack_iq2_s(const ck_block_iq2_s *w, int g)
{
    uint64_t grid[4];
    uint32_t signs;
    memcpy(&signs, w->signs+4*g, 4);
    for (int j = 0; j < 4; ++j)
        grid[j] = ck_iq2_s_codebook[w->low[4*g+j] | (((w->high[g] >> (2*j)) & 3) << 8)];
    return scaled_grid(_mm256_loadu_si256((const __m256i *)grid), signs,
                       1+2*(w->scales[g]&15), 1+2*(w->scales[g]>>4));
}

static inline __m512i unpack_iq3_xxs(const ck_block_iq3_xxs *w, int g)
{
    uint32_t grid[8], meta;
    memcpy(&meta, w->group_metadata+4*g, 4);
    for (int j = 0; j < 8; ++j) grid[j] = ck_iq3_xxs_codebook[w->grid[8*g+j]];
    const int scale = 1+2*(meta>>28);
    return scaled_grid(_mm256_loadu_si256((const __m256i *)grid), expand_signs(meta), scale, scale);
}

static inline __m512i unpack_iq3_s(const ck_block_iq3_s *w, int g)
{
    uint32_t grid[8], signs;
    memcpy(&signs, w->signs+4*g, 4);
    for (int j = 0; j < 8; ++j)
        grid[j] = ck_iq3_s_codebook[w->low[8*g+j] | (((w->high[g]>>j)&1)<<8)];
    const int scale = 1+2*((w->scales[g/2] >> (4*(g%2)))&15);
    return scaled_grid(_mm256_loadu_si256((const __m256i *)grid), signs, scale, scale);
}

static inline __m128 iq_reduce4(const __m512i dot[4])
{
    const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(dot[0], dot[1]),
                                        _mm512_unpackhi_epi32(dot[0], dot[1]));
    const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(dot[2], dot[3]),
                                        _mm512_unpackhi_epi32(dot[2], dot[3]));
    const __m512i groups = _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd),
                                            _mm512_unpackhi_epi64(ab, cd));
    const __m256i pairs = _mm256_add_epi32(_mm512_castsi512_si256(groups),
                                           _mm512_extracti64x4_epi64(groups, 1));
    return _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(pairs),
                                          _mm256_extracti128_si256(pairs, 1)));
}

/* Reuse each codebook expansion across up to 32 tokens. Widen before the
 * signed dot so even Q8_K's -128 is exact. Keep the original block order. */
#define DEFINE_BATCH(type, factor, fused) \
static void batch_##type(size_t begin, size_t end, void *opaque) \
{ \
    const struct dense_gguf *p = opaque; \
    const size_t blocks = p->k / QK_K; \
    const size_t panels = ((size_t)p->n+3)/4; \
    for (size_t i = begin; i < end; ++i) { \
        const size_t row = i / panels * 32, col = (i % panels)*4; \
        const size_t count = p->m-row < 32 ? p->m-row : 32; \
        const size_t channels = p->n-col < 4 ? p->n-col : 4; \
        const ck_block_##type *w = (const ck_block_##type *)p->w + col*blocks; \
        __m128 sums[32] = {0}; \
        for (size_t b = 0; b < blocks; ++b) { \
            __m512i weights[8][4]; \
            float d[4]; \
            for (size_t c = 0; c < 4; ++c) { \
                const ck_block_##type *block = w+(c < channels ? c*blocks : 0)+b; \
                d[c] = CK_FP16_TO_FP32(block->d); \
                for (int g = 0; g < 8; ++g) weights[g][c] = unpack_##type(block, g); \
            } \
            for (size_t r = 0; r < count; ++r) { \
                const block_q8_K *x = (const block_q8_K *)p->x + (row+r)*blocks+b; \
                __m512i dot[4] = {0}; \
                for (int g = 0; g < 8; ++g) { \
                    __m256i q = _mm256_loadu_si256((const __m256i *)(x->qs+32*g)); \
                    __m512i a = _mm512_cvtepi8_epi16(q); \
                    for (size_t c = 0; c < 4; ++c) \
                        dot[c] = _mm512_dpwssd_epi32(dot[c], weights[g][c], a); \
                } \
                const __m128 total = iq_reduce4(dot); \
                const __m128 scale = _mm_mul_ps(_mm_loadu_ps(d), _mm_set1_ps(x->d)); \
                if (fused) { \
                    const __m128 scaled = _mm_mul_ps(_mm_set1_ps(factor), total); \
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(scale, scaled)); \
                } else { \
                    const volatile __m128 value = _mm_mul_ps(scale, total); \
                    sums[r] = _mm_add_ps(sums[r], value); \
                } \
            } \
        } \
        for (size_t r = 0; r < count; ++r) { \
            __m128 result = fused ? sums[r] : _mm_mul_ps(sums[r], _mm_set1_ps(factor)); \
            _mm_mask_storeu_ps(p->y+(row+r)*p->n+col, (1u<<channels)-1, result); \
        } \
    } \
}
DEFINE_BATCH(iq2_xxs, 0.125f, 1)
DEFINE_BATCH(iq2_s, 0.125f, 0)
DEFINE_BATCH(iq3_xxs, 0.25f, 0)
DEFINE_BATCH(iq3_s, 1.0f, 0)
#define BATCH(type) batch_##type
#else
#define BATCH(type) NULL
#endif

/* The packed ABI matches gemm_nt_q4_k_q8_k_parallel_dispatch. */
#define DEFINE_IQ_GEMM(type, batch_fn) \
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
    struct dense_gguf task = { x, w, y, n, k, m }; \
    void (*batch)(size_t,size_t,void *) = batch_fn; \
    if (batch && m >= 2) ck_checked_parallel_for(((size_t)m+31)/32*(((size_t)n+3)/4), 1, batch, &task); \
    else ck_checked_parallel_for((size_t)m*n, 32, rows_##type, &task); \
    if (bias) for (size_t i = 0; i < (size_t)m*n; ++i) y[i] += bias[i % n]; \
}

DEFINE_IQ_GEMM(q3_k, NULL)
DEFINE_IQ_GEMM(iq2_xs, NULL)
DEFINE_IQ_GEMM(iq2_xxs, BATCH(iq2_xxs))
DEFINE_IQ_GEMM(iq2_s, BATCH(iq2_s))
DEFINE_IQ_GEMM(iq3_xxs, BATCH(iq3_xxs))
DEFINE_IQ_GEMM(iq3_s, BATCH(iq3_s))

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
    struct dense_gguf task = { x, w, y, n, k, m };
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
    struct dense_gguf task = { x, w, y, n, k, m }; \
    ck_checked_parallel_for((size_t)m*n, 32, rows_##type, &task); \
    if (bias) for (size_t i = 0; i < (size_t)m*n; ++i) y[i] += bias[i % n]; \
}
DEFINE_ORDERED_GEMM(iq1_s, IQ1_S, 50)
DEFINE_ORDERED_GEMM(iq1_m, IQ1_M, 56)
DEFINE_ORDERED_GEMM(q2_k, Q2_K, 84)
DEFINE_ORDERED_GEMM(iq4_xs, IQ4_XS, 136)
