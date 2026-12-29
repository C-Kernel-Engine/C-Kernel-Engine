/**
 * @file gemm_kernels_q5_k.c
 * @brief GEMM/GEMV kernels with Q5_K quantized weights
 *
 * CK-ENGINE KERNEL RULES:
 * =======================
 * 1. NO malloc/free - memory via bump allocator, pointers passed in
 * 2. NO OpenMP - parallelization at orchestrator/codegen layer
 * 3. API must define: inputs, outputs, workspace, and memory layouts
 * 4. Pure computation - deterministic, no side effects
 *
 * After changes: make test && make llamacpp-parity-full
 *
 * Implements matrix multiplication where:
 *   - Activations (input): FP32 (quantized internally to Q8_K for dot path)
 *   - Weights: Q5_K (5-bit super-block quant)
 *   - Output: FP32
 *
 * Q5_K Format (256 weights per super-block):
 *   - d: FP16 super-block scale
 *   - dmin: FP16 super-block minimum
 *   - scales[12]: 8 sub-block scales + 8 sub-block mins (6 bits each, packed)
 *   - qh[32]: high bits for 256 weights (1 bit each)
 *   - qs[128]: low 4 bits for 256 weights (4 bits each)
 *
 * Total: 2 + 2 + 12 + 32 + 128 = 176 bytes per 256 weights = 5.5 bits/weight
 *
 * Dequantization formula (matches llama.cpp):
 *   w = d * scale * q - dmin * mins
 *   where q = qs_val | (qh_bit << 4) = 5-bit value [0, 31]
 */

#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include "ckernel_quant.h"

/* Include SIMD headers based on available extensions */
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__) || defined(__SSE4_1__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Q5_K constants */
#define QK_K 256
#define CK_Q5K_STACK_Q8_BLOCKS 128

static int ck_q5k_debug_fp32_fallback(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("CK_DEBUG_Q5K_FP32_FALLBACK");
        cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return cached;
}

static int ck_q5k_debug_generic_dot(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("CK_DEBUG_Q5K_GENERIC_DOT");
        cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return cached;
}

/* Load-time representation used by the optional prepared prefill provider.
 * It expands only integer metadata: FP16 super-block scales are retained
 * verbatim, while sub-block scales/mins and 5-bit codes become byte-addressable.
 * The dot-product and FP32 reduction order remain unchanged. */
typedef struct {
    ck_half d;
    ck_half dmin;
    uint8_t scales[8];
    uint8_t mins[8];
    uint8_t qs[QK_K];
} block_q5_K_prepared;

_Static_assert(sizeof(block_q5_K_prepared) == 276,
               "Q5_K prepared-size contract changed");

/* Unpack 8 per-subblock scales and mins from packed Q5_K scale bytes.
 * This mirrors the packing contract used by llama.cpp. */
static inline void unpack_q5_k_scales(const uint8_t *scales,
                                      uint8_t *sc,
                                      uint8_t *m) {
    sc[0] = scales[0] & 0x3F;
    sc[1] = scales[1] & 0x3F;
    sc[2] = scales[2] & 0x3F;
    sc[3] = scales[3] & 0x3F;

    m[0] = scales[4] & 0x3F;
    m[1] = scales[5] & 0x3F;
    m[2] = scales[6] & 0x3F;
    m[3] = scales[7] & 0x3F;

    sc[4] = (scales[8]  & 0x0F) | ((scales[0] >> 6) << 4);
    sc[5] = (scales[9]  & 0x0F) | ((scales[1] >> 6) << 4);
    sc[6] = (scales[10] & 0x0F) | ((scales[2] >> 6) << 4);
    sc[7] = (scales[11] & 0x0F) | ((scales[3] >> 6) << 4);

    m[4] = (scales[8]  >> 4) | ((scales[4] >> 6) << 4);
    m[5] = (scales[9]  >> 4) | ((scales[5] >> 6) << 4);
    m[6] = (scales[10] >> 4) | ((scales[6] >> 6) << 4);
    m[7] = (scales[11] >> 4) | ((scales[7] >> 6) << 4);
}

size_t ck_q5_k_prepared_block_size(void)
{
    return sizeof(block_q5_K_prepared);
}

void ck_q5_k_prepare_weight(const void *src, void *dst, int N, int K)
{
    if (!src || !dst || N <= 0 || K <= 0 || (K % QK_K) != 0) return;
    const block_q5_K *input = (const block_q5_K *)src;
    block_q5_K_prepared *output = (block_q5_K_prepared *)dst;
    const size_t blocks = (size_t)N * (size_t)(K / QK_K);
    for (size_t b = 0; b < blocks; ++b) {
        output[b].d = input[b].d;
        output[b].dmin = input[b].dmin;
        unpack_q5_k_scales(input[b].scales, output[b].scales, output[b].mins);
        for (int sb = 0; sb < 8; ++sb) {
            for (int i = 0; i < 32; ++i) {
                output[b].qs[sb * 32 + i] = q5_k_quant_value(&input[b], sb, i);
            }
        }
    }
}

/* quantize_row_q8_k() is implemented in gemm_kernels_q4k_q8k.c */
void quantize_row_q8_k(const float *x, void *vy, int k);

#if defined(__AVX2__)
static inline __m256i ck_q5k_scale_shuffle_avx2(int i)
{
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_loadu_si256((const __m256i *)(const void *)(k_shuffle + 32 * i));
}

static inline __m256i ck_mm256_set_m128i(__m128i hi, __m128i lo)
{
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

static inline float ck_q5k_hsum256_ps(__m256 v)
{
    __m128 sum = _mm256_extractf128_ps(v, 1);
    sum = _mm_add_ps(sum, _mm256_castps256_ps128(v));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

static float dot_q5_k_q8_k_row_avx2(const block_q5_K *w, const block_q8_K *x, int nb) {
    static const uint32_t kmask1 = 0x3f3f3f3fU;
    static const uint32_t kmask2 = 0x0f0f0f0fU;
    static const uint32_t kmask3 = 0x03030303U;

    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);

    uint32_t utmp[4] = {0, 0, 0, 0};
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q5_K *wb = &w[b];
        const block_q8_K *xb = &x[b];
        const uint8_t *q5 = wb->qs;
        const int8_t *q8 = xb->qs;

        const float d = CK_FP16_TO_FP32(wb->d) * xb->d;
        const float dmin = -CK_FP16_TO_FP32(wb->dmin) * xb->d;

        memcpy(utmp, wb->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales =
            _mm256_cvtepu8_epi16(_mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)(const void *)xb->bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                           _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = ck_mm256_set_m128i(sc128, sc128);
        const __m256i hbits = _mm256_loadu_si256((const __m256i *)(const void *)wb->qh);
        __m256i hmask = mone;
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, ck_q5k_scale_shuffle_avx2(2 * j + 0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, ck_q5k_scale_shuffle_avx2(2 * j + 1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i *)(const void *)q5);
            q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i *)(const void *)q8);
            q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)(const void *)q8);
            q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        acc = _mm256_fmadd_ps(
                _mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    return ck_q5k_hsum256_ps(acc) + summs;
}

static void dot_q5_k_q8_k_rows4_avx2(
        const block_q5_K *w,
        const block_q8_K *const x[4],
        int rows,
        int nb,
        float out[4])
{
    static const uint32_t kmask1 = 0x3f3f3f3fU;
    static const uint32_t kmask2 = 0x0f0f0f0fU;
    static const uint32_t kmask3 = 0x03030303U;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps(),
    };
    float summs[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; ++b) {
        const block_q5_K *wb = &w[b];
        uint32_t utmp[4] = {0, 0, 0, 0};
        memcpy(utmp, wb->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) |
                  (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) |
                  (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2],
                          (int)utmp[1], (int)utmp[0]));
        const __m128i sc128 =
            _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = ck_mm256_set_m128i(sc128, sc128);
        const __m256i hbits = _mm256_loadu_si256(
            (const __m256i *)(const void *)wb->qh);
        __m256i sumi[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256(),
        };

        for (int row = 0; row < rows; ++row) {
            const block_q8_K *xb = &x[row][b];
            const __m256i q8sums = _mm256_loadu_si256(
                (const __m256i *)(const void *)xb->bsums);
            const __m128i q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256(q8sums, 0),
                _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(
                _mm256_extracti128_si256(mins_and_scales, 1), q8s);
            const __m128i hsum = _mm_hadd_epi32(
                _mm_hadd_epi32(prod, mzero), mzero);
            const float dmin = -CK_FP16_TO_FP32(wb->dmin) * xb->d;
            summs[row] += dmin * (float)_mm_extract_epi32(hsum, 0);
        }

        const uint8_t *q5 = wb->qs;
        __m256i hmask = mone;
        int bit = 0;
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(
                scales, ck_q5k_scale_shuffle_avx2(2 * j));
            const __m256i scale_1 = _mm256_shuffle_epi8(
                scales, ck_q5k_scale_shuffle_avx2(2 * j + 1));
            const __m256i q5bits = _mm256_loadu_si256(
                (const __m256i *)(const void *)q5);
            q5 += 32;
            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(
                _mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            const __m256i q5l_1 = _mm256_and_si256(
                _mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(
                _mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            for (int row = 0; row < rows; ++row) {
                const block_q8_K *xb = &x[row][b];
                const __m256i q8_0 = _mm256_loadu_si256(
                    (const __m256i *)(const void *)&xb->qs[j * 64]);
                const __m256i q8_1 = _mm256_loadu_si256(
                    (const __m256i *)(const void *)&xb->qs[j * 64 + 32]);
                __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
                p16_0 = _mm256_madd_epi16(scale_0, p16_0);
                p16_1 = _mm256_madd_epi16(scale_1, p16_1);
                sumi[row] = _mm256_add_epi32(
                    sumi[row], _mm256_add_epi32(p16_0, p16_1));
            }
        }

        for (int row = 0; row < rows; ++row) {
            const float d = CK_FP16_TO_FP32(wb->d) * x[row][b].d;
            acc[row] = _mm256_fmadd_ps(
                _mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[row]), acc[row]);
        }
    }

    for (int row = 0; row < rows; ++row) {
        out[row] = ck_q5k_hsum256_ps(acc[row]) + summs[row];
    }
}

static float dot_q5_k_prepared_q8_k_row_avx2(
        const block_q5_K_prepared *w, const block_q8_K *x, int nb)
{
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q5_K_prepared *wb = &w[b];
        const block_q8_K *xb = &x[b];
        const float d = CK_FP16_TO_FP32(wb->d) * xb->d;
        const float dmin = -CK_FP16_TO_FP32(wb->dmin) * xb->d;

        const __m128i mins8 = _mm_loadl_epi64((const __m128i *)(const void *)wb->mins);
        const __m256i mins16 = _mm256_cvtepu8_epi16(mins8);
        const __m256i q8sums = _mm256_loadu_si256((const __m256i *)(const void *)xb->bsums);
        const __m128i q8s = _mm_hadd_epi16(
                _mm256_extracti128_si256(q8sums, 0),
                _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(
                _mm256_castsi256_si128(mins16), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);

        __m256i sumi = _mm256_setzero_si256();
        for (int sb = 0; sb < 8; ++sb) {
            const __m256i q5 = _mm256_loadu_si256(
                    (const __m256i *)(const void *)(wb->qs + sb * 32));
            const __m256i q8 = _mm256_loadu_si256(
                    (const __m256i *)(const void *)(xb->qs + sb * 32));
            __m256i p16 = _mm256_maddubs_epi16(q5, q8);
            const __m256i scale = _mm256_set1_epi16((int16_t)wb->scales[sb]);
            p16 = _mm256_madd_epi16(scale, p16);
            sumi = _mm256_add_epi32(sumi, p16);
        }
        acc = _mm256_fmadd_ps(
                _mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return ck_q5k_hsum256_ps(acc) + summs;
}

static void dot_q5_k_prepared_q8_k_m4_avx2(
        const block_q5_K_prepared *w,
        const block_q8_K *const x[4],
        int rows, int nb, float out[4])
{
    const __m128i mzero = _mm_setzero_si128();
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps(),
    };
    float summs[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; ++b) {
        const block_q5_K_prepared *wb = &w[b];
        const __m128i mins8 = _mm_loadl_epi64((const __m128i *)(const void *)wb->mins);
        const __m256i mins16 = _mm256_cvtepu8_epi16(mins8);
        __m256i sumi[4] = {
            _mm256_setzero_si256(), _mm256_setzero_si256(),
            _mm256_setzero_si256(), _mm256_setzero_si256(),
        };

        for (int r = 0; r < rows; ++r) {
            const block_q8_K *xb = &x[r][b];
            const __m256i q8sums = _mm256_loadu_si256(
                    (const __m256i *)(const void *)xb->bsums);
            const __m128i q8s = _mm_hadd_epi16(
                    _mm256_extracti128_si256(q8sums, 0),
                    _mm256_extracti128_si256(q8sums, 1));
            const __m128i prod = _mm_madd_epi16(
                    _mm256_castsi256_si128(mins16), q8s);
            const __m128i hsum = _mm_hadd_epi32(
                    _mm_hadd_epi32(prod, mzero), mzero);
            const float dmin = -CK_FP16_TO_FP32(wb->dmin) * xb->d;
            summs[r] += dmin * (float)_mm_extract_epi32(hsum, 0);
        }

        for (int sb = 0; sb < 8; ++sb) {
            const __m256i q5 = _mm256_loadu_si256(
                    (const __m256i *)(const void *)(wb->qs + sb * 32));
            const __m256i scale = _mm256_set1_epi16((int16_t)wb->scales[sb]);
            for (int r = 0; r < rows; ++r) {
                const __m256i q8 = _mm256_loadu_si256(
                        (const __m256i *)(const void *)(x[r][b].qs + sb * 32));
                __m256i p16 = _mm256_maddubs_epi16(q5, q8);
                p16 = _mm256_madd_epi16(scale, p16);
                sumi[r] = _mm256_add_epi32(sumi[r], p16);
            }
        }
        for (int r = 0; r < rows; ++r) {
            const float d = CK_FP16_TO_FP32(wb->d) * x[r][b].d;
            acc[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
        }
    }
    for (int r = 0; r < rows; ++r) {
        out[r] = ck_q5k_hsum256_ps(acc[r]) + summs[r];
    }
}
#endif

#if defined(CK_ARM_Q5K_STRIDED) && !(defined(__aarch64__) && defined(__ARM_NEON))
#error "CK_ARM_Q5K_STRIDED requires AArch64 NEON"
#endif

#if defined(__ARM_FEATURE_DOTPROD) || defined(CK_ARM_Q5K_STRIDED)
#if defined(CK_ARM_Q5K_STRIDED)
/* Lane l sums positions l, l+8, l+16 and l+24. Even at the extrema
 * four products fit in int16 (4 * 31 * 128). Widen before scaling. */
static inline int16x8_t ck_q5k_strided_dot(int8x16_t a, int8x16_t b,
                                          const int8_t *q8)
{
    int16x8_t sum = vmull_s8(vget_low_s8(a), vld1_s8(q8));
    sum = vmlal_s8(sum, vget_high_s8(a), vld1_s8(q8 + 8));
    sum = vmlal_s8(sum, vget_low_s8(b), vld1_s8(q8 + 16));
    return vmlal_s8(sum, vget_high_s8(b), vld1_s8(q8 + 24));
}
#endif

static inline int32_t ck_q5k_hsum_s32x4(int32x4_t v)
{
    int32_t lanes[4];
    vst1q_s32(lanes, v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

/* The optional strided build preserves the generic eight-lane assignment
 * and uses widening NEON multiplies. Both paths share unpacking, the
 * minimum correction and the ordered final reduction.
 *
 * Default Q5_K x Q8_K dot using the AArch64 dot-product extension (SDOT), following
 * the same super-block structure as dot_q4_k_q8_k_neon. Q5 codes are in
 * [0,31] - valid non-negative int8 values for vdotq_s32 - so the integer
 * math is exact. The scalar contract keeps eight lane sums live across all
 * blocks (see dot_q5_k_q8_k_row); this kernel does the same, but with lanes
 * grouped by four CONSECUTIVE positions within each 32-value sub-block
 * (vdotq lane granularity) instead of the scalar's strided positions, so
 * tiny FP32 reassociation differences vs the generic path are possible while
 * the eight-live-lanes-per-block reduction contract is preserved.
 *
 * 5th-bit spread mirrors llama.cpp's NEON Q5_K: sub-block sb's high bits are
 * bit sb of each qh byte; the qh vectors are shifted right by 2 after each
 * 64-weight group so AND+shift yields the 0x10 contribution. Only base-NEON
 * intrinsics are used alongside vdotq_s32, so nothing here is AArch64-only
 * beyond the dot-product gate itself. By default armv8-a builds (no SDOT) keep
 * the generic scalar path, which the compiler already autovectorizes (Q4_K
 * and Q5_0 finding: hand-written plain NEON loses to it). */
static float dot_q5_k_q8_k_row_neon(const block_q5_K *w,
                                         const block_q8_K *x, int nb) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t mone = vdupq_n_u8(1);
    const uint8x16_t mtwo = vdupq_n_u8(2);

    float32x4_t sums_lo = vdupq_n_f32(0.0f);  /* lanes 0-3 of the 8-lane contract */
    float32x4_t sums_hi = vdupq_n_f32(0.0f);  /* lanes 4-7 */
    float sumf = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const block_q5_K *wb = &w[b];
        const block_q8_K *xb = &x[b];

        uint8_t sc[8], mins[8];
        unpack_q5_k_scales(wb->scales, sc, mins);

        /* min term: sumi = sum_j bsums[j] * mins[j/2], integer-exact */
        int16_t mv[16];
        for (int j = 0; j < 16; ++j) {
            mv[j] = (int16_t)mins[j / 2];
        }
        const int16x8_t bsums0 = vld1q_s16(xb->bsums);
        const int16x8_t bsums1 = vld1q_s16(xb->bsums + 8);
        const int16x8_t mv0 = vld1q_s16(mv);
        const int16x8_t mv1 = vld1q_s16(mv + 8);
        int32x4_t sumi_v = vmull_s16(vget_low_s16(bsums0), vget_low_s16(mv0));
        sumi_v = vmlal_s16(sumi_v, vget_high_s16(bsums0), vget_high_s16(mv0));
        sumi_v = vmlal_s16(sumi_v, vget_low_s16(bsums1), vget_low_s16(mv1));
        sumi_v = vmlal_s16(sumi_v, vget_high_s16(bsums1), vget_high_s16(mv1));
        const int32_t sumi_mins = ck_q5k_hsum_s32x4(sumi_v);

        uint8x16_t qh0 = vld1q_u8(wb->qh);
        uint8x16_t qh1 = vld1q_u8(wb->qh + 16);
        const uint8_t *q5 = wb->qs;
        const int8_t *q8 = xb->qs;

        int32x4_t aux_lo = vdupq_n_s32(0);
        int32x4_t aux_hi = vdupq_n_s32(0);

        for (int j = 0; j < QK_K / 64; ++j) {
            const uint8x16_t q5bits0 = vld1q_u8(q5);
            const uint8x16_t q5bits1 = vld1q_u8(q5 + 16);
            q5 += 32;

            /* sub-block 2j: low nibbles + bit 2j; sub-block 2j+1: high + bit 2j+1 */
            const int8x16_t a0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q5bits0, m4), vshlq_n_u8(vandq_u8(qh0, mone), 4)));
            const int8x16_t a1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q5bits1, m4), vshlq_n_u8(vandq_u8(qh1, mone), 4)));
            const int8x16_t a2 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(q5bits0, 4), vshlq_n_u8(vandq_u8(qh0, mtwo), 3)));
            const int8x16_t a3 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(q5bits1, 4), vshlq_n_u8(vandq_u8(qh1, mtwo), 3)));
            qh0 = vshrq_n_u8(qh0, 2);
            qh1 = vshrq_n_u8(qh1, 2);

#if defined(CK_ARM_Q5K_STRIDED)
            const int16x8_t lo = ck_q5k_strided_dot(a0, a1, q8);
            const int16x8_t hi = ck_q5k_strided_dot(a2, a3, q8 + 32);
            q8 += 64;
            aux_lo = vmlal_n_s16(aux_lo, vget_low_s16(lo), sc[2 * j]);
            aux_hi = vmlal_n_s16(aux_hi, vget_high_s16(lo), sc[2 * j]);
            aux_lo = vmlal_n_s16(aux_lo, vget_low_s16(hi), sc[2 * j + 1]);
            aux_hi = vmlal_n_s16(aux_hi, vget_high_s16(hi), sc[2 * j + 1]);
#else
            /* Keep the two 16-byte halves in separate accumulators: each
             * vdotq lane covers 4 consecutive positions, giving 8 live
             * position lanes per sub-block (4 here, 4 in the other half). */
            const int32x4_t acc_a = vdotq_s32(vdupq_n_s32(0), a0, vld1q_s8(q8));
            const int32x4_t acc_b = vdotq_s32(vdupq_n_s32(0), a1, vld1q_s8(q8 + 16));
            const int32x4_t acc_c = vdotq_s32(vdupq_n_s32(0), a2, vld1q_s8(q8 + 32));
            const int32x4_t acc_d = vdotq_s32(vdupq_n_s32(0), a3, vld1q_s8(q8 + 48));
            q8 += 64;

            const int32x4_t sc_lo = vdupq_n_s32((int32_t)sc[2 * j]);
            const int32x4_t sc_hi = vdupq_n_s32((int32_t)sc[2 * j + 1]);
            aux_lo = vmlaq_s32(aux_lo, acc_a, sc_lo);
            aux_hi = vmlaq_s32(aux_hi, acc_b, sc_lo);
            aux_lo = vmlaq_s32(aux_lo, acc_c, sc_hi);
            aux_hi = vmlaq_s32(aux_hi, acc_d, sc_hi);
#endif
        }

        const float d = CK_FP16_TO_FP32(wb->d) * xb->d;
        const float32x4_t dv = vdupq_n_f32(d);
#if defined(CK_ARM_Q5K_STRIDED)
        /* Mirror generic C expressions so the compiler follows the same
         * contraction policy. vmlaq_f32 can force a separate rounding. */
        sums_lo += dv * vcvtq_f32_s32(aux_lo);
        sums_hi += dv * vcvtq_f32_s32(aux_hi);
#else
        sums_lo = vmlaq_f32(sums_lo, dv, vcvtq_f32_s32(aux_lo));
        sums_hi = vmlaq_f32(sums_hi, dv, vcvtq_f32_s32(aux_hi));
#endif

        const float dmin = CK_FP16_TO_FP32(wb->dmin) * xb->d;
        sumf -= dmin * (float)sumi_mins;
    }

    float lanes_lo[4];
    float lanes_hi[4];
    vst1q_f32(lanes_lo, sums_lo);
    vst1q_f32(lanes_hi, sums_hi);
    for (int l = 0; l < 4; ++l) {
        sumf += lanes_lo[l];
    }
    for (int l = 0; l < 4; ++l) {
        sumf += lanes_hi[l];
    }
    return sumf;
}
#endif /* SDOT or strided NEON */

/* Llama-compatible dot path: Q5_K weights x Q8_K activations for a full row.
 * Keep the eight lane sums live across all blocks, matching ggml's generic
 * Q5_K/Q8_K reduction order. Reducing each block to a scalar first is close,
 * but can move borderline logits in long decode parity tests. */
static float dot_q5_k_q8_k_row(const block_q5_K *w, const block_q8_K *x, int nb) {
#if defined(__AVX2__)
    if (!ck_q5k_debug_generic_dot()) {
        return dot_q5_k_q8_k_row_avx2(w, x, nb);
    }
#elif defined(__ARM_FEATURE_DOTPROD) || defined(CK_ARM_Q5K_STRIDED)
    /* The generic reference stays available for both NEON variants. */
    if (!ck_q5k_debug_generic_dot()) {
        return dot_q5_k_q8_k_row_neon(w, x, nb);
    }
#endif

    static const uint32_t kmask1 = 0x3f3f3f3fU;
    static const uint32_t kmask2 = 0x0f0f0f0fU;
    static const uint32_t kmask3 = 0x03030303U;

    uint32_t utmp[4] = {0, 0, 0, 0};
    const uint8_t *scales = (const uint8_t *)&utmp[0];
    const uint8_t *mins = (const uint8_t *)&utmp[2];

    int8_t aux8[QK_K];
    int16_t aux16[8];
    float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int32_t aux32[8];

    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q5_K *wb = &w[b];
        const block_q8_K *xb = &x[b];
        const uint8_t *q4 = wb->qs;
        const uint8_t *hm = wb->qh;
        int8_t *a = aux8;
        uint8_t m = 1;
        memset(aux32, 0, sizeof(aux32));

        for (int j = 0; j < QK_K / 64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32;
            m <<= 1;

            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32;
            m <<= 1;

            q4 += 32;
        }

        memcpy(utmp, wb->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            sumi += (int)xb->bsums[j] * (int)mins[j / 2];
        }

        a = aux8;
        const int8_t *q8 = xb->qs;
        int is = 0;
        for (int j = 0; j < QK_K / 32; ++j) {
            const int32_t scale = (int32_t)scales[is++];

            for (int l = 0; l < 8; ++l) aux16[l] = (int16_t)(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;

            for (int l = 0; l < 8; ++l) aux16[l] = (int16_t)(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;

            for (int l = 0; l < 8; ++l) aux16[l] = (int16_t)(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;

            for (int l = 0; l < 8; ++l) aux16[l] = (int16_t)(q8[l] * a[l]);
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }

        const float d = CK_FP16_TO_FP32(wb->d) * xb->d;
        for (int l = 0; l < 8; ++l) {
            sums[l] += d * (float)aux32[l];
        }
        const float dmin = CK_FP16_TO_FP32(wb->dmin) * xb->d;
        sumf -= dmin * (float)sumi;
    }

    for (int l = 0; l < 8; ++l) {
        sumf += sums[l];
    }
    return sumf;
}

/* FP32 fallback for oversized K (very rare for current models). */
static void gemv_q5_k_ref_fp32(float *y, const void *W, const float *x, int M, int K)
{
    const block_q5_K *blocks = (const block_q5_K *)W;
    const int blocks_per_row = K / QK_K;

    for (int m = 0; m < M; m++) {
        const float *x_row = x;
        float sum = 0.0f;

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q5_K *block = &blocks[m * blocks_per_row + b];
            const float d = CK_FP16_TO_FP32(block->d);
            const float dmin = CK_FP16_TO_FP32(block->dmin);
            uint8_t sc_arr[8], m_arr[8];
            unpack_q5_k_scales(block->scales, sc_arr, m_arr);

            for (int sb = 0; sb < 8; sb++) {
                const float d_sub = d * (float)sc_arr[sb];
                const float m_sub = dmin * (float)m_arr[sb];

                for (int i = 0; i < 32; i++) {
                    const uint8_t q = q5_k_quant_value(block, sb, i);
                    sum += (d_sub * (float)q - m_sub) * x_row[b * QK_K + sb * 32 + i];
                }
            }
        }

        y[m] = sum;
    }
}

static void gemm_nt_q5_k_ref_fp32(const float *A,
                                  const void *B,
                                  const float *bias,
                                  float *C,
                                  int M, int N, int K)
{
    const block_q5_K *blocks = (const block_q5_K *)B;
    const int blocks_per_col = K / QK_K;

    for (int m = 0; m < M; m++) {
        const float *a_row = &A[m * K];

        for (int n = 0; n < N; n++) {
            float sum = 0.0f;
            const block_q5_K *w_row = &blocks[n * blocks_per_col];
            for (int b = 0; b < blocks_per_col; b++) {
                const block_q5_K *block = &w_row[b];
                const float d = CK_FP16_TO_FP32(block->d);
                const float dmin = CK_FP16_TO_FP32(block->dmin);
                uint8_t sc_arr[8], m_arr[8];
                unpack_q5_k_scales(block->scales, sc_arr, m_arr);

                for (int sb = 0; sb < 8; sb++) {
                    const float d_sub = d * (float)sc_arr[sb];
                    const float m_sub = dmin * (float)m_arr[sb];

                    for (int i = 0; i < 32; i++) {
                        const uint8_t q = q5_k_quant_value(block, sb, i);
                        sum += (d_sub * (float)q - m_sub) * a_row[b * QK_K + sb * 32 + i];
                    }
                }
            }

            C[m * N + n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
}

/* ============================================================================
 * Q5_K x Q8_K Kernels (explicit contract)
 *
 * WHY THESE EXIST:
 *   llama.cpp's Q5_K matmul contract is "Q5_K weights x Q8_K activations".
 *   The activation quantization is part of the numerical contract, not just
 *   an optimization. If we accidentally do FP32 activation dot here, we can
 *   get large parity drift at attn_proj/mlp_down while tests still pass if
 *   they compare against FP32-dequant references.
 *
 *   These entry points make the contract explicit in code:
 *     - gemv_q5_k_q8_k(): decode-style matrix-vector (single token)
 *     - gemm_nt_q5_k_q8_k(): prefill-style matrix-matrix
 * ============================================================================ */

void gemv_q5_k_q8_k_ref(float *y,
                        const void *W,
                        const void *x_q8,
                        int M, int K)
{
    if (!y || !W || !x_q8 || M <= 0 || K <= 0) {
        return;
    }
    if (K % QK_K != 0) {
        return;
    }

    const block_q5_K *blocks = (const block_q5_K *)W;
    const block_q8_K *x = (const block_q8_K *)x_q8;
    const int blocks_per_row = K / QK_K;

    for (int m = 0; m < M; ++m) {
        const block_q5_K *w_row = &blocks[m * blocks_per_row];
        y[m] = dot_q5_k_q8_k_row(w_row, x, blocks_per_row);
    }
}

void gemm_nt_q5_k_q8_k_ref(const void *A_q8,
                           const void *B,
                           const float *bias,
                           float *C,
                           int M, int N, int K)
{
    if (!A_q8 || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    if (K % QK_K != 0) {
        return;
    }

    const block_q8_K *A = (const block_q8_K *)A_q8;
    const block_q5_K *W = (const block_q5_K *)B;
    const int blocks_per_row = K / QK_K;

    for (int m = 0; m < M; ++m) {
        const block_q8_K *a_row = &A[m * blocks_per_row];
        for (int n = 0; n < N; ++n) {
            const block_q5_K *w_row = &W[n * blocks_per_row];
            const float sum = dot_q5_k_q8_k_row(w_row, a_row, blocks_per_row);
            C[m * N + n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
}

void gemm_nt_q5_k_prepared(const float *A,
                           const void *B_prepared,
                           const float *bias,
                           float *C,
                           int M, int N, int K)
{
#if !defined(__AVX2__)
    (void)A; (void)B_prepared; (void)bias; (void)C;
    (void)M; (void)N; (void)K;
#else
    if (!A || !B_prepared || !C || M <= 0 || N <= 0 || K <= 0 ||
            (K % QK_K) != 0) return;
    const int blocks_per_row = K / QK_K;
    if (blocks_per_row > CK_Q5K_STACK_Q8_BLOCKS) return;
    const block_q5_K_prepared *W = (const block_q5_K_prepared *)B_prepared;
    for (int m = 0; m < M; ++m) {
        block_q8_K a_q8[blocks_per_row];
        quantize_row_q8_k(A + (size_t)m * K, a_q8, K);
        for (int n = 0; n < N; ++n) {
            const float sum = dot_q5_k_prepared_q8_k_row_avx2(
                    W + (size_t)n * blocks_per_row, a_q8, blocks_per_row);
            C[(size_t)m * N + n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
#endif
}

void gemm_nt_q5_k_prepared_m4(const float *A,
                              const void *B_prepared,
                              const float *bias,
                              float *C,
                              int M, int N, int K)
{
#if !defined(__AVX2__)
    (void)A; (void)B_prepared; (void)bias; (void)C;
    (void)M; (void)N; (void)K;
#else
    if (!A || !B_prepared || !C || M <= 0 || N <= 0 || K <= 0 ||
            (K % QK_K) != 0) return;
    const int blocks_per_row = K / QK_K;
    if (blocks_per_row > CK_Q5K_STACK_Q8_BLOCKS) return;
    const block_q5_K_prepared *W = (const block_q5_K_prepared *)B_prepared;
    for (int m = 0; m < M; m += 4) {
        const int rows = M - m < 4 ? M - m : 4;
        block_q8_K a_q8[4][blocks_per_row];
        const block_q8_K *row_ptrs[4] = {
            a_q8[0], a_q8[1], a_q8[2], a_q8[3],
        };
        for (int r = 0; r < rows; ++r) {
            quantize_row_q8_k(A + (size_t)(m + r) * K, a_q8[r], K);
        }
        for (int n = 0; n < N; ++n) {
            float sums[4];
            dot_q5_k_prepared_q8_k_m4_avx2(
                    W + (size_t)n * blocks_per_row,
                    row_ptrs, rows, blocks_per_row, sums);
            for (int r = 0; r < rows; ++r) {
                C[(size_t)(m + r) * N + n] = sums[r] + (bias ? bias[n] : 0.0f);
            }
        }
    }
#endif
}

void gemm_nt_q5_k_prepared_q8_m4_nrange(const void *A_q8,
                                         const void *B_prepared,
                                         const float *bias,
                                         float *C,
                                         int M, int N, int K,
                                         int n_begin, int n_end)
{
#if !defined(__AVX2__)
    (void)A_q8; (void)B_prepared; (void)bias; (void)C;
    (void)M; (void)N; (void)K; (void)n_begin; (void)n_end;
#else
    if (!A_q8 || !B_prepared || !C || M <= 0 || N <= 0 || K <= 0 ||
            (K % QK_K) != 0 || n_begin < 0 || n_end > N ||
            n_begin >= n_end) return;
    const int blocks_per_row = K / QK_K;
    if (blocks_per_row > CK_Q5K_STACK_Q8_BLOCKS) return;
    const block_q8_K *A = (const block_q8_K *)A_q8;
    const block_q5_K_prepared *W =
        (const block_q5_K_prepared *)B_prepared;

    for (int m = 0; m < M; m += 4) {
        const int rows = M - m < 4 ? M - m : 4;
        const block_q8_K *row_ptrs[4] = {
            A + (size_t)(m + 0) * blocks_per_row,
            A + (size_t)(m + (rows > 1 ? 1 : 0)) * blocks_per_row,
            A + (size_t)(m + (rows > 2 ? 2 : 0)) * blocks_per_row,
            A + (size_t)(m + (rows > 3 ? 3 : 0)) * blocks_per_row,
        };
        for (int n = n_begin; n < n_end; ++n) {
            float sums[4];
            dot_q5_k_prepared_q8_k_m4_avx2(
                W + (size_t)n * blocks_per_row,
                row_ptrs, rows, blocks_per_row, sums);
            for (int r = 0; r < rows; ++r) {
                C[(size_t)(m + r) * N + n] =
                    sums[r] + (bias ? bias[n] : 0.0f);
            }
        }
    }
#endif
}

/* ============================================================================
 * FP32 adapter path (keeps existing call sites stable)
 *
 * Existing generated code and orchestration call gemv_q5_k/gemm_nt_q5_k with
 * FP32 activations. These adapter functions quantize activations to Q8_K and
 * then call the explicit Q5_K x Q8_K kernels above.
 * ============================================================================ */

void gemv_q5_k_ref(float *y, const void *W, const float *x, int M, int K)
{
    if (!y || !W || !x || M <= 0 || K <= 0) {
        return;
    }
    if (ck_q5k_debug_fp32_fallback()) {
        gemv_q5_k_ref_fp32(y, W, x, M, K);
        return;
    }
    if (K % QK_K != 0) {
        gemv_q5_k_ref_fp32(y, W, x, M, K);
        return;
    }

    const block_q5_K *blocks = (const block_q5_K *)W;
    const int blocks_per_row = K / QK_K;
    if (blocks_per_row > CK_Q5K_STACK_Q8_BLOCKS) {
        gemv_q5_k_ref_fp32(y, W, x, M, K);
        return;
    }

    block_q8_K x_q8[CK_Q5K_STACK_Q8_BLOCKS];
    /* Q8_K bytes are part of the numerical ABI. Use the shared provider,
     * whose FP-contraction policy is validated against llama.cpp. */
    quantize_row_q8_k(x, x_q8, K);
    gemv_q5_k_q8_k_ref(y, blocks, x_q8, M, K);
}

/* ============================================================================
 * GEMM NT Reference: C = A @ B^T + bias
 *   - A: FP32 activation matrix [M, K] (quantized internally to Q8_K per row)
 *   - B: Q5_K weight matrix [N, K] (stored transposed, accessed as [N, K])
 *   - bias: Optional FP32 bias [N]
 *   - C: FP32 output matrix [M, N]
 * ============================================================================ */

void gemm_nt_q5_k_ref(const float *A,
                      const void *B,
                      const float *bias,
                      float *C,
                      int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    if (ck_q5k_debug_fp32_fallback()) {
        gemm_nt_q5_k_ref_fp32(A, B, bias, C, M, N, K);
        return;
    }
    if (K % QK_K != 0) {
        gemm_nt_q5_k_ref_fp32(A, B, bias, C, M, N, K);
        return;
    }

    const block_q5_K *blocks = (const block_q5_K *)B;
    const int blocks_per_col = K / QK_K;
    if (blocks_per_col > CK_Q5K_STACK_Q8_BLOCKS) {
        gemm_nt_q5_k_ref_fp32(A, B, bias, C, M, N, K);
        return;
    }

    for (int m = 0; m < M; ++m) {
        const float *a_row = &A[m * K];
        block_q8_K a_q8[CK_Q5K_STACK_Q8_BLOCKS];
        quantize_row_q8_k(a_row, a_q8, K);
        gemm_nt_q5_k_q8_k_ref(a_q8, blocks, bias, &C[m * N], 1, N, K);
    }
}

/* ============================================================================
 * Dispatch wrappers - select best available implementation
 * ============================================================================ */

void gemv_q5_k_q8_k(float *y,
                    const void *W,
                    const void *x_q8,
                    int M, int K)
{
#if defined(__AVX512F__)
    /* TODO: AVX-512 implementation */
    gemv_q5_k_q8_k_ref(y, W, x_q8, M, K);
#elif defined(__AVX2__)
    /* TODO: AVX-2 implementation */
    gemv_q5_k_q8_k_ref(y, W, x_q8, M, K);
#elif defined(__AVX__)
    /* TODO: AVX implementation */
    gemv_q5_k_q8_k_ref(y, W, x_q8, M, K);
#elif defined(__SSE4_1__)
    /* TODO: SSE4.1 implementation */
    gemv_q5_k_q8_k_ref(y, W, x_q8, M, K);
#else
    gemv_q5_k_q8_k_ref(y, W, x_q8, M, K);
#endif
}

void gemm_nt_q5_k_q8_k(const void *A_q8,
                       const void *B,
                       const float *bias,
                       float *C,
                       int M, int N, int K)
{
#if defined(__AVX2__)
    if (A_q8 && B && C && M >= 4 && N > 0 && K > 0 && K % QK_K == 0 &&
        !ck_q5k_debug_generic_dot()) {
        const size_t blocks = K / QK_K;
        const block_q8_K *a = A_q8;
        const block_q5_K *w = B;
        int m = 0;
        for (; m <= M - 4; m += 4) {
            const block_q8_K *r = a + (size_t)m * blocks;
            const block_q8_K *rows[4] = {r, r + blocks, r + 2 * blocks, r + 3 * blocks};
            for (int n = 0; n < N; ++n) {
                float values[4];
                dot_q5_k_q8_k_rows4_avx2(w + (size_t)n * blocks, rows, 4, (int)blocks, values);
                for (int i = 0; i < 4; ++i)
                    C[(size_t)(m + i) * N + n] = values[i] + (bias ? bias[n] : 0.0f);
            }
        }
        if (m < M)
            gemm_nt_q5_k_q8_k_ref(a + (size_t)m * blocks, w, bias,
                                  C + (size_t)m * N, M - m, N, K);
        return;
    }
#endif
    gemm_nt_q5_k_q8_k_ref(A_q8, B, bias, C, M, N, K);
}

void gemm_q5_k_q8_k_compact_rows4(float *output,
                                   int output_stride,
                                   const void *weights,
                                   const void *const input_rows[4],
                                   int rows,
                                   int output_dim,
                                   int input_dim)
{
    if (!output || !weights || !input_rows || rows <= 0 || rows > 4 ||
        output_stride < output_dim || output_dim <= 0 || input_dim <= 0 ||
        (input_dim % QK_K) != 0) {
        return;
    }
    for (int row = 0; row < rows; ++row) {
        if (!input_rows[row]) return;
    }

#if defined(__AVX2__)
    const block_q5_K *blocks = (const block_q5_K *)weights;
    const int blocks_per_row = input_dim / QK_K;
    const block_q8_K *inputs[4] = {
        (const block_q8_K *)input_rows[0],
        (const block_q8_K *)input_rows[rows > 1 ? 1 : 0],
        (const block_q8_K *)input_rows[rows > 2 ? 2 : 0],
        (const block_q8_K *)input_rows[rows > 3 ? 3 : 0],
    };
    for (int n = 0; n < output_dim; ++n) {
        float values[4];
        dot_q5_k_q8_k_rows4_avx2(
            blocks + (size_t)n * (size_t)blocks_per_row,
            inputs, rows, blocks_per_row, values);
        for (int row = 0; row < rows; ++row) {
            output[(size_t)row * (size_t)output_stride + (size_t)n] =
                values[row];
        }
    }
#else
    for (int row = 0; row < rows; ++row) {
        gemv_q5_k_q8_k(
            output + (size_t)row * (size_t)output_stride,
            weights, input_rows[row], output_dim, input_dim);
    }
#endif
}

/* Decode M=2 adapter: preserve canonical Q8_K input bytes and use the
 * existing compact-row provider, which unpacks each Q5_K weight block once
 * for both rows on AVX2. */
void gemm_nt_q5_k_q8_k_m2(const float *A, const void *B,
                           const float *bias, float *C,
                           int M, int N, int K)
{
    if (!A || !B || !C || M != 2 || N <= 0 || K <= 0 ||
        (K % QK_K) != 0 || K / QK_K > CK_Q5K_STACK_Q8_BLOCKS) return;
    if (ck_q5k_debug_fp32_fallback()) {
        gemv_q5_k_ref_fp32(C, B, A, N, K);
        gemv_q5_k_ref_fp32(C + N, B, A + K, N, K);
    } else {
        block_q8_K x[2][CK_Q5K_STACK_Q8_BLOCKS];
        quantize_row_q8_k(A, x[0], K);
        quantize_row_q8_k(A + K, x[1], K);
        const void *rows[4] = {x[0], x[1], NULL, NULL};
        gemm_q5_k_q8_k_compact_rows4(C, N, B, rows, 2, N, K);
    }
    if (bias) {
        for (int n = 0; n < N; ++n) {
            C[n] += bias[n];
            C[(size_t)N + n] += bias[n];
        }
    }
}

void gemv_q5_k(float *y, const void *W, const float *x, int M, int K)
{
#if defined(__AVX512F__)
    /* TODO: AVX-512 implementation */
    gemv_q5_k_ref(y, W, x, M, K);
#elif defined(__AVX2__)
    /* TODO: AVX-2 implementation */
    gemv_q5_k_ref(y, W, x, M, K);
#elif defined(__AVX__)
    /* TODO: AVX implementation */
    gemv_q5_k_ref(y, W, x, M, K);
#elif defined(__SSE4_1__)
    /* TODO: SSE4.1 implementation */
    gemv_q5_k_ref(y, W, x, M, K);
#else
    gemv_q5_k_ref(y, W, x, M, K);
#endif
}

void gemm_nt_q5_k(const float *A,
                  const void *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K)
{
#if defined(__AVX512F__)
    /* TODO: AVX-512 implementation */
    gemm_nt_q5_k_ref(A, B, bias, C, M, N, K);
#elif defined(__AVX2__)
    /* TODO: AVX-2 implementation */
    gemm_nt_q5_k_ref(A, B, bias, C, M, N, K);
#elif defined(__AVX__)
    /* TODO: AVX implementation */
    gemm_nt_q5_k_ref(A, B, bias, C, M, N, K);
#elif defined(__SSE4_1__)
    /* TODO: SSE4.1 implementation */
    gemm_nt_q5_k_ref(A, B, bias, C, M, N, K);
#else
    gemm_nt_q5_k_ref(A, B, bias, C, M, N, K);
#endif
}

/* Truthful provider-name helper (same pattern as ck_q4_k_q8_k_provider_name):
 * reports the dot provider that gemv_q5_k / gemv_q5_k_q8_k actually use,
 * including the CK_DEBUG_Q5K_* escape hatches. */
const char *ck_q5_k_provider_name(void)
{
    if (ck_q5k_debug_fp32_fallback()) {
        return "q5_k_fp32_ref";
    }
    if (ck_q5k_debug_generic_dot()) {
        return "q5_k_q8_k_ref";
    }
#if defined(__AVX2__)
    return "q5_k_q8_k_avx2";
#elif defined(CK_ARM_Q5K_STRIDED)
    return "q5_k_q8_k_neon_strided";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "q5_k_q8_k_neon_sdot";
#else
    return "q5_k_q8_k_ref";
#endif
}

/* One integer dot and minimum correction per K block. Keep the two FP32
 * rounding points explicit so worker partitions cannot affect reduction. */
void gemm_nt_q5_k_slab(const float *A, const void *B, const float *bias,
                       float *C, int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || K % QK_K) return;
    const int nb = K / QK_K;
    block_q8_K x[CK_Q5K_STACK_Q8_BLOCKS];
    for (int m = 0; m < M; ++m) {
        float *out = C + (size_t)m * N;
        for (int start = 0; start < nb; start += CK_Q5K_STACK_Q8_BLOCKS) {
            int count = nb - start;
            if (count > CK_Q5K_STACK_Q8_BLOCKS) count = CK_Q5K_STACK_Q8_BLOCKS;
            quantize_row_q8_k(A + (size_t)m * K + start * QK_K, x, count * QK_K);
            for (int n = 0; n < N; ++n) {
                float acc = start ? out[n] : 0.0f;
                const block_q5_K *row = (const block_q5_K *)B + (size_t)n * nb + start;
                for (int b = 0; b < count; ++b) {
                    const block_q5_K *w = row + b;
                    uint8_t scales[8], mins[8];
                    unpack_q5_k_scales(w->scales, scales, mins);
                    int dot = 0, correction = 0;
                    for (int s = 0; s < 8; ++s) {
                        int group = 0;
                        for (int i = 0; i < 32; ++i)
                            group += q5_k_quant_value(w, s, i) * x[b].qs[s * 32 + i];
                        dot += scales[s] * group;
                        correction += mins[s] * (x[b].bsums[2*s] + x[b].bsums[2*s+1]);
                    }
                    float scaled = CK_FP16_TO_FP32(w->d) * (float)dot;
                    scaled = fmaf(-CK_FP16_TO_FP32(w->dmin), (float)correction, scaled);
                    acc = fmaf(scaled, x[b].d, acc);
                }
                out[n] = acc;
            }
        }
        if (bias) for (int n = 0; n < N; ++n) out[n] += bias[n];
    }
}
