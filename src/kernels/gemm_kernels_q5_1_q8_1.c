/**
 * @file gemm_kernels_q5_1_q8_1.c
 * @brief Q5_1 x Q8_1 contract kernels used for ggml parity (Gemma-sensitive path)
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ckernel_quant.h"

#if defined(__AVX__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#define CK_Q51_STACK_Q8_BLOCKS 256

/* Q8_1 is used only by this contract kernel path. Keep a local definition so
 * this file does not depend on global header churn.
 * Layout matches ggml: fp16 d, fp16 s, 32 int8 quants. */
#ifndef QK8_1
#define QK8_1 32
#endif

typedef struct {
    ck_half d;
    ck_half s;
    int8_t qs[QK8_1];
} block_q8_1;

/* Force-ref escape hatch (mirrors CK_DEBUG_Q5_0_Q8_0_REF): forces the scalar
 * Q8_1 quantizer and the scalar Q5_1 x Q8_1 block dot. */
static int ck_q5_1_q8_1_force_ref(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("CK_DEBUG_Q5_1_Q8_1_REF");
        cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return cached;
}

#if defined(__AVX2__)
static const uint32_t ck_q51_high_nibble_lut[16] = {
    0x00000000U, 0x00000010U, 0x00001000U, 0x00001010U,
    0x00100000U, 0x00100010U, 0x00101000U, 0x00101010U,
    0x10000000U, 0x10000010U, 0x10001000U, 0x10001010U,
    0x10100000U, 0x10100010U, 0x10101000U, 0x10101010U,
};

static inline uint32_t ck_q51_high_nibble_word(uint32_t bits4) {
    return ck_q51_high_nibble_lut[bits4 & 0x0fU];
}

static inline __m128i ck_q51_high_bits_16_avx2(uint32_t bits16) {
    const uint32_t w0 = ck_q51_high_nibble_word(bits16);
    const uint32_t w1 = ck_q51_high_nibble_word(bits16 >> 4);
    const uint32_t w2 = ck_q51_high_nibble_word(bits16 >> 8);
    const uint32_t w3 = ck_q51_high_nibble_word(bits16 >> 12);
    return _mm_set_epi32((int)w3, (int)w2, (int)w1, (int)w0);
}

static inline int ck_q51_hsum256_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i sum = _mm_add_epi32(lo, hi);
    sum = _mm_hadd_epi32(sum, sum);
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(sum);
}

#endif

/* Quantize one FP32 row to Q8_1 blocks (ggml-compatible scalar path). */
static void quantize_row_q8_1_scalar(const float *x, block_q8_1 *y, int k) {
    const int nb = k / QK8_1;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + (size_t)b * QK8_1;
        float amax = 0.0f;
        for (int j = 0; j < QK8_1; ++j) {
            float av = xb[j] >= 0.0f ? xb[j] : -xb[j];
            if (av > amax) amax = av;
        }

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = CK_FP32_TO_FP16(d);

        int sum = 0;
        for (int j = 0; j < QK8_1; ++j) {
            int q = (int)roundf(xb[j] * id);
            y[b].qs[j] = (int8_t)q;
            sum += q;
        }
        y[b].s = CK_FP32_TO_FP16((float)sum * d);
    }
}

#if defined(__aarch64__)
/* Q8_1 row quantizer, byte-exact against quantize_row_q8_1_scalar:
 * - amax via IEEE max reduction (exact),
 * - identical scalar d/id evaluation,
 * - roundf(x*id) via fcvtas (vcvtaq_s32_f32): round-to-nearest with ties
 *   away from zero, exactly roundf semantics for the in-range values here,
 * - block sum recomputed from the stored int8 payload, integer-exact.
 * AArch64-only because vcvtaq_s32_f32 has no armv7 NEON equivalent; armv7
 * keeps the scalar path through the quantize_row_q8_1 dispatcher. */
void quantize_row_q8_1_neon(const float *x, void *vy, int k) {
    block_q8_1 *y = (block_q8_1 *)vy;
    const int nb = k / QK8_1;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + (size_t)b * QK8_1;
        float32x4_t amax_v = vdupq_n_f32(0.0f);
        for (int j = 0; j < QK8_1; j += 16) {
            const float32x4_t a0 = vabsq_f32(vld1q_f32(xb + j + 0));
            const float32x4_t a1 = vabsq_f32(vld1q_f32(xb + j + 4));
            const float32x4_t a2 = vabsq_f32(vld1q_f32(xb + j + 8));
            const float32x4_t a3 = vabsq_f32(vld1q_f32(xb + j + 12));
            amax_v = vmaxq_f32(amax_v,
                               vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(a2, a3)));
        }
        float al[4];
        vst1q_f32(al, amax_v);
        const float amax = fmaxf(fmaxf(al[0], al[1]), fmaxf(al[2], al[3]));

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        y[b].d = CK_FP32_TO_FP16(d);

        const float32x4_t vid = vdupq_n_f32(id);
        int32x4_t sum_v = vdupq_n_s32(0);
        for (int j = 0; j < QK8_1; j += 16) {
            const int32x4_t q0 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 0), vid));
            const int32x4_t q1 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 4), vid));
            const int32x4_t q2 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 8), vid));
            const int32x4_t q3 = vcvtaq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 12), vid));
            sum_v = vaddq_s32(sum_v, vaddq_s32(vaddq_s32(q0, q1), vaddq_s32(q2, q3)));
            const int16x8_t p0 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            const int16x8_t p1 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            vst1q_s8(&y[b].qs[j], vcombine_s8(vmovn_s16(p0), vmovn_s16(p1)));
        }
        int32_t sl[4];
        vst1q_s32(sl, sum_v);
        const int sum = sl[0] + sl[1] + sl[2] + sl[3];
        y[b].s = CK_FP32_TO_FP16((float)sum * d);
    }
}
#endif /* __aarch64__ */

/* Q8_1 quantize dispatcher. The NEON path is byte-exact against the scalar
 * one (Q8_1 bytes are part of the numerical contract on this path), so this
 * only changes speed. CK_DEBUG_Q5_1_Q8_1_REF=1 forces the scalar path. */
#if defined(__AVX__)
/* Match GGML x86 packing. Dividing 127 by the maximum directly matters
 * near half steps, as does nearest-even rounding for both signs. */
static void quantize_row_q8_1_avx(const float *x, block_q8_1 *y, int k) {
    for (int b = 0; b < k / QK8_1; ++b) {
        const float *row = x + (size_t)b * QK8_1;
        float amax = 0.0f;
        for (int j = 0; j < QK8_1; ++j) {
            float av = fabsf(row[j]);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const __m256 inv = _mm256_set1_ps(amax ? 127.0f / amax : 0.0f);
        int sum = 0;
        for (int j = 0; j < QK8_1; j += 8) {
            const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(row + j), inv);
            const __m256 rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT);
            const __m256i q = _mm256_cvttps_epi32(rounded);
            const __m128i pairs = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                                  _mm256_extractf128_si256(q, 1));
            _mm_storel_epi64((__m128i *)(y[b].qs + j), _mm_packs_epi16(pairs, pairs));
            const __m128i sums = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
            sum += _mm_cvtsi128_si32(_mm_hadd_epi32(_mm_hadd_epi32(sums, sums),
                                                     _mm_hadd_epi32(sums, sums)));
        }
        y[b].d = CK_FP32_TO_FP16(d);
        y[b].s = CK_FP32_TO_FP16((float)sum * d);
    }
}
#endif

void quantize_row_q8_1(const float *x, void *vy, int k) {
    if (ck_q5_1_q8_1_force_ref()) {
        quantize_row_q8_1_scalar(x, (block_q8_1 *)vy, k);
        return;
    }
#if defined(__aarch64__)
    quantize_row_q8_1_neon(x, vy, k);
#elif defined(__AVX__)
    quantize_row_q8_1_avx(x, vy, k);
#else
    quantize_row_q8_1_scalar(x, (block_q8_1 *)vy, k);
#endif
}

const char *ck_quantize_row_q8_1_provider_name(void)
{
    if (ck_q5_1_q8_1_force_ref()) {
        return "q8_1_quantize_ref";
    }
#if defined(__aarch64__)
    return "q8_1_quantize_neon";
#elif defined(__AVX__)
    return "q8_1_quantize_avx";
#else
    return "q8_1_quantize_ref";
#endif
}

#if defined(__AVX2__)
static inline __m256i dot_q5_1_q8_1_block_sumi_avx2(const block_q5_1 *w,
                                                     const block_q8_1 *x) {
    uint32_t qh;
    memcpy(&qh, w->qh, sizeof(qh));

    const __m128i qpacked = _mm_loadu_si128((const __m128i *)(const void *)w->qs);
    const __m128i low_mask = _mm_set1_epi8(0x0f);
    const __m128i qlo = _mm_or_si128(_mm_and_si128(qpacked, low_mask),
                                     ck_q51_high_bits_16_avx2(qh));
    const __m128i qhi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qpacked, 4), low_mask),
                                     ck_q51_high_bits_16_avx2(qh >> 16));
    const __m256i q5 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
    const __m256i q8 = _mm256_loadu_si256((const __m256i *)(const void *)x->qs);
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), q5, q8);
#else
    const __m256i prod16 = _mm256_maddubs_epi16(q5, q8);
    return _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
}

/* One 32-element block dot: Q5_1(weights) x Q8_1(activations), AVX2.
 * The high-bit placement intentionally mirrors dot_q5_1_q8_1_block().
 */
static float dot_q5_1_q8_1_block_avx2(const block_q5_1 *w, const block_q8_1 *x) {
    const __m256i sumi = dot_q5_1_q8_1_block_sumi_avx2(w, x);

    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);
    const float xd = CK_FP16_TO_FP32(x->d);
    const float xs = CK_FP16_TO_FP32(x->s);
    return (wd * xd) * (float)ck_q51_hsum256_epi32(sumi) + wm * xs;
}

static inline void dot_q5_1_q8_1_block_m4_avx2(
        const block_q5_1 *w,
        const block_q8_1 *x0,
        const block_q8_1 *x1,
        const block_q8_1 *x2,
        const block_q8_1 *x3,
        float out[4]) {
    uint32_t qh;
    memcpy(&qh, w->qh, sizeof(qh));

    const __m128i qpacked = _mm_loadu_si128((const __m128i *)(const void *)w->qs);
    const __m128i low_mask = _mm_set1_epi8(0x0f);
    const __m128i qlo = _mm_or_si128(_mm_and_si128(qpacked, low_mask),
                                     ck_q51_high_bits_16_avx2(qh));
    const __m128i qhi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qpacked, 4), low_mask),
                                     ck_q51_high_bits_16_avx2(qh >> 16));
    const __m256i q5 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
    const block_q8_1 *rows[4] = {x0, x1, x2, x3};
    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);

    for (int row = 0; row < 4; ++row) {
        const __m256i q8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)rows[row]->qs);
#if defined(__AVXVNNI__)
        const __m256i sumi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q5, q8);
#else
        const __m256i prod16 = _mm256_maddubs_epi16(q5, q8);
        const __m256i sumi = _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
        const float xd = CK_FP16_TO_FP32(rows[row]->d);
        const float xs = CK_FP16_TO_FP32(rows[row]->s);
        out[row] = (wd * xd) * (float)ck_q51_hsum256_epi32(sumi) + wm * xs;
    }
}

/* Two decode rows share each unpacked weight block. Keep a separate FP32
 * accumulator per row and the same ascending block reduction as GEMV. */
static inline void dot_q5_1_q8_1_block_m2_avx2(
        const block_q5_1 *w, const block_q8_1 *x0,
        const block_q8_1 *x1, float out[2]) {
    uint32_t qh;
    memcpy(&qh, w->qh, sizeof(qh));
    const __m128i packed = _mm_loadu_si128((const __m128i *)(const void *)w->qs);
    const __m128i mask = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_or_si128(_mm_and_si128(packed, mask),
                                    ck_q51_high_bits_16_avx2(qh));
    const __m128i hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(packed, 4), mask),
                                    ck_q51_high_bits_16_avx2(qh >> 16));
    const __m256i q5 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);
    const block_q8_1 *rows[2] = {x0, x1};
    for (int row = 0; row < 2; ++row) {
        const __m256i q8 = _mm256_loadu_si256((const __m256i *)(const void *)rows[row]->qs);
#if defined(__AVXVNNI__)
        const __m256i sumi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q5, q8);
#else
        const __m256i prod = _mm256_maddubs_epi16(q5, q8);
        const __m256i sumi = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
#endif
        const float xd = CK_FP16_TO_FP32(rows[row]->d);
        const float xs = CK_FP16_TO_FP32(rows[row]->s);
        out[row] = (wd * xd) * (float)ck_q51_hsum256_epi32(sumi) + wm * xs;
    }
}

static inline void dot_q5_1_q8_1_block_m8_avx2(
        const block_q5_1 *w,
        const block_q8_1 *const rows[8],
        float out[8]) {
    uint32_t qh;
    memcpy(&qh, w->qh, sizeof(qh));

    const __m128i qpacked = _mm_loadu_si128((const __m128i *)(const void *)w->qs);
    const __m128i low_mask = _mm_set1_epi8(0x0f);
    const __m128i qlo = _mm_or_si128(_mm_and_si128(qpacked, low_mask),
                                     ck_q51_high_bits_16_avx2(qh));
    const __m128i qhi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(qpacked, 4), low_mask),
                                     ck_q51_high_bits_16_avx2(qh >> 16));
    const __m256i q5 = _mm256_inserti128_si256(_mm256_castsi128_si256(qlo), qhi, 1);
    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);

    for (int row = 0; row < 8; ++row) {
        const __m256i q8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)rows[row]->qs);
#if defined(__AVXVNNI__)
        const __m256i sumi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q5, q8);
#else
        const __m256i prod16 = _mm256_maddubs_epi16(q5, q8);
        const __m256i sumi = _mm256_madd_epi16(prod16, _mm256_set1_epi16(1));
#endif
        const float xd = CK_FP16_TO_FP32(rows[row]->d);
        const float xs = CK_FP16_TO_FP32(rows[row]->s);
        out[row] = (wd * xd) * (float)ck_q51_hsum256_epi32(sumi) + wm * xs;
    }
}

#endif

#if defined(__ARM_FEATURE_DOTPROD)
static inline int32_t ck_q51_hsum_s32x4(int32x4_t v)
{
    int32_t lanes[4];
    vst1q_s32(lanes, v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

/* Q5_1 x Q8_1 block dot using SDOT. Q5_1 codes are unsigned [0,31] (the min
 * m is separate), valid non-negative int8 values for vdotq_s32, so the
 * integer math is exact and the FP32 epilogue is the scalar one. The 5th-bit
 * spread uses the vdup_lane/vtstq technique from the Q5_0 SDOT kernel: bit j
 * of qh tests into byte lane j (weights 0-15, qh bytes 0-1) and bit j+16
 * into lane j of the high half (weights 16-31, qh bytes 2-3). Only base-NEON
 * intrinsics are used alongside vdotq_s32; baseline armv8-a builds (no SDOT)
 * keep the scalar block dot. */
static float dot_q5_1_q8_1_block_neon_sdot(const block_q5_1 *w,
                                           const block_q8_1 *x) {
    uint32_t qh32;
    memcpy(&qh32, w->qh, sizeof(qh32));
    const uint8x8_t qh8 = vcreate_u8((uint64_t)qh32);
    const uint8x16_t bits = {1, 2, 4, 8, 16, 32, 64, 128,
                             1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    const uint8x16_t m16 = vdupq_n_u8(0x10);

    const uint8x16_t hb_lo = vandq_u8(
        vtstq_u8(vcombine_u8(vdup_lane_u8(qh8, 0), vdup_lane_u8(qh8, 1)),
                 bits), m16);
    const uint8x16_t hb_hi = vandq_u8(
        vtstq_u8(vcombine_u8(vdup_lane_u8(qh8, 2), vdup_lane_u8(qh8, 3)),
                 bits), m16);

    const uint8x16_t qs = vld1q_u8(w->qs);
    const int8x16_t q5_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), hb_lo));
    const int8x16_t q5_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qs, 4), hb_hi));

    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), q5_lo, vld1q_s8(x->qs));
    acc = vdotq_s32(acc, q5_hi, vld1q_s8(x->qs + 16));
    const int32_t sumi = ck_q51_hsum_s32x4(acc);

    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);
    const float xd = CK_FP16_TO_FP32(x->d);
    const float xs = CK_FP16_TO_FP32(x->s);
    return (wd * xd) * (float)sumi + wm * xs;
}
#endif /* __ARM_FEATURE_DOTPROD */

/* One 32-element block dot: Q5_1(weights) x Q8_1(activations). */
static float dot_q5_1_q8_1_block(const block_q5_1 *w, const block_q8_1 *x) {
#if defined(__AVX2__)
    if (!ck_q5_1_q8_1_force_ref()) {
        return dot_q5_1_q8_1_block_avx2(w, x);
    }
    /* fall through to scalar */
#elif defined(__ARM_FEATURE_DOTPROD)
    if (!ck_q5_1_q8_1_force_ref()) {
        return dot_q5_1_q8_1_block_neon_sdot(w, x);
    }
    /* fall through to scalar */
#endif
    {
    uint32_t qh;
    memcpy(&qh, w->qh, sizeof(qh));

    int sumi0 = 0;
    int sumi1 = 0;
    for (int j = 0; j < QK5_1 / 2; ++j) {
        const uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
        const uint8_t xh1 = (uint8_t)(((qh >> (j + 12))     ) & 0x10);
        const int32_t q0 = (int32_t)((w->qs[j] & 0x0F) | xh0);
        const int32_t q1 = (int32_t)((w->qs[j] >> 4) | xh1);
        sumi0 += q0 * (int32_t)x->qs[j];
        sumi1 += q1 * (int32_t)x->qs[j + QK5_1 / 2];
    }

    const float wd = CK_FP16_TO_FP32(w->d);
    const float wm = CK_FP16_TO_FP32(w->m);
    const float xd = CK_FP16_TO_FP32(x->d);
    const float xs = CK_FP16_TO_FP32(x->s);
    return (wd * xd) * (float)(sumi0 + sumi1) + wm * xs;
    }
}

void gemv_q5_1_q8_1_ref(float *y,
                        const void *W,
                        const void *x_q8,
                        int M, int K)
{
    if (!y || !W || !x_q8 || M <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const block_q5_1 *blocks = (const block_q5_1 *)W;
    const block_q8_1 *x = (const block_q8_1 *)x_q8;
    const int blocks_per_row = K / QK5_1;

    for (int row = 0; row < M; ++row) {
        const block_q5_1 *w_row = &blocks[row * blocks_per_row];
        float sum = 0.0f;
        for (int b = 0; b < blocks_per_row; ++b) {
            sum += dot_q5_1_q8_1_block(&w_row[b], &x[b]);
        }
        y[row] = sum;
    }
}

void gemm_nt_q5_1_q8_1_ref(const void *A_q8,
                           const void *B,
                           const float *bias,
                           float *C,
                           int M, int N, int K)
{
    if (!A_q8 || !B || !C || M <= 0 || N <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const block_q8_1 *A = (const block_q8_1 *)A_q8;
    const block_q5_1 *W = (const block_q5_1 *)B;
    const int blocks_per_row = K / QK5_1;

    for (int m = 0; m < M; ++m) {
        const block_q8_1 *a_row = &A[m * blocks_per_row];
        for (int n = 0; n < N; ++n) {
            const block_q5_1 *w_row = &W[n * blocks_per_row];
            float sum = 0.0f;
            for (int b = 0; b < blocks_per_row; ++b) {
                sum += dot_q5_1_q8_1_block(&w_row[b], &a_row[b]);
            }
            C[m * N + n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
}

void gemv_q5_1_q8_1(float *y,
                    const void *W,
                    const float *x,
                    int M,
                    int K)
{
    if (!y || !W || !x || M <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const int blocks_per_row = K / QK5_1;
    if (blocks_per_row > CK_Q51_STACK_Q8_BLOCKS) {
        return;
    }

    block_q8_1 x_q8[CK_Q51_STACK_Q8_BLOCKS];
    quantize_row_q8_1(x, x_q8, K);
    gemv_q5_1_q8_1_ref(y, W, x_q8, M, K);
}

void gemm_nt_q5_1_q8_1(const float *A,
                       const void *B,
                       const float *bias,
                       float *C,
                       int M,
                       int N,
                       int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const int blocks_per_row = K / QK5_1;
    if (blocks_per_row > CK_Q51_STACK_Q8_BLOCKS) {
        return;
    }

    const block_q5_1 *W = (const block_q5_1 *)B;

    for (int m = 0; m < M; ++m) {
        block_q8_1 a_q8[CK_Q51_STACK_Q8_BLOCKS];
        quantize_row_q8_1(&A[m * K], a_q8, K);
        float *c_row = &C[(size_t)m * (size_t)N];

        int n = 0;
        for (; n + 7 < N; n += 8) {
            const block_q5_1 *w0 = &W[(size_t)(n + 0) * (size_t)blocks_per_row];
            const block_q5_1 *w1 = &W[(size_t)(n + 1) * (size_t)blocks_per_row];
            const block_q5_1 *w2 = &W[(size_t)(n + 2) * (size_t)blocks_per_row];
            const block_q5_1 *w3 = &W[(size_t)(n + 3) * (size_t)blocks_per_row];
            const block_q5_1 *w4 = &W[(size_t)(n + 4) * (size_t)blocks_per_row];
            const block_q5_1 *w5 = &W[(size_t)(n + 5) * (size_t)blocks_per_row];
            const block_q5_1 *w6 = &W[(size_t)(n + 6) * (size_t)blocks_per_row];
            const block_q5_1 *w7 = &W[(size_t)(n + 7) * (size_t)blocks_per_row];
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            float s4 = 0.0f;
            float s5 = 0.0f;
            float s6 = 0.0f;
            float s7 = 0.0f;

            for (int b = 0; b < blocks_per_row; ++b) {
                const block_q8_1 *x = &a_q8[b];
                s0 += dot_q5_1_q8_1_block(&w0[b], x);
                s1 += dot_q5_1_q8_1_block(&w1[b], x);
                s2 += dot_q5_1_q8_1_block(&w2[b], x);
                s3 += dot_q5_1_q8_1_block(&w3[b], x);
                s4 += dot_q5_1_q8_1_block(&w4[b], x);
                s5 += dot_q5_1_q8_1_block(&w5[b], x);
                s6 += dot_q5_1_q8_1_block(&w6[b], x);
                s7 += dot_q5_1_q8_1_block(&w7[b], x);
            }

            c_row[n + 0] = s0 + (bias ? bias[n + 0] : 0.0f);
            c_row[n + 1] = s1 + (bias ? bias[n + 1] : 0.0f);
            c_row[n + 2] = s2 + (bias ? bias[n + 2] : 0.0f);
            c_row[n + 3] = s3 + (bias ? bias[n + 3] : 0.0f);
            c_row[n + 4] = s4 + (bias ? bias[n + 4] : 0.0f);
            c_row[n + 5] = s5 + (bias ? bias[n + 5] : 0.0f);
            c_row[n + 6] = s6 + (bias ? bias[n + 6] : 0.0f);
            c_row[n + 7] = s7 + (bias ? bias[n + 7] : 0.0f);
        }

        for (; n < N; ++n) {
            const block_q5_1 *w_row = &W[(size_t)n * (size_t)blocks_per_row];
            float sum = 0.0f;
            for (int b = 0; b < blocks_per_row; ++b) {
                sum += dot_q5_1_q8_1_block(&w_row[b], &a_q8[b]);
            }
            c_row[n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
}

void gemm_nt_q5_1_q8_1_m2(const float *A, const void *B,
                          const float *bias, float *C, int M, int N, int K)
{
    if (!A || !B || !C || M != 2 || N <= 0 || K <= 0 || (K % QK5_1) != 0)
        return;
    const int blocks_per_row = K / QK5_1;
    if (blocks_per_row > CK_Q51_STACK_Q8_BLOCKS) return;
    block_q8_1 x[2][CK_Q51_STACK_Q8_BLOCKS];
    quantize_row_q8_1(A, x[0], K);
    quantize_row_q8_1(A + K, x[1], K);
    const block_q5_1 *weights = (const block_q5_1 *)B;
    for (int n = 0; n < N; ++n) {
        const block_q5_1 *w = weights + (size_t)n * (size_t)blocks_per_row;
        float sums[2] = {0.0f, 0.0f};
        for (int b = 0; b < blocks_per_row; ++b) {
#if defined(__AVX2__)
            float partial[2];
            dot_q5_1_q8_1_block_m2_avx2(w + b, x[0] + b, x[1] + b, partial);
            sums[0] += partial[0];
            sums[1] += partial[1];
#else
            sums[0] += dot_q5_1_q8_1_block(w + b, x[0] + b);
            sums[1] += dot_q5_1_q8_1_block(w + b, x[1] + b);
#endif
        }
        const float add = bias ? bias[n] : 0.0f;
        C[n] = sums[0] + add;
        C[(size_t)N + n] = sums[1] + add;
    }
}

void gemm_nt_q5_1_q8_1_m4(const float *A,
                          const void *B,
                          const float *bias,
                          float *C,
                          int M,
                          int N,
                          int K)
{
#if defined(__AVX2__)
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const int blocks_per_row = K / QK5_1;
    if (blocks_per_row > CK_Q51_STACK_Q8_BLOCKS) {
        gemm_nt_q5_1_q8_1(A, B, bias, C, M, N, K);
        return;
    }

    const block_q5_1 *weights = (const block_q5_1 *)B;
    int m = 0;
    for (; m + 3 < M; m += 4) {
        block_q8_1 activation_q8[4][CK_Q51_STACK_Q8_BLOCKS];
        for (int row = 0; row < 4; ++row) {
            quantize_row_q8_1(
                &A[(size_t)(m + row) * (size_t)K], activation_q8[row], K);
        }

        for (int n = 0; n < N; ++n) {
            const block_q5_1 *weight_row =
                &weights[(size_t)n * (size_t)blocks_per_row];
            float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int block = 0; block < blocks_per_row; ++block) {
                float partial[4];
                dot_q5_1_q8_1_block_m4_avx2(
                    &weight_row[block],
                    &activation_q8[0][block], &activation_q8[1][block],
                    &activation_q8[2][block], &activation_q8[3][block], partial);
                sums[0] += partial[0];
                sums[1] += partial[1];
                sums[2] += partial[2];
                sums[3] += partial[3];
            }
            const float add = bias ? bias[n] : 0.0f;
            C[(size_t)(m + 0) * (size_t)N + n] = sums[0] + add;
            C[(size_t)(m + 1) * (size_t)N + n] = sums[1] + add;
            C[(size_t)(m + 2) * (size_t)N + n] = sums[2] + add;
            C[(size_t)(m + 3) * (size_t)N + n] = sums[3] + add;
        }
    }

    if (m < M) {
        gemm_nt_q5_1_q8_1(
            A + (size_t)m * (size_t)K, B, bias,
            C + (size_t)m * (size_t)N, M - m, N, K);
    }
#else
    gemm_nt_q5_1_q8_1(A, B, bias, C, M, N, K);
#endif
}

void gemm_nt_q5_1_q8_1_m8(const float *A,
                          const void *B,
                          const float *bias,
                          float *C,
                          int M,
                          int N,
                          int K)
{
#if defined(__AVX2__)
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || (K % QK5_1) != 0) {
        return;
    }

    const int blocks_per_row = K / QK5_1;
    if (blocks_per_row > CK_Q51_STACK_Q8_BLOCKS) {
        gemm_nt_q5_1_q8_1_m4(A, B, bias, C, M, N, K);
        return;
    }

    const block_q5_1 *weights = (const block_q5_1 *)B;
    int m = 0;
    for (; m + 7 < M; m += 8) {
        block_q8_1 activation_q8[8][CK_Q51_STACK_Q8_BLOCKS];
        for (int row = 0; row < 8; ++row) {
            quantize_row_q8_1(
                &A[(size_t)(m + row) * (size_t)K], activation_q8[row], K);
        }

        for (int n = 0; n < N; ++n) {
            const block_q5_1 *weight_row =
                &weights[(size_t)n * (size_t)blocks_per_row];
            float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int block = 0; block < blocks_per_row; ++block) {
                const block_q8_1 *rows[8] = {
                    &activation_q8[0][block], &activation_q8[1][block],
                    &activation_q8[2][block], &activation_q8[3][block],
                    &activation_q8[4][block], &activation_q8[5][block],
                    &activation_q8[6][block], &activation_q8[7][block],
                };
                float partial[8];
                dot_q5_1_q8_1_block_m8_avx2(&weight_row[block], rows, partial);
                for (int row = 0; row < 8; ++row) {
                    sums[row] += partial[row];
                }
            }
            const float add = bias ? bias[n] : 0.0f;
            for (int row = 0; row < 8; ++row) {
                C[(size_t)(m + row) * (size_t)N + n] = sums[row] + add;
            }
        }
    }

    if (m < M) {
        gemm_nt_q5_1_q8_1_m4(
            A + (size_t)m * (size_t)K, B, bias,
            C + (size_t)m * (size_t)N, M - m, N, K);
    }
#else
    gemm_nt_q5_1_q8_1_m4(A, B, bias, C, M, N, K);
#endif
}

/* Truthful provider-name helper (same pattern as ck_q4_k_q8_k_provider_name):
 * reports the block-dot provider that gemv_q5_1_q8_1 / gemm_nt_q5_1_q8_1*
 * actually use, including the CK_DEBUG_Q5_1_Q8_1_REF escape hatch. The Q8_1
 * quantize provider is reported separately by
 * ck_quantize_row_q8_1_provider_name. */
const char *ck_q5_1_q8_1_provider_name(void)
{
    if (ck_q5_1_q8_1_force_ref()) {
        return "q5_1_q8_1_ref";
    }
#if defined(__AVX2__)
    return "q5_1_q8_1_avx2";
#elif defined(__ARM_FEATURE_DOTPROD)
    return "q5_1_q8_1_neon_sdot";
#else
    return "q5_1_q8_1_ref";
#endif
}
