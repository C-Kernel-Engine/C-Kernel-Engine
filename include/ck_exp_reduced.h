#ifndef CK_EXP_REDUCED_H
#define CK_EXP_REDUCED_H

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

/* Shared by fast GELU and causal softmax. For n = round(x / ln(2)),
 * exp(x) = 2^n * exp(rx) where rx = x - n * ln(2). On this interval
 * |rx| <= ln(2)/2, the sixth-degree Taylor remainder is below 1.7e-7
 * before FP32 rounding. The input clamp is specific to these activations.
 */
#if defined(__AVX512F__)
static inline __m512 ck_exp512_reduced(__m512 x) {
    // Clamp to avoid overflow/underflow
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.0f));
    x = _mm512_min_ps(x, _mm512_set1_ps(88.0f));

    // exp(x) = 2^(x * log2(e)) = 2^(x * 1.4426950408889634)
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 c1 = _mm512_set1_ps(0.693359375f);
    const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);

    __m512 t = _mm512_mul_ps(x, log2e);
    __m512 ti = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    // Reconstruct remainder: rx = x - ti * ln(2)
    __m512 rx = _mm512_sub_ps(x, _mm512_mul_ps(ti, c1));
    rx = _mm512_sub_ps(rx, _mm512_mul_ps(ti, c2));

    __m512 poly = _mm512_set1_ps(1.0f / 720.0f);
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f / 120.0f));
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f / 24.0f));
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f / 6.0f));
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f / 2.0f));
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f));
    poly = _mm512_fmadd_ps(poly, rx, _mm512_set1_ps(1.0f));

    // Scale by 2^ti using integer manipulation
    __m512i ti_int = _mm512_cvtps_epi32(ti);
    ti_int = _mm512_add_epi32(ti_int, _mm512_set1_epi32(127));
    ti_int = _mm512_slli_epi32(ti_int, 23);
    __m512 scale = _mm512_castsi512_ps(ti_int);

    return _mm512_mul_ps(poly, scale);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
// AVX2 version with integer operations
static inline __m256 ck_exp256_reduced(__m256 x) {
    // Clamp to avoid overflow/underflow
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.0f));
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));

    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);

    __m256 t = _mm256_mul_ps(x, log2e);
    __m256 ti = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    __m256 rx = _mm256_sub_ps(x, _mm256_mul_ps(ti, c1));
    rx = _mm256_sub_ps(rx, _mm256_mul_ps(ti, c2));

    __m256 poly = _mm256_set1_ps(1.0f / 720.0f);
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f / 120.0f));
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f / 24.0f));
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f / 6.0f));
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f / 2.0f));
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f));
    poly = _mm256_fmadd_ps(poly, rx, _mm256_set1_ps(1.0f));

    // Scale by 2^ti using AVX2 integer ops
    __m256i ti_int = _mm256_cvtps_epi32(ti);
    ti_int = _mm256_add_epi32(ti_int, _mm256_set1_epi32(127));
    ti_int = _mm256_slli_epi32(ti_int, 23);
    __m256 scale = _mm256_castsi256_ps(ti_int);

    return _mm256_mul_ps(poly, scale);
}
#endif

#endif
