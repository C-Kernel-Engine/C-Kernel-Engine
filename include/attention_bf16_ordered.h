#pragma once

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include "bf16_utils.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CK_ATTENTION_BF16_AVX2 __attribute__((target("avx2,fma")))

static inline CK_ATTENTION_BF16_AVX2 __m256d value_bf16x4(__m128i bits)
{
    return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bits), 16)));
}

/* One lane per key preserves ascending channel order inside each dot product. */
static CK_ATTENTION_BF16_AVX2 void attention_scores4_bf16_avx2(
    const uint16_t *query, const uint16_t *key, size_t stride, size_t channels, double out[4])
{
    const uint16_t *k1 = key+stride, *k2 = k1+stride, *k3 = k2+stride;
    __m256d sum = _mm256_setzero_pd();
    size_t d = 0;
    for (; channels-d >= 4; d += 4) {
        const __m128i k0d = _mm_loadl_epi64((const __m128i *)(key+d));
        const __m128i k1d = _mm_loadl_epi64((const __m128i *)(k1+d));
        const __m128i k2d = _mm_loadl_epi64((const __m128i *)(k2+d));
        const __m128i k3d = _mm_loadl_epi64((const __m128i *)(k3+d));
        const __m128i ab = _mm_unpacklo_epi16(k0d,k1d), cd = _mm_unpacklo_epi16(k2d,k3d);
        const __m128i lo = _mm_unpacklo_epi32(ab,cd), hi = _mm_unpackhi_epi32(ab,cd);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d])),value_bf16x4(lo),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+1])),value_bf16x4(_mm_srli_si128(lo,8)),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+2])),value_bf16x4(hi),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+3])),value_bf16x4(_mm_srli_si128(hi,8)),sum);
    }
    for (; d < channels; ++d) {
        const __m256d v = _mm256_set_pd(bf16_to_float(k3[d]),bf16_to_float(k2[d]),
                                       bf16_to_float(k1[d]),bf16_to_float(key[d]));
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d])),v,sum);
    }
    _mm256_storeu_pd(out,sum);
}

/* Lanes own output channels, not tokens. Each sum retains the original key order. */
static CK_ATTENTION_BF16_AVX2 int attention_values_bf16_avx2(
    const uint16_t *value, size_t stride, const int32_t *ranges, const float *scores,
    size_t channels, double denominator, float *out)
{
    for (size_t d = 0; d < channels; d += 16) {
        __m256d a = _mm256_setzero_pd(), b = a, c = a, e = a;
        for (size_t span = 0; span < 4; span += 2) {
            for (size_t j = (size_t)ranges[span]; j < (size_t)ranges[span+1]; ++j) {
                const __m256i v = _mm256_loadu_si256((const __m256i *)(value+j*stride+d));
                const __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v,1);
                const __m256d p = _mm256_set1_pd(scores[j]);
                // Finite FP32 times BF16 products are exact in FP64.
                a = _mm256_fmadd_pd(p,value_bf16x4(lo),a);
                b = _mm256_fmadd_pd(p,value_bf16x4(_mm_srli_si128(lo,8)),b);
                c = _mm256_fmadd_pd(p,value_bf16x4(hi),c);
                e = _mm256_fmadd_pd(p,value_bf16x4(_mm_srli_si128(hi,8)),e);
            }
        }
        double sums[16];
        _mm256_storeu_pd(sums,a);
        _mm256_storeu_pd(sums+4,b);
        _mm256_storeu_pd(sums+8,c);
        _mm256_storeu_pd(sums+12,e);
        for (size_t i = 0; i < 16; ++i) {
            const float v = bf16_to_float(float_to_bf16((float)(sums[i] / denominator)));
            if (!isfinite(v)) return 0;
            out[d+i] = v;
        }
    }
    return 1;
}
#endif
