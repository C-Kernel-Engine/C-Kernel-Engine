#ifndef CK_PACKED_IQ3_AVX2_H
#define CK_PACKED_IQ3_AVX2_H

#if defined(__AVX2__)
#include <immintrin.h>
#include <stdint.h>

static inline uint64_t ck_iq3_grid_pair(uint32_t first, uint32_t second)
{
    return first | (uint64_t)second << 32;
}

static inline __m256i ck_iq3_accumulate_16(__m256i accum, uint64_t lo, uint64_t hi,
                                           unsigned s0, unsigned s1, const int8_t *input,
                                           __m256i scale)
{
    const __m128i grid = _mm_set_epi64x((int64_t)hi, (int64_t)lo);
    const __m128i masks = _mm_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
    const __m128i signs = _mm_set_epi64x((int64_t)(s1 * UINT64_C(0x0101010101010101)),
                                         (int64_t)(s0 * UINT64_C(0x0101010101010101)));
    const __m128i zero = _mm_setzero_si128();
    const __m128i positive = _mm_cmpeq_epi8(_mm_and_si128(signs, masks), zero);
    const __m128i signed_grid = _mm_blendv_epi8(_mm_sub_epi8(zero, grid), grid, positive);
    /* Widen both operands so even an input code of -128 remains exact. */
    const __m256i product = _mm256_madd_epi16(_mm256_cvtepi8_epi16(signed_grid),
        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)input)));
    return _mm256_add_epi32(accum, _mm256_mullo_epi32(product, scale));
}

static inline int32_t ck_iq3_sum_lanes(__m256i accum)
{
    __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(accum), _mm256_extracti128_si256(accum, 1));
    sums = _mm_hadd_epi32(sums, sums);
    sums = _mm_hadd_epi32(sums, sums);
    return _mm_cvtsi128_si32(sums);
}
#endif

#endif
