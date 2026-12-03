#ifndef CK_PACKED_IQ2_XS_DOT_H
#define CK_PACKED_IQ2_XS_DOT_H

#include "ckernel_quant.h"
#include "iq2_xs_codebook.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

typedef struct {
    ck_half d;
    uint16_t codes[QK_K / 8];
    uint8_t scales[QK_K / 32];
} ck_block_iq2_xs;

_Static_assert(sizeof(ck_block_iq2_xs) == 74, "IQ2_XS GGUF layout");

static inline uint8_t ck_iq2_xs_signs(unsigned code)
{
    unsigned parity = code ^ (code >> 4);
    parity ^= parity >> 2;
    parity ^= parity >> 1;
    return (uint8_t)(code | ((parity & 1) << 7));
}

static inline float ck_dot_iq2_xs_q8_k(size_t blocks, const ck_block_iq2_xs *weights,
                                      const block_q8_K *input)
{
    float result = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const ck_block_iq2_xs *w = weights + b;
        const block_q8_K *x = input + b;
        int32_t weighted = 0;
#if defined(__AVX2__)
        __m256i lanes = _mm256_setzero_si256();
        const __m128i zero = _mm_setzero_si128();
        const __m128i masks = _mm_set1_epi64x((int64_t)UINT64_C(0x8040201008040201));
#endif
        for (size_t g = 0; g < QK_K / 16; ++g) {
            const unsigned a = w->codes[2 * g], c = w->codes[2 * g + 1];
            const uint64_t low = ck_iq2_xs_codebook[a & 511], high = ck_iq2_xs_codebook[c & 511];
            const unsigned sa = ck_iq2_xs_signs(a >> 9), sc = ck_iq2_xs_signs(c >> 9);
            const int scale = 1 + 2 * ((w->scales[g / 2] >> (4 * (g % 2))) & 15);
            const int8_t *row = x->qs + g * 16;
#if defined(__AVX2__)
            const __m128i grid = _mm_set_epi64x((int64_t)high, (int64_t)low);
            const __m128i signs = _mm_set_epi64x((int64_t)(sc * UINT64_C(0x0101010101010101)),
                                                 (int64_t)(sa * UINT64_C(0x0101010101010101)));
            const __m128i positive = _mm_cmpeq_epi8(_mm_and_si128(signs, masks), zero);
            const __m128i signed_grid = _mm_blendv_epi8(_mm_sub_epi8(zero, grid), grid, positive);
            const __m256i dot = _mm256_madd_epi16(_mm256_cvtepi8_epi16(signed_grid),
                _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)row)));
            lanes = _mm256_add_epi32(lanes, _mm256_mullo_epi32(dot, _mm256_set1_epi32(scale)));
#else
            int32_t dot = 0;
            for (size_t j = 0; j < 8; ++j) {
                const int wa = (int)((low >> (8 * j)) & 255);
                const int wc = (int)((high >> (8 * j)) & 255);
                dot += row[j] * ((sa & (1u << j)) ? -wa : wa);
                dot += row[j + 8] * ((sc & (1u << j)) ? -wc : wc);
            }
            weighted += scale * dot;
#endif
        }
#if defined(__AVX2__)
        int32_t sums[8];
        _mm256_storeu_si256((__m256i *)sums, lanes);
        for (size_t j = 0; j < 8; ++j) weighted += sums[j];
#endif
        const float scale = CK_FP16_TO_FP32(w->d) * x->d;
        volatile float contribution = scale * (float)weighted;
        result += contribution;
    }
    return result * 0.125f;
}

#endif
