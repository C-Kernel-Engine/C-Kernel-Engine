#ifndef CK_PACKED_IQ3_XXS_DOT_H
#define CK_PACKED_IQ3_XXS_DOT_H

#include "ckernel_quant.h"
#include "iq3_xxs_codebook.h"
#include "packed_iq2_xs_dot.h"
#include "packed_iq3_avx2.h"

typedef struct {
    ck_half d;
    uint8_t grid[QK_K / 4], group_metadata[QK_K / 8];
} ck_block_iq3_xxs;

_Static_assert(sizeof(ck_block_iq3_xxs) == 98, "IQ3_XXS GGUF layout");

static inline float ck_dot_iq3_xxs_q8_k(size_t blocks, const ck_block_iq3_xxs *weights,
                                       const block_q8_K *input)
{
    float result = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const ck_block_iq3_xxs *w = weights + b;
        const block_q8_K *x = input + b;
#if defined(__AVX2__)
        __m256i weighted_lanes = _mm256_setzero_si256();
#else
        int32_t weighted = 0;
#endif
        for (size_t group = 0; group < QK_K / 32; ++group) {
            const uint8_t *meta = w->group_metadata + group * 4;
            const uint32_t bits = (uint32_t)meta[0] | (uint32_t)meta[1] << 8
                                | (uint32_t)meta[2] << 16 | (uint32_t)meta[3] << 24;
#if defined(__AVX2__)
            const __m256i group_scale = _mm256_set1_epi32((int)(1 + 2 * (bits >> 28)));
            for (size_t sub = 0; sub < 4; sub += 2) {
                const uint8_t *codes = w->grid + group * 8 + sub * 2;
                const uint64_t lo = ck_iq3_grid_pair(ck_iq3_xxs_codebook[codes[0]], ck_iq3_xxs_codebook[codes[1]]);
                const uint64_t hi = ck_iq3_grid_pair(ck_iq3_xxs_codebook[codes[2]], ck_iq3_xxs_codebook[codes[3]]);
                const unsigned s0 = ck_iq2_xs_signs((bits >> (7 * sub)) & 127);
                const unsigned s1 = ck_iq2_xs_signs((bits >> (7 * (sub + 1))) & 127);
                weighted_lanes = ck_iq3_accumulate_16(weighted_lanes, lo, hi, s0, s1,
                                                      x->qs + group * 32 + sub * 8, group_scale);
            }
#else
            int32_t sum = 0;
            for (size_t sub = 0; sub < 4; ++sub) {
                const unsigned sign = ck_iq2_xs_signs((bits >> (7 * sub)) & 127);
                const size_t offset = group * 8 + sub * 2;
                for (size_t part = 0; part < 2; ++part) {
                    const uint32_t grid = ck_iq3_xxs_codebook[w->grid[offset + part]];
                    for (size_t j = 0; j < 4; ++j) {
                        const size_t lane = 4 * part + j;
                        const int mag = (int)((grid >> (8 * j)) & 255);
                        sum += x->qs[group * 32 + sub * 8 + lane] * ((sign & (1u << lane)) ? -mag : mag);
                    }
                }
            }
            weighted += (int32_t)(1 + 2 * (bits >> 28)) * sum;
#endif
        }
#if defined(__AVX2__)
        const int32_t weighted = ck_iq3_sum_lanes(weighted_lanes);
#endif
        const float scale = CK_FP16_TO_FP32(w->d) * x->d;
        const volatile float contribution = scale * (float)weighted;
        result += contribution;
    }
    return result * 0.25f;
}

#endif
