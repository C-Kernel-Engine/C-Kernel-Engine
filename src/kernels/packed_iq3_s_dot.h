#ifndef CK_PACKED_IQ3_S_DOT_H
#define CK_PACKED_IQ3_S_DOT_H

#include "ckernel_quant.h"
#include "iq3_s_codebook.h"
#include "packed_iq3_avx2.h"

typedef struct {
    ck_half d;
    uint8_t low[QK_K / 4], high[QK_K / 32];
    uint8_t signs[QK_K / 8], scales[QK_K / 64];
} ck_block_iq3_s;

_Static_assert(sizeof(ck_block_iq3_s) == 110, "IQ3_S GGUF layout");

static inline float ck_dot_iq3_s_q8_k(size_t blocks, const ck_block_iq3_s *weights,
                                     const block_q8_K *input)
{
    float result = 0.0f;
    for (size_t b = 0; b < blocks; ++b) {
        const ck_block_iq3_s *w = weights + b;
        const block_q8_K *x = input + b;
#if defined(__AVX2__)
        __m256i weighted_lanes = _mm256_setzero_si256();
#else
        int32_t weighted = 0;
#endif
        for (size_t g = 0; g < QK_K / 32; ++g) {
            const unsigned scale = 1 + 2 * ((w->scales[g / 2] >> (4 * (g % 2))) & 15);
#if defined(__AVX2__)
            const __m256i group_scale = _mm256_set1_epi32((int)scale);
            const unsigned high = w->high[g];
            for (size_t i = 0; i < 8; i += 4) {
                const uint8_t *codes = w->low + g * 8 + i;
                const unsigned bits = high >> i;
                const uint64_t lo = ck_iq3_grid_pair(
                    ck_iq3_s_codebook[codes[0] | ((bits & 1) << 8)],
                    ck_iq3_s_codebook[codes[1] | ((bits & 2) << 7)]);
                const uint64_t hi = ck_iq3_grid_pair(
                    ck_iq3_s_codebook[codes[2] | ((bits & 4) << 6)],
                    ck_iq3_s_codebook[codes[3] | ((bits & 8) << 5)]);
                const uint8_t *signs = w->signs + g * 4 + i / 2;
                weighted_lanes = ck_iq3_accumulate_16(weighted_lanes, lo, hi, signs[0], signs[1],
                                                      x->qs + g * 32 + i * 4, group_scale);
            }
#else
            int32_t sum = 0;
            for (size_t sub = 0; sub < 4; ++sub) {
                const unsigned signs = w->signs[g * 4 + sub];
                for (size_t part = 0; part < 2; ++part) {
                    const size_t i = 2 * sub + part;
                    const unsigned code = w->low[g * 8 + i] | (((w->high[g] >> i) & 1) << 8);
                    const uint32_t grid = ck_iq3_s_codebook[code];
                    for (size_t j = 0; j < 4; ++j) {
                        const size_t lane = part * 4 + j;
                        const int mag = (int)((grid >> (8 * j)) & 255);
                        sum += x->qs[g * 32 + sub * 8 + lane] * ((signs & (1u << lane)) ? -mag : mag);
                    }
                }
            }
            weighted += (int32_t)scale * sum;
#endif
        }
#if defined(__AVX2__)
        const int32_t weighted = ck_iq3_sum_lanes(weighted_lanes);
#endif
        const float scale = CK_FP16_TO_FP32(w->d) * x->d;
        const volatile float contribution = scale * (float)weighted;
        result += contribution;
    }
    return result;
}

#endif
