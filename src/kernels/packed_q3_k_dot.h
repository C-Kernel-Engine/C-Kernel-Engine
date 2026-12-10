#ifndef CK_PACKED_Q3_K_DOT_H
#define CK_PACKED_Q3_K_DOT_H

#include "ckernel_quant.h"

typedef struct {
    uint8_t high[QK_K / 8], low[QK_K / 4], scales[12];
    ck_half d;
} ck_block_q3_k;

_Static_assert(sizeof(ck_block_q3_k) == 110, "Q3_K GGUF layout");

static inline float ck_dot_q3_k_q8_k(size_t blocks, const ck_block_q3_k *weights,
                                     const block_q8_K *input)
{
    float sums[8] = {0};
    for (size_t b = 0; b < blocks; ++b) {
        const ck_block_q3_k *w = weights + b;
        const block_q8_K *x = input + b;
        int32_t weighted[8] = {0};
        for (unsigned g = 0; g < QK_K / 16; ++g) {
            const unsigned lo = (w->scales[g % 8] >> (4 * (g / 8))) & 15;
            const unsigned hi = (w->scales[8 + g % 4] >> (2 * (g / 4))) & 3;
            const int scale = (int)(lo | (hi << 4)) - 32;
            const unsigned base = (g % 2) * 16;
            const unsigned mask = 1u << (g / 2);
            const unsigned shift = 2 * ((g / 2) % 4);
            for (unsigned j = 0; j < 16; ++j) {
                const int q = (w->low[32 * (g / 8) + base + j] >> shift) & 3;
                const int signed_q = q - ((w->high[base + j] & mask) ? 0 : 4);
                weighted[j % 8] += scale * signed_q * x->qs[g * 16 + j];
            }
        }
        const float d = CK_FP16_TO_FP32(w->d) * x->d;
        for (unsigned i = 0; i < 8; ++i) {
            const volatile float contribution = d * (float)weighted[i];
            sums[i] += contribution;
        }
    }
    float result = 0;
    for (unsigned i = 0; i < 8; ++i) result += sums[i];
    return result;
}

#endif
