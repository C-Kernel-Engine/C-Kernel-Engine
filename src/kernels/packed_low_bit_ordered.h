#ifndef CK_PACKED_LOW_BIT_ORDERED_H
#define CK_PACKED_LOW_BIT_ORDERED_H

#include "packed_iq2_xs_dot.h"
#include "iq1_s_codebook.h"
#include "iq2_xxs_codebook.h"
#include "iq2_s_codebook.h"
#include "iq3_s_codebook.h"
#include "iq3_xxs_codebook.h"

/* GGUF little-endian fields can start at arbitrary byte offsets. */
static inline unsigned low_u16(const unsigned char *p)
{
    return p[0] | ((unsigned)p[1] << 8);
}

static inline unsigned low_nibble(const unsigned char *p, unsigned i)
{
    return (p[i / 2] >> (4 * (i % 2))) & 15;
}

enum low_format { IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_K, IQ3_XXS, IQ3_S, IQ4_XS };

static inline void low_decode(const unsigned char *p, float *out, enum low_format fmt)
{
    unsigned half = low_u16(p);
    if (fmt == IQ1_M) {
        /* The four high nibbles of the scale words form one binary16. */
        half = 0;
        for (unsigned i = 0; i < 4; ++i)
            half |= (low_u16(p + 48 + 2*i) >> 12) << (4*i);
    } else if (fmt == Q2_K) {
        half = low_u16(p + 80);
    }
    const float d = CK_FP16_TO_FP32((ck_half)half);
    if (fmt == Q2_K) {
        const float m = CK_FP16_TO_FP32((ck_half)low_u16(p + 82));
        for (unsigned i = 0; i < 256; ++i) {
            const unsigned sc = p[i / 16];
            const unsigned q = p[16 + 32*(i / 128) + i%32] >> (2*((i / 32)%4));
            out[i] = d * (sc & 15) * (q & 3) - m * (sc >> 4);
        }
        return;
    }
    if (fmt == IQ4_XS) {
        static const int8_t values[16] = {
            -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113
        };
        for (unsigned g = 0; g < 8; ++g) {
            const int sc = low_nibble(p + 4, g) | (((low_u16(p+2) >> (2*g)) & 3) << 4);
            for (unsigned j = 0; j < 32; ++j) {
                const unsigned q = p[8 + 16*g + j%16] >> (4*(j / 16));
                out[32*g+j] = d * (sc - 32) * values[q & 15];
            }
        }
        return;
    }
    for (unsigned i = 0; i < 32; ++i) {
        const unsigned g = i / 4, lane = i % 4;
        if (fmt == IQ1_S || fmt == IQ1_M) {
            unsigned scale, code, negative;
            if (fmt == IQ1_S) {
                const unsigned h = low_u16(p + 34 + 2*g);
                scale = (h >> 12) & 7;
                code = p[2+i] | (((h >> (3*lane)) & 7) << 8);
                negative = h >> 15;
            } else {
                const unsigned h = low_nibble(p + 32, i);
                scale = (low_u16(p + 48 + 2*(i/8)) >> (3*((i/2)%4))) & 7;
                code = p[i] | ((h & 7) << 8);
                negative = h >> 3;
            }
            const uint64_t grid = ck_iq1_s_codebook[code];
            for (unsigned j = 0; j < 8; ++j) {
                const int8_t value = (int8_t)(grid >> (8*j));
                out[8*i+j] = d * (2*scale+1) * (value + (negative ? -0.125f : 0.125f));
            }
            continue;
        }

        uint64_t grid;
        unsigned signs;
        float step;
        if (fmt == IQ2_XS) {
            const unsigned word = low_u16(p + 2 + 2*i);
            grid = ck_iq2_xs_codebook[word & 511];
            signs = ck_iq2_xs_signs(word >> 9);
            step = d * (0.5f + low_nibble(p + 66, i/2)) * 0.25f;
        } else if (fmt == IQ2_S) {
            grid = ck_iq2_s_codebook[p[2+i] | (((p[66+g] >> (2*lane)) & 3) << 8)];
            signs = p[34+i];
            step = d * (0.5f + low_nibble(p + 74, i/2)) * 0.25f;
        } else if (fmt == IQ3_S) {
            const unsigned hi = p[66+g] >> (2*lane);
            grid = ck_iq3_s_codebook[p[2+2*i] | ((hi & 1) << 8)] |
                ((uint64_t)ck_iq3_s_codebook[p[3+2*i] | ((hi & 2) << 7)] << 32);
            signs = p[74+i];
            step = d * (1 + 2*low_nibble(p + 106, g));
        } else {
            /* XXS packs four parity-coded signs and one scale in 32 bits. */
            const unsigned char *s = p + (fmt == IQ2_XXS ? 6 + 8*g : 66 + 4*g);
            const unsigned word = low_u16(s) | (low_u16(s+2) << 16);
            signs = ck_iq2_xs_signs((word >> (7*lane)) & 127);
            step = d * (0.5f + (word >> 28)) * (fmt == IQ2_XXS ? 0.25f : 0.5f);
            grid = fmt == IQ2_XXS ? ck_iq2_xxs_codebook[p[2 + 8*g + lane]] :
                ck_iq3_xxs_codebook[p[2+2*i]] | ((uint64_t)ck_iq3_xxs_codebook[p[3+2*i]] << 32);
        }
        for (unsigned j = 0; j < 8; ++j) {
            const int value = (grid >> (8*j)) & 255;
            out[8*i+j] = step * ((signs >> j) & 1 ? -value : value);
        }
    }
}

static inline float low_dot(const float *input, const unsigned char *weight,
                            size_t width, size_t bytes, enum low_format fmt)
{
    double sum = 0;
    for (size_t start = 0; start < width; start += 256, weight += bytes) {
        float values[256];
        low_decode(weight, values, fmt);
        for (unsigned j = 0; j < 256; ++j)
            sum += (double)input[start+j] * values[j];
    }
    return (float)sum;
}
#endif
