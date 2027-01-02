// Opt-in block reduction. Integer reduction over 32 values changes FP32 rounding
// relative to CKE's eight independent accumulators. Never use for strict parity.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void ck_q8_block16_tile(const void *a, const void *w, const float *bias, float *out,
                    int m, int n, int k) {
    struct Panel { __m512i weights[8], correction; __m512 scale; } panel[96];
    const int nb = k / 32;
    const int stride = nb * 34;
    const __m512i offsets = _mm512_mullo_epi32(_mm512_set1_epi32(stride),
        _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    const __m512i sign = _mm512_set1_epi8(-128);
    struct Row { int bytes[8]; float scale; };
    struct Row rows[32 * 96];
    for (int i = 0; i < m; ++i) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t *x = (const uint8_t *)a + i * stride + b * 34;
            uint16_t d;
            memcpy(&d, x, 2);
            struct Row *row = &rows[(i/8 * nb + b)*8 + i%8];
            row->scale = _cvtsh_ss(d);
            const __m256i q = _mm256_loadu_si256((const __m256i *)(x+2));
            _mm256_storeu_si256((__m256i *)(row->bytes),
                                _mm256_xor_si256(q, _mm256_set1_epi8(-128)));
        }
    }
    for (int j = 0; j < n; j += 16) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t *v = (const uint8_t *)w + j * stride + b * 34;
            const __m512i scales = _mm512_i32gather_epi32(offsets, v, 1);
            panel[b].scale = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(scales));
            // Transpose 16 contiguous 32-byte loads to eight groups of
            // four bytes per output. The high lanes hold columns 8..15.
            __m512i t[8], u[8], v4[8];
            for (int c = 0; c < 8; ++c) {
                __m256i lo = _mm256_loadu_si256((const __m256i *)(v + c*stride + 2));
                __m256i hi = _mm256_loadu_si256((const __m256i *)(v + (c+8)*stride + 2));
                t[c] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            }
            for (int c = 0; c < 8; c += 2) {
                u[c] = _mm512_unpacklo_epi32(t[c], t[c+1]);
                u[c+1] = _mm512_unpackhi_epi32(t[c], t[c+1]);
            }
            for (int c = 0; c < 8; c += 4) {
                v4[c] = _mm512_unpacklo_epi64(u[c], u[c+2]);
                v4[c+1] = _mm512_unpackhi_epi64(u[c], u[c+2]);
                v4[c+2] = _mm512_unpacklo_epi64(u[c+1], u[c+3]);
                v4[c+3] = _mm512_unpackhi_epi64(u[c+1], u[c+3]);
            }
            __m512i sum = _mm512_setzero_si512();
            for (int p = 0; p < 8; ++p) {
                const __m512i order = _mm512_add_epi64(_mm512_set1_epi64(p < 4 ? 0 : 2),
                    _mm512_setr_epi64(0,1,8,9,4,5,12,13));
                __m512i q = _mm512_permutex2var_epi64(v4[p%4], order, v4[p%4+4]);
                panel[b].weights[p] = q;
                sum = _mm512_dpbusd_epi32(sum, sign, q);
            }
            panel[b].correction = _mm512_sub_epi32(_mm512_setzero_si512(), sum);
        }
        const __m512 add = bias ? _mm512_loadu_ps(bias + j) : _mm512_setzero_ps();
        for (int i = 0; i < m; i += 8) {
            __m512 acc[8] = {0};
            for (int b = 0; b < nb; ++b) {
                const struct Row *x = &rows[i*nb + b*8];
                __m512i dot[8];
                for (int r = 0; r < 8; ++r) dot[r] = panel[b].correction;
#pragma GCC unroll 8
                for (int p = 0; p < 8; ++p) {
                    for (int r = 0; r < 8; ++r) {
                        const __m512i q = _mm512_set1_epi32(x[r].bytes[p]);
                        dot[r] = _mm512_dpbusd_epi32(dot[r], q, panel[b].weights[p]);
                    }
                }
                for (int r = 0; r < 8; ++r) {
                    __m512 scale = _mm512_mul_ps(panel[b].scale, _mm512_set1_ps(x[r].scale));
                    acc[r] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dot[r]), acc[r]);
                }
            }
            for (int r = 0; r < 8; ++r)
                _mm512_storeu_ps(out + (i+r)*n+j, bias ? _mm512_add_ps(acc[r], add) : acc[r]);
        }
    }
}

static int ck_q8_block16(const void *a, const void *w, const float *bias, float *out,
                         int m, int n, int k) {
    if (m < 8 || m > 512 || m % 8 || n <= 0 || n > 16384 || n % 16 ||
        k <= 0 || k > 3072 || k % 32) return 0;
    // Bound the activation scratch independently of prompt length.
    for (int base = 0; base < m; base += 32) {
        const int rows = m - base < 32 ? m - base : 32;
        ck_q8_block16_tile((const uint8_t *)a + (size_t)base * (k / 32) * 34,
                           w, bias, out + (size_t)base * n, rows, n, k);
    }
    return 1;
}
