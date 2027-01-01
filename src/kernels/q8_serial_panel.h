#pragma once
#include <stdlib.h>

/* Experimental serial route. Expand one octet of weights once per call site
 * and reuse its correction and scales across M/4 tiles. Bound scratch to
 * 72 KiB, independent of the number of tokens and output columns. */
static int ck_q8_try_serial_panel(const block_q8_0 *a, const block_q8_0 *w,
                           float *C, int M, int N, int K)
{
    const char *debug = getenv("CK_DEBUG_Q8_0_Q8_0_REF");
    enum { MAX_BLOCKS = 96 };
    if (M < 16 || M % 4 || N <= 0 || N % 8 || K <= 0 || K % QK8_0 ||
        K > MAX_BLOCKS * QK8_0 || (debug && *debug && *debug != '0')) return 0;
    const int nb = K / QK8_0;

    /* The x4 fallback uses psignb on activations. Negating -128 wraps
     * there, so keep those externally packed inputs on that same path. */
    for (size_t i = 0; i < (size_t)M * nb; ++i) {
        const __m256i bytes = _mm256_loadu_si256((const __m256i *)a[i].qs);
        if (_mm256_cmpeq_epi8_mask(bytes, _mm256_set1_epi8(-128))) return 0;
    }
    struct { __m512i w, offset; __m512 scale; } panel[MAX_BLOCKS][4];
    for (int n = 0; n < N; n += 8) {
        for (int ib = 0; ib < nb; ++ib) {
            for (int c = 0; c < 4; ++c) {
                const block_q8_0 *v = w + (size_t)(n + 2*c) * nb + ib;
                const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(
                        _mm256_loadu_si256((const __m256i *)v->qs)),
                        _mm256_loadu_si256((const __m256i *)v[nb].qs), 1);
                const __m512 dw = _mm512_mask_blend_ps(0xff00,
                        _mm512_set1_ps(CK_FP16_TO_FP32(v->d)),
                        _mm512_set1_ps(CK_FP16_TO_FP32(v[nb].d)));
                const __m512i zero = _mm512_setzero_si512();
                const __m512i offset = _mm512_sub_epi32(zero,
                        _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), qw));
                panel[ib][c].w = qw;
                panel[ib][c].offset = offset;
                panel[ib][c].scale = dw;
            }
        }
        for (int m = 0; m < M; m += 4) {
            __m512 acc[4][4] = {0};
            for (int ib = 0; ib < nb; ++ib) {
                __m512i qa[4];
                float da[4];
                for (int r = 0; r < 4; ++r) {
                    const block_q8_0 *x = a + (size_t)(m + r) * nb + ib;
                    qa[r] = _mm512_xor_si512(_mm512_set1_epi8(-128),
                            _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->qs)));
                    da[r] = CK_FP16_TO_FP32(x->d);
                }
                for (int c = 0; c < 4; ++c) {
                    const __m512i qw = panel[ib][c].w;
                    const __m512i offset = panel[ib][c].offset;
                    const __m512 dw = panel[ib][c].scale;
                    for (int r = 0; r < 4; ++r) {
                        const __m512i dot = _mm512_dpbusd_epi32(offset, qa[r], qw);
                        acc[r][c] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(da[r])),
                                                   _mm512_cvtepi32_ps(dot), acc[r][c]);
                    }
                }
            }
            /* Reduce eight independent columns in the x4 provider's order.
             * Pair 128-bit halves, then lanes two apart, then adjacent lanes. */
            for (int r = 0; r < 4; ++r) {
                const __m512 x = _mm512_add_ps(
                    _mm512_shuffle_f32x4(acc[r][0], acc[r][1], 0x88),
                    _mm512_shuffle_f32x4(acc[r][0], acc[r][1], 0xdd));
                const __m512 y = _mm512_add_ps(
                    _mm512_shuffle_f32x4(acc[r][2], acc[r][3], 0x88),
                    _mm512_shuffle_f32x4(acc[r][2], acc[r][3], 0xdd));
                const __m512 pairs = _mm512_add_ps(_mm512_shuffle_ps(x, y, 0x44),
                                                    _mm512_shuffle_ps(x, y, 0xee));
                const __m512 sums = _mm512_add_ps(pairs, _mm512_movehdup_ps(pairs));
                const __m512i order = _mm512_setr_epi32(0,4,8,12,2,6,10,14,0,0,0,0,0,0,0,0);
                _mm256_storeu_ps(C + (size_t)(m + r) * N + n,
                                 _mm512_castps512_ps256(_mm512_permutexvar_ps(order, sums)));
            }
        }
    }
    return 1;
}
