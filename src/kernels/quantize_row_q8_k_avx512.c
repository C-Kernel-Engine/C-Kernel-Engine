/** @file quantize_row_q8_k_avx512.c
 * Byte-exact Q8_K activation packing for CPU projections. */
#include "ckernel_quant.h"
#include <float.h>
#include <string.h>
#include <stdlib.h>

void quantize_row_q8_k_ref(const float *x, void *vy, int k);

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

void quantize_row_q8_k_avx512(const float *x, void *vy, int k) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const char *enabled = getenv("CK_ENABLE_Q8K_VECTOR_PACK");
    if (!enabled || strcmp(enabled, "1") != 0 || !x || !vy || k <= 0 || k % QK_K ||
        _MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST) {
        quantize_row_q8_k_ref(x, vy, k);
        return;
    }
    block_q8_K *out = vy;
    const __m512i mask = _mm512_set1_epi32(0x7fffffff);
    for (int i = 0; i < k / QK_K; ++i, x += QK_K) {
        /* Unsigned magnitude bits sort finite FP32 values by absolute value.
         * NaN and infinity sort above all finite values. */
        __m512i peak = _mm512_setzero_si512();
        for (int j = 0; j < QK_K; j += 16)
            peak = _mm512_max_epi32(peak, _mm512_loadu_si512(x + j) & mask);
        const int bits = _mm512_reduce_max_epi32(peak);
        if (!bits) {
            memset(out + i, 0, sizeof(*out));
            continue;
        }
        float magnitude;
        memcpy(&magnitude, &bits, sizeof(bits));
        if (bits >= 0x7f800000 || magnitude < FLT_MIN * 128 || magnitude > FLT_MAX / 128) {
            quantize_row_q8_k_ref(x, out + i, QK_K);
            continue;
        }
        /* Retain the sign of the first maximum, including opposite-sign ties. */
        int first = 0;
        for (int j = 0; j < QK_K; j += 16) {
            const unsigned match = _mm512_cmpeq_epi32_mask(
                _mm512_loadu_si512(x + j) & mask, _mm512_set1_epi32(bits));
            if (match) {
                first = j + __builtin_ctz(match);
                break;
            }
        }
        const float scale = -127.0f / x[first];
        out[i].d = 1.0f / scale;
        for (int j = 0; j < QK_K; j += 16) {
            /* Round the FP32 product before conversion, never fuse the multiply.
             * Current rounding mode matches the reference magic-constant add. */
            const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + j), _mm512_set1_ps(scale));
            const __m512i q = _mm512_cvtps_epi32(v);
            _mm_storeu_si128((__m128i *)(out[i].qs + j), _mm512_cvtsepi32_epi8(q));
            out[i].bsums[j / 16] = (int16_t)_mm512_reduce_add_epi32(q);
        }
    }
#else
    quantize_row_q8_k_ref(x, vy, k);
#endif
}
