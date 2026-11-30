#include "checked_float_buffer.h"
#include <float.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

int image_nearest2x_chw_f32(const float *input, size_t input_elements,
                           float *output, size_t output_elements,
                           size_t rows, size_t columns) {
    size_t n;
    if (!ck_checked_span(rows, columns, columns, &n) || n > SIZE_MAX / 4 ||
        input_elements != n || output_elements != 4 * n ||
        !ck_checked_region(input, n) || !ck_checked_region(output, 4 * n) ||
        ck_checked_overlap(input, n, output, 4 * n))
        return -1;
    for (size_t r = 0; r < rows; ++r) {
        const float *src = input + r * columns;
        float *dst = output + r * columns * 4;
        for (size_t x = 0; x < columns; ++x) {
            dst[2*x] = dst[2*x+1] = src[x];
            dst[2*columns+2*x] = dst[2*columns+2*x+1] = src[x];
        }
    }
    return 0;
}

int image_sigmoid_f32(const float *input, size_t input_elements,
                      float *output, size_t output_elements, size_t elements) {
    if (!elements || input_elements != elements || output_elements != elements ||
        !ck_checked_region(input, elements) || !ck_checked_region(output, elements) ||
        ck_checked_overlap(input, elements, output, elements))
        return -1;
    for (size_t i = 0; i < elements; ++i)
        output[i] = 1.0f / (1.0f + expf(-input[i]));
    return 0;
}

int affine_qdq_u8_f32(const float *input, size_t input_elements,
                      float *output, size_t output_elements, size_t elements,
                      float scale, size_t zero_point) {
    if (!elements || input_elements != elements || output_elements != elements ||
        !isfinite(scale) || scale <= 0 || scale > FLT_MAX / 255.0f || zero_point > 255 ||
        !ck_checked_region(input, elements) || !ck_checked_region(output, elements) ||
        ck_checked_overlap(input, elements, output, elements))
        return -1;
    const int zp = (int)zero_point;
    size_t start = 0;
#if defined(__AVX2__)
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    const size_t vector_count = elements & ~(size_t)7;
    for (size_t i = 0; i < vector_count; i += 8) {
        const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(input + i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(_mm256_and_si256(bits, exponent), exponent)))
            return -1;
    }
    if (!ck_checked_finite(input + vector_count, elements - vector_count))
        return -1;
    const __m256 qscale = _mm256_set1_ps(scale);
    const __m256 lo = _mm256_set1_ps((float)-zp), hi = _mm256_set1_ps((float)(255-zp));
    const __m256 positive_zero = _mm256_setzero_ps();
    for (; start < vector_count; start += 8) {
        const __m256 value = _mm256_div_ps(_mm256_loadu_ps(input + start), qscale);
        const __m256 bounded = _mm256_max_ps(lo, _mm256_min_ps(hi, value));
        const __m256 rounded = _mm256_round_ps(bounded, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // Scalar conversion through int produces positive zero, including at negative ties.
        const __m256 zero = _mm256_cmp_ps(rounded, positive_zero, _CMP_EQ_OQ);
        _mm256_storeu_ps(output + start, _mm256_mul_ps(_mm256_blendv_ps(rounded, positive_zero, zero), qscale));
    }
#else
    if (!ck_checked_finite(input, elements))
        return -1;
#endif
    for (size_t i = start; i < elements; ++i) {
        const float x = fmaxf(-zp, fminf(255-zp, input[i] / scale));
        const float base = floorf(x);
        int q = (int)base;
        const float fraction = x - base;
        q += fraction > 0.5f || (fraction == 0.5f && q % 2 != 0);
        output[i] = q * scale;
    }
    return 0;
}

int ctc_top1_confidence_f32(const float *input, size_t input_elements,
                            int32_t *ids, size_t ids_elements,
                            float *confidence, size_t confidence_elements,
                            size_t classes, size_t steps) {
    size_t n;
    const float *id_span = (const float *)(const void *)ids;
    if (classes > INT32_MAX || !ck_checked_span(classes, steps, steps, &n) ||
        input_elements != n || ids_elements != steps || confidence_elements != steps ||
        !ck_checked_region(input, n) || !ck_checked_region(id_span, steps) ||
        !ck_checked_region(confidence, steps) ||
        ck_checked_overlap(input, n, id_span, steps) ||
        ck_checked_overlap(input, n, confidence, steps) ||
        ck_checked_overlap(id_span, steps, confidence, steps) ||
        !ck_checked_finite(input, n))
        return -1;
    for (size_t t = 0; t < steps; ++t) {
        float best = input[t];
        int32_t id = 0;
        for (size_t c = 1; c < classes; ++c) {
            const float x = input[c * steps + t];
            if (x > best) {
                best = x;
                id = (int32_t)c;
            }
        }
        float sum = 0;
        for (size_t c = 0; c < classes; ++c)
            sum += expf(input[c * steps + t] - best);
        ids[t] = id;
        confidence[t] = expf(best - (best + logf(sum)));
    }
    return 0;
}
