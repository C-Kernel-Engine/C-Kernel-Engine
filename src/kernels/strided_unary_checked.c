#include "ckernel_strided_unary_checked.h"
#include "checked_float_buffer.h"

#if defined(__AVX2__)
#include <immintrin.h>

static int relu_zero_slope_avx2(const float *input, size_t input_stride,
                                float *output, size_t output_stride,
                                size_t rows, size_t columns) {
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    const __m256 negative_zero = _mm256_set1_ps(-0.0f);
    /* Validate the entire input before storing, including the final partial row. */
    for (size_t row = 0; row < rows; ++row) {
        const float *src = input + row * input_stride;
        size_t x = 0;
        for (; columns - x >= 8; x += 8) {
            const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(src + x));
            const __m256i nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(bits, exponent), exponent);
            if (_mm256_movemask_epi8(nonfinite)) return -3;
        }
        for (; x < columns; ++x) if (!isfinite(src[x])) return -3;
    }
    for (size_t row = 0; row < rows; ++row) {
        const float *src = input + row * input_stride;
        float *dst = output + row * output_stride;
        size_t x = 0;
        for (; columns - x >= 8; x += 8) {
            const __m256 value = _mm256_loadu_ps(src + x);
            const __m256 negative = _mm256_cmp_ps(value, _mm256_setzero_ps(), _CMP_LT_OQ);
            _mm256_storeu_ps(dst + x, _mm256_blendv_ps(value, negative_zero, negative));
        }
        for (; x < columns; ++x) dst[x] = src[x] >= 0.0f ? src[x] : -0.0f;
    }
    return 0;
}
#endif

int transpose_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns) {
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(columns, rows, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
    for (size_t row = 0; row < rows; ++row)
        if (!ck_checked_finite(input + row * input_stride, columns)) return -3;
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column)
            output[column * output_stride + row] = input[row * input_stride + column];
    return 0;
}

int leaky_relu_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns, float negative_slope) {
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(rows, columns, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!isfinite(negative_slope) || negative_slope < 0 ||
        !ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
#if defined(__AVX2__)
    /* Positive zero preserves the existing signed result of x * negative_slope. */
    if (negative_slope == 0.0f && !signbit(negative_slope) && columns >= 8)
        return relu_zero_slope_avx2(input, input_stride, output, output_stride, rows, columns);
#endif
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column) {
            float value = input[row * input_stride + column];
            if (!isfinite(value) || (value < 0 && !isfinite(value * negative_slope)))
                return -3;
        }
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column) {
            float value = input[row * input_stride + column];
            output[row * output_stride + column] =
                value >= 0 ? value : value * negative_slope;
        }
    return 0;
}

int tanh_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns) {
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(rows, columns, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
    for (size_t row = 0; row < rows; ++row)
        if (!ck_checked_finite(input + row * input_stride, columns)) return -3;
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column)
            output[row * output_stride + column] =
                tanhf(input[row * input_stride + column]);
    return 0;
}

int clip_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns, float minimum, float maximum) {
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(rows, columns, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!isfinite(minimum) || !isfinite(maximum) || minimum > maximum ||
        !ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
    for (size_t row = 0; row < rows; ++row)
        if (!ck_checked_finite(input + row * input_stride, columns)) return -3;
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column) {
            const float value = input[row * input_stride + column];
            output[row * output_stride + column] =
                value < minimum ? minimum : value > maximum ? maximum : value;
        }
    return 0;
}

int silu_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns) {
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(rows, columns, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
    for (size_t row = 0; row < rows; ++row)
        if (!ck_checked_finite(input + row * input_stride, columns)) return -3;
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column) {
            const float value = input[row * input_stride + column];
            output[row * output_stride + column] =
                value / (1.0f + expf(-value));
        }
    return 0;
}
