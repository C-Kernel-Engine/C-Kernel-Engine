#include "ckernel_strided_unary_checked.h"
#include "checked_float_buffer.h"
#include <string.h>

int prefix_pad_channel_rows_f32_checked(
    const float *rows, const float *prefix, float *output,
    size_t channels, size_t row_count, size_t prefix_count, size_t width,
    size_t left, size_t right) {
    if (row_count > SIZE_MAX - prefix_count || width > SIZE_MAX - left ||
        width + left > SIZE_MAX - right) return -2;
    size_t padded_width = width + left + right;
    size_t input_plane, prefix_plane, output_plane, ni, np, no;
    if (!ck_checked_span(row_count, width, width, &input_plane) ||
        !ck_checked_span(prefix_count, width, width, &prefix_plane) ||
        !ck_checked_span(row_count + prefix_count, padded_width, padded_width, &output_plane) ||
        !ck_checked_span(channels, input_plane, input_plane, &ni) ||
        !ck_checked_span(channels, prefix_plane, prefix_plane, &np) ||
        !ck_checked_span(channels, output_plane, output_plane, &no)) return -2;
    if (!ck_checked_region(rows, ni) || !ck_checked_region(prefix, np) ||
        !ck_checked_region(output, no) || ck_checked_overlap(output, no, rows, ni) ||
        ck_checked_overlap(output, no, prefix, np) ||
        !ck_checked_finite(rows, ni) || !ck_checked_finite(prefix, np)) return -1;
    memset(output, 0, no * sizeof(float));
    for (size_t channel = 0; channel < channels; ++channel) {
        float *plane = output + channel * output_plane;
        for (size_t i = 0; i < prefix_count; ++i)
            memcpy(plane + i * padded_width + left,
                   prefix + channel * prefix_plane + i * width, width * sizeof(float));
        for (size_t i = 0; i < row_count; ++i)
            memcpy(plane + (i + prefix_count) * padded_width + left,
                   rows + channel * input_plane + i * width, width * sizeof(float));
    }
    return 0;
}

int channel_time_transpose_f32_checked(
    const float *input, float *output, size_t channels, size_t rows, size_t width) {
    size_t plane, count;
    if (!ck_checked_span(rows, width, width, &plane) ||
        !ck_checked_span(channels, plane, plane, &count)) return -2;
    if (!ck_checked_region(input, count) || !ck_checked_region(output, count) ||
        ck_checked_overlap(input, count, output, count) || !ck_checked_finite(input, count)) return -1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t channel = 0; channel < channels; ++channel)
            memcpy(output + (row * channels + channel) * width,
                   input + (channel * rows + row) * width, width * sizeof(float));
    return 0;
}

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

/* Explicit alternative to the system tanhf contract. For |x| <= 1/4
 * the first omitted Taylor term is below 2.2e-9. Keep the arithmetic
 * independent across elements, including the scalar tail. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
int tanh_strided_poly9_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    size_t ni, no;
    if (!ck_checked_span(rows, columns, input_stride, &ni) ||
        !ck_checked_span(rows, columns, output_stride, &no) ||
        input_elements < ni || output_elements < no)
        return -2;
    if (!ck_checked_region(input, ni) || !ck_checked_region(output, no) ||
        ck_checked_overlap(input, ni, output, no)) return -1;
    if (input_stride != columns || output_stride != columns)
        return tanh_strided_f32_checked(input, input_elements, input_stride,
                                        output, output_elements, output_stride, rows, columns);
    unsigned outside = 0;
    size_t i = 0;
#if defined(__AVX2__)
    const __m256i mask = _mm256_set1_epi32(INT32_MAX);
    __m256i maximum = _mm256_setzero_si256();
    for (; ni - i >= 8; i += 8) {
        const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(input + i));
        maximum = _mm256_max_epi32(maximum, _mm256_and_si256(bits, mask));
    }
    outside = _mm256_movemask_ps(_mm256_castsi256_ps(
        _mm256_cmpgt_epi32(maximum, _mm256_set1_epi32(0x3e800000))));
#endif
    for (; i < ni; ++i) {
        uint32_t bits;
        memcpy(&bits, input + i, sizeof(bits));
        outside |= (bits & 0x7fffffffU) > 0x3e800000U;
    }
    /* The checked fallback rejects nonfinite values before any store. */
    if (outside)
        return tanh_strided_f32_checked(input, input_elements, input_stride,
                                        output, output_elements, output_stride, rows, columns);
    i = 0;
#if defined(__AVX2__)
    for (; ni - i >= 8; i += 8) {
        const __m256 x = _mm256_loadu_ps(input + i);
        const __m256 z = _mm256_mul_ps(x, x);
        __m256 p = _mm256_set1_ps(62.0f / 2835.0f);
        p = _mm256_sub_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(17.0f / 315.0f));
        p = _mm256_add_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(2.0f / 15.0f));
        p = _mm256_sub_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(1.0f / 3.0f));
        p = _mm256_add_ps(_mm256_mul_ps(p, z), _mm256_set1_ps(1.0f));
        _mm256_storeu_ps(output + i, _mm256_mul_ps(x, p));
    }
#endif
    for (; i < ni; ++i) {
        const float x = input[i], z = x * x;
        float p = 62.0f / 2835.0f;
        p = p * z - 17.0f / 315.0f;
        p = p * z + 2.0f / 15.0f;
        p = p * z - 1.0f / 3.0f;
        output[i] = x * (1.0f + z * p);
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

int elu_strided_f32_checked(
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
            output[row * output_stride + column] = value >= 0 ? value : expm1f(value);
        }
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


int multiply_add_rows_f32_checked(
    const float *input, size_t input_elements, const float *factor, size_t factor_elements,
    const float *addend, size_t addend_elements, float *output, size_t output_elements,
    size_t elements, float factor_offset)
{
    if (!elements || input_elements < elements || factor_elements < elements ||
        addend_elements < elements || output_elements < elements) return -2;
    if (!isfinite(factor_offset) || !ck_checked_region(input, elements) ||
        !ck_checked_region(factor, elements) || !ck_checked_region(addend, elements) ||
        !ck_checked_region(output, elements) || ck_checked_overlap(output, elements, input, elements) ||
        ck_checked_overlap(output, elements, factor, elements) ||
        ck_checked_overlap(output, elements, addend, elements)) return -1;
    for (size_t i = 0; i < elements; ++i) {
        volatile float scale = factor[i] + factor_offset;
        volatile float product = input[i] * scale;
        if (!isfinite(product) || !isfinite(product + addend[i])) return -3;
    }
    for (size_t i = 0; i < elements; ++i) {
        volatile float scale = factor[i] + factor_offset;
        volatile float product = input[i] * scale;
        output[i] = product + addend[i];
    }
    return 0;
}

static float multiply_add_channel(float input, float factor, float addend, float factor_offset)
{
    const float scale = factor + factor_offset;
    const volatile float product = input * scale;
    return product + addend;
}

/* Apply the same dynamic scale and addend vectors to every row. */
int multiply_add_channels_f32_checked(
    const float *input, size_t input_elements, const float *factor, size_t factor_elements,
    const float *addend, size_t addend_elements, float *output, size_t output_elements,
    size_t rows, size_t channels, float factor_offset)
{
    size_t count;
    if (!ck_checked_span(rows, channels, channels, &count) || input_elements < count ||
        factor_elements < channels || addend_elements < channels || output_elements < count)
        return -2;
    if (!isfinite(factor_offset) || !ck_checked_region(input, count) ||
        !ck_checked_region(factor, channels) || !ck_checked_region(addend, channels) ||
        !ck_checked_region(output, count) || ck_checked_overlap(output, count, input, count) ||
        ck_checked_overlap(output, count, factor, channels) ||
        ck_checked_overlap(output, count, addend, channels))
        return -1;

    for (size_t row = 0; row < rows; ++row)
        for (size_t channel = 0; channel < channels; ++channel)
            if (!isfinite(multiply_add_channel(input[row * channels + channel], factor[channel],
                                               addend[channel], factor_offset)))
                return -3;
    for (size_t row = 0; row < rows; ++row)
        for (size_t channel = 0; channel < channels; ++channel) {
            const size_t index = row * channels + channel;
            output[index] = multiply_add_channel(input[index], factor[channel], addend[channel], factor_offset);
        }
    return 0;
}
