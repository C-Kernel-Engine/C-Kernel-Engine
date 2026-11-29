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
