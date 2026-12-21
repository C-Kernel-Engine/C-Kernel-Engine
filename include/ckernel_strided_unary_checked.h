#ifndef CKERNEL_STRIDED_UNARY_CHECKED_H
#define CKERNEL_STRIDED_UNARY_CHECKED_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Providers validate all used input before writing any output.
 * Input and output must not overlap; padding is left untouched. */
int prefix_pad_channel_rows_f32_checked(
    const float *rows, const float *prefix, float *output,
    size_t channels, size_t row_count, size_t prefix_count, size_t width,
    size_t left, size_t right);

int channel_time_transpose_f32_checked(
    const float *input, float *output, size_t channels, size_t rows, size_t width);

int transpose_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns);

int leaky_relu_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns, float negative_slope);

int tanh_strided_poly9_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns);

int tanh_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns);

int clip_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns, float minimum, float maximum);

/* SiLU on bounded token-major rows, with unchanged output on rejection. */
int elu_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns);

int silu_strided_f32_checked(
    const float *input, size_t input_elements, size_t input_stride,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t columns);

#ifdef __cplusplus
}
#endif

#endif
