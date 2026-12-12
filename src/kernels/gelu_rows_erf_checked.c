#include "ckernel_engine.h"
#include "checked_float_buffer.h"
#include "gelu_erf_piecewise_coefficients.h"

#include <float.h>

#include <string.h>

/* Stage checked row inputs and commit only a completely finite result. */
static int checked_rows(const float *input, size_t input_elements,
    size_t input_stride, float *output, size_t output_elements,
    size_t output_stride, float *scratch, size_t scratch_elements,
    size_t rows, size_t channels, void (*activate)(float *, size_t)) {
    size_t input_span, output_span, staged;
    if (!ck_checked_span(rows, channels, input_stride, &input_span) ||
        !ck_checked_span(rows, channels, output_stride, &output_span) ||
        rows > SIZE_MAX / channels || rows * channels > SIZE_MAX / sizeof(float))
        return -2;
    staged = rows * channels;
    if (input_elements < input_span || output_elements < output_span ||
        scratch_elements < staged)
        return -3;
    if (!ck_checked_region(input, input_span) ||
        !ck_checked_region(output, output_span) ||
        !ck_checked_region(scratch, staged) ||
        ck_checked_overlap(input, input_span, output, output_span) ||
        ck_checked_overlap(input, input_span, scratch, staged) ||
        ck_checked_overlap(output, output_span, scratch, staged))
        return -1;
    for (size_t r = 0; r < rows; ++r)
        if (!ck_checked_finite(input + r * input_stride, channels)) return -4;
    for (size_t r = 0; r < rows; ++r)
        memcpy(scratch + r * channels, input + r * input_stride,
               channels * sizeof(float));
    activate(scratch, staged);
    if (!ck_checked_finite(scratch, staged)) return -4;
    for (size_t r = 0; r < rows; ++r)
        memcpy(output + r * output_stride, scratch + r * channels,
               channels * sizeof(float));
    return 0;
}

static float read_bits(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void gelu_piecewise_f32_inplace(float *data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        float x = data[i];
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        uint32_t magnitude_bits = bits & UINT32_C(0x7fffffff);
        float magnitude = read_bits(magnitude_bits);
        int region = 23;
        if (magnitude <= read_bits(UINT32_C(0x40b15cee))) {
            region = (int)((magnitude_bits + UINT32_C(0x1fffff)) >> 21) - 496;
            if (region < 1) region = 1;
            if (region > 24) region = 24;
        }
        float erf_value = read_bits(ck_gelu_minimax_coefficients[5][region]);
        for (int degree = 4; degree >= 0; --degree) {
            erf_value = fmaf(erf_value, magnitude, read_bits(ck_gelu_minimax_coefficients[degree][region]));
        }
        uint32_t erf_bits;
        memcpy(&erf_bits, &erf_value, sizeof(erf_bits));
        erf_value = read_bits(erf_bits ^ (bits & UINT32_C(0x80000000)));
        float result = (x * (1.0f + erf_value)) * 0.5f;
        data[i] = fabsf(result) < FLT_MIN ? copysignf(0.0f, result) : result;
    }
}

int gelu_rows_erf_checked_f32(const float *input, size_t input_elements,
    size_t input_stride, float *output, size_t output_elements,
    size_t output_stride, float *scratch, size_t scratch_elements,
    size_t rows, size_t channels) {
    return checked_rows(input, input_elements, input_stride, output, output_elements, output_stride,
                        scratch, scratch_elements, rows, channels, gelu_erf_fp64_f32_inplace);
}

int gelu_rows_erf_piecewise_checked_f32(const float *input, size_t input_elements,
    size_t input_stride, float *output, size_t output_elements,
    size_t output_stride, float *scratch, size_t scratch_elements,
    size_t rows, size_t channels) {
    return checked_rows(input, input_elements, input_stride, output, output_elements, output_stride,
                        scratch, scratch_elements, rows, channels, gelu_piecewise_f32_inplace);
}
