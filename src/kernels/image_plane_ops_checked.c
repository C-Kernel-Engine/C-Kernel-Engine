#include "checked_float_buffer.h"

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
