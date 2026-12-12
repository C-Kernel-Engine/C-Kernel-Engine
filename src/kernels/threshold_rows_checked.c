#include "checked_float_buffer.h"

int threshold_rows_checked_f32(const float *input, size_t input_elements, float *output,
                               size_t output_elements, size_t elements, float threshold)
{
    if (!elements || !isfinite(threshold) || input_elements < elements || output_elements < elements ||
        !ck_checked_region(input, elements) || !ck_checked_region(output, elements) ||
        ck_checked_overlap(input, elements, output, elements) ||
        !ck_checked_finite_bulk(input, elements)) return -1;
    for (size_t i = 0; i < elements; ++i)
        output[i] = input[i] > threshold ? 1.0f : 0.0f;
    return 0;
}
