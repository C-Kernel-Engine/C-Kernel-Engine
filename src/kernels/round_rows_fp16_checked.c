#include "checked_float_buffer.h"
#include "ckernel_quant.h"

int round_rows_fp16_checked_f32(const float *input, size_t input_elements, float *output,
                                size_t output_elements, size_t elements)
{
    if (!elements || input_elements < elements || output_elements < elements ||
        !ck_checked_region(input, elements) || !ck_checked_region(output, elements) ||
        ck_checked_overlap(input, elements, output, elements)) return -1;
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(input[i]) || fabsf(input[i]) >= 65520.0f) return -1;
    for (size_t i = 0; i < elements; ++i)
        output[i] = ck_fp16_to_fp32_soft(ck_fp32_to_fp16_soft(input[i]));
    return 0;
}
