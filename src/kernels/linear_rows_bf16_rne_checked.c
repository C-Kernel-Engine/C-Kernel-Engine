#include "checked_float_buffer.h"
#include "ckernel_engine.h"

#include <limits.h>
#include <string.h>

int linear_rows_bf16_rne_checked_f32(const float *input, size_t input_elements,
                                    const void *weight, size_t weight_bytes,
                                    float *output, size_t output_elements,
                                    size_t rows, size_t width, size_t channels,
                                    float *work, size_t work_elements)
{
    size_t in, out, weights;
    if (rows > INT_MAX - 128 || width > INT_MAX - 128 || channels > INT_MAX - 128 ||
        !ck_checked_span(rows, width, width, &in) ||
        !ck_checked_span(rows, channels, channels, &out) ||
        !ck_checked_span(channels, width, width, &weights) ||
        in > input_elements || out > output_elements || out > work_elements ||
        weight_bytes != weights * sizeof(uint16_t)) return -2;
    const uintptr_t w = (uintptr_t)weight, s = (uintptr_t)work, y = (uintptr_t)output;
    if (!weight || w % _Alignof(uint16_t) || w > UINTPTR_MAX - weight_bytes ||
        !ck_checked_region(input, in) || !ck_checked_region(output, out) ||
        !ck_checked_region(work, out) ||
        ck_checked_overlap(input, in, output, out) ||
        ck_checked_overlap(work, out, input, in) ||
        ck_checked_overlap(work, out, output, out) ||
        (y < w + weight_bytes && w < y + out * sizeof(float)) ||
        (s < w + weight_bytes && w < s + out * sizeof(float))) return -1;
    if (!ck_checked_finite_bulk(input, in)) return -3;

    gemm_nt_bf16_parallel_dispatch(input, weight, NULL, work, (int)rows, (int)channels, (int)width);
    if (!ck_checked_finite_bulk(work, out)) return -3;
    memcpy(output, work, out * sizeof(float));
    return 0;
}
