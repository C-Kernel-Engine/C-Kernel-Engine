#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"

/* Combine a BF16 branch and an FP32 residual stream. Bias precedes scale on
 * both branches. BF16 round-to-nearest-even is applied after both branch ops. */
int ck_affine_residual_bf16_f32_checked(
    const uint16_t *branch, const float *residual, const uint16_t *branch_bias,
    const uint16_t *branch_scale, const uint16_t *residual_bias,
    const uint16_t *residual_scale, float *output, float *stage, size_t rows, size_t width,
    size_t elements)
{
    if (!rows || !width || rows > SIZE_MAX / sizeof(float) / width || rows * width != elements)
        return -2;
    const void *ptrs[] = {output, stage, branch, residual, branch_bias, branch_scale, residual_bias, residual_scale};
    const size_t counts[] = {elements, elements, elements, elements, width, width, width, width};
    const size_t sizes[] = {4, 4, 2, 4, 2, 2, 2, 2};
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(*ptrs); ++i) {
        const uintptr_t start = (uintptr_t)ptrs[i];
        if (!start || start % sizes[i] || counts[i] > (UINTPTR_MAX - start) / sizes[i])
            return -2;
        for (size_t j = 0; j < i && j < 2; ++j) {
            const uintptr_t earlier = (uintptr_t)ptrs[j];
            if (start < earlier + counts[j] * sizes[j] && earlier < start + counts[i] * sizes[i])
                return -2;
        }
    }
    for (size_t t = 0; t < rows; ++t) {
        for (size_t c = 0; c < width; ++c) {
            const size_t i = t * width + c;
            const float adjusted = bf16_to_float(float_to_bf16(
                bf16_to_float(branch[i]) + bf16_to_float(branch_bias[c])));
            const float scaled = bf16_to_float(float_to_bf16(adjusted * bf16_to_float(branch_scale[c])));
            const float scaled_residual = (residual[i] + bf16_to_float(residual_bias[c])) *
                                          bf16_to_float(residual_scale[c]);
            stage[i] = scaled_residual + scaled;
            if (!isfinite(stage[i]))
                return -3;
        }
    }
    memcpy(output, stage, elements * sizeof(*output));
    return 0;
}
