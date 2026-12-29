/* Run the checked inference projection on BF16 operands while exposing
 * FP32 master edges. The mixed projection VJP reuses the saved operands. */
#include "bf16_utils.h"
#include <stdint.h>
#include <string.h>

extern int ck_linear_rows_bf16_checked(
    const uint16_t *, size_t, const uint16_t *, size_t, uint16_t *, size_t,
    uint16_t *, size_t, size_t, size_t, size_t);
extern int ck_linear_rows_bias_bf16_checked(
    const uint16_t *, size_t, const uint16_t *, size_t, const uint16_t *, size_t,
    uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t);

static int save_operand(const float *src, uint16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        uint16_t value = float_to_bf16(src[i]);
        if ((value & 0x7f80u) == 0x7f80u) return -1;
        dst[i] = value;
    }
    return 0;
}

static int project(const float *input, size_t x, const float *weight, size_t w,
                   const float *bias, size_t b, float *output, size_t y,
                   uint16_t *sx, size_t sxn, uint16_t *sw, size_t swn,
                   uint16_t *scratch, size_t capacity, size_t rows, size_t inputs, size_t outputs)
{
    if (!rows || !inputs || !outputs || rows > SIZE_MAX / inputs ||
        rows > SIZE_MAX / outputs || outputs > SIZE_MAX / inputs ||
        x != rows*inputs || w != outputs*inputs || y != rows*outputs ||
        sxn != x || swn != w || (bias ? b != outputs : b != 0) ||
        y > (SIZE_MAX - b)/2 || capacity < 2*y + b) return -2;

    const void *buffers[] = {input, weight, bias, output, sx, sw, scratch};
    const size_t counts[] = {x, w, b, y, x, w, capacity};
    const size_t widths[] = {4, 4, 4, 4, 2, 2, 2};
    for (size_t i = 0; i < 7; ++i) {
        if (!counts[i]) continue;
        uintptr_t start = (uintptr_t)buffers[i];
        if (!start || start % widths[i] || counts[i] > (UINTPTR_MAX - start)/widths[i])
            return -1;
        if (i < 3) continue;
        for (size_t j = 0; j < i; ++j) {
            uintptr_t other = (uintptr_t)buffers[j];
            if (start < other + counts[j]*widths[j] && other < start + counts[i]*widths[i])
                return -1;
        }
    }
    if (save_operand(input, sx, x) || save_operand(weight, sw, w)) return -1;
    int status;
    if (bias) {
        uint16_t *sb = scratch + 2*y;
        if (save_operand(bias, sb, b)) return -1;
        status = ck_linear_rows_bias_bf16_checked(sx, x, sw, w, sb, b, scratch, y,
                                                    scratch + y, y, rows, inputs, outputs);
    } else {
        status = ck_linear_rows_bf16_checked(sx, x, sw, w, scratch, y,
                                             scratch + y, y, rows, inputs, outputs);
    }
    if (status) return status;
    for (size_t i = 0; i < y; ++i) output[i] = bf16_to_float(scratch[i]);
    return 0;
}

int ck_linear_rows_bf16_train_forward(
    const float *input, size_t input_elements, const float *weight, size_t weight_elements,
    float *output, size_t output_elements, uint16_t *saved_input, size_t saved_input_elements,
    uint16_t *saved_weight, size_t saved_weight_elements, uint16_t *scratch, size_t scratch_elements,
    size_t rows, size_t inputs, size_t outputs)
{
    return project(input, input_elements, weight, weight_elements, NULL, 0, output,
                   output_elements, saved_input, saved_input_elements, saved_weight,
                   saved_weight_elements, scratch, scratch_elements, rows, inputs, outputs);
}

int ck_linear_rows_bf16_train_bias_forward(
    const float *input, size_t input_elements, const float *weight, size_t weight_elements,
    const float *bias, size_t bias_elements, float *output, size_t output_elements,
    uint16_t *saved_input, size_t saved_input_elements, uint16_t *saved_weight,
    size_t saved_weight_elements, uint16_t *scratch, size_t scratch_elements,
    size_t rows, size_t inputs, size_t outputs)
{
    if (!bias) return -1;
    return project(input, input_elements, weight, weight_elements, bias, bias_elements, output,
                   output_elements, saved_input, saved_input_elements, saved_weight,
                   saved_weight_elements, scratch, scratch_elements, rows, inputs, outputs);
}
