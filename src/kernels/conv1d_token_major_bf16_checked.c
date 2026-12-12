#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"

static int region(const uint16_t *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(*ptr);
}

static int overlap(const uint16_t *left, size_t lhs, const uint16_t *right, size_t rhs)
{
    return (uintptr_t)left < (uintptr_t)right + rhs * sizeof(*right) &&
           (uintptr_t)right < (uintptr_t)left + lhs * sizeof(*left);
}

static int all_finite(const uint16_t *data, size_t elements)
{
    for (size_t i = 0; i < elements; ++i)
        if ((data[i] & UINT16_C(0x7f80)) == UINT16_C(0x7f80)) return 0;
    return 1;
}

/* Stride-one valid cross-correlation. A caller may supply preceding rows as
 * part of input; no padding convention or persistent state is implicit. */
int ck_conv1d_token_major_bf16_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements,
    size_t input_rows, size_t rows, size_t channels, size_t out_channels,
    size_t taps, size_t groups, size_t input_group_width)
{
    if (!taps || taps > input_rows || rows != input_rows - taps + 1 ||
        !groups || !channels || channels % groups || !out_channels || out_channels % groups ||
        input_rows > SIZE_MAX / channels || rows > SIZE_MAX / out_channels)
        return -2;
    const size_t in_group = channels / groups;
    const size_t out_group = out_channels / groups;
    if (input_group_width != in_group || taps > SIZE_MAX / in_group || out_channels > SIZE_MAX / (in_group * taps))
        return -2;
    const size_t inputs = input_rows * channels;
    const size_t weights = out_channels * in_group * taps;
    const size_t outputs = rows * out_channels;
    if (input_elements < inputs || weight_elements < weights || bias_elements < out_channels ||
        output_elements < outputs || staged_elements < outputs ||
        !region(input, inputs) || !region(weight, weights) || !region(bias, out_channels) ||
        !region(output, outputs) || !region(staged, outputs) ||
        overlap(output, outputs, input, inputs) || overlap(output, outputs, weight, weights) ||
        overlap(output, outputs, bias, out_channels) || overlap(output, outputs, staged, outputs) ||
        overlap(staged, outputs, input, inputs) || overlap(staged, outputs, weight, weights) ||
        overlap(staged, outputs, bias, out_channels))
        return -2;
    if (!all_finite(input, inputs) || !all_finite(weight, weights) || !all_finite(bias, out_channels))
        return -3;

    for (size_t row = 0; row < rows; ++row) {
        for (size_t out = 0; out < out_channels; ++out) {
            const size_t first_channel = (out / out_group) * in_group;
            const uint16_t *filter = weight + out * in_group * taps;
            double sum = 0.0;
            for (size_t channel = 0; channel < in_group; ++channel) {
                for (size_t tap = 0; tap < taps; ++tap) {
                    sum += (double)bf16_to_float(input[(row + tap) * channels + first_channel + channel]) *
                           bf16_to_float(filter[channel * taps + tap]);
                }
            }
            const uint16_t result = float_to_bf16((float)(sum + bf16_to_float(bias[out])));
            if ((result & UINT16_C(0x7f80)) == UINT16_C(0x7f80)) return -3;
            staged[row * out_channels + out] = result;
        }
    }
    memcpy(output, staged, outputs * sizeof(*output));
    return 0;
}
