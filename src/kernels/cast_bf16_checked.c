#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "bf16_utils.h"

static int checked_cast_spans(const void *input, size_t element_in, const void *output,
                              size_t element_out, size_t count)
{
    const uintptr_t from = (uintptr_t)input, to = (uintptr_t)output;
    if (!from || !to || !count || from % element_in || to % element_out ||
        count > (UINTPTR_MAX - from) / element_in || count > (UINTPTR_MAX - to) / element_out)
        return 0;
    return from + count * element_in <= to || to + count * element_out <= from;
}

int ck_cast_f32_bf16_checked(const float *input, uint16_t *output, size_t count)
{
    if (!checked_cast_spans(input, sizeof(*input), output, sizeof(*output), count))
        return -2;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(input[i]) || !isfinite(bf16_to_float(float_to_bf16(input[i]))))
            return -3;
    for (size_t i = 0; i < count; ++i)
        output[i] = float_to_bf16(input[i]);
    return 0;
}

int ck_cast_bf16_f32_checked(const uint16_t *input, float *output, size_t count)
{
    if (!checked_cast_spans(input, sizeof(*input), output, sizeof(*output), count))
        return -2;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(bf16_to_float(input[i])))
            return -3;
    for (size_t i = 0; i < count; ++i)
        output[i] = bf16_to_float(input[i]);
    return 0;
}
