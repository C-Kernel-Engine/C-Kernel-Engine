#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int valid_span(const float *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(float) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(float);
}

/* Copy each row's selected prefix, filling remaining output columns with zero. */
int ck_row_prefix_f32_checked(const float *input, float *output, size_t input_elements,
                              size_t output_elements, size_t rows, size_t input_width,
                              size_t output_width, size_t prefix_width)
{
    if (!rows || !prefix_width || prefix_width > input_width || prefix_width > output_width ||
        rows > SIZE_MAX / input_width || rows > SIZE_MAX / output_width ||
        input_elements != rows * input_width || output_elements != rows * output_width ||
        !valid_span(input, input_elements) || !valid_span(output, output_elements))
        return -2;
    const uintptr_t src = (uintptr_t)input, dst = (uintptr_t)output;
    if (src < dst + output_elements * sizeof(float) && dst < src + input_elements * sizeof(float))
        return -2;
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < prefix_width; ++c)
            if (!isfinite(input[r * input_width + c]))
                return -3;
    for (size_t r = 0; r < rows; ++r) {
        float *out = output + r * output_width;
        memcpy(out, input + r * input_width, prefix_width * sizeof(float));
        memset(out + prefix_width, 0, (output_width - prefix_width) * sizeof(float));
    }
    return 0;
}
