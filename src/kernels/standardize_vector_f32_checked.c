#include <math.h>
#include <stddef.h>
#include <stdint.h>

static int valid_span(const float *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(float) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(float);
}

static float standardize(float input, float mean, float scale)
{
    const volatile float centered = input - mean;
    return centered / scale;
}

int ck_standardize_vector_f32_checked(const float *input, const float *mean,
                                      const float *scale, float *out, size_t elements)
{
    if (!elements || !valid_span(input, elements) || !valid_span(mean, elements) ||
        !valid_span(scale, elements) || !valid_span(out, elements))
        return -2;
    const uintptr_t dst = (uintptr_t)out;
    const size_t bytes = elements * sizeof(float);
    const float *sources[] = {input, mean, scale};
    for (size_t i = 0; i < 3; ++i) {
        const uintptr_t src = (uintptr_t)sources[i];
        if (dst < src + bytes && src < dst + bytes)
            return -2;
    }
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(input[i]) || !isfinite(mean[i]) || !isfinite(scale[i]) || scale[i] <= 0.0f ||
            !isfinite(standardize(input[i], mean[i], scale[i])))
            return -3;
    for (size_t i = 0; i < elements; ++i)
        out[i] = standardize(input[i], mean[i], scale[i]);
    return 0;
}
