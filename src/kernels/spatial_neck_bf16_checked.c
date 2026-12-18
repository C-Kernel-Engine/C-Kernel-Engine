#include "bf16_utils.h"

#include <math.h>
#include <string.h>

static int valid(const uint16_t *p, size_t elements)
{
    return p && (uintptr_t)p % sizeof(*p) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)p) / sizeof(*p);
}

static int overlap(const uint16_t *a, size_t na, const uint16_t *b, size_t nb)
{
    return (uintptr_t)a < (uintptr_t)b + nb * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + na * sizeof(*a);
}

int ck_spatial_im2rows_bf16_checked(const uint16_t *input, uint16_t *rows,
    size_t input_elements, size_t row_elements, size_t height, size_t width,
    size_t channels, size_t kernel, size_t stride, size_t pad)
{
    if (!height || height > 128 || !width || width > 128 || !channels || channels > 1024 ||
        !kernel || kernel > 3 || !stride || stride > 2 || pad > 1 ||
        height + 2*pad < kernel || width + 2*pad < kernel)
        return -2;
    const size_t oh = (height + 2*pad - kernel) / stride + 1;
    const size_t ow = (width + 2*pad - kernel) / stride + 1;
    if (input_elements != height * width * channels ||
        row_elements != oh * ow * channels * kernel * kernel)
        return -2;
    if (!valid(input,input_elements) || !valid(rows,row_elements) ||
        overlap(input,input_elements,rows,row_elements))
        return -1;
    if (kernel == 1 && stride == 1 && pad == 0) {
        memcpy(rows,input,input_elements*sizeof(*input));
        return 0;
    }
    for (size_t y = 0; y < oh; ++y)
        for (size_t x = 0; x < ow; ++x)
            for (size_t c = 0; c < channels; ++c)
                for (size_t ky = 0; ky < kernel; ++ky)
                    for (size_t kx = 0; kx < kernel; ++kx) {
                        const size_t iy = y*stride+ky-pad, ix = x*stride+kx-pad;
                        *rows++ = iy < height && ix < width ? input[(iy*width+ix)*channels+c] : 0;
                    }
    return 0;
}

static float round_bf16(float v)
{
    return bf16_to_float(float_to_bf16(v));
}

int ck_layernorm_rows_step_bf16_checked(const uint16_t *input, const uint16_t *gamma,
    const uint16_t *beta, uint16_t *output, uint16_t *stage,
    size_t rows, size_t channels, size_t elements, float epsilon)
{
    if (!rows || rows > 128 * 128 || !channels || channels > 1024 ||
        elements != rows*channels || !isfinite(epsilon) || epsilon <= 0.0f)
        return -2;
    const uint16_t *read[] = {input,gamma,beta};
    const size_t size[] = {elements,channels,channels};
    if (!valid(output,elements) || !valid(stage,elements) || overlap(output,elements,stage,elements))
        return -1;
    for (size_t i = 0; i < 3; ++i)
        if (!valid(read[i],size[i]) || overlap(read[i],size[i],output,elements) ||
            overlap(read[i],size[i],stage,elements))
            return -1;

    // The source uses separate BF16 tensor operations rather than fused LayerNorm.
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t *src = input+r*channels;
        uint16_t *dst = stage+r*channels;
        double sum = 0.0;
        for (size_t c = 0; c < channels; ++c)
            sum += bf16_to_float(src[c]);
        const float mean = round_bf16((float)(sum / channels));
        if (!isfinite(mean)) return -3;
        sum = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            dst[c] = float_to_bf16(bf16_to_float(src[c])-mean);
            const float centered = bf16_to_float(dst[c]);
            sum += round_bf16(centered*centered);
        }
        const float variance = round_bf16((float)(sum / channels));
        const float denom = round_bf16(sqrtf(round_bf16(variance + epsilon)));
        if (!isfinite(denom) || denom <= 0.0f) return -3;
        for (size_t c = 0; c < channels; ++c) {
            const float normalized = round_bf16(bf16_to_float(dst[c]) / denom);
            const float scaled = round_bf16(normalized * bf16_to_float(gamma[c]));
            dst[c] = float_to_bf16(scaled+bf16_to_float(beta[c]));
            if (!isfinite(bf16_to_float(dst[c]))) return -3;
        }
    }
    memcpy(output,stage,elements*sizeof(*output));
    return 0;
}
