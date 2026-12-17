#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include "bf16_utils.h"
#include <string.h>

/* E4M3FN has a finite exponent-15 range except for mantissa 7. */
static float ck_e4m3fn(unsigned byte)
{
    const unsigned magnitude = byte & 127u, e = magnitude >> 3, m = magnitude & 7;
    if (magnitude == 127) return NAN;
    const float value = e ? ldexpf((float)(8 + m), (int)e - 10) : (float)m / 512;
    return byte & 128 ? -value : value;
}

/* Finite saturating conversion with ties to even, including subnormals. */
static float ck_e4m3_activation(float x, float scale)
{
    const float value = fminf(fabsf(x / scale), 448.f);
    int exponent;
    frexpf(value, &exponent);
    const float step = ldexpf(1.f, exponent < -5 ? -9 : exponent - 4);
    const float units = value / step;
    const unsigned lower = (unsigned)units;
    const float frac = units - lower;
    const unsigned rounded = lower + (frac > .5f || (frac == .5f && (lower & 1)));
    return copysignf(rounded * step * scale, x);
}

struct modelopt_job {
    const float *x;
    const unsigned char *bytes;
    float *work;
    size_t width, channels, stride;
    float scale;
    int fp4;
};

static void ck_modelopt_rows(size_t begin, size_t end, void *opaque)
{
    static const float e2m1[16] = {0,.5,1,1.5,2,3,4,6,-0.f,-.5,-1,-1.5,-2,-3,-4,-6};
    const struct modelopt_job *p = opaque;
    for (size_t j = begin; j < end; ++j) {
        const float *x = p->x + j / p->channels * p->width;
        const unsigned char *w = p->bytes + j % p->channels * p->stride;
        double sum = 0;
        if (p->fp4) {
            const unsigned char *scales = w + p->width / 2;
            for (size_t k = 0; k < p->width; k += 16) {
                const float scale = ck_e4m3fn(scales[k / 16]) * p->scale;
                if (scale < 0) { sum = NAN; break; }
                for (size_t t = k; t < k + 16; t += 2) {
                    const unsigned pair = w[t / 2];
                    sum += (double)x[t] * (scale * e2m1[pair & 15]);
                    sum += (double)x[t + 1] * (scale * e2m1[pair >> 4]);
                }
            }
        } else {
            for (size_t k = 0; k < p->width; ++k)
                sum += (double)x[k] * (p->scale * ck_e4m3fn(w[k]));
        }
        p->work[j] = (float)sum;
    }
}

static int ck_modelopt_linear(const float *input, size_t input_elements, const void *weight,
    size_t weight_bytes, const float *scale, float *output, size_t output_elements,
    size_t rows, size_t width, size_t channels, float *work, size_t work_elements, int fp4)
{
    size_t in, out, bytes;
    const size_t stride = fp4 ? width / 16 * 9 : width;
    if ((fp4 && width % 16) || !ck_checked_span(rows, width, width, &in) ||
        !ck_checked_span(rows, channels, channels, &out) ||
        !ck_checked_span(channels, stride, stride, &bytes) || bytes != weight_bytes ||
        in > input_elements || out > output_elements || out > work_elements ||
        in > work_elements - out) return -2;
    const size_t scratch = in + out, scales = fp4 ? 1 : 2;
    const uintptr_t w = (uintptr_t)weight, s = (uintptr_t)work, y = (uintptr_t)output;
    if (!weight || w > UINTPTR_MAX - bytes || !ck_checked_region(scale, scales) ||
        !ck_checked_region(input, in) || !ck_checked_region(output, out) ||
        !ck_checked_region(work, scratch) || ck_checked_overlap(output, out, input, in) ||
        ck_checked_overlap(work, scratch, input, in) || ck_checked_overlap(work, scratch, output, out) ||
        ck_checked_overlap(work, scratch, scale, scales) || ck_checked_overlap(output, out, scale, scales) ||
        (y < w + bytes && w < y + out * sizeof(float)) ||
        (s < w + bytes && w < s + scratch * sizeof(float))) return -1;
    if (!isfinite(*scale) || *scale <= 0 || !ck_checked_finite_bulk(input, in)) return -3;
    if (!fp4 && (!isfinite(scale[1]) || scale[1] <= 0)) return -3;
    float *rounded = work + out;
    for (size_t i = 0; i < in; ++i)
        rounded[i] = fp4 ? bf16_to_float(float_to_bf16(input[i])) : ck_e4m3_activation(input[i], scale[1]);
    struct modelopt_job job = {rounded, weight, work, width, channels, stride, *scale, fp4};
    ck_checked_parallel_for(out, 64, ck_modelopt_rows, &job);
    if (!ck_checked_finite_bulk(work, scratch)) return -3;
    memcpy(output, work, out * sizeof(float));
    return 0;
}

int linear_rows_modelopt_e4m3fn_checked_f32(
    const float *input, size_t input_elements, const void *weight, size_t weight_bytes,
    const float *scale, size_t scale_elements, float *output, size_t output_elements,
    size_t rows, size_t width, size_t channels, float *work, size_t work_elements)
{
    if (scale_elements != 2) return -2;
    return ck_modelopt_linear(input, input_elements, weight, weight_bytes, scale, output,
                              output_elements, rows, width, channels, work, work_elements, 0);
}

int linear_rows_modelopt_nvfp4_checked_f32(
    const float *input, size_t input_elements, const void *weight, size_t weight_bytes,
    const float *scale, size_t scale_elements, float *output, size_t output_elements,
    size_t rows, size_t width, size_t channels, float *work, size_t work_elements)
{
    if (scale_elements != 1) return -2;
    return ck_modelopt_linear(input, input_elements, weight, weight_bytes, scale, output,
                              output_elements, rows, width, channels, work, work_elements, 1);
}
