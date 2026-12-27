#ifndef CK_MX_CACHE_ROUNDING_H
#define CK_MX_CACHE_ROUNDING_H
#include "bf16_utils.h"
#include <math.h>

/* Reference precision simulation: values remain addressable as floats.
 * Power-of-two block scales, nearest-even, finite E4M3 or E2M1. */
static float mx_bf16(float x) { return bf16_to_float(float_to_bf16(x)); }

static float mx_nearest(float x, int mantissa, int min_exp, float limit)
{
    float a = fminf(fabsf(x),limit);
    if (a == 0) return x;
    int exponent = ilogbf(a);
    int shift = (exponent < min_exp ? min_exp : exponent) - mantissa;
    float scaled = ldexpf(a,-shift);
    int base = (int)scaled;
    float fraction = scaled-base;
    if (fraction > 0.5f || (fraction == 0.5f && (base & 1))) ++base;
    return copysignf(ldexpf((float)base,shift),x);
}

static int mx_round_blocks(float *x, size_t n, int fp4)
{
    const size_t group = fp4 ? 32 : 64;
    const float limit = fp4 ? 6.0f : 448.0f;
    if (n % group) return -1;
    for (size_t i = 0; i < n; i += group) {
        float peak = fp4 ? 6.0f*0x1p-126f : 1e-4f;
        for (size_t j = i; j < i+group; ++j) {
            if (!isfinite(x[j])) return -1;
            peak = fmaxf(peak,fabsf(x[j]));
        }
        int exponent;
        float fraction = frexpf(peak*(1.0f/limit), &exponent);
        float scale = ldexpf(1.0f,exponent-(fraction == 0.5f));
        for (size_t j = i; j < i+group; ++j) {
            float value = mx_nearest(x[j]/scale,fp4 ? 1 : 3,fp4 ? 0 : -6,limit);
            x[j] = mx_bf16(value*scale);
            if (!isfinite(x[j])) return -1;
        }
    }
    return 0;
}

static int mx_kv(float *x, size_t dim, size_t rotary)
{
    for (size_t j = 0; j < dim; ++j) x[j] = mx_bf16(x[j]);
    return mx_round_blocks(x,dim-rotary,0);
}

static int mx_index(float *x, size_t dim)
{
    /* Orthogonal Walsh-Hadamard transform on both sides of the index dot. */
    if (!dim || (dim & (dim-1))) return -1;
    for (size_t j = 0; j < dim; ++j) x[j] = mx_bf16(x[j]);
    for (size_t step = 1; step < dim; step *= 2) {
        for (size_t i = 0; i < dim; i += 2*step) {
            for (size_t j = i; j < i+step; ++j) {
                float a = x[j], b = x[j+step];
                x[j] = a+b;
                x[j+step] = a-b;
            }
        }
    }
    float scale = 1.0f/sqrtf((float)dim);
    for (size_t j = 0; j < dim; ++j) x[j] = mx_bf16(x[j]*scale);
    return mx_round_blocks(x,dim,1);
}
#endif
