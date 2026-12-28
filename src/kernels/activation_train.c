/* Checked pointwise training on contiguous inputs. Mixed mode saves the
 * rounded operand and applies the straight-through derivative of rounding.
 * Outputs and activation gradients remain FP32. */
#include "bf16_utils.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

enum activation { RELU2 = 1, SILU, TANH_ACT, GELU_TANH, GELU_ERF };

static int finite_value(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static float evaluate(double x, int kind, const float *dy) {
    double y, derivative;
    switch (kind) {
        case RELU2:
            y = x > 0 ? x*x : 0;
            derivative = x > 0 ? 2*x : 0;
            break;
        case SILU: {
            double e = exp(-fabs(x));
            double s = x < 0 ? e / (1+e) : 1 / (1+e);
            y = x*s;
            derivative = s + y*(1-s);
            break;
        }
        case TANH_ACT:
            y = tanh(x);
            derivative = 1-y*y;
            break;
        case GELU_TANH: {
            const double a = 0.7978845608028654, b = 0.044715;
            double t = tanh(a*x*(1+b*x*x));
            y = .5*x*(1+t);
            derivative = .5*(1+t+x*(1-t*t)*a*(1+3*b*x*x));
            break;
        }
        default: {
            double cdf = .5*erfc(-x*0.7071067811865475);
            y = x*cdf;
            derivative = cdf+x*exp(-.5*x*x)*0.3989422804014327;
        }
    }
    return (float)(dy ? *dy * derivative : y);
}

static int compute(const float *x, const uint16_t *saved, const float *dy,
                   float *out, uint16_t *save, size_t n, int kind) {
    if (!n || n > SIZE_MAX/4 || kind < RELU2 || kind > GELU_ERF) return -1;
    const void *ptrs[] = {x, saved, dy, out, save};
    const size_t widths[] = {4, 2, 4, 4, 2};
    for (int i = 0; i < 5; ++i) {
        if (!ptrs[i]) continue;
        uintptr_t p = (uintptr_t)ptrs[i];
        if (p % widths[i] || p > UINTPTR_MAX - n*widths[i]) return -1;
        if (i < 3) continue;
        for (int j = 0; j < i; ++j) {
            uintptr_t q = (uintptr_t)ptrs[j];
            if (q && p < q+n*widths[j] && q < p+n*widths[i]) return -1;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        float operand = saved ? bf16_to_float(saved[i]) : x[i];
        if (!finite_value(operand) || (dy && !finite_value(dy[i]))) return -2;
        if (save) {
            save[i] = float_to_bf16(operand);
            operand = bf16_to_float(save[i]);
            if (!finite_value(operand)) return -2;
        }
        float y = evaluate(operand, kind, dy ? dy+i : NULL);
        if (!finite_value(y)) return -2;
        out[i] = y;
    }
    return 0;
}

int ck_activation_train_f32_forward(const float *input, float *output, size_t n, int kind) {
    if (!input || !output) return -1;
    return compute(input, NULL, NULL, output, NULL, n, kind);
}

int ck_activation_train_f32_backward(const float *input, const float *d_output,
                                      float *d_input, size_t n, int kind) {
    if (!input || !d_output || !d_input) return -1;
    return compute(input, NULL, d_output, d_input, NULL, n, kind);
}

int ck_activation_train_bf16_forward(const float *input, float *output, uint16_t *saved_input,
                                      size_t n, int kind) {
    if (!input || !output || !saved_input) return -1;
    return compute(input, NULL, NULL, output, saved_input, n, kind);
}

int ck_activation_train_bf16_backward(const uint16_t *saved_input, const float *d_output,
                                       float *d_input, size_t n, int kind) {
    if (!saved_input || !d_output || !d_input) return -1;
    return compute(NULL, saved_input, d_output, d_input, NULL, n, kind);
}
