/* Reuse the checked BF16 inference kernels on FP32 master edges. Every
 * conversion uses RNE in forward and a straight-through derivative in reverse.
 * The FP32 output buffer doubles as staging until the checked call succeeds. */
#include "ckernel_engine.h"
#include "bf16_utils.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

int ck_silu_bf16_checked(const uint16_t *, uint16_t *, uint16_t *, size_t);
int ck_relu2_bf16_checked(const uint16_t *, uint16_t *, float *, size_t);
int ck_add_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, uint16_t *, size_t);
int ck_mul_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, uint16_t *, size_t);
int ck_sigmoid_mul_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, float *, size_t);
int ck_swiglu_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, float *, size_t);
int ck_geglu_tanh_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, float *, size_t);

enum unary_op { SQUARED_RELU = 1, SILU };
enum binary_op { ADD = 1, MUL, SIGMOID_MUL, SWIGLU, GEGLU_TANH };

static int valid_buffers(size_t n, const void **buffers, const size_t *widths,
                         size_t count, size_t reads)
{
    if (!n || n > SIZE_MAX / 4) return 0;
    for (size_t i = 0; i < count; ++i) {
        uintptr_t p = (uintptr_t)buffers[i];
        if (!p || p % widths[i] || p > UINTPTR_MAX - widths[i]*n) return 0;
        if (i < reads) continue;
        for (size_t j = 0; j < i; ++j) {
            uintptr_t q = (uintptr_t)buffers[j];
            if (p < q + widths[j]*n && q < p + widths[i]*n) return 0;
        }
    }
    return 1;
}

static int valid_number(float x)
{
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static int save(const float *src, uint16_t *dst, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        if (!valid_number(src[i])) return -2;
        dst[i] = float_to_bf16(src[i]);
        if (!valid_number(bf16_to_float(dst[i]))) return -2;
    }
    return 0;
}

int ck_unary_bf16_train_forward(const float *input, float *output, uint16_t *saved_input,
                                uint16_t *packed, uint16_t *stage, size_t n, int kind)
{
    const void *p[] = {input, output, saved_input, packed, stage};
    const size_t sizes[] = {4, 4, 2, 2, 2};
    if (!valid_buffers(n, p, sizes, 5, 1) || kind < SQUARED_RELU || kind > SILU) return -1;
    if (save(input, saved_input, n)) return -2;
    int rc = kind == SILU ? ck_silu_bf16_checked(saved_input, packed, stage, n)
                          : ck_relu2_bf16_checked(saved_input, packed, output, n);
    if (rc) return rc;
    for (size_t i = 0; i < n; ++i) output[i] = bf16_to_float(packed[i]);
    return 0;
}

static float sigmoid(float x)
{
    float e = expf(-fabsf(x));
    return x < 0 ? e/(1+e) : 1/(1+e);
}

int ck_unary_bf16_train_backward(const uint16_t *saved_input, const float *d_output,
                                 float *d_input, size_t n, int kind)
{
    const void *p[] = {saved_input, d_output, d_input};
    const size_t sizes[] = {2, 4, 4};
    if (!valid_buffers(n, p, sizes, 3, 2) || kind < SQUARED_RELU || kind > SILU) return -1;
    for (size_t i = 0; i < n; ++i) {
        float x = bf16_to_float(saved_input[i]);
        if (!valid_number(x) || !valid_number(d_output[i])) return -2;
        float derivative = x > 0 ? 2*x : 0;
        if (kind == SILU) {
            float s = sigmoid(x);
            derivative = s + x*s*(1-s);
        }
        d_input[i] = d_output[i] * derivative;
        if (!valid_number(d_input[i])) return -2;
    }
    return 0;
}

int ck_binary_bf16_train_forward(const float *left, const float *right, float *output,
                                 uint16_t *saved_left, uint16_t *saved_right,
                                 uint16_t *packed, uint16_t *stage, size_t n, int kind)
{
    const void *p[] = {left, right, output, saved_left, saved_right, packed, stage};
    const size_t sizes[] = {4, 4, 4, 2, 2, 2, 2};
    if (!valid_buffers(n, p, sizes, 7, 2) || kind < ADD || kind > GEGLU_TANH) return -1;
    if (save(left, saved_left, n) || save(right, saved_right, n)) return -2;
    int rc;
    switch (kind) {
        case ADD: rc = ck_add_bf16_checked(saved_left, saved_right, packed, stage, n); break;
        case MUL: rc = ck_mul_bf16_checked(saved_left, saved_right, packed, stage, n); break;
        case SIGMOID_MUL: rc = ck_sigmoid_mul_bf16_checked(saved_left, saved_right, packed, output, n); break;
        case SWIGLU: rc = ck_swiglu_bf16_checked(saved_left, saved_right, packed, output, n); break;
        default: rc = ck_geglu_tanh_bf16_checked(saved_left, saved_right, packed, output, n);
    }
    if (rc) return rc;
    for (size_t i = 0; i < n; ++i) output[i] = bf16_to_float(packed[i]);
    return 0;
}

int ck_binary_bf16_train_backward(const uint16_t *saved_left, const uint16_t *saved_right,
                                  const float *d_output, float *d_left, float *d_right,
                                  size_t n, int kind)
{
    const void *p[] = {saved_left, saved_right, d_output, d_left, d_right};
    const size_t sizes[] = {2, 2, 4, 4, 4};
    if (!valid_buffers(n, p, sizes, 5, 3) || kind < ADD || kind > GEGLU_TANH) return -1;
    for (size_t i = 0; i < n; ++i) {
        float x = bf16_to_float(saved_left[i]), b = bf16_to_float(saved_right[i]);
        if (!valid_number(x) || !valid_number(b) || !valid_number(d_output[i])) return -2;
        float gate = x, derivative = 1;
        if (kind == GEGLU_TANH) {
            gelu_pytorch_tanh_bf16_storage(&gate, 1);
            const double a = 0.7978845608028654, k = 0.044715;
            double t = tanh(a*x*(1+k*x*x));
            derivative = (float)(.5*(1+t+x*(1-t*t)*a*(1+3*k*x*x)));
        } else if (kind == SIGMOID_MUL || kind == SWIGLU) {
            float s = sigmoid(x);
            derivative = kind == SWIGLU ? s + x*s*(1-s) : s*(1-s);
            gate = (kind == SWIGLU ? x : 1.f) / (1.f + expf(-x));
            gate = bf16_to_float(float_to_bf16(gate));
        }
        d_left[i] = kind == ADD ? d_output[i] : d_output[i] * b * derivative;
        d_right[i] = kind == ADD ? d_output[i] : d_output[i] * gate;
        if (!valid_number(d_left[i]) || !valid_number(d_right[i])) return -2;
    }
    return 0;
}
