/* Expand one BF16 matrix into planner-owned scratch, then use the same
 * accumulation and finite-result checks as the FP32 checked projection. */
#include "ckernel_linear_checked.h"
#include <stdint.h>
#include <limits.h>
#include <string.h>

static int valid_region(const float *p, size_t count)
{
    return p && (uintptr_t)p % _Alignof(float) == 0 &&
        count <= (UINTPTR_MAX - (uintptr_t)p) / sizeof(float);
}

static int intersects(const float *a, size_t an, const float *b, size_t bn)
{
    return (uintptr_t)a < (uintptr_t)b + bn*sizeof(float) &&
           (uintptr_t)b < (uintptr_t)a + an*sizeof(float);
}

int ck_linear_rows_bf16_weight_checked(
    const float *x, size_t xn, const uint16_t *w, size_t wn,
    const float *bias, size_t bn, float *out, size_t on,
    float *stage, size_t sn, size_t m, size_t k, size_t n)
{
    if (!m || !k || !n || m > INT_MAX || k > INT_MAX || n > INT_MAX ||
        m > xn/k || n > wn/k || n > bn || m > on/n || n > sn/k ||
        m > (sn - n*k)/n || !w || (uintptr_t)w % _Alignof(uint16_t) ||
        wn > (UINTPTR_MAX - (uintptr_t)w)/sizeof(uint16_t) ||
        !valid_region(x,xn) || !valid_region(bias,bn) ||
        !valid_region(out,on) || !valid_region(stage,sn)) return -2;
    uintptr_t lo = (uintptr_t)w, hi = lo + wn*sizeof(uint16_t);
    if (intersects(stage,sn,x,xn) || intersects(stage,sn,bias,bn) ||
        intersects(stage,sn,out,on) || intersects(out,on,x,xn) ||
        intersects(out,on,bias,bn) ||
        (lo < (uintptr_t)stage + sn*sizeof(float) && (uintptr_t)stage < hi) ||
        (lo < (uintptr_t)out + on*sizeof(float) && (uintptr_t)out < hi)) return -1;
    for (size_t i = 0; i < n*k; ++i) {
        uint32_t bits = (uint32_t)w[i] << 16;
        memcpy(stage + i, &bits, sizeof(bits));
    }
    float *result = stage + n*k;
    int status = linear_rows_checked_f32(x, xn, k, stage, n*k, k, bias, bn,
                                         result, sn-n*k, n, m, k, n);
    if (status) return status;
    memcpy(out, result, m*n*sizeof(float));
    return 0;
}
