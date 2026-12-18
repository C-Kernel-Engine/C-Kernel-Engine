#ifndef CK_CHECKED_SOFTMAX_FP32_H
#define CK_CHECKED_SOFTMAX_FP32_H
#include <math.h>

/* Range reduction for max-subtracted scores. The split ln(2) and FP32
 * rounding points keep scalar evaluation consistent with vector softmax.
 * Use the system implementation for the underflow region. */
static inline float ck_softmax_exp_fp32(float x)
{
    if (x < -87.0f) return expf(x);
    float power = nearbyintf(x * 1.4426950408889634f);
    float r = fmaf(power, -0.693145751953125f, x);
    r = fmaf(power, -1.428606765330187e-6f, r);
    float p = 0.00019852761761285365f;
    p = fmaf(p, r, 0.0013930435525253415f);
    p = fmaf(p, r, 0.008333360776305199f);
    p = fmaf(p, r, 0.041666485369205475f);
    p = fmaf(p, r, 0.1666666716337204f);
    p = fmaf(p, r, 0.5f);
    return ldexpf(fmaf(r*r, p, r) + 1.0f, (int)power);
}
#endif
