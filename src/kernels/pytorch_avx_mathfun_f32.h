#ifndef CK_PYTORCH_AVX_MATHFUN_F32_H
#define CK_PYTORCH_AVX_MATHFUN_F32_H

/*
 * AVX log/sincos subset adapted from PyTorch's
 * aten/src/ATen/native/cpu/avx_mathfun.h, itself based on sse_mathfun.h.
 *
 * Copyright (C) 2012 Giovanni Garberoglio, LISC/FBK and University of Trento.
 * Provided 'as-is', without warranty. Permission is granted to use, alter,
 * and redistribute this software for any purpose provided its origin is not
 * misrepresented, altered versions are marked, and this notice is retained.
 *
 * CKE changes: prefix every identifier, retain only the FP32 AVX2 log and
 * combined sine/cosine routines needed by the pinned PyTorch CPU randn
 * contract. Added a portable single-lane evaluation for the bounded
 * Box-Muller inputs, sharing coefficients with the intrinsic path.
 */

#include <math.h>

#if defined(__GNUC__)
#define CK_PT_ALIGN32 __attribute__((aligned(32)))
#else
#define CK_PT_ALIGN32
#endif

#define CK_PT_PS256_CONST(name, value) \
    static const CK_PT_ALIGN32 float ck_pt_ps256_##name[8] = { \
        value, value, value, value, value, value, value, value }
#define CK_PT_PI256_CONST(name, value) \
    static const CK_PT_ALIGN32 int ck_pt_pi256_##name[8] = { \
        value, value, value, value, value, value, value, value }

CK_PT_PS256_CONST(one, 1.0f);
CK_PT_PS256_CONST(half, 0.5f);
CK_PT_PI256_CONST(min_norm_pos, 0x00800000);
CK_PT_PI256_CONST(inv_mant_mask, ~0x7f800000);
CK_PT_PI256_CONST(sign_mask, (int)0x80000000);
CK_PT_PI256_CONST(inv_sign_mask, ~((int)0x80000000));
CK_PT_PI256_CONST(i0, 0);
CK_PT_PI256_CONST(i1, 1);
CK_PT_PI256_CONST(inv1, ~1);
CK_PT_PI256_CONST(i2, 2);
CK_PT_PI256_CONST(i4, 4);
CK_PT_PI256_CONST(i127, 0x7f);
CK_PT_PS256_CONST(sqrt_half, 0.707106781186547524f);
CK_PT_PS256_CONST(log_p0, 7.0376836292E-2f);
CK_PT_PS256_CONST(log_p1, -1.1514610310E-1f);
CK_PT_PS256_CONST(log_p2, 1.1676998740E-1f);
CK_PT_PS256_CONST(log_p3, -1.2420140846E-1f);
CK_PT_PS256_CONST(log_p4, 1.424932E-1f);
CK_PT_PS256_CONST(log_p5, -1.6668057665E-1f);
CK_PT_PS256_CONST(log_p6, 2.0000714765E-1f);
CK_PT_PS256_CONST(log_p7, -2.4999993993E-1f);
CK_PT_PS256_CONST(log_p8, 3.3333331174E-1f);
CK_PT_PS256_CONST(log_q1, -2.12194440e-4f);
CK_PT_PS256_CONST(log_q2, 0.693359375f);
CK_PT_PS256_CONST(minus_dp1, -0.78515625f);
CK_PT_PS256_CONST(minus_dp2, -2.4187564849853515625e-4f);
CK_PT_PS256_CONST(minus_dp3, -3.77489497744594108e-8f);
CK_PT_PS256_CONST(sin_p0, -1.9515295891E-4f);
CK_PT_PS256_CONST(sin_p1, 8.3321608736E-3f);
CK_PT_PS256_CONST(sin_p2, -1.6666654611E-1f);
CK_PT_PS256_CONST(cos_p0, 2.443315711809948E-005f);
CK_PT_PS256_CONST(cos_p1, -1.388731625493765E-003f);
CK_PT_PS256_CONST(cos_p2, 4.166664568298827E-002f);
CK_PT_PS256_CONST(four_over_pi, 1.27323954473516f);

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
static inline __m256 ck_pt_load_ps(const float values[8]) {
    return _mm256_load_ps(values);
}

static inline __m256i ck_pt_load_si(const int values[8]) {
    return _mm256_load_si256((const __m256i *)(const void *)values);
}

static inline __m256 ck_pytorch_log256_ps(__m256 x) {
    __m256i exponent;
    const __m256 one = ck_pt_load_ps(ck_pt_ps256_one);
    const __m256 invalid = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OS);
    x = _mm256_max_ps(x, _mm256_castsi256_ps(
        ck_pt_load_si(ck_pt_pi256_min_norm_pos)));
    exponent = _mm256_srli_epi32(_mm256_castps_si256(x), 23);
    x = _mm256_and_ps(x, _mm256_castsi256_ps(
        ck_pt_load_si(ck_pt_pi256_inv_mant_mask)));
    x = _mm256_or_ps(x, ck_pt_load_ps(ck_pt_ps256_half));
    exponent = _mm256_sub_epi32(exponent, ck_pt_load_si(ck_pt_pi256_i127));
    __m256 e = _mm256_add_ps(_mm256_cvtepi32_ps(exponent), one);
    const __m256 mask = _mm256_cmp_ps(
        x, ck_pt_load_ps(ck_pt_ps256_sqrt_half), _CMP_LT_OS);
    const __m256 masked_x = _mm256_and_ps(x, mask);
    x = _mm256_sub_ps(x, one);
    e = _mm256_sub_ps(e, _mm256_and_ps(one, mask));
    x = _mm256_add_ps(x, masked_x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = ck_pt_load_ps(ck_pt_ps256_log_p0);
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p1));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p2));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p3));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p4));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p5));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p6));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p7));
    y = _mm256_add_ps(_mm256_mul_ps(y, x), ck_pt_load_ps(ck_pt_ps256_log_p8));
    y = _mm256_mul_ps(_mm256_mul_ps(y, x), z);
    y = _mm256_add_ps(y, _mm256_mul_ps(
        e, ck_pt_load_ps(ck_pt_ps256_log_q1)));
    y = _mm256_sub_ps(y, _mm256_mul_ps(
        z, ck_pt_load_ps(ck_pt_ps256_half)));
    x = _mm256_add_ps(x, y);
    x = _mm256_add_ps(x, _mm256_mul_ps(
        e, ck_pt_load_ps(ck_pt_ps256_log_q2)));
    return _mm256_or_ps(x, invalid);
}

static inline void ck_pytorch_sincos256_ps(
    __m256 x, __m256 *sine, __m256 *cosine)
{
    __m256 sign_sine = x;
    x = _mm256_and_ps(x, _mm256_castsi256_ps(
        ck_pt_load_si(ck_pt_pi256_inv_sign_mask)));
    sign_sine = _mm256_and_ps(sign_sine, _mm256_castsi256_ps(
        ck_pt_load_si(ck_pt_pi256_sign_mask)));
    __m256 y = _mm256_mul_ps(x, ck_pt_load_ps(ck_pt_ps256_four_over_pi));
    __m256i quadrant = _mm256_cvttps_epi32(y);
    quadrant = _mm256_add_epi32(quadrant, ck_pt_load_si(ck_pt_pi256_i1));
    quadrant = _mm256_and_si256(quadrant, ck_pt_load_si(ck_pt_pi256_inv1));
    y = _mm256_cvtepi32_ps(quadrant);
    const __m256i original_quadrant = quadrant;
    __m256i swap = _mm256_and_si256(quadrant, ck_pt_load_si(ck_pt_pi256_i4));
    swap = _mm256_slli_epi32(swap, 29);
    quadrant = _mm256_and_si256(quadrant, ck_pt_load_si(ck_pt_pi256_i2));
    quadrant = _mm256_cmpeq_epi32(quadrant, ck_pt_load_si(ck_pt_pi256_i0));
    const __m256 poly_mask = _mm256_castsi256_ps(quadrant);
    sign_sine = _mm256_xor_ps(sign_sine, _mm256_castsi256_ps(swap));
    x = _mm256_add_ps(x, _mm256_mul_ps(
        y, ck_pt_load_ps(ck_pt_ps256_minus_dp1)));
    x = _mm256_add_ps(x, _mm256_mul_ps(
        y, ck_pt_load_ps(ck_pt_ps256_minus_dp2)));
    x = _mm256_add_ps(x, _mm256_mul_ps(
        y, ck_pt_load_ps(ck_pt_ps256_minus_dp3)));
    __m256i cosine_sign_bits = _mm256_sub_epi32(
        original_quadrant, ck_pt_load_si(ck_pt_pi256_i2));
    cosine_sign_bits = _mm256_andnot_si256(
        cosine_sign_bits, ck_pt_load_si(ck_pt_pi256_i4));
    cosine_sign_bits = _mm256_slli_epi32(cosine_sign_bits, 29);
    const __m256 cosine_sign = _mm256_castsi256_ps(cosine_sign_bits);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 cosine_poly = ck_pt_load_ps(ck_pt_ps256_cos_p0);
    cosine_poly = _mm256_add_ps(
        _mm256_mul_ps(cosine_poly, z), ck_pt_load_ps(ck_pt_ps256_cos_p1));
    cosine_poly = _mm256_add_ps(
        _mm256_mul_ps(cosine_poly, z), ck_pt_load_ps(ck_pt_ps256_cos_p2));
    cosine_poly = _mm256_mul_ps(_mm256_mul_ps(cosine_poly, z), z);
    cosine_poly = _mm256_sub_ps(cosine_poly, _mm256_mul_ps(
        z, ck_pt_load_ps(ck_pt_ps256_half)));
    cosine_poly = _mm256_add_ps(cosine_poly, ck_pt_load_ps(ck_pt_ps256_one));
    __m256 sine_poly = ck_pt_load_ps(ck_pt_ps256_sin_p0);
    sine_poly = _mm256_add_ps(
        _mm256_mul_ps(sine_poly, z), ck_pt_load_ps(ck_pt_ps256_sin_p1));
    sine_poly = _mm256_add_ps(
        _mm256_mul_ps(sine_poly, z), ck_pt_load_ps(ck_pt_ps256_sin_p2));
    sine_poly = _mm256_add_ps(_mm256_mul_ps(
        _mm256_mul_ps(sine_poly, z), x), x);
    const __m256 masked_sine = _mm256_and_ps(poly_mask, sine_poly);
    const __m256 masked_cosine = _mm256_andnot_ps(poly_mask, cosine_poly);
    sine_poly = _mm256_sub_ps(sine_poly, masked_sine);
    cosine_poly = _mm256_sub_ps(cosine_poly, masked_cosine);
    const __m256 sine_value = _mm256_add_ps(masked_sine, masked_cosine);
    const __m256 cosine_value = _mm256_add_ps(cosine_poly, sine_poly);
    *sine = _mm256_xor_ps(sine_value, sign_sine);
    *cosine = _mm256_xor_ps(cosine_value, cosine_sign);
}

#else
/* Uniform inputs guarantee 2^-24 <= u <= 1 and 0 <= angle < 2*pi.
 * The pinned CPU vector transform contracts polynomial multiply-adds. */
#define COEFF(name) ck_pt_ps256_##name[0]
static inline float ck_pt_normal_log(float u) {
    int exponent;
    float m = frexpf(u, &exponent);
    float x = m - 1.0f;
    if (m < COEFF(sqrt_half)) {
        --exponent;
        x += m;
    }
    float z = x * x;
    float p = COEFF(log_p0);
    p = fmaf(p, x, COEFF(log_p1));
    p = fmaf(p, x, COEFF(log_p2));
    p = fmaf(p, x, COEFF(log_p3));
    p = fmaf(p, x, COEFF(log_p4));
    p = fmaf(p, x, COEFF(log_p5));
    p = fmaf(p, x, COEFF(log_p6));
    p = fmaf(p, x, COEFF(log_p7));
    p = fmaf(p, x, COEFF(log_p8));
    float y = fmaf(p * x, z, (float)exponent * COEFF(log_q1));
    return fmaf((float)exponent, COEFF(log_q2), x + (y - z * 0.5f));
}

static inline void ck_pt_normal_sincos(float x, float *sine, float *cosine) {
    const int q = ((int)(x * COEFF(four_over_pi)) + 1) & ~1;
    x = fmaf(q, COEFF(minus_dp1), x);
    x = fmaf(q, COEFF(minus_dp2), x);
    x = fmaf(q, COEFF(minus_dp3), x);
    const float z = x * x;
    float c = fmaf(COEFF(cos_p0), z, COEFF(cos_p1));
    c = fmaf(c, z, COEFF(cos_p2));
    c = fmaf(c * z, z, -0.5f * z) + 1.0f;
    float s = fmaf(COEFF(sin_p0), z, COEFF(sin_p1));
    s = fmaf(s, z, COEFF(sin_p2));
    s = fmaf(s * z, x, x);
    *sine = (q & 4 ? -1.0f : 1.0f) * (q & 2 ? c : s);
    *cosine = ((q + 2) & 4 ? -1.0f : 1.0f) * (q & 2 ? s : c);
}
#undef COEFF
#endif

#undef CK_PT_PS256_CONST
#undef CK_PT_PI256_CONST
#undef CK_PT_ALIGN32


#endif /* CK_PYTORCH_AVX_MATHFUN_F32_H */
