#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include <float.h>
#include <limits.h>
#include <string.h>

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
#include <immintrin.h>
#endif

static inline int nearest_even(float x)
{
    const int base = (int)x;
    const float delta = x - (float)base;
    if (delta > 0.5f || (delta == 0.5f && base % 2 != 0)) return base + 1;
    if (delta < -0.5f || (delta == -0.5f && base % 2 != 0)) return base - 1;
    return base;
}

static inline float centered(float value, int zero)
{
    const float lo = (float)-zero, hi = (float)(255-zero);
    return value < lo ? lo : value > hi ? hi : value;
}

static int overlaps(const void *a, size_t an, const void *b, size_t bn)
{
    return (uintptr_t)a < (uintptr_t)b + bn && (uintptr_t)b < (uintptr_t)a + an;
}

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
static inline __m512i quant16(const float *x, __m512 scale, __m512 lo, __m512 hi, __m512i zp)
{
    const __m512 value = _mm512_div_ps(_mm512_loadu_ps(x), scale);
    const __m512 bounded = _mm512_max_ps(lo, _mm512_min_ps(value, hi));
    return _mm512_add_epi32(zp, _mm512_cvt_roundps_epi32(
        bounded, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

static inline __m512i dot4(__m512i acc, const uint8_t *input, __m512i weights)
{
    int32_t value;
    memcpy(&value, input, 4);
    return _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(value), weights);
}

static inline void store_result(float *out, __m512i sums, __m512 mul, __m512 oscale,
                                __m512 lo, __m512 hi, __m512i stride, __mmask16 valid)
{
    const __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(sums), mul);
    const __m512 bounded = _mm512_max_ps(lo, _mm512_min_ps(f, hi));
    const __m512 q = _mm512_roundscale_ps(bounded, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 clean = _mm512_mask_mov_ps(q, _mm512_cmp_ps_mask(q, zero, _CMP_EQ_OQ), zero);
    _mm512_mask_i32scatter_ps(out, valid, stride, _mm512_mul_ps(clean, oscale), 4);
}
#endif

struct pointwise_work {
    const uint8_t *workspace;
    const uint8_t *weights;
    const int32_t *bias;
    const float *scales;
    float *output;
    size_t channels, outputs, positions;
    float output_scale;
    int output_zero;
};

static void pointwise_range(size_t begin, size_t end, void *data)
{
    const struct pointwise_work *work = data;
    const uint8_t *workspace = work->workspace, *weights = work->weights;
    const int32_t *corrected_bias = work->bias;
    const float *scales = work->scales;
    float *output = work->output;
    const size_t channels = work->channels, outputs = work->outputs, positions = work->positions;
    const float output_scale = work->output_scale;
    const int oz = work->output_zero;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    const __m512i lane = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
#endif
    for (size_t block = begin; block < end; ++block) {
        const uint8_t *panel = weights + block*16*channels;
        const size_t remain = outputs-block*16, lanes = remain < 16 ? remain : 16;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        const __m512i init = _mm512_loadu_si512(corrected_bias+block*16);
        const __m512 mul = _mm512_loadu_ps(scales+block*16);
        const __m512 lo = _mm512_set1_ps((float)-oz), hi = _mm512_set1_ps((float)(255-oz));
        const __m512 oscale = _mm512_set1_ps(output_scale);
        const __m512i stride = _mm512_mullo_epi32(_mm512_set1_epi32((int)positions), lane);
        const __mmask16 valid = (__mmask16)((1u << lanes)-1u);
        size_t p = 0;
        for (; p + 4 <= positions; p += 4) {
            __m512i a = init, b = init, c = init, d = init;
            const uint8_t *x = workspace+p*channels;
            for (size_t k = 0; k < channels; k += 4) {
                const __m512i w = _mm512_loadu_si512(panel + k*16);
                a = dot4(a, x+k, w);
                b = dot4(b, x+k+channels, w);
                c = dot4(c, x+k+2*channels, w);
                d = dot4(d, x+k+3*channels, w);
            }
            float *out = output+block*16*positions+p;
            store_result(out, a, mul, oscale, lo, hi, stride, valid);
            store_result(out+1, b, mul, oscale, lo, hi, stride, valid);
            store_result(out+2, c, mul, oscale, lo, hi, stride, valid);
            store_result(out+3, d, mul, oscale, lo, hi, stride, valid);
        }
        for (; p < positions; ++p) {
            __m512i sum = init;
            for (size_t k = 0; k < channels; k += 4)
                sum = dot4(sum, workspace+p*channels+k, _mm512_loadu_si512(panel+k*16));
            store_result(output+block*16*positions+p, sum, mul, oscale, lo, hi, stride, valid);
        }
#else
        for (size_t p = 0; p < positions; ++p)
            for (size_t lane = 0; lane < lanes; ++lane) {
                const size_t oc = block*16+lane;
                int32_t acc = corrected_bias[oc];
                for (size_t k = 0; k < channels; ++k) {
                    const unsigned byte = panel[(k/4)*64+lane*4+k%4];
                    const int weight = (int)(byte ^ 128u)-128;
                    acc += workspace[p*channels+k]*weight;
                }
                output[oc*positions+p] = (float)nearest_even(centered((float)acc*scales[oc],oz))*output_scale;
            }
#endif
    }
}

/* Weights are [output tile][input/4][16 output lanes][4 adjacent input bytes]. */
int affine_pointwise_u8_i8_f32(
    const float *input, size_t input_elements, const uint8_t *weights, size_t weight_bytes,
    const int32_t *corrected_bias, size_t bias_elements, const float *scales, size_t scale_elements,
    uint8_t *workspace, size_t workspace_bytes, float *output, size_t output_elements,
    size_t channels, size_t outputs, size_t positions, size_t blocks,
    float input_scale, size_t input_zero, float output_scale, size_t output_zero)
{
    if (!channels || channels > 8192 || channels % 4 || !outputs || outputs > 8192 ||
        !positions || positions > (1u<<16) || blocks != (outputs + 15)/16 ||
        input_elements != channels * positions || weight_bytes != blocks * channels * 16 ||
        bias_elements != blocks * 16 || scale_elements != bias_elements ||
        workspace_bytes != input_elements || output_elements != outputs * positions ||
        !isfinite(input_scale) || input_scale <= 0 || !isfinite(output_scale) ||
        output_scale <= 0 || output_scale > FLT_MAX / 255.0f || input_zero > 255 || output_zero > 255 ||
        !weights || !workspace || (uintptr_t)weights > UINTPTR_MAX-weight_bytes ||
        (uintptr_t)workspace > UINTPTR_MAX-workspace_bytes ||
        !ck_checked_region(input,input_elements) || !ck_checked_region(output,output_elements) ||
        !ck_checked_region(scales,scale_elements) ||
        !ck_checked_region((const float *)(const void *)corrected_bias,bias_elements) ||
        !ck_checked_finite(input,input_elements))
        return -1;
    const void *sources[] = {input, weights, corrected_bias, scales};
    const size_t sizes[] = {input_elements*4, weight_bytes, bias_elements*4, scale_elements*4};
    for (size_t i = 0; i < 4; ++i)
        if (overlaps(output,output_elements*4,sources[i],sizes[i]) ||
            overlaps(workspace,workspace_bytes,sources[i],sizes[i]))
            return -1;
    if (overlaps(workspace,workspace_bytes,output,output_elements*4)) return -1;
    const int64_t max_dot = (int64_t)channels * 255 * 128;
    for (size_t i = 0; i < bias_elements; ++i)
        if (!isfinite(scales[i]) || scales[i] < 0 || scales[i] > FLT_MAX / (float)INT32_MAX ||
            (i < outputs && scales[i] == 0) ||
            (int64_t)corrected_bias[i] - max_dot < INT32_MIN ||
            (int64_t)corrected_bias[i] + max_dot > INT32_MAX)
            return -1;
    const int iz = (int)input_zero, oz = (int)output_zero;
    size_t start = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    const __m512i lane = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const __m512 iscale = _mm512_set1_ps(input_scale);
    const __m512 ilo = _mm512_set1_ps((float)-iz), ihi = _mm512_set1_ps((float)(255-iz));
    const __m512i zp = _mm512_set1_epi32(iz);
    const __m512i istep = _mm512_mullo_epi32(lane, _mm512_set1_epi32((int)channels));
    start = positions & ~(size_t)15;
    for (size_t k = 0; k < channels; k += 4) {
        const float *x = input+k*positions;
        for (size_t p = 0; p < start; p += 16) {
            __m512i a = quant16(x+p, iscale, ilo, ihi, zp);
            const __m512i b = quant16(x+p+positions, iscale, ilo, ihi, zp);
            const __m512i c = quant16(x+p+2*positions, iscale, ilo, ihi, zp);
            const __m512i d = quant16(x+p+3*positions, iscale, ilo, ihi, zp);
            a = _mm512_or_si512(a, _mm512_slli_epi32(b,8));
            a = _mm512_or_si512(a, _mm512_slli_epi32(c,16));
            a = _mm512_or_si512(a, _mm512_slli_epi32(d,24));
            _mm512_i32scatter_epi32(workspace+p*channels+k, istep, a, 1);
        }
    }
#endif
    for (size_t k = 0; k < channels; ++k)
        for (size_t p = start; p < positions; ++p)
            workspace[p*channels+k] = (uint8_t)(nearest_even(centered(input[k*positions+p]/input_scale,iz))+iz);

    struct pointwise_work work = {workspace, weights, corrected_bias, scales, output,
                                  channels, outputs, positions, output_scale, oz};
    if (positions * channels >= 4096)
        ck_checked_parallel_for(blocks, 1, pointwise_range, &work);
    else
        pointwise_range(0, blocks, &work);
    return 0;
}
