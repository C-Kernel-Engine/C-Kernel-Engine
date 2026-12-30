#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include <float.h>
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <limits.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

static int valid_region(const void *p, size_t n)
{
    return p && n && (uintptr_t)p <= UINTPTR_MAX-n;
}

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
    uint8_t *byte_output;
};

#if defined(__AVX512F__) && defined(__AVX512VNNI__)
static inline void store_u8(uint8_t *out, __m512 value, int zero, size_t lanes)
{
    const __m512 v = _mm512_max_ps(_mm512_set1_ps((float)-zero),
        _mm512_min_ps(_mm512_set1_ps((float)(255-zero)),value));
    const __m512i q = _mm512_add_epi32(_mm512_set1_epi32(zero),
        _mm512_cvt_roundps_epi32(v,_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    if (lanes == 16) _mm_storeu_si128((__m128i *)(void *)out,_mm512_cvtusepi32_epi8(q));
    else {
        uint8_t bytes[16];
        _mm_storeu_si128((__m128i *)(void *)bytes,_mm512_cvtusepi32_epi8(q));
        memcpy(out,bytes,lanes);
    }
}
#endif

static inline uint8_t byte_round(float x, int zero)
{
    return (uint8_t)(nearest_even(centered(x,zero))+zero);
}

#if defined(__AVX2__) && !(defined(__AVX512F__) && defined(__AVX512VNNI__))
static inline void store_u8_256(uint8_t *out, __m256 x, int zero, size_t lanes)
{
    const __m256 v = _mm256_max_ps(_mm256_set1_ps((float)-zero),
        _mm256_min_ps(_mm256_set1_ps((float)(255-zero)),x));
    const __m256i q = _mm256_add_epi32(_mm256_set1_epi32(zero),
        _mm256_cvttps_epi32(_mm256_round_ps(v,_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
    const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
    const __m128i bytes = _mm_packus_epi16(words,words);
    if (lanes == 8) _mm_storel_epi64((__m128i *)(void *)out,bytes);
    else {
        uint8_t tail[8];
        _mm_storel_epi64((__m128i *)(void *)tail,bytes);
        memcpy(out,tail,lanes);
    }
}

static inline __m128i load_bytes8(const uint8_t *p)
{
    return _mm_loadl_epi64((const __m128i *)(const void *)p);
}

#if defined(__AVXVNNI__)
static void pointwise_byte_vnni256(const struct pointwise_work *a, size_t start, size_t stop)
{
    const int oz = a->output_zero;
    for (size_t block = start; block < stop; ++block) {
        const uint8_t *panel = a->weights+block*16*a->channels;
        for (size_t half = 0; half < 16 && block*16+half < a->outputs; half += 8) {
            const size_t c = block*16+half;
            const size_t lanes = a->outputs-c >= 8 ? 8 : a->outputs-c;
            const __m256i bias = _mm256_loadu_si256((const __m256i *)(const void *)(a->bias+c));
            const __m256 mult = _mm256_loadu_ps(a->scales+c);
            size_t p = 0;
            for (; a->positions-p>=4; p+=4) {
                __m256i s0=bias,s1=bias,s2=bias,s3=bias;
                const uint8_t *src=a->workspace+p*a->channels;
                for (size_t k=0; k<a->channels; k+=4) {
                    const __m256i w=_mm256_loadu_si256((const __m256i *)(const void *)(panel+k*16+half*4));
                    int32_t x0,x1,x2,x3;
                    memcpy(&x0,src+k,4);
                    memcpy(&x1,src+k+a->channels,4);
                    memcpy(&x2,src+k+2*a->channels,4);
                    memcpy(&x3,src+k+3*a->channels,4);
                    s0=_mm256_dpbusd_avx_epi32(s0,_mm256_set1_epi32(x0),w);
                    s1=_mm256_dpbusd_avx_epi32(s1,_mm256_set1_epi32(x1),w);
                    s2=_mm256_dpbusd_avx_epi32(s2,_mm256_set1_epi32(x2),w);
                    s3=_mm256_dpbusd_avx_epi32(s3,_mm256_set1_epi32(x3),w);
                }
                uint8_t *dst=a->byte_output+p*a->outputs+c;
                store_u8_256(dst,_mm256_mul_ps(_mm256_cvtepi32_ps(s0),mult),oz,lanes);
                store_u8_256(dst+a->outputs,_mm256_mul_ps(_mm256_cvtepi32_ps(s1),mult),oz,lanes);
                store_u8_256(dst+2*a->outputs,_mm256_mul_ps(_mm256_cvtepi32_ps(s2),mult),oz,lanes);
                store_u8_256(dst+3*a->outputs,_mm256_mul_ps(_mm256_cvtepi32_ps(s3),mult),oz,lanes);
            }
            for (; p<a->positions; ++p) {
                __m256i sum=bias;
                for (size_t k=0; k<a->channels; k+=4) {
                    const __m256i w=_mm256_loadu_si256((const __m256i *)(const void *)(panel+k*16+half*4));
                    int32_t x;
                    memcpy(&x,a->workspace+p*a->channels+k,4);
                    sum=_mm256_dpbusd_avx_epi32(sum,_mm256_set1_epi32(x),w);
                }
                store_u8_256(a->byte_output+p*a->outputs+c,
                    _mm256_mul_ps(_mm256_cvtepi32_ps(sum),mult),oz,lanes);
            }
        }
    }
}
#endif
#endif

static void pointwise_range(size_t begin, size_t end, void *data)
{
    const struct pointwise_work *work = data;
#if defined(__AVXVNNI__) && !(defined(__AVX512F__) && defined(__AVX512VNNI__))
    if (work->byte_output) {
        pointwise_byte_vnni256(work,begin,end);
        return;
    }
#endif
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
        if (work->byte_output) {
            for (size_t p = 0; p < positions;) {
                __m512i a = init, b = init, c = init, d = init;
                const uint8_t *x = workspace+p*channels;
                const size_t rows = positions-p >= 4 ? 4 : 1;
                if (rows == 4) {
                    for (size_t k = 0; k < channels; k += 4) {
                        const __m512i w = _mm512_loadu_si512(panel+k*16);
                        a = dot4(a,x+k,w); b = dot4(b,x+k+channels,w);
                        c = dot4(c,x+k+2*channels,w); d = dot4(d,x+k+3*channels,w);
                    }
                } else {
                    for (size_t k = 0; k < channels; k += 4)
                        a = dot4(a,x+k,_mm512_loadu_si512(panel+k*16));
                }
                uint8_t *out = work->byte_output+p*outputs+block*16;
                store_u8(out,_mm512_mul_ps(_mm512_cvtepi32_ps(a),mul),oz,lanes);
                if (rows == 4) {
                    store_u8(out+outputs,_mm512_mul_ps(_mm512_cvtepi32_ps(b),mul),oz,lanes);
                    store_u8(out+2*outputs,_mm512_mul_ps(_mm512_cvtepi32_ps(c),mul),oz,lanes);
                    store_u8(out+3*outputs,_mm512_mul_ps(_mm512_cvtepi32_ps(d),mul),oz,lanes);
                }
                p += rows;
            }
            continue;
        }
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
#elif (defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_NEON)) || defined(__AVX2__)
        for (size_t p = 0; p < positions; ++p) {
            int32_t sums[16];
            const uint8_t *x = workspace + p*channels;
#if defined(__ARM_FEATURE_MATMUL_INT8) && defined(__ARM_NEON)
            for (size_t j = 0; j < lanes; j += 4) {
                int32x4_t sum = vld1q_s32(corrected_bias + block*16 + j);
                for (size_t k = 0; k < channels; k += 4) {
                    uint32_t bits;
                    memcpy(&bits, x+k, 4);
                    const uint8x16_t input = vreinterpretq_u8_u32(vdupq_n_u32(bits));
                    const int8x16_t weights4 = vreinterpretq_s8_u8(vld1q_u8(panel+k*16+j*4));
                    sum = vusdotq_s32(sum, input, weights4);
                }
                vst1q_s32(sums+j, sum);
            }
#else
            /* Split the high bit so even 2 * 128 * -128 fits signed int16. */
            const __m256i mask = _mm256_set1_epi8(127);
            const __m256i ones = _mm256_set1_epi16(1);
            for (size_t j = 0; j < lanes; j += 8) {
                __m256i sum = _mm256_loadu_si256((const __m256i *)(const void *)(corrected_bias+block*16+j));
                for (size_t k = 0; k < channels; k += 4) {
                    int32_t bits;
                    memcpy(&bits, x+k, 4);
                    const __m256i v = _mm256_set1_epi32(bits);
                    const __m256i w = _mm256_loadu_si256((const __m256i *)(const void *)(panel+k*16+j*4));
                    const __m256i lo = _mm256_maddubs_epi16(_mm256_and_si256(v,mask),w);
                    const __m256i hi = _mm256_maddubs_epi16(_mm256_andnot_si256(mask,v),w);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(lo,ones));
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(hi,ones));
                }
                _mm256_storeu_si256((__m256i *)(void *)(sums+j),sum);
            }
#endif
            for (size_t j = 0; j < lanes; ++j) {
                const size_t oc = block*16+j;
                const float value = (float)sums[j]*scales[oc];
                if (work->byte_output)
                    work->byte_output[p*outputs+oc] = byte_round(value,oz);
                else
                    output[oc*positions+p] = (float)nearest_even(centered(value,oz))*output_scale;
            }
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
                if (work->byte_output)
                    work->byte_output[p*outputs+oc] = byte_round((float)acc*scales[oc],oz);
                else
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
                                  channels, outputs, positions, output_scale, oz, NULL};
    if (positions * channels >= 4096)
        ck_checked_parallel_for(blocks, 1, pointwise_range, &work);
    else
        pointwise_range(0, blocks, &work);
    return 0;
}

int affine_pointwise_u8_i8_u8(
    const uint8_t *input, size_t input_bytes, const uint8_t *weights, size_t weight_bytes,
    const int32_t *bias, size_t bias_elements, const float *scales, size_t scale_elements,
    uint8_t *output, size_t output_bytes, size_t channels, size_t outputs,
    size_t positions, size_t blocks, size_t output_zero)
{
    if (!channels || channels > 8192 || channels % 4 || !outputs || outputs > 8192 ||
        !positions || positions > (1u<<16) || blocks != (outputs+15)/16 ||
        input_bytes != positions*channels || weight_bytes != blocks*channels*16 ||
        bias_elements != blocks*16 || scale_elements != bias_elements ||
        output_bytes != positions*outputs || output_zero > 255 ||
        !valid_region(input,input_bytes) || !valid_region(weights,weight_bytes) ||
        !valid_region(output,output_bytes) || !ck_checked_region(scales,scale_elements) ||
        !ck_checked_region((const float *)(const void *)bias,bias_elements) ||
        overlaps(output,output_bytes,input,input_bytes) || overlaps(output,output_bytes,weights,weight_bytes) ||
        overlaps(output,output_bytes,bias,bias_elements*4) || overlaps(output,output_bytes,scales,scale_elements*4))
        return -1;
    const int64_t max_dot = (int64_t)channels*255*128;
    for (size_t i = 0; i < bias_elements; ++i)
        if (!isfinite(scales[i]) || scales[i] < 0 || scales[i] > FLT_MAX/(float)INT32_MAX ||
            (i < outputs && scales[i] == 0) ||
            (int64_t)bias[i]-max_dot < INT32_MIN || (int64_t)bias[i]+max_dot > INT32_MAX)
            return -1;
    struct pointwise_work work = {input,weights,bias,scales,NULL,channels,outputs,positions,0,
                                  (int)output_zero,output};
    if (positions*channels >= 4096) ck_checked_parallel_for(blocks,1,pointwise_range,&work);
    else pointwise_range(0,blocks,&work);
    return 0;
}

int affine_quantize_f32_u8(const float *input, uint8_t *output, size_t n, float scale, size_t zero)
{
    if (!ck_checked_region(input,n) || !valid_region(output,n) || !isfinite(scale) ||
        scale <= 0 || zero > 255 || overlaps(input,n*4,output,n) || !ck_checked_finite(input,n))
        return -1;
    size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    for (; n-i >= 16; i += 16) {
        const __m512i q = quant16(input+i,_mm512_set1_ps(scale),_mm512_set1_ps((float)-(int)zero),
            _mm512_set1_ps((float)(255-zero)),_mm512_set1_epi32((int)zero));
        _mm_storeu_si128((__m128i *)(void *)(output+i),_mm512_cvtusepi32_epi8(q));
    }
#elif defined(__AVX2__)
    for (; n-i >= 8; i+=8)
        store_u8_256(output+i,_mm256_div_ps(_mm256_loadu_ps(input+i),_mm256_set1_ps(scale)),(int)zero,8);
#endif
    for (; i < n; ++i) output[i] = byte_round(input[i]/scale,(int)zero);
    return 0;
}

int affine_add_u8(const uint8_t *left, const uint8_t *right, uint8_t *output,
                  size_t n, float left_ratio, float right_ratio,
                  size_t left_zero, size_t right_zero, size_t output_zero)
{
    if (!valid_region(left,n) || !valid_region(right,n) || !valid_region(output,n) ||
        overlaps(left,n,output,n) || overlaps(right,n,output,n) ||
        !isfinite(left_ratio) || !isfinite(right_ratio) || left_ratio <= 0 || right_ratio <= 0 ||
        left_ratio > FLT_MAX/1024 || right_ratio > FLT_MAX/1024 ||
        left_zero > 255 || right_zero > 255 || output_zero > 255)
        return -1;
    size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
    for (; n-i >= 16; i += 16) {
        const __m512i a = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(const void *)(left+i)));
        const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(const void *)(right+i)));
        const __m512 l = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(a,_mm512_set1_epi32((int)left_zero))),
                                     _mm512_set1_ps(left_ratio));
        const __m512 r = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(b,_mm512_set1_epi32((int)right_zero))),
                                     _mm512_set1_ps(right_ratio));
        store_u8(output+i,_mm512_add_ps(l,r),(int)output_zero,16);
    }
#elif defined(__AVX2__)
    for (; n-i>=8; i+=8) {
        const __m256i a=_mm256_cvtepu8_epi32(load_bytes8(left+i));
        const __m256i b=_mm256_cvtepu8_epi32(load_bytes8(right+i));
        const __m256 l=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a,_mm256_set1_epi32((int)left_zero))),
                                     _mm256_set1_ps(left_ratio));
        const __m256 r=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(b,_mm256_set1_epi32((int)right_zero))),
                                     _mm256_set1_ps(right_ratio));
        store_u8_256(output+i,_mm256_add_ps(l,r),(int)output_zero,8);
    }
#endif
    for (; i < n; ++i)
        output[i] = byte_round((left[i]-(int)left_zero)*left_ratio+
                               (right[i]-(int)right_zero)*right_ratio,(int)output_zero);
    return 0;
}

int affine_dequantize_pc_u8_f32(const uint8_t *input, float *output, size_t n, size_t positions, size_t channels,
                                float scale, size_t zero)
{
    if (!positions || positions > (1u<<16) || !channels ||
        channels > (positions == 1 ? (1u<<24) : 8192u) ||
        !isfinite(scale) || scale <= 0 || scale > FLT_MAX/255 || zero > 255)
        return -1;
    if (n != positions*channels) return -1;
    if (!valid_region(input,n) || !ck_checked_region(output,n) || overlaps(input,n,output,n*4))
        return -1;
    /* A flat tensor is its own transpose. Keep the row-major producer layout. */
    if (positions == 1) {
        for (size_t i = 0; i < n; ++i)
            output[i] = (input[i]-(int)zero)*scale;
        return 0;
    }
    for (size_t c = 0; c < channels; ++c)
        for (size_t p = 0; p < positions; ++p)
            output[c*positions+p] = (input[p*channels+c]-(int)zero)*scale;
    return 0;
}

struct spatial_work {
    const uint8_t *input, *weights;
    const int32_t *bias;
    const float *scales;
    uint8_t *output;
    size_t iw, ih, ic, ow, oc, kh, kw, sy, sx, py, px;
    int iz, oz;
};

static void spatial_range(size_t begin, size_t end, void *data)
{
    const struct spatial_work *a = data;
    for (size_t p = begin; p < end; ++p) {
        const int y0 = (int)((p/a->ow)*a->sy)-(int)a->py;
        const int x0 = (int)((p%a->ow)*a->sx)-(int)a->px;
        size_t c = 0;
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
        for (; a->oc-c >= 16; c += 16) {
            __m512i acc = _mm512_loadu_si512(a->bias+c);
            for (size_t ky = 0; ky < a->kh; ++ky) {
                const size_t y = (size_t)(y0+(int)ky);
                if (y >= a->ih) continue;
                for (size_t kx = 0; kx < a->kw; ++kx) {
                    const size_t x = (size_t)(x0+(int)kx);
                    if (x >= a->iw) continue;
                    const uint8_t *in = a->input+(y*a->iw+x)*a->ic;
                    const __m512i values = a->ic == 1 ? _mm512_set1_epi32(*in-a->iz) :
                        _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(const void *)(in+c))),
                                         _mm512_set1_epi32(a->iz));
                    const uint8_t *w = a->weights+(ky*a->kw+kx)*a->oc+c;
                    const __m512i weight = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(const void *)w));
                    acc = _mm512_add_epi32(acc,_mm512_mullo_epi32(weight,values));
                }
            }
            store_u8(a->output+p*a->oc+c,_mm512_mul_ps(_mm512_cvtepi32_ps(acc),_mm512_loadu_ps(a->scales+c)),a->oz,16);
        }
#elif defined(__AVX2__)
        for (; a->oc-c>=8; c+=8) {
            __m256i acc=_mm256_loadu_si256((const __m256i *)(const void *)(a->bias+c));
            for (size_t ky=0; ky<a->kh; ++ky) {
                const size_t y=(size_t)(y0+(int)ky);
                if (y>=a->ih) continue;
                for (size_t kx=0; kx<a->kw; ++kx) {
                    const size_t x=(size_t)(x0+(int)kx);
                    if (x>=a->iw) continue;
                    const uint8_t *in=a->input+(y*a->iw+x)*a->ic;
                    const __m256i values=a->ic==1 ? _mm256_set1_epi32(*in-a->iz) :
                        _mm256_sub_epi32(_mm256_cvtepu8_epi32(load_bytes8(in+c)),_mm256_set1_epi32(a->iz));
                    const __m256i w=_mm256_cvtepi8_epi32(load_bytes8(a->weights+(ky*a->kw+kx)*a->oc+c));
                    acc=_mm256_add_epi32(acc,_mm256_mullo_epi32(values,w));
                }
            }
            store_u8_256(a->output+p*a->oc+c,
                _mm256_mul_ps(_mm256_cvtepi32_ps(acc),_mm256_loadu_ps(a->scales+c)),a->oz,8);
        }
#endif
        for (; c < a->oc; ++c) {
            int32_t acc = a->bias[c];
            for (size_t ky = 0; ky < a->kh; ++ky) {
                const size_t y = (size_t)(y0+(int)ky);
                if (y >= a->ih) continue;
                for (size_t kx = 0; kx < a->kw; ++kx) {
                    const size_t x = (size_t)(x0+(int)kx);
                    if (x >= a->iw) continue;
                    const unsigned b = a->weights[(ky*a->kw+kx)*a->oc+c];
                    const int v = a->input[(y*a->iw+x)*a->ic+(a->ic==1 ? 0 : c)]-a->iz;
                    acc += ((int)(b^128u)-128)*v;
                }
            }
            a->output[p*a->oc+c] = byte_round((float)acc*a->scales[c],a->oz);
        }
    }
}

int affine_spatial_u8_i8_u8(
    const uint8_t *input, const uint8_t *weights, const int32_t *bias,
    const float *scales, uint8_t *output, size_t iw, size_t ih, size_t ic, size_t ow,
    size_t oh, size_t oc, size_t kh, size_t kw, size_t sy, size_t sx, size_t py,
    size_t px, size_t input_zero, size_t output_zero, size_t ni, size_t nw, size_t ny)
{
    if (!iw || iw>4096 || !ih || ih>4096 || !oc || oc>8192 ||
        (ic!=1 && ic!=oc) || !kh || kh>16 || !kw || kw>16 || !sy || sy>16 ||
        !sx || sx>16 || py>16 || px>16 || ih+2*py<kh || iw+2*px<kw ||
        oh!=(ih+2*py-kh)/sy+1 || ow!=(iw+2*px-kw)/sx+1 || input_zero>255 || output_zero>255)
        return -1;
    if (iw*ih > SIZE_MAX/ic || ow*oh > SIZE_MAX/oc ||
        ni != iw*ih*ic || nw != kh*kw*oc || ny != ow*oh*oc) return -1;
    if (!valid_region(input,ni) || !valid_region(weights,nw) || !valid_region(output,ny) ||
        !ck_checked_region((const float *)(const void *)bias,oc) || !ck_checked_region(scales,oc) ||
        overlaps(output,ny,input,ni) || overlaps(output,ny,weights,nw) ||
        overlaps(output,ny,bias,oc*4) || overlaps(output,ny,scales,oc*4))
        return -1;
    const int64_t max_dot = (int64_t)kh*kw*255*128;
    for (size_t c = 0; c < oc; ++c)
        if (!isfinite(scales[c]) || scales[c]<=0 || scales[c]>FLT_MAX/(float)INT32_MAX ||
            (int64_t)bias[c]-max_dot<INT32_MIN || (int64_t)bias[c]+max_dot>INT32_MAX)
            return -1;
    struct spatial_work args = {input,weights,bias,scales,output,iw,ih,ic,ow,oc,kh,kw,sy,sx,py,px,
                                (int)input_zero,(int)output_zero};
    if (ny >= 32768) ck_checked_parallel_for(ow*oh,32,spatial_range,&args);
    else spatial_range(0,ow*oh,&args);
    return 0;
}
