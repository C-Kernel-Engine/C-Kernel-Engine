#include "ckernel_linear_checked.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

static int span_fits(size_t rows, size_t stride, size_t width, size_t elements)
{
    return rows && width && stride >= width &&
           rows - 1 <= (SIZE_MAX - width) / stride &&
           (rows - 1) * stride + width <= elements;
}

static double dot_bias(const float *input, const float *weight,
                       size_t width, float bias)
{
    double sum = (double)bias;
    for (size_t c = 0; c < width; ++c) {
        volatile double product = (double)input[c] * (double)weight[c];
        sum += product;
    }
    return sum;
}


#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#if defined(__ELF__)
#include "checked_parallel.h"
/* Standalone checked kernels can be built without a runtime pool. */
#pragma weak ck_get_num_threads
#pragma weak ck_threadpool_global
#pragma weak ck_threadpool_in_dispatch
#pragma weak ck_threadpool_n_threads
#pragma weak ck_threadpool_parallel_for_n
#endif
/* Independent rows share weight loads; tail rows vectorize output channels.
 * Each lane preserves ordered FP64
 * multiplication and addition. No horizontal reduction or FMA is introduced. */
/* Disable contraction without removing FMA from the ISA target. GCC 15
 * intrinsics can inherit the translation unit's FMA target. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
__attribute__((target("avx2"), always_inline))
static inline void compute_lanes(const float *input, size_t input_stride,
                              const float *weight, size_t weight_stride,
                              const float *bias, float *output, size_t output_stride,
                              size_t rows, size_t width, size_t channels)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp exceptions(strict)
#endif
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        for (size_t o = 0; o < channels; ++o) {
            __m256d sum = _mm256_set1_pd(bias ? (double)bias[o] : 0.0);
            size_t c = 0;
            for (; c + 4 <= width; c += 4) {
                __m128 a = _mm_loadu_ps(input + r * input_stride + c);
                __m128 b = _mm_loadu_ps(input + (r + 1) * input_stride + c);
                __m128 d = _mm_loadu_ps(input + (r + 2) * input_stride + c);
                __m128 e = _mm_loadu_ps(input + (r + 3) * input_stride + c);
                _MM_TRANSPOSE4_PS(a, b, d, e);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(a),
                    _mm256_set1_pd((double)weight[o * weight_stride + c])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(b),
                    _mm256_set1_pd((double)weight[o * weight_stride + c + 1])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(d),
                    _mm256_set1_pd((double)weight[o * weight_stride + c + 2])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(e),
                    _mm256_set1_pd((double)weight[o * weight_stride + c + 3])));
            }
            for (; c < width; ++c) {
                __m256d values = _mm256_set_pd(input[(r+3)*input_stride+c],
                    input[(r+2)*input_stride+c], input[(r+1)*input_stride+c],
                    input[r*input_stride+c]);
                __m256d w = _mm256_set1_pd((double)weight[o*weight_stride+c]);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(values, w));
            }
            double lanes[4];
            _mm256_storeu_pd(lanes, sum);
            for (size_t lane = 0; lane < 4; ++lane)
                output[(r+lane)*output_stride+o] = (float)lanes[lane];
        }
    }
    for (; r < rows; ++r) {
        size_t o = 0;
        for (; o + 4 <= channels; o += 4) {
            __m256d sum = bias ? _mm256_cvtps_pd(_mm_loadu_ps(bias + o)) :
                                _mm256_setzero_pd();
            size_t c = 0;
            for (; c + 4 <= width; c += 4) {
                __m128 a = _mm_loadu_ps(weight + o * weight_stride + c);
                __m128 b = _mm_loadu_ps(weight + (o + 1) * weight_stride + c);
                __m128 d = _mm_loadu_ps(weight + (o + 2) * weight_stride + c);
                __m128 e = _mm_loadu_ps(weight + (o + 3) * weight_stride + c);
                _MM_TRANSPOSE4_PS(a, b, d, e);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(a),
                    _mm256_set1_pd((double)input[r * input_stride + c])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(b),
                    _mm256_set1_pd((double)input[r * input_stride + c + 1])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(d),
                    _mm256_set1_pd((double)input[r * input_stride + c + 2])));
                sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_cvtps_pd(e),
                    _mm256_set1_pd((double)input[r * input_stride + c + 3])));
            }
            for (; c < width; ++c) {
                const __m256d w = _mm256_set_pd(weight[(o+3)*weight_stride+c],
                    weight[(o+2)*weight_stride+c], weight[(o+1)*weight_stride+c],
                    weight[o*weight_stride+c]);
                const __m256d value = _mm256_set1_pd((double)input[r*input_stride+c]);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(value, w));
            }
            _mm_storeu_ps(output+r*output_stride+o, _mm256_cvtpd_ps(sum));
        }
        for (; o < channels; ++o)
            output[r*output_stride+o] = (float)dot_bias(input+r*input_stride,
                weight+o*weight_stride, width, bias ? bias[o] : 0.0f);
    }
}

/* Expose fixed strides to the compiler for dense 9-to-1 projections.
 * The same arithmetic body handles the general case and incomplete tiles. */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
__attribute__((target("avx2"), noinline))
static void compute_independent_lanes(const float *input, size_t input_stride,
                              const float *weight, size_t weight_stride,
                              const float *bias, float *output, size_t output_stride,
                              size_t rows, size_t width, size_t channels)
{
    if (width == 9 && input_stride == 9 && channels == 1 && output_stride == 1)
        compute_lanes(input, 9, weight, weight_stride, bias, output, 1, rows, 9, 1);
    else
        compute_lanes(input, input_stride, weight, weight_stride, bias,
                      output, output_stride, rows, width, channels);
}

/* Contiguous rows form one span. Positive IEEE float bit patterns sort
 * like their magnitudes, including infinities and all NaN payloads. Reduce
 * independent integer maxima so validation needs only one final branch. */
__attribute__((target("avx2"), noinline))
static int validate_dense(const float *input, size_t n, double *bound)
{
    const __m256i mask = _mm256_set1_epi32(INT32_MAX);
    __m256i a = _mm256_setzero_si256(), b = a;
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        a = _mm256_max_epi32(a, _mm256_and_si256(mask,
            _mm256_castps_si256(_mm256_loadu_ps(input + i))));
        b = _mm256_max_epi32(b, _mm256_and_si256(mask,
            _mm256_castps_si256(_mm256_loadu_ps(input + i + 8))));
    }
    uint32_t lanes[8];
    _mm256_storeu_si256((__m256i *)lanes, _mm256_max_epi32(a, b));
    uint32_t peak = 0;
    for (size_t j = 0; j < 8; ++j)
        if (lanes[j] > peak) peak = lanes[j];
    for (; i < n; ++i) {
        uint32_t bits;
        __builtin_memcpy(&bits, input + i, sizeof(bits));
        bits &= INT32_MAX;
        if (bits > peak) peak = bits;
    }
    if (peak >= 0x7f800000u) return -1;
    float maximum;
    __builtin_memcpy(&maximum, &peak, sizeof(maximum));
    *bound = maximum;
    return 0;
}

/* The maximum absolute FP32 operand widens to the same FP64 value as
 * the scalar scan. Padding remains outside each row's validation. */
__attribute__((target("avx2"), noinline))
static int validate_inputs(const float *input, size_t rows, size_t stride, size_t width,
                           double *max_input)
{
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 limit = _mm256_set1_ps(FLT_MAX);
    __m256 maximum = _mm256_setzero_ps();
    float tail_max = 0.0f;
    for (size_t r = 0; r < rows; ++r) {
        const float *row = input + r * stride;
        size_t k = 0;
        for (; width - k >= 8; k += 8) {
            const __m256 absolute = _mm256_andnot_ps(sign, _mm256_loadu_ps(row + k));
            if (_mm256_movemask_ps(_mm256_cmp_ps(absolute, limit, _CMP_LE_OQ)) != 255)
                return -1;
            maximum = _mm256_max_ps(maximum, absolute);
        }
        for (; k < width; ++k) {
            const float absolute = fabsf(row[k]);
            if (!isfinite(absolute))
                return -1;
            if (absolute > tail_max)
                tail_max = absolute;
        }
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, maximum);
    for (size_t i = 0; i < 8; ++i)
        if (lanes[i] > tail_max)
            tail_max = lanes[i];
    *max_input = tail_max;
    return 0;
}

/* Validate four independent weight rows with the original per-row L1 order.
 * No output is published here; a late nonfinite value still rejects atomically. */
__attribute__((target("avx2"), noinline))
static int validate_weight_rows(const float *weight, size_t stride,
                                const float *bias, size_t width, size_t channels,
                                double *max_l1, double *max_bias)
{
    size_t o = 0;
    const __m256d sign = _mm256_set1_pd(-0.0);
    const __m256d limit = _mm256_set1_pd((double)FLT_MAX);
    for (; o + 4 <= channels; o += 4) {
        __m256d sums = _mm256_setzero_pd();
        size_t c = 0;
        for (; c + 4 <= width; c += 4) {
            const __m128 sign32 = _mm_set1_ps(-0.0f);
            const __m128 limit32 = _mm_set1_ps(FLT_MAX);
            __m128 a = _mm_andnot_ps(sign32, _mm_loadu_ps(weight + o * stride + c));
            __m128 b = _mm_andnot_ps(sign32, _mm_loadu_ps(weight + (o + 1) * stride + c));
            __m128 d = _mm_andnot_ps(sign32, _mm_loadu_ps(weight + (o + 2) * stride + c));
            __m128 e = _mm_andnot_ps(sign32, _mm_loadu_ps(weight + (o + 3) * stride + c));
            const __m128 finite = _mm_and_ps(_mm_and_ps(_mm_cmple_ps(a, limit32),
                _mm_cmple_ps(b, limit32)), _mm_and_ps(_mm_cmple_ps(d, limit32),
                _mm_cmple_ps(e, limit32)));
            if (_mm_movemask_ps(finite) != 15) return -1;
            _MM_TRANSPOSE4_PS(a, b, d, e);
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(a));
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(b));
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(d));
            sums = _mm256_add_pd(sums, _mm256_cvtps_pd(e));
        }
        for (; c < width; ++c) {
            __m256d v = _mm256_set_pd(weight[(o+3)*stride+c], weight[(o+2)*stride+c],
                                     weight[(o+1)*stride+c], weight[o*stride+c]);
            v = _mm256_andnot_pd(sign, v);
            if (_mm256_movemask_pd(_mm256_cmp_pd(v, limit, _CMP_LE_OQ)) != 15)
                return -1;
            sums = _mm256_add_pd(sums, v);
        }
        double lanes[4];
        _mm256_storeu_pd(lanes, sums);
        for (size_t lane = 0; lane < 4; ++lane) {
            if (lanes[lane] > *max_l1) *max_l1 = lanes[lane];
            if (bias) {
                if (!isfinite(bias[o+lane])) return -1;
                const double b = fabs((double)bias[o+lane]);
                if (b > *max_bias) *max_bias = b;
            }
        }
    }
    for (; o < channels; ++o) {
        double sum = 0.0;
        for (size_t c = 0; c < width; ++c) {
            const float v = weight[o*stride+c];
            if (!isfinite(v)) return -1;
            sum += fabs((double)v);
        }
        if (sum > *max_l1) *max_l1 = sum;
        if (bias) {
            if (!isfinite(bias[o])) return -1;
            const double b = fabs((double)bias[o]);
            if (b > *max_bias) *max_bias = b;
        }
    }
    return 0;
}

/* A narrow K panel fits in private stack storage. Each vector holds eight
 * consecutive output channels, so four activation rows share each weight
 * load and can write contiguous results. The bias and every K term stay
 * in their original FP64 order. */
#if defined(__x86_64__) && defined(__ELF__)
enum { narrow_projection_max_width = 32 };

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
__attribute__((target("avx512f"), noinline))
static void compute_narrow_k_panel(const float *input, size_t input_stride,
                                   const float *weight, size_t weight_stride,
                                   const float *bias, float *output, size_t output_stride,
                                   size_t rows, size_t width, size_t channels)
{
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp exceptions(strict)
#endif
    size_t o = 0;
    for (; channels - o >= 8; o += 8) {
        double panel[narrow_projection_max_width][8];
        for (size_t lane = 0; lane < 8; ++lane)
            for (size_t k = 0; k < width; ++k)
                panel[k][lane] = weight[(o + lane) * weight_stride + k];
        const __m512d initial = bias ? _mm512_cvtps_pd(_mm256_loadu_ps(bias + o))
                                    : _mm512_setzero_pd();
        size_t r = 0;
        for (; rows - r >= 4; r += 4) {
            const float *x0 = input + r * input_stride;
            const float *x1 = x0 + input_stride;
            const float *x2 = x1 + input_stride;
            const float *x3 = x2 + input_stride;
            __m512d sum0 = initial, sum1 = initial, sum2 = initial, sum3 = initial;
            for (size_t k = 0; k < width; ++k) {
                const __m512d w = _mm512_loadu_pd(panel[k]);
                sum0 = _mm512_add_pd(sum0, _mm512_mul_pd(w, _mm512_set1_pd(x0[k])));
                sum1 = _mm512_add_pd(sum1, _mm512_mul_pd(w, _mm512_set1_pd(x1[k])));
                sum2 = _mm512_add_pd(sum2, _mm512_mul_pd(w, _mm512_set1_pd(x2[k])));
                sum3 = _mm512_add_pd(sum3, _mm512_mul_pd(w, _mm512_set1_pd(x3[k])));
            }
            float *y = output + r * output_stride + o;
            _mm256_storeu_ps(y, _mm512_cvtpd_ps(sum0));
            _mm256_storeu_ps(y + output_stride, _mm512_cvtpd_ps(sum1));
            _mm256_storeu_ps(y + 2 * output_stride, _mm512_cvtpd_ps(sum2));
            _mm256_storeu_ps(y + 3 * output_stride, _mm512_cvtpd_ps(sum3));
        }
        for (; r < rows; ++r) {
            __m512d sum = initial;
            for (size_t k = 0; k < width; ++k) {
                const __m512d w = _mm512_loadu_pd(panel[k]);
                const __m512d x = _mm512_set1_pd(input[r * input_stride + k]);
                sum = _mm512_add_pd(sum, _mm512_mul_pd(w, x));
            }
            _mm256_storeu_ps(output + r * output_stride + o, _mm512_cvtpd_ps(sum));
        }
    }
    if (o < channels)
        compute_independent_lanes(input, input_stride, weight + o * weight_stride, weight_stride,
                                  bias ? bias + o : NULL, output + o, output_stride,
                                  rows, width, channels - o);
}
#endif

#if defined(__ELF__)
enum { projection_tile_channels = 32, validation_parts = 64 };

static int can_tile_large_matrix(size_t width, size_t channels)
{
    /* A short packet can still visit a multi-MiB matrix twice. */
    return channels >= 128 && width >= 16 && width > ((1u << 20) - 1) / channels &&
           ck_get_num_threads && ck_threadpool_global && ck_threadpool_in_dispatch &&
           ck_threadpool_n_threads && ck_threadpool_parallel_for_n;
}

struct validation_tiles {
    const float *weight, *bias;
    size_t stride, width, channels, tile;
    struct { double l1, bias; int invalid; } bounds[validation_parts];
};

static void validate_tiles(size_t begin, size_t end, void *opaque)
{
    struct validation_tiles *p = opaque;
    for (size_t i = begin; i < end; ++i) {
        size_t first = i * p->tile, count = p->channels - first;
        p->bounds[i].invalid = validate_weight_rows(
            p->weight + first * p->stride, p->stride, p->bias ? p->bias + first : NULL,
            p->width, count < p->tile ? count : p->tile,
            &p->bounds[i].l1, &p->bounds[i].bias);
    }
}


typedef void (*projection_compute_fn)(const float *, size_t, const float *, size_t,
                                      const float *, float *, size_t, size_t, size_t, size_t);

struct projection_tiles {
    const float *input, *weight, *bias;
    float *output;
    size_t input_stride, weight_stride, output_stride, rows, width, channels;
    size_t row_tile, channel_tile, channel_tiles;
    projection_compute_fn compute;
};

static void compute_projection_tiles(size_t begin, size_t end, void *opaque)
{
    const struct projection_tiles *p = opaque;
    for (size_t tile = begin; tile < end; ++tile) {
        const size_t row = tile / p->channel_tiles * p->row_tile;
        const size_t first = tile % p->channel_tiles * p->channel_tile;
        const size_t channels_left = p->channels - first, rows_left = p->rows - row;
        const size_t channels = channels_left < p->channel_tile ? channels_left : p->channel_tile;
        const size_t rows = rows_left < p->row_tile ? rows_left : p->row_tile;
        p->compute(p->input + row * p->input_stride, p->input_stride,
            p->weight + first * p->weight_stride, p->weight_stride, p->bias ? p->bias + first : NULL,
            p->output + row * p->output_stride + first, p->output_stride, rows, p->width, channels);
    }
}
#endif

static int disjoint(const float *a, size_t na, const float *b, size_t nb)
{
    if (!b || !nb) return 1;
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    if (na > (UINTPTR_MAX-x)/sizeof(float) || nb > (UINTPTR_MAX-y)/sizeof(float))
        return 0;
    return x + na*sizeof(float) <= y || y + nb*sizeof(float) <= x;
}
#endif

int linear_rows_checked_f32(
    const float *input, size_t input_elements, size_t input_stride,
    const float *weight, size_t weight_elements, size_t weight_stride,
    const float *bias, size_t bias_elements,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t input_channels, size_t output_channels)
{
    if (!input || !weight || !output ||
        !span_fits(rows, input_stride, input_channels, input_elements) ||
        !span_fits(output_channels, weight_stride, input_channels, weight_elements) ||
        !span_fits(rows, output_stride, output_channels, output_elements) ||
        (bias ? bias_elements < output_channels : bias_elements != 0))
        return -1;

    /* Validate every accessed value before the first write. A conservative
     * absolute bound permits one compute pass for ordinary model values.
     * Values near the FP32 limit retain the exact two-pass staging path. */
    double max_input = 0.0;
    double max_weight_l1 = 0.0;
    double max_bias = 0.0;
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (input_stride == input_channels && rows * input_channels >= 64 &&
        __builtin_cpu_supports("avx2")) {
        if (validate_dense(input, rows * input_channels, &max_input)) return -1;
    } else if (input_channels >= 16 && __builtin_cpu_supports("avx2")) {
        if (validate_inputs(input, rows, input_stride, input_channels, &max_input))
            return -1;
    } else
#endif
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < input_channels; ++c)
        {
            const float value = input[r * input_stride + c];
            if (!isfinite(value)) return -1;
            const double absolute = fabs((double)value);
            if (absolute > max_input) max_input = absolute;
        }
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if (output_channels >= 4 && __builtin_cpu_supports("avx2")) {
#if defined(__ELF__)
        if (can_tile_large_matrix(input_channels, output_channels)) {
            /* Preserve four-channel validation groups. Join all checks before
             * allowing a single output write, including on late NaN failures. */
            size_t tile = 4 * (1 + (output_channels - 1) / (4 * validation_parts));
            size_t parts = 1 + (output_channels - 1) / tile;
            struct validation_tiles work = {
                .weight = weight, .bias = bias, .stride = weight_stride,
                .width = input_channels, .channels = output_channels, .tile = tile,
            };
            ck_checked_parallel_for(parts, 1, validate_tiles, &work);
            for (size_t i = 0; i < parts; ++i) {
                if (work.bounds[i].invalid) return -1;
                if (work.bounds[i].l1 > max_weight_l1) max_weight_l1 = work.bounds[i].l1;
                if (work.bounds[i].bias > max_bias) max_bias = work.bounds[i].bias;
            }
        } else
#endif
        if (validate_weight_rows(weight, weight_stride, bias, input_channels,
                                 output_channels, &max_weight_l1, &max_bias))
            return -1;
    } else
#endif
    for (size_t o = 0; o < output_channels; ++o) {
        if (bias && !isfinite(bias[o])) return -1;
        if (bias && fabs((double)bias[o]) > max_bias)
            max_bias = fabs((double)bias[o]);
        double weight_l1 = 0.0;
        for (size_t c = 0; c < input_channels; ++c)
        {
            const float value = weight[o * weight_stride + c];
            if (!isfinite(value)) return -1;
            weight_l1 += fabs((double)value);
        }
        if (weight_l1 > max_weight_l1) max_weight_l1 = weight_l1;
    }
    /* At most UINT32_MAX positive terms keep FP64 summation error far below
     * the 4x guard, including error in the L1 bound. Every result therefore
     * fits FP32 and publishing cannot fail after the first output write. */
    if (input_channels <= (SIZE_MAX / 4) && input_channels <= UINT32_MAX &&
        max_input * max_weight_l1 + max_bias <= (double)FLT_MAX / 4.0) {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
        if ((rows >= 4 || output_channels >= 4) && __builtin_cpu_supports("avx2") &&
            disjoint(output, output_elements, input, input_elements) &&
            disjoint(output, output_elements, weight, weight_elements) &&
            disjoint(output, output_elements, bias, bias_elements)) {
#if defined(__ELF__)
            const int narrow = output_channels < 128 && output_channels >= 16 && input_channels >= 256;
            if (can_tile_large_matrix(input_channels, output_channels) ||
                (rows >= 16 && input_channels >= 16 && (output_channels >= 128 || narrow) &&
                 ck_get_num_threads && ck_threadpool_global && ck_threadpool_in_dispatch &&
                 ck_threadpool_n_threads && ck_threadpool_parallel_for_n)) {
                projection_compute_fn compute = compute_independent_lanes;
                size_t row_tile = narrow ? 4 : rows;
                size_t channel_tile = projection_tile_channels;
#if defined(__x86_64__)
                if (input_channels <= narrow_projection_max_width && __builtin_cpu_supports("avx512f")) {
                    compute = compute_narrow_k_panel;
                    row_tile = 256;
                    if (rows >= 512 && output_channels >= 512) {
                        row_tile = 128;
                        channel_tile = 128;
                    }
                }
#endif
                struct projection_tiles work = {
                    .input = input, .weight = weight, .bias = bias, .output = output,
                    .input_stride = input_stride, .weight_stride = weight_stride,
                    .output_stride = output_stride, .rows = rows, .width = input_channels,
                    .channels = output_channels, .row_tile = row_tile, .channel_tile = channel_tile,
                    .channel_tiles = (output_channels - 1) / channel_tile + 1, .compute = compute,
                };
                const size_t row_tiles = (rows - 1) / work.row_tile + 1;
                ck_checked_parallel_for(row_tiles * work.channel_tiles, 1, compute_projection_tiles, &work);
                return 0;
            }
#endif
            compute_independent_lanes(input, input_stride, weight, weight_stride, bias,
                                      output, output_stride, rows, input_channels,
                                      output_channels);
            return 0;
        }
#endif
        for (size_t r = 0; r < rows; ++r)
            for (size_t o = 0; o < output_channels; ++o)
                output[r * output_stride + o] = (float)dot_bias(
                    input + r * input_stride, weight + o * weight_stride,
                    input_channels, bias ? bias[o] : 0.0f);
        return 0;
    }
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < output_channels; ++o) {
            const double result = dot_bias(input + r * input_stride,
                                           weight + o * weight_stride,
                                           input_channels, bias ? bias[o] : 0.0f);
            if (!isfinite(result) || fabs(result) > FLT_MAX) return -1;
        }
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < output_channels; ++o)
            output[r * output_stride + o] = (float)dot_bias(
                input + r * input_stride, weight + o * weight_stride,
                input_channels, bias ? bias[o] : 0.0f);
    return 0;
}

/* Eight FP32 lanes with adjacent pairs followed by half-width reductions.
 * Two passes keep publication transactional even on intermediate overflow. */
int linear_rows_checked_lanes8_f32(
    const float *input, size_t input_elements, size_t input_stride,
    const float *weight, size_t weight_elements, size_t weight_stride,
    const float *bias, size_t bias_elements,
    float *output, size_t output_elements, size_t output_stride,
    size_t rows, size_t input_channels, size_t output_channels)
{
    if (!input || !weight || !output || bias || bias_elements ||
        !span_fits(rows, input_stride, input_channels, input_elements) ||
        !span_fits(output_channels, weight_stride, input_channels, weight_elements) ||
        !span_fits(rows, output_stride, output_channels, output_elements))
        return -1;

    for (int publish = 0; publish <= 1; ++publish) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t o = 0; o < output_channels; ++o) {
                float a[8] = {0};
                for (size_t i = 0; i < input_channels; ++i) {
                    a[i % 8] = fmaf(input[r*input_stride+i], weight[o*weight_stride+i], a[i % 8]);
                }
                const float sum = ((a[0]+a[1])+(a[4]+a[5])) + ((a[2]+a[3])+(a[6]+a[7]));
                if (!isfinite(sum)) return -1;
                if (publish) output[r*output_stride+o] = sum;
            }
        }
    }
    return 0;
}
