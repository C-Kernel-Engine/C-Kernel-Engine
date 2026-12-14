#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "bf16_utils.h"
#include "checked_parallel.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CK_ATTENTION_BF16_AVX2 __attribute__((target("avx2,fma")))

static inline CK_ATTENTION_BF16_AVX2 __m256d value_bf16x4(__m128i bits)
{
    return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(bits), 16)));
}

/* One lane per key preserves ascending channel order inside each dot product. */
static CK_ATTENTION_BF16_AVX2 void attention_scores4_bf16_avx2(
    const uint16_t *query, const uint16_t *key, size_t stride, size_t channels, double out[4])
{
    const uint16_t *k1 = key+stride, *k2 = k1+stride, *k3 = k2+stride;
    __m256d sum = _mm256_setzero_pd();
    size_t d = 0;
    for (; channels-d >= 4; d += 4) {
        const __m128i k0d = _mm_loadl_epi64((const __m128i *)(key+d));
        const __m128i k1d = _mm_loadl_epi64((const __m128i *)(k1+d));
        const __m128i k2d = _mm_loadl_epi64((const __m128i *)(k2+d));
        const __m128i k3d = _mm_loadl_epi64((const __m128i *)(k3+d));
        const __m128i ab = _mm_unpacklo_epi16(k0d,k1d), cd = _mm_unpacklo_epi16(k2d,k3d);
        const __m128i lo = _mm_unpacklo_epi32(ab,cd), hi = _mm_unpackhi_epi32(ab,cd);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d])),value_bf16x4(lo),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+1])),value_bf16x4(_mm_srli_si128(lo,8)),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+2])),value_bf16x4(hi),sum);
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d+3])),value_bf16x4(_mm_srli_si128(hi,8)),sum);
    }
    for (; d < channels; ++d) {
        const __m256d v = _mm256_set_pd(bf16_to_float(k3[d]),bf16_to_float(k2[d]),
                                       bf16_to_float(k1[d]),bf16_to_float(key[d]));
        sum = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(query[d])),v,sum);
    }
    _mm256_storeu_pd(out,sum);
}

/* Lanes own output channels, not tokens. Each sum retains the original key order. */
static CK_ATTENTION_BF16_AVX2 int attention_values_bf16_avx2(
    const uint16_t *value, size_t stride, const int32_t *ranges, const float *scores,
    size_t channels, double denominator, float *out)
{
    for (size_t d = 0; d < channels; d += 16) {
        __m256d a = _mm256_setzero_pd(), b = a, c = a, e = a;
        for (size_t span = 0; span < 4; span += 2) {
            for (size_t j = (size_t)ranges[span]; j < (size_t)ranges[span+1]; ++j) {
                const __m256i v = _mm256_loadu_si256((const __m256i *)(value+j*stride+d));
                const __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v,1);
                const __m256d p = _mm256_set1_pd(scores[j]);
                // Finite FP32 times BF16 products are exact in FP64.
                a = _mm256_fmadd_pd(p,value_bf16x4(lo),a);
                b = _mm256_fmadd_pd(p,value_bf16x4(_mm_srli_si128(lo,8)),b);
                c = _mm256_fmadd_pd(p,value_bf16x4(hi),c);
                e = _mm256_fmadd_pd(p,value_bf16x4(_mm_srli_si128(hi,8)),e);
            }
        }
        double sums[16];
        _mm256_storeu_pd(sums,a);
        _mm256_storeu_pd(sums+4,b);
        _mm256_storeu_pd(sums+8,c);
        _mm256_storeu_pd(sums+12,e);
        for (size_t i = 0; i < 16; ++i) {
            const float v = bf16_to_float(float_to_bf16((float)(sums[i] / denominator)));
            if (!isfinite(v)) return 0;
            out[d+i] = v;
        }
    }
    return 1;
}
#endif

static int region_valid(const void *ptr, size_t count, size_t width)
{
    return ptr && (uintptr_t)ptr % width == 0 && count <= SIZE_MAX / width &&
           (uintptr_t)ptr <= UINTPTR_MAX - count * width;
}

static int regions_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes)
{
    return (uintptr_t)a < (uintptr_t)b + b_bytes &&
           (uintptr_t)b < (uintptr_t)a + a_bytes;
}

static float read_element(const void *buffer, size_t index, int bf16)
{
    return bf16 ? bf16_to_float(((const uint16_t *)buffer)[index]) : ((const float *)buffer)[index];
}

static double attention_dot(const void *q, const void *k, size_t q_offset,
                            size_t k_offset, size_t width, int bf16)
{
    double sum = 0.0;
    for (size_t i = 0; i < width; ++i) {
        volatile double product = (double)read_element(q, q_offset + i, bf16) *
                                  read_element(k, k_offset + i, bf16);
        sum += product;
    }
    return sum;
}

typedef struct {
    const float *key;
    size_t key_elements;
    size_t rows;
    const float *content_bias;
    const float *position_bias;
    size_t bias_elements;
} relative_attention_f32;

static double biased_attention_dot(const float *q, const float *bias, const float *k,
                                   size_t width)
{
    double sum = 0.0;
    for (size_t i = 0; i < width; ++i) {
        const float shifted = q[i] + bias[i];
        volatile double product = (double)shifted * k[i];
        sum += product;
    }
    return sum;
}

enum { ATTENTION_MAX_JOBS = 16, ATTENTION_BF16_VALUE_FP32 = 2, ATTENTION_BF16_LANES_AND_PAIRS = 3 };

struct attention_rows {
    const void *query, *key, *value;
    const int32_t *ranges;
    const relative_attention_f32 *relative;
    float *staged, *scores;
    size_t query_tokens, memory_tokens, heads, kv_heads, head_dim, jobs;
    float scale;
    int bf16, round_intermediates;
    int status[ATTENTION_MAX_JOBS];
};

static int evaluate_rows(const struct attention_rows *work, size_t begin, size_t end, float *scores)
{
    const void *query = work->query, *key = work->key, *value = work->value;
    const relative_attention_f32 *relative = work->relative;
    const size_t query_tokens = work->query_tokens, heads = work->heads;
    const size_t kv_heads = work->kv_heads, head_dim = work->head_dim;
    const size_t qw = heads * head_dim, kw = kv_heads * head_dim;
    const float scale = work->scale;
    const int bf16 = work->bf16, round_intermediates = work->round_intermediates;
    const int lanes_and_pairs = round_intermediates == ATTENTION_BF16_LANES_AND_PAIRS;
    const int fp32_values = lanes_and_pairs || round_intermediates == ATTENTION_BF16_VALUE_FP32;
    const int wide_softmax = lanes_and_pairs && work->memory_tokens >= 16;
    float *staged = work->staged;
#ifdef CK_ATTENTION_BF16_AVX2
    const int vector_bf16 = bf16 && head_dim >= 16 &&
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    for (size_t row = begin; row < end; ++row) {
        const size_t t = row / heads, h = row % heads;
        const int32_t *r = work->ranges + 4 * t;
        int32_t merged[4];
        if (lanes_and_pairs && r[1] == r[2] && r[2] < r[3]) {
            merged[0] = r[0];
            merged[1] = merged[2] = merged[3] = r[3];
            r = merged;
        }
        const size_t query_head = t * qw + h * head_dim;
        const size_t head_offset = (h / (heads / kv_heads)) * head_dim;
        float largest = -INFINITY;
        for (size_t span = 0; span < 4; span += 2) {
            const size_t end = (size_t)r[span+1];
#ifdef CK_ATTENTION_BF16_AVX2
            size_t group_end = 0;
            double grouped[4];
#endif
            for (size_t j = (size_t)r[span]; j < end; ++j) {
                double s;
                if (relative) {
                    const size_t offset = h * head_dim;
                    const size_t relative_row = query_tokens - 1 - t + j;
                    const float *q_row = (const float *)query + query_head;
                    const float *k_row = (const float *)key + j * kw + head_offset;
                    const float *r_row = relative->key + relative_row * qw + offset;
                    volatile const float content = (float)biased_attention_dot(
                        q_row, relative->content_bias + offset, k_row, head_dim) * scale;
                    volatile const float position = (float)biased_attention_dot(
                        q_row, relative->position_bias + offset, r_row, head_dim) * scale;
                    s = content + position;
                } else {
                    double dot;
#ifdef CK_ATTENTION_BF16_AVX2
                    if (vector_bf16 && j >= group_end && end-j >= 4) {
                        attention_scores4_bf16_avx2((const uint16_t *)query+query_head,
                            (const uint16_t *)key+j*kw+head_offset,kw,head_dim,grouped);
                        group_end = j+4;
                    }
                    if (j < group_end)
                        dot = grouped[j-(group_end-4)];
                    else
#endif
                        dot = attention_dot(query,key,query_head,j*kw+head_offset,head_dim,bf16);
                    if (round_intermediates) dot = bf16_to_float(float_to_bf16((float)dot));
                    s = dot * scale;
                }
                if (!isfinite(s) || fabs(s) > FLT_MAX) return -1;
                scores[j] = round_intermediates ? bf16_to_float(float_to_bf16((float)s)) : (float)s;
                if (!isfinite(scores[j])) return -1;
                if (scores[j] > largest) largest = scores[j];
            }
        }
        double denom = 0.0;
        /* Left padding must not change the logical reduction lanes or BF16 pairs. */
        float lanes[16] = {0};
        for (size_t span = 0; span < 4; span += 2) {
            for (size_t j = (size_t)r[span]; j < (size_t)r[span + 1]; ++j) {
                scores[j] = (float)exp((double)scores[j] - largest);
                if (lanes_and_pairs) lanes[wide_softmax ? (j - (size_t)r[0]) % 16 : 0] += scores[j];
                else denom += scores[j];
            }
        }
        if (wide_softmax) {
            for (size_t stride = 8; stride; stride /= 2)
                for (size_t lane = 0; lane < stride; ++lane)
                    lanes[lane] += lanes[lane + stride];
        }
        const float inverse = lanes_and_pairs ? 1.0f / lanes[0] : 0.0f;
        if (round_intermediates) {
            for (size_t span = 0; span < 4; span += 2) {
                for (size_t j = (size_t)r[span]; j < (size_t)r[span + 1]; ++j) {
                    const float probability = lanes_and_pairs ? scores[j] * inverse : (float)(scores[j] / denom);
                    scores[j] = bf16_to_float(float_to_bf16(probability));
                }
            }
        }
        size_t d = 0;
#ifdef CK_ATTENTION_BF16_AVX2
        if (vector_bf16 && !fp32_values) {
            d = head_dim / 16 * 16;
            if (!attention_values_bf16_avx2((const uint16_t *)value+head_offset, kw, r, scores,
                                            d, round_intermediates ? 1.0 : denom,
                                            staged+query_head)) return -1;
        }
#endif
        for (; d < head_dim; ++d) {
            double sum = 0.0;
            float rounded_sum = 0.0;
            for (size_t span = 0; span < 4; span += 2) {
                for (size_t j = (size_t)r[span]; j < (size_t)r[span + 1]; ++j) {
                    if (lanes_and_pairs && (j - (size_t)r[0]) % 2 == 0 && j + 1 < (size_t)r[span + 1]) {
                        volatile double high = (double)scores[j + 1] *
                            read_element(value, (j + 1) * kw + head_offset + d, bf16);
                        volatile double low = (double)scores[j] *
                            read_element(value, j * kw + head_offset + d, bf16);
                        rounded_sum += (float)high;
                        rounded_sum += (float)low;
                        ++j;
                        continue;
                    }
                    volatile double product = (double)scores[j] *
                        read_element(value, j * kw + head_offset + d, bf16);
                    if (fp32_values) rounded_sum += (float)product;
                    else sum += product;
                }
            }
            float v = fp32_values ? rounded_sum : (float)(round_intermediates ? sum : sum / denom);
            if (bf16) v = bf16_to_float(float_to_bf16(v));
            if (!isfinite(v)) return -1;
            staged[t * qw + h * head_dim + d] = v;
        }
    }
    return 0;
}

static void evaluate_jobs(size_t begin, size_t end, void *opaque)
{
    struct attention_rows *work = opaque;
    const size_t rows = work->query_tokens * work->heads;
    const size_t share = rows / work->jobs, remainder = rows % work->jobs;
    for (size_t job = begin; job < end; ++job) {
        const size_t first = job * share + (job < remainder ? job : remainder);
        work->status[job] = evaluate_rows(work, first, first + share + (job < remainder),
                                         work->scores + job * work->memory_tokens);
    }
}

/* Per-query visibility is two ordered, disjoint half-open key ranges.
 * An empty second range means one interval. Output commits atomically. */
static int attention_ranges_checked(
    const void *query, size_t query_elements,
    const void *key, size_t key_elements,
    const void *value, size_t value_elements,
    const int32_t *ranges, size_t range_elements,
    void *output, size_t output_elements,
    float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens,
    size_t heads, size_t kv_heads, size_t head_dim, float scale, int bf16,
    int round_intermediates, const relative_attention_f32 *relative)
{
    if (!query_tokens || !memory_tokens || memory_tokens > INT32_MAX ||
        !heads || !kv_heads || heads % kv_heads || !head_dim ||
        heads > SIZE_MAX / head_dim || query_tokens > SIZE_MAX / 4 ||
        !isfinite(scale) || scale <= 0.0f) return -2;
    const size_t qw = heads * head_dim;
    const size_t kw = kv_heads * head_dim;
    if (query_tokens > SIZE_MAX / qw || memory_tokens > SIZE_MAX / kw) return -2;
    const size_t q = query_tokens * qw;
    const size_t k = memory_tokens * kw;
    if (q > SIZE_MAX - memory_tokens || range_elements < 4 * query_tokens ||
        query_elements < q || key_elements < k || value_elements < k ||
        output_elements < q || scratch_elements < q + memory_tokens) return -2;

    const void *inputs[] = {query, key, value, ranges};
    const size_t counts[] = {query_elements, key_elements, value_elements, range_elements};
    const size_t element_width = bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t widths[] = {element_width, element_width, element_width, sizeof(int32_t)};
    if (!region_valid(output, output_elements, element_width) ||
        !region_valid(scratch, scratch_elements, sizeof(float))) return -1;
    const size_t output_bytes = output_elements * element_width;
    const size_t scratch_bytes = scratch_elements * sizeof(float);
    if (regions_overlap(output, output_bytes, scratch, scratch_bytes)) return -1;
    for (size_t i = 0; i < 4; ++i) {
        if (!region_valid(inputs[i], counts[i], widths[i])) return -1;
        const size_t bytes = counts[i] * widths[i];
        if (regions_overlap(output, output_bytes, inputs[i], bytes) ||
            regions_overlap(scratch, scratch_bytes, inputs[i], bytes)) return -1;
    }
    if (relative) {
        if (query_tokens > memory_tokens || relative->rows < memory_tokens ||
            relative->rows - memory_tokens < query_tokens - 1 ||
            relative->rows > SIZE_MAX / qw || relative->key_elements < relative->rows * qw ||
            relative->bias_elements < qw) return -2;
        const float *extra[] = {relative->key, relative->content_bias, relative->position_bias};
        const size_t capacities[] = {relative->key_elements, relative->bias_elements, relative->bias_elements};
        const size_t used[] = {relative->rows * qw, qw, qw};
        for (size_t i = 0; i < 3; ++i) {
            if (!region_valid(extra[i], capacities[i], sizeof(float))) return -1;
            const size_t bytes = capacities[i] * sizeof(float);
            if (regions_overlap(output, output_bytes, extra[i], bytes) ||
                regions_overlap(scratch, scratch_bytes, extra[i], bytes)) return -1;
            for (size_t j = 0; j < used[i]; ++j)
                if (!isfinite(extra[i][j])) return -1;
        }
    }
    for (size_t t = 0; t < query_tokens; ++t) {
        const int32_t *r = ranges + 4 * t;
        if (r[0] < 0 || r[0] > r[1] || r[1] > r[2] ||
            r[2] > r[3] || (size_t)r[3] > memory_tokens ||
            (r[0] == r[1] && r[2] == r[3])) return -2;
    }
    for (size_t i = 0; i < q; ++i)
        if (!isfinite(read_element(query, i, bf16))) return -1;
    for (size_t i = 0; i < k; ++i)
        if (!isfinite(read_element(key, i, bf16)) || !isfinite(read_element(value, i, bf16))) return -1;

    float *staged = scratch;
    size_t jobs = 1;
    if (bf16 && !round_intermediates && query_tokens >= 64) {
        jobs = (scratch_elements - q) / memory_tokens;
        if (jobs > ATTENTION_MAX_JOBS) jobs = ATTENTION_MAX_JOBS;
    }
    struct attention_rows work = {
        .query = query, .key = key, .value = value, .ranges = ranges, .relative = relative,
        .staged = staged, .scores = scratch + q, .query_tokens = query_tokens,
        .memory_tokens = memory_tokens, .heads = heads, .kv_heads = kv_heads,
        .head_dim = head_dim, .jobs = jobs, .scale = scale, .bf16 = bf16,
        .round_intermediates = round_intermediates,
    };
    ck_checked_parallel_for(jobs, 1, evaluate_jobs, &work);
    for (size_t job = 0; job < jobs; ++job)
        if (work.status[job]) return work.status[job];

    if (bf16) {
        for (size_t i = 0; i < q; ++i) ((uint16_t *)output)[i] = float_to_bf16(staged[i]);
    } else {
        for (size_t i = 0; i < q; ++i) ((float *)output)[i] = staged[i];
    }
    return 0;
}

int ck_attention_ranges_checked_f32(
    const float *query, size_t query_elements, const float *key, size_t key_elements,
    const float *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    float *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 0, 0, NULL);
}

int ck_attention_ranges_checked_bf16(
    const uint16_t *query, size_t query_elements, const uint16_t *key, size_t key_elements,
    const uint16_t *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    uint16_t *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 1, 1, NULL);
}

int ck_attention_ranges_checked_bf16_pv_f32(
    const uint16_t *query, size_t query_elements, const uint16_t *key, size_t key_elements,
    const uint16_t *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    uint16_t *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 1, ATTENTION_BF16_VALUE_FP32, NULL);
}

int ck_attention_ranges_checked_bf16_softmax_lanes_pv_pairs(
    const uint16_t *query, size_t query_elements, const uint16_t *key, size_t key_elements,
    const uint16_t *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    uint16_t *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 1, ATTENTION_BF16_LANES_AND_PAIRS, NULL);
}

int ck_attention_ranges_checked_bf16_math(
    const uint16_t *query, size_t query_elements, const uint16_t *key, size_t key_elements,
    const uint16_t *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    uint16_t *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 1, 0, NULL);
}


int ck_attention_relative_ranges_checked_f32(
    const float *query, size_t query_elements, const float *key, size_t key_elements,
    const float *value, size_t value_elements, const int32_t *ranges, size_t range_elements,
    const float *relative_key, size_t relative_elements, size_t relative_rows,
    const float *content_bias, const float *position_bias, size_t bias_elements,
    float *output, size_t output_elements, float *scratch, size_t scratch_elements,
    size_t query_tokens, size_t memory_tokens, size_t heads, size_t kv_heads, size_t head_dim, float scale)
{
    const relative_attention_f32 relative = {
        .key = relative_key, .key_elements = relative_elements, .rows = relative_rows,
        .content_bias = content_bias, .position_bias = position_bias, .bias_elements = bias_elements,
    };
    return attention_ranges_checked(query, query_elements, key, key_elements, value, value_elements,
        ranges, range_elements, output, output_elements, scratch, scratch_elements,
        query_tokens, memory_tokens, heads, kv_heads, head_dim, scale, 0, 0, &relative);
}
