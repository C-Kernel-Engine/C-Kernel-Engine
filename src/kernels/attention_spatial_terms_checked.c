#include "bf16_utils.h"
#include "attention_bf16_ordered.h"
#include "checked_parallel.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>

static int valid_region(const void *p, size_t n, size_t width)
{
    return p && (uintptr_t)p % width == 0 && (uintptr_t)p <= UINTPTR_MAX - n * width;
}

static int overlaps(const void *a, size_t na, const void *b, size_t nb)
{
    return (uintptr_t)a < (uintptr_t)b + nb && (uintptr_t)b < (uintptr_t)a + na;
}

static double dot(const uint16_t *q, const uint16_t *k, size_t channels)
{
    double sum = 0.0;
    for (size_t c = 0; c < channels; ++c)
        sum += (double)bf16_to_float(q[c]) * bf16_to_float(k[c]);
    return sum;
}

struct spatial_attention {
    const uint16_t *query, *key, *value, *terms;
    uint16_t *staged;
    float *scores;
    size_t rows, height, width, channels, lanes;
    atomic_int failed;
};

static int attend_rows(const struct spatial_attention *a, size_t begin, size_t end, float *scores)
{
    const size_t height = a->height, width = a->width, channels = a->channels;
    const size_t tokens = height * width, axes = height + width;
    const float scale = 1.0f / sqrtf((float)channels);
#ifdef CK_ATTENTION_BF16_AVX2
    const int vector = channels >= 16 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    for (size_t row = begin; row < end; ++row) {
        const size_t base = row / tokens * tokens * channels;
        const uint16_t *q = a->query + row * channels;
        const uint16_t *t = a->terms + row * axes;
#ifdef CK_ATTENTION_BF16_AVX2
        size_t group_end = 0;
        double grouped[4];
#endif
        float largest = -INFINITY;
        for (size_t y = 0, j = 0; y < height; ++y) {
            const float h = bf16_to_float(t[y]);
            for (size_t x = 0; x < width; ++x, ++j) {
                // The reference adds the two stored BF16 terms before the FP32 score.
                const float bias = bf16_to_float(float_to_bf16(h + bf16_to_float(t[height + x])));
                double product;
#ifdef CK_ATTENTION_BF16_AVX2
                if (vector && j >= group_end && tokens - j >= 4) {
                    attention_scores4_bf16_avx2(q, a->key + base + j * channels, channels, channels, grouped);
                    group_end = j + 4;
                }
                if (j < group_end)
                    product = grouped[j - (group_end - 4)];
                else
#endif
                    product = dot(q, a->key + base + j * channels, channels);
                const double score = product * scale + bias;
                if (!isfinite(score) || fabs(score) > FLT_MAX)
                    return -3;
                scores[j] = (float)score;
                if (scores[j] > largest)
                    largest = scores[j];
            }
        }
        double denom = 0.0;
        for (size_t j = 0; j < tokens; ++j) {
            scores[j] = (float)exp((double)scores[j] - largest);
            denom += scores[j];
        }
#ifdef CK_ATTENTION_BF16_AVX2
        if (vector && channels % 16 == 0) {
            const int32_t ranges[4] = {0, (int32_t)tokens, 0, 0};
            float out[128];
            if (!attention_values_bf16_avx2(a->value + base, channels, ranges, scores, channels, denom, out))
                return -3;
            for (size_t c = 0; c < channels; ++c)
                a->staged[row * channels + c] = float_to_bf16(out[c]);
            continue;
        }
#endif
        // Read each value row once while preserving key order per channel.
        double sums[128] = {0};
        for (size_t j = 0; j < tokens; ++j) {
            const uint16_t *v = a->value + base + j * channels;
            for (size_t c = 0; c < channels; ++c)
                sums[c] += (double)scores[j] * bf16_to_float(v[c]);
        }
        for (size_t c = 0; c < channels; ++c) {
            const uint16_t result = float_to_bf16((float)(sums[c] / denom));
            if ((result & 0x7f80u) == 0x7f80u)
                return -3;
            a->staged[row * channels + c] = result;
        }
    }
    return 0;
}

static void attend_lanes(size_t begin, size_t end, void *ctx)
{
    struct spatial_attention *a = ctx;
    const size_t tokens = a->height * a->width;
    for (size_t lane = begin; lane < end; ++lane) {
        if (atomic_load_explicit(&a->failed, memory_order_relaxed))
            return;
        if (attend_rows(a, a->rows * lane / a->lanes,
                        a->rows * (lane + 1) / a->lanes, a->scores + lane * tokens)) {
            atomic_store_explicit(&a->failed, 1, memory_order_relaxed);
            return;
        }
    }
}

int ck_attention_spatial_terms_bf16_checked(
    const uint16_t *query, const uint16_t *key, const uint16_t *value,
    const uint16_t *terms, uint16_t *output, float *scores, uint16_t *staged,
    size_t qkv_elements, size_t term_elements, size_t score_elements,
    size_t planes, size_t height, size_t width, size_t channels)
{
    if (!planes || planes > 1200 || !height || height > 128 || !width || width > 128 ||
        !channels || channels > 128)
        return -2;
    const size_t tokens = height * width, rows = planes * tokens, axes = height + width;
    const size_t lanes = score_elements / tokens;
    if (rows > 64 * 64 * 64 || qkv_elements != rows * channels ||
        term_elements != rows * axes || score_elements % tokens ||
        !lanes || lanes > CK_THREADPOOL_MAX_THREADS || lanes > rows)
        return -2;

    const size_t qkv_bytes = qkv_elements * sizeof(*query);
    const size_t score_bytes = score_elements * sizeof(*scores);
    const void *input[] = {query, key, value, terms};
    const size_t count[] = {qkv_elements, qkv_elements, qkv_elements, term_elements};
    if (!valid_region(output, qkv_elements, sizeof(*output)) ||
        !valid_region(staged, qkv_elements, sizeof(*staged)) ||
        !valid_region(scores, score_elements, sizeof(*scores)) ||
        overlaps(output, qkv_bytes, staged, qkv_bytes) ||
        overlaps(output, qkv_bytes, scores, score_bytes) ||
        overlaps(staged, qkv_bytes, scores, score_bytes))
        return -1;
    for (size_t i = 0; i < 4; ++i) {
        const size_t bytes = count[i] * sizeof(*query);
        if (!valid_region(input[i], count[i], sizeof(*query)) ||
            overlaps(input[i], bytes, output, qkv_bytes) ||
            overlaps(input[i], bytes, staged, qkv_bytes) ||
            overlaps(input[i], bytes, scores, score_bytes))
            return -1;
        const uint16_t *bits = input[i];
        for (size_t j = 0; j < count[i]; ++j)
            if ((bits[j] & 0x7f80u) == 0x7f80u)
                return -3;
    }

    struct spatial_attention attention = {
        query, key, value, terms, staged, scores, rows, height, width, channels, lanes, 0,
    };
    ck_checked_parallel_for(lanes, 1, attend_lanes, &attention);
    if (atomic_load_explicit(&attention.failed, memory_order_relaxed))
        return -3;
    memcpy(output, staged, qkv_bytes);
    return 0;
}
