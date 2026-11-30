#include "bf16_utils.h"

#include <float.h>
#include <math.h>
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

int ck_attention_spatial_terms_bf16_checked(
    const uint16_t *query, const uint16_t *key, const uint16_t *value,
    const uint16_t *terms, uint16_t *output, float *scores, uint16_t *staged,
    size_t qkv_elements, size_t term_elements, size_t score_elements,
    size_t planes, size_t height, size_t width, size_t channels)
{
    if (!planes || planes > 384 || !height || height > 64 || !width || width > 64 ||
        !channels || channels > 128)
        return -2;
    const size_t tokens = height * width, rows = planes * tokens, axes = height + width;
    if (rows > 64 * 64 * 64 || qkv_elements != rows * channels ||
        term_elements != rows * axes || score_elements != tokens)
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

    const float scale = 1.0f / sqrtf((float)channels);
    for (size_t row = 0; row < rows; ++row) {
        const size_t base = row / tokens * tokens * channels;
        const uint16_t *q = query + row * channels;
        const uint16_t *t = terms + row * axes;
        float largest = -INFINITY;
        for (size_t y = 0, j = 0; y < height; ++y) {
            const float h = bf16_to_float(t[y]);
            for (size_t x = 0; x < width; ++x, ++j) {
                // The reference adds the two stored BF16 terms before the FP32 score.
                const float bias = bf16_to_float(float_to_bf16(h + bf16_to_float(t[height + x])));
                const double score = dot(q, key + base + j * channels, channels) * scale + bias;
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
        for (size_t c = 0; c < channels; ++c) {
            double sum = 0.0;
            for (size_t j = 0; j < tokens; ++j)
                sum += (double)scores[j] * bf16_to_float(value[base + j * channels + c]);
            const uint16_t result = float_to_bf16((float)(sum / denom));
            if ((result & 0x7f80u) == 0x7f80u)
                return -3;
            staged[row * channels + c] = result;
        }
    }
    memcpy(output, staged, qkv_bytes);
    return 0;
}
