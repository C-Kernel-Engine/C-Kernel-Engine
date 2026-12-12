#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"

static float rounded(float value)
{
    return bf16_to_float(float_to_bf16(value));
}

static int valid_span(const uint16_t *ptr, size_t count)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           count <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(*ptr);
}

static int overlap(const uint16_t *a, size_t a_count, const uint16_t *b, size_t b_count)
{
    return (uintptr_t)a < (uintptr_t)b + b_count * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + a_count * sizeof(*a);
}

static int normalize(uint16_t *row, size_t dim, float target, float temperature)
{
    double square_sum = 0.0;
    for (size_t d = 0; d < dim; ++d) {
        const float x = bf16_to_float(row[d]);
        if (!isfinite(x)) return 0;
        square_sum += (double)x * x;
    }
    const float norm = fmaxf(rounded((float)sqrt(square_sum)), 1.0f / 128.0f);
    /* The BF16 reciprocal rounds before the scalar multiply. */
    const float scale = rounded(target * rounded(1.0f / norm));
    for (size_t d = 0; d < dim; ++d) {
        const float x = rounded(bf16_to_float(row[d]) * scale);
        row[d] = float_to_bf16(x * temperature);
        if (!isfinite(bf16_to_float(row[d]))) return 0;
    }
    return 1;
}

/* Add grouped residuals to a packed temporal mixer and normalize each head.
 * The query residual is the BF16 average of raw query and its repeated key;
 * the key residual is the mean of that group's rounded query residuals. */
int ck_gqa_mix_l2_bf16_checked(
    const uint16_t *query, const uint16_t *key, const uint16_t *mixed, const uint16_t *temperature,
    uint16_t *query_out, uint16_t *key_out, uint16_t *stage,
    size_t rows, size_t heads, size_t kv_heads, size_t dim,
    size_t query_elements, size_t key_elements, size_t mixed_elements)
{
    if (!rows || !heads || !kv_heads || !dim || heads % kv_heads ||
        rows > SIZE_MAX / heads || rows * heads > SIZE_MAX / dim)
        return -2;
    const size_t q = rows * heads * dim;
    const size_t k = rows * kv_heads * dim;
    if (q > SIZE_MAX - k || q != query_elements || k != key_elements || q + k != mixed_elements)
        return -2;
    const uint16_t *reads[] = {query, key, mixed, temperature};
    const size_t read_counts[] = {q, k, q + k, kv_heads};
    const uint16_t *writes[] = {query_out, key_out, stage};
    const size_t write_counts[] = {q, k, q + k};
    for (size_t i = 0; i < 3; ++i) {
        if (!valid_span(writes[i], write_counts[i])) return -2;
        for (size_t j = 0; j < i; ++j)
            if (overlap(writes[i], write_counts[i], writes[j], write_counts[j])) return -2;
        for (size_t j = 0; j < 4; ++j)
            if (!valid_span(reads[j], read_counts[j]) ||
                overlap(writes[i], write_counts[i], reads[j], read_counts[j])) return -2;
    }

    const size_t group = heads / kv_heads;
    const size_t q_width = heads * dim, k_width = kv_heads * dim;
    const float target = sqrtf((float)dim);
    for (size_t t = 0; t < rows; ++t) {
        const uint16_t *m = mixed + t * (q_width + k_width);
        uint16_t *qs = stage + t * q_width;
        uint16_t *ks = stage + q + t * k_width;
        for (size_t h = 0; h < kv_heads; ++h) {
            for (size_t d = 0; d < dim; ++d) {
                const float key_value = bf16_to_float(key[t * k_width + h * dim + d]);
                double mean = 0.0;
                for (size_t j = 0; j < group; ++j) {
                    const size_t p = (h * group + j) * dim + d;
                    const float raw = bf16_to_float(query[t * q_width + p]);
                    const float residual = rounded(rounded(raw + key_value) * 0.5f);
                    mean += residual;
                    qs[p] = float_to_bf16(bf16_to_float(m[p]) + residual);
                }
                const size_t p = h * dim + d;
                ks[p] = float_to_bf16(bf16_to_float(m[q_width + p]) + rounded((float)(mean / group)));
            }
        }
        for (size_t h = 0; h < heads; ++h)
            if (!normalize(qs + h * dim, dim, target, 1.0f)) return -3;
        for (size_t h = 0; h < kv_heads; ++h)
            if (!normalize(ks + h * dim, dim, target, bf16_to_float(temperature[h]))) return -3;
    }
    memcpy(query_out, stage, q * sizeof(*stage));
    memcpy(key_out, stage + q, k * sizeof(*stage));
    return 0;
}
