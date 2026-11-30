/* Materialized BF16 causal GQA with a relative logit band and zero-value sink. */
#include "bf16_utils.h"
#include "checked_float_buffer.h"
#include <string.h>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

typedef struct {
    const void *address;
    size_t bytes;
    size_t alignment;
} attention_span;

static int valid_span(attention_span span)
{
    const uintptr_t start = (uintptr_t)span.address;
    return start && start % span.alignment == 0 && span.bytes <= UINTPTR_MAX - start;
}

static int overlap(attention_span first, attention_span second)
{
    const uintptr_t a = (uintptr_t)first.address, b = (uintptr_t)second.address;
    return a < b + second.bytes && b < a + first.bytes;
}

static int finite_bits(const uint16_t *input, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        if ((input[i] & 0x7f80u) == 0x7f80u) return 0;
    return 1;
}

static inline float rounded_bf16(float value)
{
    return bf16_to_float(float_to_bf16(value));
}

int ck_gqa_relative_sink_checked_bf16(
    const uint16_t *query, size_t query_elements, const uint16_t *key, size_t key_elements,
    const uint16_t *value, size_t value_elements, const uint16_t *relative, size_t relative_elements,
    const uint16_t *sink, size_t sink_elements, uint16_t *output, size_t output_elements,
    float *scores, size_t score_elements, uint16_t *staged, size_t staged_elements,
    size_t tokens, size_t heads, size_t kv_heads, size_t dim, size_t capacity, size_t position,
    size_t relative_extent, size_t window)
{
    if (!tokens || !heads || !kv_heads || heads % kv_heads || !dim || dim > 1024 ||
        heads > 256 || !capacity || capacity > 16384 || position >= capacity ||
        tokens > capacity - position || !relative_extent || relative_extent > 16384 ||
        window > 16384) return -2;
    const size_t queries = tokens * heads;
    size_t output_count, cache_count, bias_count;
    if (!ck_checked_span(queries, dim, dim, &output_count) ||
        !ck_checked_span(kv_heads * capacity, dim, dim, &cache_count) ||
        !ck_checked_span(queries, relative_extent, relative_extent, &bias_count)) return -2;
    const size_t active = position + tokens;
    const size_t visible = window && window < active ? window : active;
    if (query_elements < output_count || key_elements < cache_count || value_elements < cache_count ||
        relative_elements < bias_count || sink_elements < queries || output_elements < output_count ||
        staged_elements < output_count || score_elements < visible) return -2;
    const attention_span spans[] = {
        {query, output_count * 2, 2}, {key, cache_count * 2, 2}, {value, cache_count * 2, 2},
        {relative, bias_count * 2, 2}, {sink, queries * 2, 2}, {output, output_count * 2, 2},
        {scores, visible * sizeof(float), _Alignof(float)}, {staged, output_count * 2, 2},
    };
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i)
        if (!valid_span(spans[i])) return -2;
    for (size_t i = 5; i < sizeof(spans) / sizeof(spans[0]); ++i)
        for (size_t j = 0; j < i; ++j)
            if (overlap(spans[i], spans[j])) return -2;
    if (!finite_bits(query, output_count) || !finite_bits(relative, bias_count) ||
        !finite_bits(sink, queries)) return -3;
    for (size_t head = 0; head < kv_heads; ++head)
        if (!finite_bits(key + head * capacity * dim, active * dim) ||
            !finite_bits(value + head * capacity * dim, active * dim)) return -3;

    const float scale = 1.0f / sqrtf((float)dim);
    for (size_t row = 0; row < queries; ++row) {
        const size_t current = position + row / heads;
        const size_t start = window && current >= window ? current + 1 - window : 0;
        const size_t count = current - start + 1;
        const size_t kv_head = (row % heads) / (heads / kv_heads);
        const uint16_t *key_rows = key + (kv_head * capacity + start) * dim;
        const uint16_t *value_rows = value + (kv_head * capacity + start) * dim;
        const float sink_logit = bf16_to_float(sink[row]);
        float maximum = sink_logit;
        for (size_t index = 0; index < count; ++index) {
            float dot = 0.0f;
            for (size_t channel = 0; channel < dim; ++channel)
                dot += bf16_to_float(query[row * dim + channel]) *
                       bf16_to_float(key_rows[index * dim + channel]);
            const size_t distance = count - index - 1;
            const float bias = distance < relative_extent
                ? bf16_to_float(relative[row * relative_extent + distance]) : 0.0f;
            const uint16_t score_bits = float_to_bf16(rounded_bf16(rounded_bf16(dot) * scale) + bias);
            if ((score_bits & 0x7f80u) == 0x7f80u) return -3;
            const float score = bf16_to_float(score_bits);
            scores[index] = score;
            if (score > maximum) maximum = score;
        }

        float denominator = 0.0f;
        for (size_t index = 0; index < count; ++index) {
            scores[index] = expf(scores[index] - maximum);
            denominator += scores[index];
        }
        denominator += expf(sink_logit - maximum);
        for (size_t index = 0; index < count; ++index)
            scores[index] = rounded_bf16(scores[index] / denominator);

        for (size_t channel = 0; channel < dim; ++channel) {
            float sum = 0.0f;
            for (size_t index = 0; index < count; ++index)
                sum += scores[index] * bf16_to_float(value_rows[index * dim + channel]);
            const uint16_t result = float_to_bf16(sum);
            if ((result & 0x7f80u) == 0x7f80u) return -3;
            staged[row * dim + channel] = result;
        }
    }
    memcpy(output, staged, output_count * sizeof(*output));
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
