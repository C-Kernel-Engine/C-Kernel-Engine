#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "bf16_utils.h"

static int span(const void *ptr, size_t count, size_t width)
{
    return ptr && (uintptr_t)ptr % width == 0 &&
           count <= (UINTPTR_MAX - (uintptr_t)ptr) / width;
}

static int overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes)
{
    return (uintptr_t)a < (uintptr_t)b + b_bytes && (uintptr_t)b < (uintptr_t)a + a_bytes;
}

/* Round softmax to BF16 before ranking. Bias only affects choice. A reserved
 * class produces a zero-weight route, keeping IDs valid for gather kernels.
 * Equal scores prefer the lower ID. Oracle top-k tie order can be backend-specific. */
int ck_softmax_top1_router_bf16_checked(
    const uint16_t *logits, const float *bias, int32_t *expert, float *route,
    size_t rows, size_t classes, size_t logits_elements, size_t skip_last)
{
    if (!rows || !classes || classes > INT32_MAX || rows > SIZE_MAX / classes ||
        logits_elements != rows * classes || skip_last > 1 ||
        (classes == 1 && skip_last) ||
        !span(logits, logits_elements, sizeof(*logits)) || !span(bias, classes, sizeof(*bias)) ||
        !span(expert, rows, sizeof(*expert)) || !span(route, rows, sizeof(*route)))
        return -2;
    const size_t expert_bytes = rows * sizeof(*expert), route_bytes = rows * sizeof(*route);
    if (overlap(expert, expert_bytes, route, route_bytes) ||
        overlap(expert, expert_bytes, logits, logits_elements * sizeof(*logits)) ||
        overlap(expert, expert_bytes, bias, classes * sizeof(*bias)) ||
        overlap(route, route_bytes, logits, logits_elements * sizeof(*logits)) ||
        overlap(route, route_bytes, bias, classes * sizeof(*bias)))
        return -2;
    for (size_t c = 0; c < classes; ++c)
        if (!isfinite(bias[c])) return -3;
    for (size_t i = 0; i < logits_elements; ++i)
        if (!isfinite(bf16_to_float(logits[i]))) return -3;

    for (size_t t = 0; t < rows; ++t) {
        const uint16_t *row = logits + t * classes;
        float max_logit = -INFINITY;
        for (size_t c = 0; c < classes; ++c)
            max_logit = fmaxf(max_logit, bf16_to_float(row[c]));
        float sum = 0.0f;
        for (size_t c = 0; c < classes; ++c)
            sum += expf(bf16_to_float(row[c]) - max_logit);

        float best_score = -INFINITY, best_probability = 0.0f;
        int32_t best_class = 0;
        for (size_t c = 0; c < classes; ++c) {
            const float p = expf(bf16_to_float(row[c]) - max_logit) / sum;
            const float rounded = bf16_to_float(float_to_bf16(p));
            const float score = rounded + bias[c];
            if (score > best_score) {
                best_score = score;
                best_probability = rounded;
                best_class = (int32_t)c;
            }
        }
        const int skip = skip_last && (size_t)best_class == classes - 1;
        expert[t] = skip ? 0 : best_class;
        route[t] = skip ? 0.0f : best_probability;
    }
    return 0;
}
