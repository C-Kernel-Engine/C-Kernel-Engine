#include <stddef.h>
#include <stdint.h>

/* Read verified (draft, target) pairs. A leading run of (-1, -1) denotes
 * an incomplete history. The caller owns the decision to retire the draft. */
int ck_speculative_acceptance_window_i32_checked(
    const int32_t *pairs, int32_t *output, size_t window, size_t minimum_hits,
    size_t pair_elements, size_t output_elements)
{
    const uintptr_t in = (uintptr_t)pairs, out = (uintptr_t)output;
    if (!pairs || !output || in % sizeof(*pairs) || out % sizeof(*output) ||
        !window || window > 65536 || minimum_hits > window ||
        pair_elements != 2 * window || output_elements != 1 ||
        pair_elements > (UINTPTR_MAX - in) / sizeof(*pairs) ||
        out > UINTPTR_MAX - sizeof(*output) ||
        (out < in + pair_elements * sizeof(*pairs) && in < out + sizeof(*output)))
        return -2;

    size_t hits = 0, seen = 0;
    for (size_t i = 0; i < window; ++i) {
        const int32_t draft = pairs[2 * i], target = pairs[2 * i + 1];
        if (!seen && draft == -1 && target == -1)
            continue;
        if (draft < 0 || target < 0)
            return -3;
        hits += draft == target;
        ++seen;
    }
    *output = seen == window && hits < minimum_hits;
    return 0;
}
