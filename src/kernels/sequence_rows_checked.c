/* Contiguous, caller-owned tensor operations for fixed-capacity batches. */
#include "checked_float_buffer.h"

static int valid_i32(const int32_t *p, size_t n)
{
    return p && (uintptr_t)p % _Alignof(int32_t) == 0 &&
           n <= SIZE_MAX / sizeof(*p) && (uintptr_t)p <= UINTPTR_MAX - n * sizeof(*p);
}

static int overlap_i32(const int32_t *a, size_t na, const int32_t *b, size_t nb)
{
    return (uintptr_t)a < (uintptr_t)b + nb * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + na * sizeof(*a);
}

/* Each query attends only to its own sequence. Even padding queries need a
 * nonempty range. Pooling discards them and they are never used as keys. */
int ck_prefix_mask_ranges_i32(const int32_t *mask, size_t mask_elements,
                              int32_t *ranges, size_t range_elements,
                              int32_t *spans, size_t span_elements,
                              size_t batch, size_t capacity, size_t pool_first)
{
    if (!batch || !capacity || batch > INT32_MAX / capacity || pool_first > 1 ||
        batch * capacity > SIZE_MAX / 4 || mask_elements != batch * capacity ||
        range_elements != 4 * mask_elements || span_elements != 2 * batch) return -2;
    if (!valid_i32(mask, mask_elements) || !valid_i32(ranges, range_elements) ||
        !valid_i32(spans, span_elements) ||
        overlap_i32(mask, mask_elements, ranges, range_elements) ||
        overlap_i32(mask, mask_elements, spans, span_elements) ||
        overlap_i32(spans, span_elements, ranges, range_elements)) return -1;
    for (size_t t = 0; t < mask_elements; ++t) {
        if (mask[t] != 0 && mask[t] != 1) return -2;
        if (t % capacity == 0 ? !mask[t] : mask[t] > mask[t-1]) return -2;
    }
    for (size_t b = 0; b < batch; ++b) {
        size_t start = b * capacity, end = start;
        while (end < start + capacity && mask[end]) ++end;
        spans[2*b] = (int32_t)start;
        spans[2*b+1] = (int32_t)(pool_first ? start + 1 : end);
        for (size_t t = start; t < start + capacity; ++t) {
            ranges[4*t] = (int32_t)start;
            ranges[4*t+1] = ranges[4*t+2] = ranges[4*t+3] = (int32_t)end;
        }
    }
    return 0;
}

int ck_l2_normalize_rows_f32(const float *input, size_t input_elements,
                             float *output, size_t output_elements,
                             size_t rows, size_t channels)
{
    size_t count;
    if (!ck_checked_span(rows, channels, channels, &count) ||
        input_elements != count || output_elements != count) return -2;
    if (!ck_checked_region(input, count) || !ck_checked_region(output, count) ||
        ck_checked_overlap(input, count, output, count) ||
        !ck_checked_finite(input, count)) return -1;
    for (size_t start = 0; start < count; start += channels) {
        double squares = 0;
        for (size_t c = 0; c < channels; ++c) {
            double value = input[start+c];
            squares += value * value;
        }
        double norm = fmax(sqrt(squares), 1e-12);
        for (size_t c = 0; c < channels; ++c)
            output[start+c] = (float)(input[start+c] / norm);
    }
    return 0;
}
