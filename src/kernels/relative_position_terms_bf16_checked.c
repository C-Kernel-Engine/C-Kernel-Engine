#include "bf16_utils.h"

static int valid(const uint16_t *p, size_t n)
{
    return p && (uintptr_t)p % sizeof(*p) == 0 &&
           (uintptr_t)p <= UINTPTR_MAX - n * sizeof(*p);
}

static int overlaps(const uint16_t *a, size_t na, const uint16_t *b, size_t nb)
{
    return (uintptr_t)a < (uintptr_t)b + nb * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + na * sizeof(*a);
}

static int finite_bf16(const uint16_t *p, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if ((p[i] & 0x7f80u) == 0x7f80u)
            return 0;
    return 1;
}

static uint16_t relative_dot(const uint16_t *q, const uint16_t *table, size_t channels)
{
    double sum = 0.0;
    for (size_t c = 0; c < channels; ++c)
        sum += (double)bf16_to_float(q[c]) * (double)bf16_to_float(table[c]);
    return float_to_bf16((float)sum);
}

int ck_relative_position_terms_bf16_checked(
    const uint16_t *query, const uint16_t *height_table, const uint16_t *width_table,
    uint16_t *terms, size_t query_elements, size_t height_elements, size_t width_elements,
    size_t term_elements, size_t planes, size_t height, size_t width, size_t channels)
{
    if (!planes || planes > 1200 || !height || height > 128 || !width || width > 128 ||
        !channels || channels > 128)
        return -2;
    const size_t pixels = height * width, rows = planes * pixels, stride = height + width;
    if (rows > 64 * 64 * 64 || query_elements != rows * channels ||
        height_elements != (2 * height - 1) * channels ||
        width_elements != (2 * width - 1) * channels || term_elements != rows * stride)
        return -2;
    if (!valid(query, query_elements) || !valid(height_table, height_elements) ||
        !valid(width_table, width_elements) || !valid(terms, term_elements) ||
        overlaps(terms, term_elements, query, query_elements) ||
        overlaps(terms, term_elements, height_table, height_elements) ||
        overlaps(terms, term_elements, width_table, width_elements))
        return -1;
    if (!finite_bf16(query, query_elements) || !finite_bf16(height_table, height_elements) ||
        !finite_bf16(width_table, width_elements))
        return -3;

    for (size_t row = 0; row < rows; ++row) {
        const size_t y = row % pixels / width, x = row % width;
        const uint16_t *q = query + row * channels;
        uint16_t *dst = terms + row * stride;
        // Materialize only the two axes, in key order, not a dense attention bias.
        for (size_t ky = 0; ky < height; ++ky)
            dst[ky] = relative_dot(q, height_table + (y + height - 1 - ky) * channels, channels);
        for (size_t kx = 0; kx < width; ++kx)
            dst[height + kx] = relative_dot(q, width_table + (x + width - 1 - kx) * channels, channels);
    }
    return 0;
}
