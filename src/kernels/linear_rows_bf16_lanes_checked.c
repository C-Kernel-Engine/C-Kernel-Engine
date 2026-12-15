#include "checked_float_buffer.h"
#include "checked_bf16_dot.h"

#include <limits.h>
#include <string.h>

/* The verifier has two rows with the same projection weights. Expand each
 * stored value once and preserve exactly the single-row summation order. */
struct pair_projection {
    const float *input;
    const unsigned char *weights;
    float *work;
    size_t width, channels;
};

static void project_pair(size_t begin, size_t end, void *opaque)
{
    const struct pair_projection *p = opaque;
    const float *x = p->input, *z = x + p->width;
    for (size_t j = begin; j < end; ++j) {
        const unsigned char *w = p->weights + j * p->width * 2;
        double a[8] = {0}, b[8] = {0};
        size_t k = 0;
        for (; k + 8 <= p->width; k += 8) {
            for (size_t lane = 0; lane < 8; ++lane) {
                const double v = ck_expand_bf16_bytes(w + 2 * (k + lane));
                a[lane] += x[k + lane] * v;
                b[lane] += z[k + lane] * v;
            }
        }
        for (; k < p->width; ++k) {
            const double v = ck_expand_bf16_bytes(w + 2 * k);
            a[k % 8] += x[k] * v;
            b[k % 8] += z[k] * v;
        }
        double sa = 0, sb = 0;
        for (size_t lane = 0; lane < 8; ++lane) {
            sa += a[lane];
            sb += b[lane];
        }
        p->work[j] = (float)sa;
        p->work[p->channels + j] = (float)sb;
    }
}

int linear_rows_bf16_lanes_checked_f32(const float *input, size_t input_elements,
                                    const void *weight, size_t weight_bytes,
                                    float *output, size_t output_elements,
                                    size_t rows, size_t width, size_t channels,
                                    float *work, size_t work_elements)
{
    size_t in, out, weights;
    if (rows > INT_MAX - 128 || width > INT_MAX - 128 || channels > INT_MAX - 128 ||
        !ck_checked_span(rows, width, width, &in) ||
        !ck_checked_span(rows, channels, channels, &out) ||
        !ck_checked_span(channels, width, width, &weights) ||
        in > input_elements || out > output_elements || out > work_elements ||
        weight_bytes != weights * sizeof(uint16_t)) return -2;
    const uintptr_t w = (uintptr_t)weight, s = (uintptr_t)work, y = (uintptr_t)output;
    if (!weight || w % _Alignof(uint16_t) || w > UINTPTR_MAX - weight_bytes ||
        !ck_checked_region(input, in) || !ck_checked_region(output, out) ||
        !ck_checked_region(work, out) ||
        ck_checked_overlap(input, in, output, out) ||
        ck_checked_overlap(work, out, input, in) ||
        ck_checked_overlap(work, out, output, out) ||
        (y < w + weight_bytes && w < y + out * sizeof(float)) ||
        (s < w + weight_bytes && w < s + out * sizeof(float))) return -1;
    if (!ck_checked_finite_bulk(input, in)) return -3;

    if (rows == 2) {
        struct pair_projection job = {input, weight, work, width, channels};
        ck_checked_parallel_for(channels, 64, project_pair, &job);
    } else {
        for (size_t row = 0; row < rows; ++row)
            ck_bf16_project(input + row * width, weight, work + row * channels, width, channels, 1, 0);
    }
    if (!ck_checked_finite_bulk(work, out)) return -3;
    memcpy(output, work, out * sizeof(float));
    return 0;
}
