#ifndef CK_CHECKED_BF16_DOT_H
#define CK_CHECKED_BF16_DOT_H

#include "checked_parallel.h"
#include <stdint.h>
#include <string.h>

/* Eight independent double lanes. Each lane sees the same K order on every
 * ISA, including the scalar tail. Parallelize only across output channels. */
struct ck_bf16_projection {
    const float *x;
    const unsigned char *weights;
    float *out;
    size_t width;
    float scale;
    int accumulate;
};

static inline float ck_expand_bf16_bytes(const unsigned char *p)
{
    uint16_t bits;
    memcpy(&bits, p, sizeof(bits));
    uint32_t wide = (uint32_t)bits << 16;
    float value;
    memcpy(&value, &wide, sizeof(value));
    return value;
}

static void ck_bf16_project_range(size_t begin, size_t end, void *opaque)
{
    const struct ck_bf16_projection *job = opaque;
    for (size_t j = begin; j < end; ++j) {
        const unsigned char *w = job->weights + j * job->width * 2;
        double sums[8] = {0};
        size_t k = 0;
        for (; k + 8 <= job->width; k += 8) {
            for (size_t lane = 0; lane < 8; ++lane)
                sums[lane] += (double)job->x[k + lane] * ck_expand_bf16_bytes(w + (k + lane) * 2);
        }
        for (; k < job->width; ++k)
            sums[k % 8] += (double)job->x[k] * ck_expand_bf16_bytes(w + k * 2);
        double sum = 0;
        for (size_t lane = 0; lane < 8; ++lane) sum += sums[lane];
        const float y = (float)sum;
        if (job->accumulate) {
            const volatile float term = job->scale * y;
            job->out[j] += term;
        } else {
            job->out[j] = y;
        }
    }
}

static inline void ck_bf16_project(const float *x, const void *w, float *y,
                                  size_t width, size_t channels, float scale, int accumulate)
{
    struct ck_bf16_projection job = {x, w, y, width, scale, accumulate};
    ck_checked_parallel_for(channels, 64, ck_bf16_project_range, &job);
}
#endif
