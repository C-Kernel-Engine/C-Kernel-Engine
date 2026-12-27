/* FP32 token-major Q/K/V, head-major cache. Keep each head's existing
 * online softmax and its physical traversal order, including after wrap. */
#include "checked_parallel.h"
#include <math.h>
#include <string.h>

struct ring_job {
    const float *q, *keys, *values;
    float *out;
    int heads, kv_heads, dim, capacity, first;
    float scale;
};

static void ring_heads(size_t begin, size_t end, void *opaque)
{
    const struct ring_job *job = opaque;
    for (size_t i = begin; i < end; ++i) {
        const size_t row = i / job->heads;
        const size_t head = i % job->heads;
        const size_t kv = head / (job->heads / job->kv_heads);
        const size_t offset = kv * job->capacity * job->dim;
        attention_flash_decode(job->out + i * job->dim, job->q + i * job->dim,
                               job->keys + offset, job->values + offset,
                               1, job->first + (int)row, 1, job->dim, job->scale);
    }
}

void attention_gqa_ring_append_f32(const float *q, const float *k, const float *v,
                                   float *keys, float *values, float *out,
                                   int rows, int heads, int kv_heads, int dim,
                                   int pos, int capacity)
{
    if (!q || !k || !v || !keys || !values || !out || rows <= 0 ||
        heads <= 0 || kv_heads <= 0 || heads % kv_heads || dim <= 0 ||
        capacity <= 0 || pos < 0 || pos > INT_MAX - rows) return;
    const size_t max_rows = SIZE_MAX / sizeof(float) / dim;
    if ((size_t)rows > max_rows / heads || (size_t)capacity > max_rows / kv_heads) return;
    const size_t stride = (size_t)heads * dim;
    struct ring_job job = {q, keys, values, out, heads, kv_heads, dim,
                           capacity, 0, 1.0f / sqrtf((float)dim)};
    for (int start = 0; start < rows; ) {
        const int current = pos + start;
        /* An unused suffix can be populated at once. Each query still reads
         * just its prefix. In a full ring, readers must finish before the
         * next overwrite, so parallelize heads within that query only. */
        const int unused = capacity - current;
        const int count = unused <= 0 ? 1 : (unused < rows-start ? unused : rows-start);
        for (int r = start; r < start + count; ++r) {
            const int slot = (pos+r) % capacity;
            for (int h = 0; h < kv_heads; ++h) {
                const size_t src = ((size_t)r * kv_heads + h) * dim;
                const size_t dst = ((size_t)h * capacity + slot) * dim;
                memcpy(keys + dst, k + src, (size_t)dim * sizeof(float));
                memcpy(values + dst, v + src, (size_t)dim * sizeof(float));
            }
        }
        job.first = current < capacity ? current + 1 : capacity;
        job.q = q + start * stride;
        job.out = out + start * stride;
        const size_t tasks = (size_t)count * heads;
        if (tasks <= 2047u / (job.first + (size_t)count - 1))
            ring_heads(0, tasks, &job);
        else
            ck_checked_parallel_for(tasks, count == 1 ? 1 : 8, ring_heads, &job);
        start += count;
    }
}
