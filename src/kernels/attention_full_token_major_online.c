#include "ckernel_attention_full_token_major.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"
#include "checked_parallel.h"

static int checked_geometry(size_t tokens, size_t heads, size_t head_dim,
                            size_t *width, size_t *elements)
{
    if (!tokens || !heads || !head_dim || heads > SIZE_MAX / head_dim)
        return 0;
    *width = heads * head_dim;
    if (tokens > SIZE_MAX / *width)
        return 0;
    *elements = tokens * *width;
    return 1;
}

static double score(const float *query, const float *key, size_t head_dim,
                    double scale)
{
    double sum = 0.0;
    for (size_t d = 0; d < head_dim; ++d) {
        volatile double product = (double)query[d] * (double)key[d];
        sum += product;
    }
    return sum * scale;
}

static int float_region(const float *ptr, size_t count)
{
    return ptr && (uintptr_t)ptr % _Alignof(float) == 0 &&
           count <= (UINTPTR_MAX-(uintptr_t)ptr)/sizeof(float);
}

static int float_overlap(const float *a, size_t ac, const float *b, size_t bc)
{
    return (uintptr_t)a < (uintptr_t)b + bc*sizeof(float) &&
           (uintptr_t)b < (uintptr_t)a + ac*sizeof(float);
}

struct online_attention_job {
    const float *query, *key, *value;
    float *stage;
    size_t tokens, heads, head_dim, width;
    double scale;
    atomic_int failed;
};

enum { ONLINE_BLOCK_KEYS = 512 };

static void online_attention_rows(size_t begin, size_t end, void *opaque)
{
    struct online_attention_job *job = opaque;
    const size_t tokens = job->tokens, heads = job->heads;
    const size_t head_dim = job->head_dim, width = job->width;
    float scratch[ONLINE_BLOCK_KEYS];
    for (size_t row = begin; row < end; ++row) {
        const size_t t = row / heads, offset = (row % heads)*head_dim;
        const float *q = job->query+t*width+offset;
        float *dst = job->stage+t*width+offset;
        memset(dst,0,head_dim*sizeof(float));
        float maximum = -INFINITY, denominator = 0.0f;
        for (size_t start = 0; start < tokens;) {
            const size_t block = tokens-start < ONLINE_BLOCK_KEYS ? tokens-start : ONLINE_BLOCK_KEYS;
            float next_max = maximum;
            for (size_t k = 0; k < block; ++k) {
                const double s = score(q,job->key+(start+k)*width+offset,head_dim,job->scale);
                if (!isfinite(s) || fabs(s) > FLT_MAX) {
                    atomic_store_explicit(&job->failed,1,memory_order_relaxed);
                    return;
                }
                scratch[k] = (float)s;
                if (scratch[k] > next_max) next_max = scratch[k];
            }
            const float carry = expf(maximum-next_max);
            float sum = 0.0f;
            // The denominator uses unrounded exponentials.
            for (size_t k = 0; k < block; ++k) {
                const float e = expf(scratch[k]-next_max);
                sum += e;
                scratch[k] = bf16_to_float(float_to_bf16(e));
            }
            volatile const float old_sum = denominator*carry;
            denominator = old_sum + sum;
            for (size_t d = 0; d < head_dim; ++d) {
                double weighted = 0;
                for (size_t k = 0; k < block; ++k) {
                    volatile const double product = (double)scratch[k]*job->value[(start+k)*width+offset+d];
                    weighted += product;
                }
                volatile const float old_weighted = dst[d]*carry;
                dst[d] = old_weighted + (float)weighted;
            }
            maximum = next_max;
            start += block;
        }
        for (size_t d = 0; d < head_dim; ++d) {
            dst[d] /= denominator;
            if (!isfinite(dst[d])) {
                atomic_store_explicit(&job->failed,1,memory_order_relaxed);
                return;
            }
        }
    }
}

int attention_full_token_major_online_bf16_exp_checked(
    const float *query, size_t query_elements, const float *key, size_t key_elements,
    const float *value, size_t value_elements, float *output, size_t output_elements,
    float *scratch, size_t scratch_bytes, size_t tokens, size_t heads, size_t head_dim)
{
    size_t width, elements;
    if (!checked_geometry(tokens, heads, head_dim, &width, &elements) ||
        elements > scratch_bytes/sizeof(float) ||
        query_elements < elements || key_elements < elements ||
        value_elements < elements || output_elements < elements ||
        !float_region(output,elements) || !float_region(scratch,elements) ||
        float_overlap(output,elements,scratch,elements))
        return -1;
    const float *inputs[] = {query,key,value};
    for (size_t j = 0; j < 3; ++j) {
        if (!float_region(inputs[j],elements) || float_overlap(output,elements,inputs[j],elements) ||
            float_overlap(scratch,elements,inputs[j],elements))
            return -1;
        for (size_t i = 0; i < elements; ++i)
            if (!isfinite(inputs[j][i])) return -1;
    }
    struct online_attention_job job = {query,key,value,scratch,tokens,heads,head_dim,width,
                                       1.0/sqrt((double)head_dim),0};
    ck_checked_parallel_for(tokens*heads,4,online_attention_rows,&job);
    if (atomic_load_explicit(&job.failed,memory_order_relaxed))
        return -1;
    memcpy(output,scratch,elements*sizeof(float));
    return 0;
}
