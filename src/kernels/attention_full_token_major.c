#include "ckernel_attention_full_token_major.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"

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

int attention_full_token_major_f32_checked(
    const float *query, size_t query_elements,
    const float *key, size_t key_elements,
    const float *value, size_t value_elements,
    float *output, size_t output_elements,
    float *scratch, size_t scratch_bytes,
    size_t tokens, size_t heads, size_t head_dim)
{
    size_t width, elements;
    if (!query || !key || !value || !output || !scratch ||
        !checked_geometry(tokens, heads, head_dim, &width, &elements) ||
        query_elements < elements || key_elements < elements ||
        value_elements < elements || output_elements < elements ||
        tokens > scratch_bytes / sizeof(float))
        return -1;

    /* A rejected input never publishes a partially updated output. */
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(query[i]) || !isfinite(key[i]) || !isfinite(value[i]))
            return -1;

    const double scale = 1.0 / sqrt((double)head_dim);
    for (size_t t = 0; t < tokens; ++t)
        for (size_t h = 0; h < heads; ++h)
            for (size_t k = 0; k < tokens; ++k) {
                const double s = score(query + t * width + h * head_dim,
                                       key + k * width + h * head_dim,
                                       head_dim, scale);
                if (!isfinite(s) || fabs(s) > FLT_MAX)
                    return -1;
            }

    for (size_t t = 0; t < tokens; ++t) {
        for (size_t h = 0; h < heads; ++h) {
            const float *q = query + t * width + h * head_dim;
            double maximum = -INFINITY;
            for (size_t k = 0; k < tokens; ++k) {
                const float *kv = key + k * width + h * head_dim;
                const double s = score(q, kv, head_dim, scale);
                scratch[k] = (float)s;
                /* Softmax consumes rounded FP32 scores. Its maximum must be
                 * drawn from those same values: using the unrounded dot can
                 * make even a one-token softmax overflow or underflow. At least
                 * one exponent is then exactly exp(0), and all are in [0, 1]. */
                if ((double)scratch[k] > maximum) maximum = scratch[k];
            }
            double denominator = 0.0;
            for (size_t k = 0; k < tokens; ++k) {
                scratch[k] = (float)exp((double)scratch[k] - maximum);
                denominator += scratch[k];
            }
            for (size_t d = 0; d < head_dim; ++d) {
                double weighted = 0.0;
                for (size_t k = 0; k < tokens; ++k) {
                    volatile double product = (double)scratch[k] *
                        (double)value[k * width + h * head_dim + d];
                    weighted += product;
                }
                output[t * width + h * head_dim + d] = (float)(weighted / denominator);
            }
        }
    }
    return 0;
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

int attention_full_token_major_online_bf16_exp_checked(
    const float *query, size_t query_elements, const float *key, size_t key_elements,
    const float *value, size_t value_elements, float *output, size_t output_elements,
    float *scratch, size_t scratch_bytes, size_t tokens, size_t heads, size_t head_dim)
{
    size_t width, elements;
    if (!checked_geometry(tokens, heads, head_dim, &width, &elements) ||
        tokens > SIZE_MAX-elements || elements+tokens > scratch_bytes/sizeof(float) ||
        query_elements < elements || key_elements < elements ||
        value_elements < elements || output_elements < elements ||
        !float_region(output,elements) || !float_region(scratch,elements+tokens) ||
        float_overlap(output,elements,scratch,elements+tokens))
        return -1;
    const float *inputs[] = {query,key,value};
    for (size_t j = 0; j < 3; ++j) {
        if (!float_region(inputs[j],elements) || float_overlap(output,elements,inputs[j],elements) ||
            float_overlap(scratch,elements+tokens,inputs[j],elements))
            return -1;
        for (size_t i = 0; i < elements; ++i)
            if (!isfinite(inputs[j][i])) return -1;
    }
    float *stage = scratch+tokens;
    const double scale = 1.0/sqrt((double)head_dim);
    for (size_t t = 0; t < tokens; ++t)
        for (size_t h = 0; h < heads; ++h) {
            const size_t offset = h*head_dim;
            const float *q = query+t*width+offset;
            float *dst = stage+t*width+offset;
            memset(dst,0,head_dim*sizeof(float));
            float maximum = -INFINITY, denominator = 0.0f;
            for (size_t start = 0; start < tokens;) {
                const size_t block = tokens-start < 512 ? tokens-start : 512;
                float next_max = maximum;
                for (size_t k = 0; k < block; ++k) {
                    const double s = score(q,key+(start+k)*width+offset,head_dim,scale);
                    if (!isfinite(s) || fabs(s) > FLT_MAX) return -1;
                    scratch[k] = (float)s;
                    if (scratch[k] > next_max) next_max = scratch[k];
                }
                const float carry = expf(maximum-next_max);
                float sum = 0.0f;
                // Only the weighted-value numerator consumes rounded exponentials.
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
                        volatile const double product = (double)scratch[k]*value[(start+k)*width+offset+d];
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
                if (!isfinite(dst[d])) return -1;
            }
        }
    memcpy(output,stage,elements*sizeof(float));
    return 0;
}
