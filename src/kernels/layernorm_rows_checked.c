#include "ckernel_normalization_checked.h"
#include "ckernel_engine.h"
#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include <limits.h>
#include <string.h>

int layernorm_rows_checked_workspace(size_t rows, size_t channels, size_t *elements) {
    /* Keep the legacy provider's signed loop indices below addition overflow. */
    if (!elements || !rows || !channels || channels > (size_t)INT_MAX - 8 ||
        channels > SIZE_MAX - 2 || rows > SIZE_MAX / (channels + 2) ||
        rows * (channels + 2) > SIZE_MAX / sizeof(float)) return -2;
    *elements = rows * (channels + 2);
    return 0;
}

struct norm_rows {
    const float *input, *gamma, *beta;
    float *scratch, *means, *rstd;
    size_t stride, channels;
    float epsilon;
};
static void normalize_range(size_t begin,size_t end,void *opaque)
{
    const struct norm_rows *a=opaque;
    for (size_t r=begin; r<end; ++r)
        ck_layernorm_row_fixed_chunk4_f32(a->input+r*a->stride,a->gamma,a->beta,
            a->scratch+r*a->channels,a->means+r,a->rstd+r,(int)a->channels,a->epsilon);
}

static int norm_impl(const float *input, size_t input_elements, size_t input_stride,
    const float *gamma, size_t gamma_elements, const float *beta, size_t beta_elements,
    float *output, size_t output_elements, size_t output_stride,
    float *scratch, size_t scratch_elements, size_t rows, size_t channels, float epsilon, int pool) {
    size_t ni, no, ns;
    if (layernorm_rows_checked_workspace(rows, channels, &ns) ||
        !ck_checked_span(rows, channels, input_stride, &ni) ||
        !ck_checked_span(rows, channels, output_stride, &no) ||
        input_elements < ni || output_elements < no || gamma_elements < channels ||
        beta_elements < channels || scratch_elements < ns) return -2;
    if (!isfinite(epsilon) || epsilon <= 0 || !ck_checked_region(input, ni) ||
        !ck_checked_region(output, no) || !ck_checked_region(gamma, channels) ||
        !ck_checked_region(beta, channels) || !ck_checked_region(scratch, ns)) return -1;
    if (ck_checked_overlap(output, no, input, ni) ||
        ck_checked_overlap(output, no, gamma, channels) ||
        ck_checked_overlap(output, no, beta, channels) ||
        ck_checked_overlap(output, no, scratch, ns) ||
        ck_checked_overlap(scratch, ns, input, ni) ||
        ck_checked_overlap(scratch, ns, gamma, channels) ||
        ck_checked_overlap(scratch, ns, beta, channels)) return -1;
    if (!ck_checked_finite_bulk(gamma, channels) || !ck_checked_finite_bulk(beta, channels)) return -3;
    for (size_t r = 0; r < rows; ++r)
        if (!ck_checked_finite_bulk(input + r * input_stride, channels)) return -3;
    float *means = scratch + rows * channels;
    float *rstd = means + rows;
    struct norm_rows work = {input,gamma,beta,scratch,means,rstd,input_stride,channels,epsilon};
    if (pool) ck_checked_parallel_for(rows,8,normalize_range,&work);
    else normalize_range(0,rows,&work);
    if (!ck_checked_finite_bulk(means,rows) || !ck_checked_finite_bulk(rstd,rows) ||
        !ck_checked_finite_bulk(scratch,rows*channels)) return -4;
    for (size_t r = 0; r < rows; ++r)
        memcpy(output + r * output_stride, scratch + r * channels, channels * sizeof(float));
    return 0;
}

int layernorm_rows_checked_f32(const float *input, size_t input_elements, size_t input_stride,
    const float *gamma, size_t gamma_elements, const float *beta, size_t beta_elements,
    float *output, size_t output_elements, size_t output_stride,
    float *scratch, size_t scratch_elements, size_t rows, size_t channels, float epsilon)
{ return norm_impl(input,input_elements,input_stride,gamma,gamma_elements,beta,beta_elements,output,output_elements,output_stride,scratch,scratch_elements,rows,channels,epsilon,0); }

int ck_layernorm_rows_pool_f32(const float *input, size_t input_elements, size_t input_stride,
    const float *gamma, size_t gamma_elements, const float *beta, size_t beta_elements,
    float *output, size_t output_elements, size_t output_stride,
    float *scratch, size_t scratch_elements, size_t rows, size_t channels, float epsilon)
{ return norm_impl(input,input_elements,input_stride,gamma,gamma_elements,beta,beta_elements,output,output_elements,output_stride,scratch,scratch_elements,rows,channels,epsilon,1); }
