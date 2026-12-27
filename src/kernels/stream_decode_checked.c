#include "checked_float_buffer.h"
#include <string.h>

static int read_span(const float *x, size_t available, size_t n, float *out, size_t m)
{
    return available >= n && ck_checked_region(x,n) && !ck_checked_overlap(x,n,out,m);
}

int embedding_streams4_checked_f32(
    const int32_t *tokens, size_t tokens_elements, const float *table, size_t table_elements,
    float *output, size_t output_elements, size_t vocab, size_t width)
{
    size_t n, m;
    if (!ck_checked_span(vocab,width,width,&n) || !ck_checked_span(4,width,width,&m) ||
        output_elements < m || !ck_checked_region(output,m) ||
        !read_span((const float *)(const void *)tokens,tokens_elements,1,output,m) ||
        !read_span(table,table_elements,n,output,m) || *tokens < 0 || (size_t)*tokens >= vocab)
        return -1;
    const float *row = table + (size_t)*tokens*width;
    if (!ck_checked_finite(row,width)) return -3;
    for (size_t s = 0; s < 4; ++s) memcpy(output+s*width,row,width*sizeof(float));
    return 0;
}

int stream_projection4_checked_f32(
    const float *streams, size_t streams_elements, const float *weight, size_t weight_elements,
    float *output, size_t output_elements, size_t width)
{
    size_t n, m;
    if (!ck_checked_span(4,width,width,&n) || !ck_checked_span(24,n,n,&m) ||
        output_elements < 24 || !ck_checked_region(output,24) ||
        !read_span(streams,streams_elements,n,output,24) || !read_span(weight,weight_elements,m,output,24))
        return -1;
    double ss = 0;
    for (size_t j = 0; j < n; ++j) ss += (double)streams[j]*streams[j];
    double inv = 1/sqrt(ss/n + 1e-6);
    float tmp[24];
    for (size_t i = 0; i < 24; ++i) {
        double sum = 0;
        for (size_t j = 0; j < n; ++j) sum += (double)streams[j]*weight[i*n+j];
        tmp[i] = (float)(sum*inv);
        if (!isfinite(tmp[i])) return -3;
    }
    memcpy(output,tmp,sizeof(tmp));
    return 0;
}

/* Dense reference bank for bounded single-token replay. Last slot is shared.
 * Each slot contains [gate,up,down-transposed] in inner-major order. */
int routed_clamped_bank_checked_f32(
    const float *hidden, size_t hidden_elements, const int32_t *ids, size_t ids_elements,
    const float *routes, size_t routes_elements, const float *bank, size_t bank_elements,
    float *output, size_t output_elements, size_t width, size_t inner, size_t slots, size_t top_k)
{
    size_t matrix, n;
    if (!width || width > 4096 || !top_k || top_k >= slots ||
        !ck_checked_span(inner,width,width,&matrix) ||
        !ck_checked_span(slots,3*matrix,3*matrix,&n) ||
        output_elements < width || !ck_checked_region(output,width) ||
        !read_span(hidden,hidden_elements,width,output,width) ||
        !read_span((const float *)(const void *)ids,ids_elements,top_k,output,width) ||
        !read_span(routes,routes_elements,top_k,output,width) ||
        !read_span(bank,bank_elements,n,output,width) ||
        !ck_checked_finite(hidden,width) || !ck_checked_finite(routes,top_k)) return -1;
    double acc[4096] = {0};
    for (size_t r = 0; r <= top_k; ++r) {
        size_t slot = slots-1;
        if (r < top_k) {
            if (ids[r] < 0 || (size_t)ids[r] >= slots-1) return -2;
            slot = (size_t)ids[r];
        }
        const float *w = bank + slot*3*matrix;
        if (!ck_checked_finite(w,3*matrix)) return -3;
        for (size_t i = 0; i < inner; ++i) {
            const float *row = w + i*width;
            double gate = 0, up = 0;
            for (size_t j = 0; j < width; ++j) {
                gate += (double)hidden[j]*row[j];
                up += (double)hidden[j]*row[matrix+j];
            }
            gate = fmin(10,gate);
            up = fmax(-10,fmin(10,up));
            double v = gate/(1+exp(-gate))*up*(r < top_k ? routes[r] : 1);
            for (size_t j = 0; j < width; ++j) acc[j] += v*row[2*matrix+j];
        }
    }
    for (size_t j = 0; j < width; ++j) if (!isfinite((float)acc[j])) return -3;
    for (size_t j = 0; j < width; ++j) output[j] = (float)acc[j];
    return 0;
}
