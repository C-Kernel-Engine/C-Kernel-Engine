#include "checked_float_buffer.h"
#include <string.h>
#include "mx_cache_rounding.h"

/* One decode step. The caller commits the candidate only after the complete
 * graph succeeds. Cache order: cursor, local ring, completed vectors, pending
 * compressor rows. Sparse compression stores [main,index] adjacent per row.
 * All sizes below count float32 elements (position is one int32). */
static double dot(const float *x, const float *y, size_t n)
{
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += (double)x[i]*y[i];
    return s;
}

static void normalize(float *x, const float *gamma, size_t n)
{
    double r = 1.0/sqrt(dot(x,x,n)/n + 1e-6);
    for (size_t j = 0; j < n; ++j) x[j] = (float)(x[j]*r*(gamma ? gamma[j] : 1));
}

static void rotate(float *x, const float *freq, size_t pairs, double pos)
{
    for (size_t i = 0; i < pairs; ++i) {
        double a = x[2*i], b = x[2*i+1], angle = pos*freq[i];
        double c = cos(angle), s = sin(angle);
        x[2*i] = (float)(a*c-b*s);
        x[2*i+1] = (float)(a*s+b*c);
    }
}

/* Each pending row is [values, logits]. With overlap the previous group's
 * first channel bank and this group's second bank compete in one softmax.
 * The first group has no predecessor. */
static void compress(float *dst, const float *pending, size_t ratio,
                     size_t width, size_t group)
{
    size_t banks = ratio == 4 ? 2 : 1;
    size_t start = banks == 2 && group == 0 ? ratio : 0;
    size_t channels = banks*width;
    for (size_t j = 0; j < width; ++j) {
        double maximum = -INFINITY, mass = 0, sum = 0;
        for (size_t t = start; t < banks*ratio; ++t) {
            const float *v = pending + t*2*channels + (t/ratio)*width + j;
            double score = v[channels], next = fmax(maximum, score);
            double old = exp(maximum-next), add = exp(score-next);
            sum = old*sum + add*v[0];
            mass = old*mass + add;
            maximum = next;
        }
        dst[j] = (float)(sum/mass);
    }
}

static void select_blocks(const float *keys, size_t count, size_t stride,
                          const float *queries, const float *weights,
                          size_t heads, size_t dim, size_t k, size_t *ids)
{
    double scores[512];
    for (size_t i = 0; i < count; ++i) {
        double score = 0;
        for (size_t h = 0; h < heads; ++h)
            score += weights[h]*fmax(0, dot(queries+h*dim, keys+i*stride, dim));
        /* Common positive score scale does not affect ranking. Earlier wins ties. */
        size_t slot = i < k ? i : k;
        while (slot && score > scores[slot-1]) {
            if (slot < k) {
                scores[slot] = scores[slot-1];
                ids[slot] = ids[slot-1];
            }
            --slot;
        }
        if (slot < k) {
            scores[slot] = score;
            ids[slot] = i;
        }
    }
}

static int window_step(int mx,
    const int32_t *position, size_t position_elements,
    const float *queries, size_t queries_elements,
    const float *features, size_t features_elements,
    const float *cache, size_t cache_elements,
    const float *params, size_t params_elements,
    float *output, size_t output_elements,
    float *candidate, size_t candidate_elements,
    size_t heads, size_t dim, size_t index_heads, size_t index_dim,
    size_t pairs, size_t window, size_t capacity, size_t ratio, size_t top_k)
{
    if (!heads || heads > 128 || !dim || dim > 512 || !pairs || pairs > dim/2 ||
        !window || window > 4096 || !capacity || capacity > 1048576 ||
        (ratio != 0 && ratio != 4 && ratio != 128) ||
        (ratio == 4 ? (!index_heads || index_heads > 64 || index_dim > 128 ||
                       pairs > index_dim/2 || !top_k || top_k > 512)
                    : (index_heads || index_dim || top_k))) return -2;
    if (mx && (dim <= 2*pairs || (dim-2*pairs)%64 ||
        (index_dim && (index_dim%32 || (index_dim & (index_dim-1)))))) return -2;
    size_t stride = dim+index_dim, banks = ratio == 4 ? 2 : 1;
    size_t channels = ratio ? banks*stride : 0;
    size_t blocks = ratio ? capacity/ratio : 0;
    size_t state = 1 + window*dim + blocks*stride + 2*banks*ratio*channels;
    size_t nq = heads*dim + index_heads*index_dim;
    size_t nf = dim + 2*channels + index_heads;
    size_t np = pairs + heads + dim + (ratio ? stride : 0) + ratio*channels;
    if (!position_elements || queries_elements < nq || features_elements < nf ||
        cache_elements < state || params_elements < np || output_elements < heads*dim ||
        candidate_elements < state) return -2;
    const float *inputs[] = {(const float *)(const void *)position, queries, features, cache, params};
    size_t sizes[] = {1, nq, nf, state, np};
    if (!ck_checked_region(candidate,state) || !ck_checked_region(output,heads*dim) ||
        ck_checked_overlap(candidate,state,output,heads*dim)) return -1;
    for (size_t i = 0; i < 5; ++i) {
        if (!ck_checked_region(inputs[i],sizes[i]) ||
            ck_checked_overlap(inputs[i],sizes[i],candidate,state) ||
            ck_checked_overlap(inputs[i],sizes[i],output,heads*dim)) return -1;
        if (i && !ck_checked_finite(inputs[i],sizes[i])) return -3;
    }
    if (*position < 0 || (size_t)*position >= capacity || cache[0] != (float)*position) return -2;
    size_t pos = (size_t)*position;
    const float *sink = params+pairs, *gamma = sink+heads;
    float *ring = candidate+1, *history = ring+window*dim;
    float *pending = history+blocks*stride;
    memcpy(candidate,cache,state*sizeof(float));
    candidate[0] = (float)(pos+1);
    float *local = ring+(pos%window)*dim;
    memcpy(local,features,dim*sizeof(float));
    normalize(local,gamma,dim);
    rotate(local+dim-2*pairs,params,pairs,pos);
    if (mx && mx_kv(local,dim,2*pairs)) return -3;
    size_t count = ratio ? (pos+1)/ratio : 0;
    if (ratio) {
        size_t t = pos%ratio;
        float *row = pending+2*channels*((banks-1)*ratio+t);
        const float *ape = gamma+dim+stride+t*channels;
        memcpy(row,features+dim,2*channels*sizeof(float));
        for (size_t i = 0; i < channels; ++i) row[channels+i] += ape[i];
        if (!ck_checked_finite(row,2*channels)) return -3;
        if (t+1 == ratio) {
            float *dst = history+(count-1)*stride;
            compress(dst,pending,ratio,stride,count-1);
            normalize(dst,gamma+dim,dim);
            rotate(dst+dim-2*pairs,params,pairs,pos+1-ratio);
            if (mx && mx_kv(dst,dim,2*pairs)) return -3;
            if (index_dim) {
                normalize(dst+dim,gamma+2*dim,index_dim);
                rotate(dst+stride-2*pairs,params,pairs,pos+1-ratio);
                if (mx && mx_index(dst+dim,index_dim)) return -3;
                memcpy(pending,pending+2*ratio*channels,2*ratio*channels*sizeof(float));
            }
        }
    }
    if (!ck_checked_finite(candidate,state)) return -3;
    size_t ids[512];
    if (index_dim && count > top_k) {
        float iq[64*128];
        memcpy(iq,queries+heads*dim,index_heads*index_dim*sizeof(float));
        for (size_t h = 0; h < index_heads; ++h)
            rotate(iq+(h+1)*index_dim-2*pairs,params,pairs,pos);
        if (mx) for (size_t h = 0; h < index_heads; ++h)
            if (mx_index(iq+h*index_dim,index_dim)) return -3;
        if (!ck_checked_finite(iq,index_heads*index_dim)) return -3;
        select_blocks(history+dim,count,stride,iq,features+dim+2*channels,
                      index_heads,index_dim,top_k,ids);
    }
    size_t visible = index_dim && count > top_k ? top_k : count;
    size_t recent = pos+1 < window ? pos+1 : window;
    for (size_t h = 0; h < heads; ++h) {
        float q[512];
        double acc[512] = {0}, maximum = sink[h], mass = 1;
        memcpy(q,queries+h*dim,dim*sizeof(float));
        normalize(q,NULL,dim);
        rotate(q+dim-2*pairs,params,pairs,pos);
        for (size_t t = 0; t < recent+visible; ++t) {
            const float *v;
            if (t < recent) v = ring + ((pos+1-recent+t)%window)*dim;
            else {
                size_t block = t-recent;
                if (visible < count) block = ids[block];
                v = history+block*stride;
            }
            double score = dot(q,v,dim)/sqrt((double)dim), next = fmax(maximum,score);
            double old = exp(maximum-next), add = exp(score-next);
            for (size_t j = 0; j < dim; ++j) acc[j] = old*acc[j]+add*v[j];
            mass = old*mass+add;
            maximum = next;
        }
        float *o = output+h*dim;
        for (size_t j = 0; j < dim; ++j) o[j] = (float)(acc[j]/mass);
        rotate(o+dim-2*pairs,params,pairs,-(double)pos);
    }
    return ck_checked_finite(output,heads*dim) ? 0 : -3;
}

int compressed_window_step_checked_f32(
    const int32_t *position, size_t position_elements,
    const float *queries, size_t queries_elements,
    const float *features, size_t features_elements,
    const float *cache, size_t cache_elements,
    const float *params, size_t params_elements,
    float *output, size_t output_elements,
    float *candidate, size_t candidate_elements,
    size_t heads, size_t dim, size_t index_heads, size_t index_dim,
    size_t pairs, size_t window, size_t capacity, size_t ratio, size_t top_k)
{
    return window_step(0,
        position, position_elements, queries, queries_elements, features,
        features_elements, cache, cache_elements, params, params_elements,
        output, output_elements, candidate, candidate_elements, heads,
        dim, index_heads, index_dim, pairs, window,
        capacity, ratio, top_k);
}

int compressed_window_step_mx_checked_f32(
    const int32_t *position, size_t position_elements,
    const float *queries, size_t queries_elements,
    const float *features, size_t features_elements,
    const float *cache, size_t cache_elements,
    const float *params, size_t params_elements,
    float *output, size_t output_elements,
    float *candidate, size_t candidate_elements,
    size_t heads, size_t dim, size_t index_heads, size_t index_dim,
    size_t pairs, size_t window, size_t capacity, size_t ratio, size_t top_k)
{
    return window_step(1,
        position, position_elements, queries, queries_elements, features,
        features_elements, cache, cache_elements, params, params_elements,
        output, output_elements, candidate, candidate_elements, heads,
        dim, index_heads, index_dim, pairs, window,
        capacity, ratio, top_k);
}
