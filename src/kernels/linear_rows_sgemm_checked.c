/* Explicit LP64 CBLAS row-major projection. BLAS owns the FP32 reduction. */
#include "checked_float_buffer.h"
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void (*sgemm_fn)(int, int, int, int, int, int, float, const float *,
                         int, const float *, int, float, float *, int);
static sgemm_fn sgemm;
typedef void (*vector_erf_fn)(int, const float *, float *);
static vector_erf_fn vector_erf;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void bind_sgemm(void)
{
    const char *path = getenv("CK_BLAS_LIBRARY");
    if (!path || !*path) return;
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle) {
        void *symbol = dlsym(handle, "cblas_sgemm");
        memcpy(&sgemm, &symbol, sizeof(sgemm));
        symbol = dlsym(handle, "vsErf");
        memcpy(&vector_erf, &symbol, sizeof(vector_erf));
        if (!sgemm && !vector_erf) dlclose(handle);
    }
}

static int valid_region(const float *p, size_t count)
{
    return p && (uintptr_t)p % _Alignof(float) == 0 &&
        count <= (UINTPTR_MAX - (uintptr_t)p) / sizeof(float);
}

static int intersects(const float *a, size_t an, const float *b, size_t bn)
{
    return (uintptr_t)a < (uintptr_t)b + bn*sizeof(float) &&
           (uintptr_t)b < (uintptr_t)a + an*sizeof(float);
}

int ck_linear_rows_sgemm_checked(const float *x, size_t xn, const float *w, size_t wn,
    const float *bias, size_t bn, float *out, size_t on, float *stage, size_t sn,
    size_t m, size_t k, size_t n)
{
    if (!m || !k || !n || m > INT_MAX || n > INT_MAX || k > INT_MAX ||
        m > xn/k || n > wn/k || n > bn || m > on/n || m > sn/n ||
        !valid_region(x,xn) || !valid_region(w,wn) || !valid_region(bias,bn) ||
        !valid_region(out,on) || !valid_region(stage,sn)) return -2;
    if (intersects(out,on,stage,sn) || intersects(stage,sn,x,xn) ||
        intersects(stage,sn,w,wn) || intersects(stage,sn,bias,bn) ||
        intersects(out,on,x,xn) || intersects(out,on,w,wn) ||
        intersects(out,on,bias,bn)) return -2;
    pthread_once(&once, bind_sgemm);
    if (!sgemm) return -4;
    /* RowMajor, NoTrans, Trans. beta=0 permits uninitialized scratch. */
    sgemm(101,111,112,(int)m,(int)n,(int)k,1.0f,x,(int)k,w,(int)k,0.0f,stage,(int)n);
    for (size_t i=0; i<m; ++i)
        for (size_t j=0; j<n; ++j) {
            float v = stage[i*n+j] + bias[j];
            if (!isfinite(v)) return -1;
            stage[i*n+j] = v;
        }
    memcpy(out,stage,m*n*sizeof(float));
    return 0;
}

int ck_attention_cross_sgemm_f32(const float *query, size_t qn, const float *key,
    size_t kn, const float *value, size_t vn, float *out, size_t on,
    float *scratch, size_t sn, size_t queries, size_t memory, size_t heads, size_t dim)
{
    if (!heads || !dim || !queries || !memory || dim > INT_MAX / heads ||
        queries > INT_MAX || memory > INT_MAX) return -2;
    size_t width = heads * dim;
    if (queries > qn/width || queries > on/width || memory > kn/width ||
        memory > vn/width || queries > sn/(width + memory)) return -2;
    if (!valid_region(query,qn) || !valid_region(key,kn) || !valid_region(value,vn) ||
        !valid_region(out,on) || !valid_region(scratch,sn) || intersects(out,on,scratch,sn) ||
        intersects(out,on,query,qn) || intersects(out,on,key,kn) || intersects(out,on,value,vn) ||
        intersects(scratch,sn,query,qn) || intersects(scratch,sn,key,kn) ||
        intersects(scratch,sn,value,vn)) return -1;
    pthread_once(&once, bind_sgemm);
    if (!sgemm) return -4;
    float *stage = scratch + queries * memory;
    float scale = 1.0f / sqrtf((float)dim);
    for (size_t h=0; h<heads; ++h) {
        sgemm(101,111,112,(int)queries,(int)memory,(int)dim,scale,query+h*dim,(int)width,
              key+h*dim,(int)width,0.0f,scratch,(int)memory);
        for (size_t r=0; r<queries; ++r) {
            float *row = scratch + r*memory;
            float peak = row[0];
            for (size_t j=0; j<memory; ++j) {
                if (!isfinite(row[j])) return -1;
                if (row[j] > peak) peak = row[j];
            }
            double sum = 0;
            for (size_t j=0; j<memory; ++j) {
                row[j] = expf(row[j] - peak);
                sum += row[j];
            }
            float inv = (float)(1.0/sum);
            for (size_t j=0; j<memory; ++j) row[j] *= inv;
        }
        sgemm(101,111,111,(int)queries,(int)dim,(int)memory,1.0f,scratch,(int)memory,
              value+h*dim,(int)width,0.0f,stage+h*dim,(int)width);
    }
    if (!ck_checked_finite(stage,queries*width)) return -1;
    memcpy(out,stage,queries*width*sizeof(float));
    return 0;
}

int ck_gelu_rows_vector_erf_f32(const float *x, size_t xn, size_t xs, float *out,
    size_t on, size_t os, float *stage, size_t sn, size_t rows, size_t channels)
{
    size_t input_span, output_span;
    if (!ck_checked_span(rows,channels,xs,&input_span) ||
        !ck_checked_span(rows,channels,os,&output_span) || rows > INT_MAX/channels ||
        xn < input_span || on < output_span || rows > sn/channels) return -2;
    size_t count = rows*channels;
    if (!valid_region(x,input_span) || !valid_region(out,output_span) || !valid_region(stage,count) ||
        intersects(x,input_span,stage,count) || intersects(out,output_span,x,input_span) ||
        intersects(out,output_span,stage,count)) return -1;
    pthread_once(&once, bind_sgemm);
    if (!vector_erf) return -4;
    for (size_t r=0; r<rows; ++r) {
        if (!ck_checked_finite(x+r*xs,channels)) return -1;
        for (size_t j=0; j<channels; ++j)
            stage[r*channels+j] = x[r*xs+j]*0.7071067811865475f;
    }
    vector_erf((int)count,stage,stage);
    for (size_t r=0; r<rows; ++r)
        for (size_t j=0; j<channels; ++j)
            stage[r*channels+j] = (0.5f*x[r*xs+j])*(1.0f+stage[r*channels+j]);
    if (!ck_checked_finite(stage,count)) return -1;
    for (size_t r=0; r<rows; ++r) memcpy(out+r*os,stage+r*channels,channels*sizeof(float));
    return 0;
}
