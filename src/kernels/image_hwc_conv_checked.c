#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include <float.h>
#include <stdatomic.h>
#include <string.h>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

struct image_conv {
    const float *input, *weight, *bias;
    float *output;
    size_t ih, iw, ic, ow, oc, kh, kw, sy, sx, py, px;
    int relu;
    atomic_int failed;
};

static inline float finish(float x, int relu, int *bad)
{
    if (!relu) return x;
    *bad |= !isfinite(x);
    return x < 0.0f ? -0.0f : x;
}

#if defined(__AVX512F__)
typedef __m512 image_vec;
typedef __mmask16 image_mask;
enum { IMAGE_LANES = 16 };
#define image_broadcast _mm512_set1_ps
#define image_fma _mm512_fmadd_ps
#define image_load _mm512_maskz_loadu_ps
#define image_load_full _mm512_loadu_ps
#define image_store_full _mm512_storeu_ps

static inline image_vec finish_vec(image_vec x, image_mask valid, int relu, int *bad)
{
    if (relu) {
        const __m512 mag = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(x),_mm512_set1_epi32(0x7fffffff)));
        *bad |= (valid & _mm512_cmp_ps_mask(mag,_mm512_set1_ps(FLT_MAX),_CMP_NLE_UQ)) != 0;
        x = _mm512_mask_mov_ps(x,_mm512_cmp_ps_mask(x,_mm512_setzero_ps(),_CMP_LT_OQ),
                               _mm512_set1_ps(-0.0f));
    }
    return x;
}

static inline void write16(float *dst, image_vec x, image_mask valid, int relu, int *bad)
{
    _mm512_mask_storeu_ps(dst,valid,finish_vec(x,valid,relu,bad));
}

static inline __mmask16 lanes(size_t n)
{
    return n >= 16 ? (__mmask16)0xffff : (__mmask16)((1u<<n)-1);
}
#elif defined(__AVX2__) && defined(__FMA__)
typedef __m256 image_vec;
typedef __m256i image_mask;
enum { IMAGE_LANES = 8 };
#define image_broadcast _mm256_set1_ps
#define image_fma _mm256_fmadd_ps
#define image_load_full _mm256_loadu_ps
#define image_store_full _mm256_storeu_ps

static inline image_mask lanes(size_t n)
{
    return _mm256_cmpgt_epi32(_mm256_set1_epi32((int)n),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
}

static inline image_vec image_load(image_mask mask, const float *src)
{
    return _mm256_maskload_ps(src,mask);
}

static inline image_vec finish_vec(image_vec x, image_mask valid, int relu, int *bad)
{
    if (relu) {
        const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f),x);
        const __m256 nonfinite = _mm256_cmp_ps(mag,_mm256_set1_ps(FLT_MAX),_CMP_NLE_UQ);
        *bad |= _mm256_movemask_ps(_mm256_and_ps(nonfinite,_mm256_castsi256_ps(valid))) != 0;
        x = _mm256_blendv_ps(x,_mm256_set1_ps(-0.0f),_mm256_cmp_ps(x,_mm256_setzero_ps(),_CMP_LT_OQ));
    }
    return x;
}

static inline void write16(float *dst, image_vec x, image_mask valid, int relu, int *bad)
{
    _mm256_maskstore_ps(dst,valid,finish_vec(x,valid,relu,bad));
}
#endif

static void pointwise(size_t begin, size_t end, void *context)
{
    struct image_conv *a = context;
    int bad = 0;
    size_t p = begin;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
    for (; end-p >= 4; p += 4) {
        const float *x = a->input+p*a->ic;
        float *y = a->output+p*a->oc;
        size_t c = 0;
        for (; c < a->oc; c += IMAGE_LANES) {
            const image_mask mask = lanes(a->oc-c);
            const image_vec b = image_load(mask,a->bias+c);
            image_vec s0=b,s1=b,s2=b,s3=b;
            for (size_t k = 0; k < a->ic; ++k) {
                const image_vec w = image_load(mask,a->weight+k*a->oc+c);
                s0 = image_fma(image_broadcast(x[k]),w,s0);
                s1 = image_fma(image_broadcast(x[k+a->ic]),w,s1);
                s2 = image_fma(image_broadcast(x[k+2*a->ic]),w,s2);
                s3 = image_fma(image_broadcast(x[k+3*a->ic]),w,s3);
            }
            write16(y+c,s0,mask,a->relu,&bad);
            write16(y+c+a->oc,s1,mask,a->relu,&bad);
            write16(y+c+2*a->oc,s2,mask,a->relu,&bad);
            write16(y+c+3*a->oc,s3,mask,a->relu,&bad);
        }
    }
#endif
    for (; p < end; ++p)
        for (size_t c = 0; c < a->oc; ++c) {
            float v = a->bias[c];
            for (size_t k = 0; k < a->ic; ++k)
                v = fmaf(a->input[p*a->ic+k],a->weight[k*a->oc+c],v);
            a->output[p*a->oc+c] = finish(v,a->relu,&bad);
        }
    if (bad) atomic_store_explicit(&a->failed,1,memory_order_relaxed);
}

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
static inline image_vec spatial_row3(image_vec v, const float *in, const float *w,
                                     size_t ic, size_t oc, int broadcast)
{
    for (size_t x=0; x<3; ++x) {
        const float *src = in+x*ic;
        const image_vec value = broadcast ? image_broadcast(*src) : image_load_full(src);
        v = image_fma(value,image_load_full(w+x*oc),v);
    }
    return v;
}

static inline size_t spatial_interior3(const struct image_conv *a, const float *in, float *out,
                                       int broadcast, int *bad)
{
    const size_t row = a->iw*a->ic;
    const image_mask full = lanes(IMAGE_LANES);
    size_t c = 0;
    for (; a->oc-c >= IMAGE_LANES; c += IMAGE_LANES) {
        const float *src = in+(broadcast ? 0 : c);
        const float *w = a->weight+c;
        image_vec v = image_load_full(a->bias+c);
        // Keep bias-first, row-major tap order, with one FP32 FMA per tap.
        v = spatial_row3(v,src,w,a->ic,a->oc,broadcast);
        v = spatial_row3(v,src+row,w+3*a->oc,a->ic,a->oc,broadcast);
        v = spatial_row3(v,src+2*row,w+6*a->oc,a->ic,a->oc,broadcast);
        image_store_full(out+c,finish_vec(v,full,a->relu,bad));
    }
    return c;
}
#endif

static void spatial(size_t begin, size_t end, void *context)
{
    struct image_conv *a = context;
    int bad = 0;
    for (size_t p=begin; p < end; ++p) {
        const int y0=(int)(p/a->ow*a->sy)-(int)a->py, x0=(int)(p%a->ow*a->sx)-(int)a->px;
        size_t c = 0;
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
        if (a->kh==3 && a->kw==3 && a->oc>=IMAGE_LANES &&
            y0>=0 && x0>=0 && (size_t)y0+2<a->ih && (size_t)x0+2<a->iw) {
            const float *in = a->input+((size_t)y0*a->iw+(size_t)x0)*a->ic;
            float *out = a->output+p*a->oc;
            c = a->ic==1 ? spatial_interior3(a,in,out,1,&bad)
                         : spatial_interior3(a,in,out,0,&bad);
        }
        for (; c < a->oc; c += IMAGE_LANES) {
            const image_mask mask = lanes(a->oc-c);
            image_vec v = image_load(mask,a->bias+c);
            for (size_t ky=0; ky<a->kh; ++ky) {
                const size_t y=(size_t)(y0+(int)ky);
                if (y >= a->ih) continue;
                for (size_t kx=0; kx<a->kw; ++kx) {
                    const size_t x=(size_t)(x0+(int)kx);
                    if (x >= a->iw) continue;
                    const float *in = a->input+(y*a->iw+x)*a->ic;
                    const image_vec value = a->ic==1 ? image_broadcast(*in) : image_load(mask,in+c);
                    v = image_fma(value,image_load(mask,a->weight+(ky*a->kw+kx)*a->oc+c),v);
                }
            }
            write16(a->output+p*a->oc+c,v,mask,a->relu,&bad);
        }
#endif
        for (; c<a->oc; ++c) {
            float v=a->bias[c];
            for(size_t ky=0; ky<a->kh; ++ky) {
                const size_t y=(size_t)(y0+(int)ky);
                if(y>=a->ih) continue;
                for(size_t kx=0; kx<a->kw; ++kx) {
                    const size_t x=(size_t)(x0+(int)kx);
                    if(x>=a->iw) continue;
                    const float in=a->input[(y*a->iw+x)*a->ic+(a->ic==1?0:c)];
                    v=fmaf(in,a->weight[(ky*a->kw+kx)*a->oc+c],v);
                }
            }
            a->output[p*a->oc+c]=finish(v,a->relu,&bad);
        }
    }
    if(bad) atomic_store_explicit(&a->failed,1,memory_order_relaxed);
}

int image_conv_hwc_f32(const float *input, const float *weight, const float *bias, float *output,
    size_t ih,size_t iw,size_t ic,size_t oh,size_t ow,size_t oc,size_t kh,size_t kw,
    size_t sy,size_t sx,size_t py,size_t px,size_t groups,size_t relu,size_t ni,size_t nw,size_t no)
{
    if (!ih || ih>1024 || !iw || iw>1024 || !ic || ic>1024 || !oc || oc>1024 ||
        !kh || kh>3 || !kw || kw>3 || !sy || sy>2 || !sx || sx>2 || py>1 || px>1 ||
        relu>1 || ih+2*py<kh || iw+2*px<kw || oh!=(ih+2*py-kh)/sy+1 || ow!=(iw+2*px-kw)/sx+1)
        return -1;
    const int pw = kh==1 && kw==1 && sy==1 && sx==1 && py==0 && px==0 && groups==1;
    if (!pw && !((groups==1 && ic==1) || (groups==ic && ic==oc))) return -1;
    if (ni != ih*iw*ic || nw != kh*kw*oc*(pw ? ic : 1) || no != oh*ow*oc ||
        !ck_checked_region(input,ni) || !ck_checked_region(weight,nw) ||
        !ck_checked_region(bias,oc) || !ck_checked_region(output,no) ||
        ck_checked_overlap(output,no,input,ni) || ck_checked_overlap(output,no,weight,nw) ||
        ck_checked_overlap(output,no,bias,oc))
        return -1;
    struct image_conv a={input,weight,bias,output,ih,iw,ic,ow,oc,kh,kw,sy,sx,py,px,(int)relu,0};
    ck_checked_parallel_for(oh*ow,64,pw?pointwise:spatial,&a);
    /* On failure this graph's private activation arena is not published. */
    return atomic_load_explicit(&a.failed,memory_order_relaxed) ? -1 : 0;
}

int image_nearest2x_hwc_f32(const float *input,float *output,size_t h,size_t w,size_t c,size_t ni,size_t no)
{
    if (!h || h>1024 || !w || w>1024 || !c || c>1024 || ni!=h*w*c || ni>SIZE_MAX/4 || no!=4*ni ||
        !ck_checked_region(input,ni) || !ck_checked_region(output,no) ||
        ck_checked_overlap(input,ni,output,no)) return -1;
    for (size_t y=0; y<h; ++y) {
        float *top=output+y*4*w*c;
        for (size_t x=0; x<w; ++x) {
            const float *src=input+(y*w+x)*c;
            memcpy(top+2*x*c,src,c*4);
            memcpy(top+(2*x+1)*c,src,c*4);
        }
        memcpy(top+2*w*c,top,2*w*c*4);
    }
    return 0;
}

int image_concat_hwc_f32(const float *left,const float *right,float *output,
    size_t p,size_t l,size_t r,size_t oc,size_t nl,size_t nr,size_t no)
{
    if (!p || p>(1u<<20) || !l || l>512 || !r || r>512 || oc!=l+r ||
        nl!=p*l || nr!=p*r || no!=p*oc ||
        !ck_checked_region(left,nl) || !ck_checked_region(right,nr) ||
        !ck_checked_region(output,no) || ck_checked_overlap(left,nl,output,no) ||
        ck_checked_overlap(right,nr,output,no)) return -1;
    for (size_t x=0; x<p; ++x) {
        memcpy(output+x*oc,left+x*l,l*4);
        memcpy(output+x*oc+l,right+x*r,r*4);
    }
    return 0;
}
