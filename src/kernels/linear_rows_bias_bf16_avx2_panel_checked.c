#include "bf16_utils.h"

#include <math.h>
#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include "checked_parallel.h"
#include <immintrin.h>
#include <stdatomic.h>

enum { PANEL = 16 };

struct project_panel {
    const uint16_t *input, *weight, *bias;
    uint16_t *staged;
    double *packed;
    size_t rows, k, n;
    atomic_int failed;
};

static int region(const void *ptr, size_t count, size_t size)
{
    return ptr && (uintptr_t)ptr % size == 0 &&
           count <= (UINTPTR_MAX - (uintptr_t)ptr) / size;
}

static int overlaps(const void *left, size_t a, const void *right, size_t b)
{
    return (uintptr_t)left < (uintptr_t)right+b &&
           (uintptr_t)right < (uintptr_t)left+a;
}

static int finite_bf16(const uint16_t *src, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if ((src[i] & 0x7f80u) == 0x7f80u)
            return 0;
    return 1;
}

static void panel_range(size_t begin, size_t end, void *opaque)
{
    struct project_panel *p = opaque;
    for (size_t part = begin; part < end; ++part) {
        const size_t start = part*PANEL, count = p->n-start < PANEL ? p->n-start : PANEL;
        double *panel = p->packed+part*p->k*PANEL;
        for (size_t k = 0; k < p->k; ++k) {
            for (size_t j = 0; j < count; ++j)
                panel[k*PANEL+j] = bf16_to_float(p->weight[(start+j)*p->k+k]);
            for (size_t j = count; j < PANEL; ++j)
                panel[k*PANEL+j] = 0.0;
        }
        for (size_t row = 0; row < p->rows; row += 2) {
            const uint16_t *x = p->input+row*p->k;
            const int second = row+1 < p->rows;
            const uint16_t *y = second ? x+p->k : x;
            __m256d a0[4], a1[4];
            for (size_t j = 0; j < 4; ++j)
                a0[j] = a1[j] = _mm256_setzero_pd();
            // BF16 products fit FP64 exactly; FMA retains each lane's ascending K sum.
            for (size_t k = 0; k < p->k; ++k) {
                const __m256d v0 = _mm256_set1_pd(bf16_to_float(x[k]));
                const __m256d v1 = _mm256_set1_pd(bf16_to_float(y[k]));
                for (size_t j = 0; j < 4; ++j) {
                    const __m256d w = _mm256_loadu_pd(panel+k*PANEL+j*4);
                    a0[j] = _mm256_fmadd_pd(v0,w,a0[j]);
                    a1[j] = _mm256_fmadd_pd(v1,w,a1[j]);
                }
            }
            double vals[2][PANEL];
            for (size_t j = 0; j < 4; ++j) {
                _mm256_storeu_pd(vals[0]+j*4,a0[j]);
                _mm256_storeu_pd(vals[1]+j*4,a1[j]);
            }
            for (int lane = 0; lane <= second; ++lane) {
                uint16_t *dst = p->staged+(row+(size_t)lane)*p->n+start;
                for (size_t j = 0; j < count; ++j) {
                    const uint16_t b = float_to_bf16((float)(vals[lane][j]+bf16_to_float(p->bias[start+j])));
                    if ((b & 0x7f80u) == 0x7f80u) {
                        atomic_store_explicit(&p->failed,1,memory_order_relaxed);
                        return;
                    }
                    dst[j] = b;
                }
            }
        }
    }
}
#endif

int ck_linear_rows_bias_bf16_avx2_panel_checked(
    const uint16_t *input, const uint16_t *weight, const uint16_t *bias,
    uint16_t *output, uint16_t *staged, double *packed, size_t input_elements,
    size_t weight_elements, size_t bias_elements, size_t output_elements,
    size_t packed_elements, size_t rows, size_t input_width, size_t output_width)
{
#if defined(__AVX2__) && defined(__FMA__)
    if (!rows || !input_width || !output_width || output_width > SIZE_MAX-(PANEL-1) ||
        rows > SIZE_MAX/input_width || rows > SIZE_MAX/output_width ||
        output_width > SIZE_MAX/input_width)
        return -2;
    const size_t padded = (output_width+PANEL-1)/PANEL*PANEL;
    if (padded > SIZE_MAX/input_width || input_elements != rows*input_width ||
        weight_elements != output_width*input_width || bias_elements != output_width ||
        output_elements != rows*output_width || packed_elements != padded*input_width)
        return -2;
    const void *ptrs[] = {input,weight,bias,output,staged,packed};
    const size_t sizes[] = {2,2,2,2,2,8};
    const size_t counts[] = {input_elements,weight_elements,bias_elements,output_elements,output_elements,packed_elements};
    for (size_t i = 0; i < 6; ++i) {
        if (!region(ptrs[i],counts[i],sizes[i])) return -1;
        if (i >= 3)
            for (size_t j = 0; j < i; ++j)
                if (overlaps(ptrs[i],counts[i]*sizes[i],ptrs[j],counts[j]*sizes[j])) return -1;
    }
    if (!finite_bf16(input,input_elements) || !finite_bf16(weight,weight_elements) ||
        !finite_bf16(bias,bias_elements))
        return -3;
    struct project_panel projection = {input,weight,bias,staged,packed,rows,input_width,output_width,0};
    ck_checked_parallel_for(padded/PANEL,2,panel_range,&projection);
    if (atomic_load_explicit(&projection.failed,memory_order_relaxed)) return -3;
    memcpy(output,staged,output_elements*sizeof(*output));
    return 0;
#else
    (void)input; (void)weight; (void)bias; (void)output; (void)staged; (void)packed;
    (void)input_elements; (void)weight_elements; (void)bias_elements; (void)output_elements;
    (void)packed_elements; (void)rows; (void)input_width; (void)output_width;
    return -4;
#endif
}
