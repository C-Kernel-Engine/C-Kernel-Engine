/* Immutable FP32 weights laid out as [output panel][2 halves][input channel][16 lanes].
 * Each pool job owns complete output columns, including their ordered reductions. */
#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include <string.h>
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

enum { PANEL = 32 };
struct projection {
    const float *x, *weights, *bias;
    float *stage;
    size_t rows, inputs, outputs;
};

#if defined(__AVX512F__)
enum { TILE_ROWS = 8, LANES = 16, TILE_COLS = 32 };
typedef __m512 vec;
#define VZERO _mm512_setzero_ps
#define VBROADCAST _mm512_set1_ps
#define VLOAD _mm512_loadu_ps
#define VFMA _mm512_fmadd_ps
#define VADD _mm512_add_ps
#define VSTORE _mm512_storeu_ps
#elif defined(__AVX2__) && defined(__FMA__)
enum { TILE_ROWS = 6, LANES = 8, TILE_COLS = 16 };
typedef __m256 vec;
#define VZERO _mm256_setzero_ps
#define VBROADCAST _mm256_set1_ps
#define VLOAD _mm256_loadu_ps
#define VFMA _mm256_fmadd_ps
#define VADD _mm256_add_ps
#define VSTORE _mm256_storeu_ps
#endif

static void project_panels(size_t begin, size_t end, void *opaque)
{
    const struct projection *p = opaque;
    for (size_t panel = begin; panel < end; ++panel) {
        const float *w = p->weights + panel * PANEL * p->inputs;
        const size_t col = panel * PANEL;
#ifdef VFMA
        for (size_t offset = 0; offset < PANEL; offset += TILE_COLS) {
            for (size_t row = 0; row < p->rows; row += TILE_ROWS) {
                const float *x[TILE_ROWS];
                vec low[TILE_ROWS], high[TILE_ROWS];
                const size_t valid = p->rows-row < TILE_ROWS ? p->rows-row : TILE_ROWS;
                for (int t = 0; t < TILE_ROWS; ++t) {
                    x[t] = p->x + (row + ((size_t)t < valid ? (size_t)t : 0)) * p->inputs;
                    low[t] = high[t] = VZERO();
                }
                for (size_t k = 0; k < p->inputs; ++k) {
                    const float *half = w + (offset/16)*p->inputs*16 + k*16;
                    const vec a = VLOAD(half);
                    const vec b = VLOAD(half + (LANES == 16 ? p->inputs*16 : LANES));
                    #pragma GCC unroll 8
                    for (int t = 0; t < TILE_ROWS; ++t) {
                        vec v = VBROADCAST(x[t][k]);
                        low[t] = VFMA(v,a,low[t]);
                        high[t] = VFMA(v,b,high[t]);
                    }
                }
                for (size_t t = 0; t < valid; ++t) {
                    float *y = p->stage + (row+t)*p->outputs + col + offset;
                    VSTORE(y, VADD(low[t], VLOAD(p->bias+col+offset)));
                    VSTORE(y+LANES, VADD(high[t], VLOAD(p->bias+col+offset+LANES)));
                }
            }
        }
#else
        for (size_t row = 0; row < p->rows; ++row) {
            for (size_t lane = 0; lane < PANEL; ++lane) {
                float sum = 0;
                for (size_t k = 0; k < p->inputs; ++k)
                    sum = fmaf(p->x[row*p->inputs+k], w[(lane/16)*p->inputs*16+k*16+lane%16], sum);
                p->stage[row*p->outputs+col+lane] = sum + p->bias[col+lane];
            }
        }
#endif
    }
}

/* Keep each activation window in cache while sweeping the panels. */
static void project_windows(size_t begin, size_t end, void *opaque)
{
    const struct projection *p = opaque;
    const size_t panels = p->outputs / PANEL;
    while (begin < end) {
        const size_t row = begin / panels * 96;
        struct projection slice = *p;
        slice.x += row * p->inputs;
        slice.stage += row * p->outputs;
        slice.rows = p->rows - row < 96 ? p->rows - row : 96;
        const size_t first = begin % panels;
        const size_t count = end - begin < panels - first ? end - begin : panels - first;
        project_panels(first, first + count, &slice);
        begin += count;
    }
}

struct publication {
    float *out;
    const float *stage;
    int invalid;
};

static void validate_range(size_t begin, size_t end, void *opaque)
{
    struct publication *p = opaque;
    if (!ck_checked_finite_bulk(p->stage + begin, end - begin))
        __atomic_store_n(&p->invalid, 1, __ATOMIC_RELAXED);
}

static void publish_range(size_t begin, size_t end, void *opaque)
{
    const struct publication *p = opaque;
    memcpy(p->out + begin, p->stage + begin, (end - begin) * sizeof(float));
}

int ck_linear_rows_panel32_checked(const float *x, size_t xn, const float *w, size_t wn,
    const float *bias, size_t bn, float *out, size_t on, float *stage, size_t sn,
    size_t m, size_t k, size_t n)
{
    if (!m || !k || !n || n%PANEL || m > xn/k || n > wn/k ||
        n > bn || m > on/n || m > sn/n) return -2;
    if (!ck_checked_region(x,xn) || !ck_checked_region(w,wn) || !ck_checked_region(bias,bn) ||
        !ck_checked_region(out,on) || !ck_checked_region(stage,sn) ||
        ck_checked_overlap(out,on,stage,sn) || ck_checked_overlap(stage,sn,x,xn) ||
        ck_checked_overlap(stage,sn,w,wn) || ck_checked_overlap(stage,sn,bias,bn) ||
        ck_checked_overlap(out,on,x,xn) || ck_checked_overlap(out,on,w,wn) ||
        ck_checked_overlap(out,on,bias,bn)) return -2;
    struct projection p = {x,w,bias,stage,m,k,n};
    if (m >= 192)
        ck_checked_parallel_for(((m+95)/96)*(n/PANEL),1,project_windows,&p);
    else
        ck_checked_parallel_for(n/PANEL,1,project_panels,&p);
    if (m*n >= 262144) {
        struct publication job = {out, stage, 0};
        ck_checked_parallel_for(m*n, 32768, validate_range, &job);
        if (__atomic_load_n(&job.invalid, __ATOMIC_RELAXED)) return -1;
        ck_checked_parallel_for(m*n, 32768, publish_range, &job);
        return 0;
    }
    if (!ck_checked_finite_bulk(stage,m*n)) return -1;
    memcpy(out,stage,m*n*sizeof(float));
    return 0;
}
