#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#include "bf16_utils.h"
#include "checked_parallel.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CK_ORDERED_AVX2 __attribute__((target("avx2,fma")))
#endif

static int region_valid(const uint16_t *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           elements <= SIZE_MAX / sizeof(uint16_t) &&
           (uintptr_t)ptr <= UINTPTR_MAX - elements * sizeof(uint16_t);
}

static int overlap(const uint16_t *a, size_t a_count,
                   const uint16_t *b, size_t b_count)
{
    return (uintptr_t)a < (uintptr_t)b + b_count * sizeof(uint16_t) &&
           (uintptr_t)b < (uintptr_t)a + a_count * sizeof(uint16_t);
}

struct ordered_projection {
    const uint16_t *input, *weight, *bias;
    const double *wide_row;
    uint16_t *stage;
    size_t rows, input_width, output_width;
    int avx2;
    atomic_int failed;
};

static int stage_ordered_row(struct ordered_projection *p, size_t row, size_t start,
                             size_t lanes, const double *sums)
{
    for (size_t j = 0; j < lanes; ++j) {
        double sum = sums[j];
        if (p->bias) sum += bf16_to_float(p->bias[start + j]);
        const uint16_t value = float_to_bf16((float)sum);
        if ((value & 0x7f80u) == 0x7f80u) {
            atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
            return -1;
        }
        p->stage[row * p->output_width + start + j] = value;
    }
    return 0;
}

#ifdef CK_ORDERED_AVX2
static CK_ORDERED_AVX2 __m256d ordered_bf16x4(__m128i x)
{
    return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(x),16)));
}

static CK_ORDERED_AVX2 int ordered_weights_finite(const uint16_t *w, size_t n)
{
    const __m256i exp = _mm256_set1_epi16(0x7f80);
    size_t i = 0;
    for (; n-i >= 16; i += 16) {
        const __m256i value = _mm256_loadu_si256((const __m256i *)(w+i));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_and_si256(value,exp),exp)))
            return 0;
    }
    for (; i < n; ++i)
        if ((w[i] & 0x7f80u) == 0x7f80u)
            return 0;
    return 1;
}

// Transpose four adjacent K values so each FP64 lane owns one output.
static inline CK_ORDERED_AVX2 __attribute__((always_inline))
int ordered_cols(const uint16_t *w, size_t k_count, __m256d lanes[4], int check)
{
    const __m128i w0 = _mm_loadl_epi64((const __m128i *)w);
    const __m128i w1 = _mm_loadl_epi64((const __m128i *)(w+k_count));
    const __m128i w2 = _mm_loadl_epi64((const __m128i *)(w+2*k_count));
    const __m128i w3 = _mm_loadl_epi64((const __m128i *)(w+3*k_count));
    const __m128i ab = _mm_unpacklo_epi16(w0,w1), cd = _mm_unpacklo_epi16(w2,w3);
    if (check) {
        const __m128i exp = _mm_set1_epi16(0x7f80);
        const __m128i bad_ab = _mm_cmpeq_epi16(_mm_and_si128(ab,exp),exp);
        const __m128i bad_cd = _mm_cmpeq_epi16(_mm_and_si128(cd,exp),exp);
        if (_mm_movemask_epi8(_mm_or_si128(bad_ab,bad_cd)))
            return 0;
    }
    const __m128i lo = _mm_unpacklo_epi32(ab,cd), hi = _mm_unpackhi_epi32(ab,cd);
    lanes[0] = ordered_bf16x4(lo);
    lanes[1] = ordered_bf16x4(_mm_srli_si128(lo,8));
    lanes[2] = ordered_bf16x4(hi);
    lanes[3] = ordered_bf16x4(_mm_srli_si128(hi,8));
    return 1;
}

static inline CK_ORDERED_AVX2 __attribute__((always_inline))
int store_avx2_row(const struct ordered_projection *p, size_t start, size_t row, __m256d sum)
{
    double sums[4];
    _mm256_storeu_pd(sums,sum);
    for (size_t j = 0; j < 4; ++j) {
        const double value = sums[j] + (p->bias ? bf16_to_float(p->bias[start+j]) : 0.0);
        const uint16_t out = float_to_bf16((float)value);
        if ((out & 0x7f80u) == 0x7f80u)
            return 0;
        p->stage[row*p->output_width+start+j] = out;
    }
    return 1;
}

static inline CK_ORDERED_AVX2 __attribute__((always_inline))
int project_avx2_rows(const struct ordered_projection *p, size_t start, size_t row, size_t rows)
{
    const size_t k_count = p->input_width;
    const uint16_t *w = p->weight + start*k_count;
    const uint16_t *x = p->input+row*k_count;
    __m256d acc[8];
    for (size_t r = 0; r < rows; ++r)
        acc[r] = _mm256_setzero_pd();
    size_t k = 0;
    for (; k_count-k >= 4; k += 4) {
        __m256d lanes[4];
        ordered_cols(w+k,k_count,lanes,0);
        // BF16 products are exactly representable in FP64, including subnormals.
        for (size_t i = 0; i < 4; ++i)
            for (size_t r = 0; r < rows; ++r)
                acc[r] = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(x[r*k_count+k+i])),lanes[i],acc[r]);
    }
    for (; k < k_count; ++k) {
        const __m256d lanes = _mm256_set_pd(bf16_to_float(w[3*k_count+k]),bf16_to_float(w[2*k_count+k]),
                                            bf16_to_float(w[k_count+k]),bf16_to_float(w[k]));
        for (size_t r = 0; r < rows; ++r)
            acc[r] = _mm256_fmadd_pd(_mm256_set1_pd(bf16_to_float(x[r*k_count+k])),lanes,acc[r]);
    }
    for (size_t r = 0; r < rows; ++r)
        if (!store_avx2_row(p,start,row+r,acc[r]))
            return 0;
    return 1;
}

static CK_ORDERED_AVX2 int project_four_avx2(const struct ordered_projection *p, size_t start)
{
    const size_t k_count = p->input_width;
    if (!ordered_weights_finite(p->weight+start*k_count,4*k_count))
        return 0;
    size_t row = 0;
    for (; p->rows-row >= 8; row += 8)
        if (!project_avx2_rows(p,start,row,8))
            return 0;
    for (; p->rows-row >= 4; row += 4)
        if (!project_avx2_rows(p,start,row,4))
            return 0;
    if (p->rows-row >= 2) {
        if (!project_avx2_rows(p,start,row,2))
            return 0;
        row += 2;
    }
    return row == p->rows || project_avx2_rows(p,start,row,1);
}

static inline CK_ORDERED_AVX2 __attribute__((always_inline))
int project_avx2_single_pair(const struct ordered_projection *p, size_t start, int widened)
{
    const size_t k_count = p->input_width;
    const uint16_t *w = p->weight + start*k_count, *z = w+4*k_count;
    __m256d a = _mm256_setzero_pd(), b = a;
    size_t k = 0;
    for (; k_count-k >= 4; k += 4) {
        __m256d lo[4], hi[4];
        if (!ordered_cols(w+k,k_count,lo,1) || !ordered_cols(z+k,k_count,hi,1))
            return 0;
        for (size_t i = 0; i < 4; ++i) {
            const __m256d x = _mm256_set1_pd(widened ? p->wide_row[k+i] : bf16_to_float(p->input[k+i]));
            a = _mm256_fmadd_pd(x,lo[i],a);
            b = _mm256_fmadd_pd(x,hi[i],b);
        }
    }
    for (; k < k_count; ++k) {
        for (size_t j = 0; j < 8; ++j)
            if ((w[j*k_count+k] & 0x7f80u) == 0x7f80u)
                return 0;
        const __m256d x = _mm256_set1_pd(widened ? p->wide_row[k] : bf16_to_float(p->input[k]));
        const __m256d lo = _mm256_set_pd(bf16_to_float(w[3*k_count+k]),bf16_to_float(w[2*k_count+k]),
                                         bf16_to_float(w[k_count+k]),bf16_to_float(w[k]));
        const __m256d hi = _mm256_set_pd(bf16_to_float(z[3*k_count+k]),bf16_to_float(z[2*k_count+k]),
                                         bf16_to_float(z[k_count+k]),bf16_to_float(z[k]));
        a = _mm256_fmadd_pd(x,lo,a);
        b = _mm256_fmadd_pd(x,hi,b);
    }
    return store_avx2_row(p,start,0,a) && store_avx2_row(p,start+4,0,b);
}
#endif

static void project_ordered_tiles(size_t begin, size_t end, void *opaque)
{
    struct ordered_projection *p = opaque;
    const size_t k_count = p->input_width, n = p->output_width;
    for (size_t tile = begin; tile < end; ++tile) {
        const size_t start = tile * 4;
        const size_t lanes = n - start >= 4 ? 4 : n - start;
        const uint16_t *w = p->weight + start * k_count;
#ifdef CK_ORDERED_AVX2
        if (p->avx2 && lanes == 4) {
            if (!project_four_avx2(p,start)) {
                atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
                return;
            }
            continue;
        }
#endif
        for (size_t i = 0; i < lanes * k_count; ++i)
            if ((w[i] & 0x7f80u) == 0x7f80u) {
                atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
                return;
            }
        size_t row = 0;
        if (lanes == 4) {
            for (; row + 1 < p->rows; row += 2) {
                const uint16_t *first = p->input + row * k_count;
                const uint16_t *second = first + k_count;
                double first_sums[4] = {0}, second_sums[4] = {0};
                // Reuse decoded weights across two rows while preserving ascending K order.
                for (size_t k = 0; k < k_count; ++k) {
                    const double a = bf16_to_float(first[k]);
                    const double b = bf16_to_float(second[k]);
                    for (size_t j = 0; j < 4; ++j) {
                        const double weight = bf16_to_float(w[j * k_count + k]);
                        first_sums[j] += a * weight;
                        second_sums[j] += b * weight;
                    }
                }
                if (stage_ordered_row(p, row, start, 4, first_sums) ||
                    stage_ordered_row(p, row + 1, start, 4, second_sums)) return;
            }
        }
        for (; row < p->rows; ++row) {
            const uint16_t *x = p->input + row * k_count;
            double sums[4] = {0};
            if (lanes == 4) {
                // Products are exact in FP64. Each lane still accumulates in ascending K order.
                for (size_t k = 0; k < k_count; ++k) {
                    const double value = bf16_to_float(x[k]);
                    for (size_t j = 0; j < 4; ++j)
                        sums[j] += value * (double)bf16_to_float(w[j * k_count + k]);
                }
            } else {
                for (size_t j = 0; j < lanes; ++j)
                    for (size_t k = 0; k < k_count; ++k)
                        sums[j] += (double)bf16_to_float(x[k]) * bf16_to_float(w[j * k_count + k]);
            }
            if (stage_ordered_row(p, row, start, lanes, sums)) return;
        }
    }
}

#ifdef CK_ORDERED_AVX2
enum { ORDERED_PANEL_N = 16, ORDERED_PANEL_K = 128, ORDERED_PANEL_M = 64 };

/* Vector lanes own distinct outputs. Each output keeps its ascending K chain. */
static __attribute__((target("avx512f")))
void project_avx512_panel_rows(const uint16_t *input, size_t k_count, size_t rows, size_t ks,
                               double packed[][ORDERED_PANEL_N], double sums[][ORDERED_PANEL_N])
{
    size_t r = 0;
    for (; rows - r >= 4; r += 4) {
        __m512d lo[4], hi[4];
        for (size_t i = 0; i < 4; ++i) {
            lo[i] = _mm512_loadu_pd(sums[r + i]);
            hi[i] = _mm512_loadu_pd(sums[r + i] + 8);
        }
        for (size_t k = 0; k < ks; ++k) {
            const __m512d low_weights = _mm512_loadu_pd(packed[k]);
            const __m512d high_weights = _mm512_loadu_pd(packed[k] + 8);
            for (size_t i = 0; i < 4; ++i) {
                const __m512d x = _mm512_set1_pd(bf16_to_float(input[(r + i) * k_count + k]));
                lo[i] = _mm512_fmadd_pd(x, low_weights, lo[i]);
                hi[i] = _mm512_fmadd_pd(x, high_weights, hi[i]);
            }
        }
        for (size_t i = 0; i < 4; ++i) {
            _mm512_storeu_pd(sums[r + i], lo[i]);
            _mm512_storeu_pd(sums[r + i] + 8, hi[i]);
        }
    }
    for (; r < rows; ++r) {
        __m512d lo = _mm512_loadu_pd(sums[r]);
        __m512d hi = _mm512_loadu_pd(sums[r] + 8);
        for (size_t k = 0; k < ks; ++k) {
            const __m512d x = _mm512_set1_pd(bf16_to_float(input[r * k_count + k]));
            lo = _mm512_fmadd_pd(x, _mm512_loadu_pd(packed[k]), lo);
            hi = _mm512_fmadd_pd(x, _mm512_loadu_pd(packed[k] + 8), hi);
        }
        _mm512_storeu_pd(sums[r], lo);
        _mm512_storeu_pd(sums[r] + 8, hi);
    }
}

static CK_ORDERED_AVX2 int project_avx2_panel(const struct ordered_projection *p, size_t start)
{
    const size_t k_count = p->input_width;
    const uint16_t *w = p->weight + start*k_count;
    if (!ordered_weights_finite(w, ORDERED_PANEL_N*k_count))
        return 0;
    const int use_avx512 = __builtin_cpu_supports("avx512f");
    double packed[ORDERED_PANEL_K][ORDERED_PANEL_N];
    double sums[ORDERED_PANEL_M][ORDERED_PANEL_N];
    for (size_t row = 0; row < p->rows; row += ORDERED_PANEL_M) {
        const size_t rows = p->rows-row < ORDERED_PANEL_M ? p->rows-row : ORDERED_PANEL_M;
        memset(sums, 0, rows*sizeof(*sums));
        // Bound storage per worker while reusing converted weights across the row block.
        for (size_t base = 0; base < k_count; base += ORDERED_PANEL_K) {
            const size_t ks = k_count-base < ORDERED_PANEL_K ? k_count-base : ORDERED_PANEL_K;
            size_t k = 0;
            for (; ks-k >= 4; k += 4)
                for (size_t g = 0; g < 4; ++g) {
                    __m256d cols[4];
                    ordered_cols(w+g*4*k_count+base+k,k_count,cols,0);
                    for (size_t t = 0; t < 4; ++t)
                        _mm256_storeu_pd(packed[k+t]+g*4,cols[t]);
                }
            for (; k < ks; ++k)
                for (size_t j = 0; j < ORDERED_PANEL_N; ++j)
                    packed[k][j] = bf16_to_float(w[j*k_count+base+k]);
            if (use_avx512) {
                project_avx512_panel_rows(p->input + row * k_count + base, k_count, rows, ks, packed, sums);
                continue;
            }
            for (size_t r = 0; r < rows; r += 2) {
                const int second = r+1 < rows;
                const uint16_t *x = p->input+(row+r)*k_count+base;
                const uint16_t *y = second ? x+k_count : x;
                __m256d a[4], b[4];
                for (size_t j = 0; j < 4; ++j) {
                    a[j] = _mm256_loadu_pd(sums[r]+j*4);
                    b[j] = _mm256_loadu_pd(sums[r+(size_t)second]+j*4);
                }
                for (size_t t = 0; t < ks; ++t) {
                    const __m256d xv = _mm256_set1_pd(bf16_to_float(x[t]));
                    const __m256d yv = _mm256_set1_pd(bf16_to_float(y[t]));
                    for (size_t j = 0; j < 4; ++j) {
                        const __m256d v = _mm256_loadu_pd(packed[t]+j*4);
                        a[j] = _mm256_fmadd_pd(xv,v,a[j]);
                        b[j] = _mm256_fmadd_pd(yv,v,b[j]);
                    }
                }
                for (size_t j = 0; j < 4; ++j) {
                    _mm256_storeu_pd(sums[r]+j*4,a[j]);
                    if (second) _mm256_storeu_pd(sums[r+1]+j*4,b[j]);
                }
            }
        }
        for (size_t r = 0; r < rows; ++r)
            for (size_t j = 0; j < 4; ++j)
                if (!store_avx2_row(p,start+j*4,row+r,_mm256_loadu_pd(sums[r]+j*4)))
                    return 0;
    }
    return 1;
}

static void project_avx2_panels(size_t begin, size_t end, void *opaque)
{
    struct ordered_projection *p = opaque;
    for (size_t tile = begin; tile < end; ++tile) {
        const size_t start = tile*ORDERED_PANEL_N;
        if (p->output_width-start < ORDERED_PANEL_N) {
            project_ordered_tiles(start/4,(p->output_width-1)/4+1,p);
        } else if (!project_avx2_panel(p,start)) {
            atomic_store_explicit(&p->failed,1,memory_order_relaxed);
            return;
        }
    }
}

static CK_ORDERED_AVX2 void project_avx2_single_pairs(size_t begin, size_t end, void *opaque)
{
    struct ordered_projection *p = opaque;
    for (size_t tile = begin; tile < end; ++tile) {
        if (p->output_width-tile*8 < 8) {
            project_ordered_tiles(tile*2,(p->output_width-1)/4+1,p);
        } else if (!(p->wide_row ? project_avx2_single_pair(p,tile*8,1)
                                 : project_avx2_single_pair(p,tile*8,0))) {
            atomic_store_explicit(&p->failed,1,memory_order_relaxed);
            return;
        }
    }
}

enum { ORDERED_WIDE_ROW_MAX = 2048 };

/* Share the exact BF16-to-FP64 expansion across all synchronous output jobs. */
static CK_ORDERED_AVX2 void project_avx2_widened_row(struct ordered_projection *p, size_t tiles, int grain)
{
    double wide_row[ORDERED_WIDE_ROW_MAX];
    for (size_t k = 0; k < p->input_width; ++k)
        wide_row[k] = bf16_to_float(p->input[k]);
    p->wide_row = wide_row;
    ck_checked_parallel_for(tiles, grain, project_avx2_single_pairs, p);
    p->wide_row = NULL;
}
#endif

/* Fixed 64-way FP32 reduction for BF16 CPU dot products. The tree is part
 * of the numerical contract, independent of the target's vector width. */
static float dot64(const uint16_t *x, const uint16_t *w, size_t k)
{
    float sums[64] = {0};
    for (size_t i = 0; i < k; i += 64)
        for (size_t j = 0; j < 64; j++)
            sums[j] += bf16_to_float(x[i+j]) * bf16_to_float(w[i+j]);
    for (size_t n = 32; n; n /= 2)
        for (size_t j = 0; j < n; j++) sums[j] += sums[j+n];
    return sums[0];
}

#ifdef CK_ORDERED_AVX2
static CK_ORDERED_AVX2 float dot64_avx2(const uint16_t *x, const uint16_t *w, size_t k)
{
    __m256 a[8] = {0};
    for (size_t i = 0; i < k; i += 64) {
        for (int j = 0; j < 8; j++) {
            const __m128i xv = _mm_loadu_si128((const __m128i *)(x+i+8*j));
            const __m128i wv = _mm_loadu_si128((const __m128i *)(w+i+8*j));
            const __m256 xf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(xv),16));
            const __m256 wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(wv),16));
            a[j] = _mm256_fmadd_ps(xf, wf, a[j]);
        }
    }
    for (int j = 0; j < 4; j++) a[j] = _mm256_add_ps(a[j], a[j+4]);
    __m256 t = _mm256_add_ps(_mm256_add_ps(a[0],a[2]), _mm256_add_ps(a[1],a[3]));
    __m128 v = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t,1));
    v = _mm_add_ps(v, _mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v,v,0x55)));
}
#endif

static void project_tree64(size_t begin, size_t end, void *opaque)
{
    struct ordered_projection *p = opaque;
    const size_t k = p->input_width;
    for (size_t col = begin; col < end; col++) {
        const uint16_t *w = p->weight + col*k;
        for (size_t row = 0; row < p->rows; row++) {
            const uint16_t *x = p->input + row*k;
            float sum;
#ifdef CK_ORDERED_AVX2
            if (p->avx2) sum = dot64_avx2(x,w,k);
            else
#endif
            sum = dot64(x,w,k);
            const uint16_t value = float_to_bf16(sum);
            if ((value & 0x7f80u) == 0x7f80u) {
                atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
                return;
            }
            p->stage[row*p->output_width+col] = value;
        }
    }
}

/* Ascending FP64 reduction, narrowed through FP32 to BF16 RNE on publication. */
static int linear_rows_bf16_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width, int tree64)
{
    if (!rows || !input_width || !output_width ||
        rows > SIZE_MAX / input_width || output_width > SIZE_MAX / input_width ||
        rows > SIZE_MAX / output_width) return -2;
    const size_t in_count = rows * input_width;
    const size_t w_count = output_width * input_width;
    const size_t out_count = rows * output_width;
    if (input_elements < in_count || weight_elements < w_count ||
        output_elements < out_count || staged_elements < out_count ||
        (bias && bias_elements < output_width)) return -2;
    if (!region_valid(input, input_elements) || !region_valid(weight, weight_elements) ||
        !region_valid(output, output_elements) || !region_valid(staged, staged_elements) ||
        overlap(output, output_elements, input, input_elements) ||
        overlap(output, output_elements, weight, weight_elements) ||
        overlap(output, output_elements, staged, staged_elements) ||
        overlap(staged, staged_elements, input, input_elements) ||
        overlap(staged, staged_elements, weight, weight_elements)) return -1;
    if (bias) {
        if (!region_valid(bias, bias_elements) ||
            overlap(output, output_elements, bias, bias_elements) ||
            overlap(staged, staged_elements, bias, bias_elements)) return -1;
        for (size_t o = 0; o < output_width; ++o)
            if (!isfinite(bf16_to_float(bias[o]))) return -1;
    }
    for (size_t i = 0; i < in_count; ++i)
        if (!isfinite(bf16_to_float(input[i]))) return -1;
    int avx2 = 0;
#ifdef CK_ORDERED_AVX2
    avx2 = input_width >= 8 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    struct ordered_projection work = {input, weight, bias, NULL, staged, rows, input_width, output_width, avx2, 0};
    if (tree64) {
        if (input_width % 64) return -2;
        ck_checked_parallel_for(output_width, 4, project_tree64, &work);
        if (atomic_load_explicit(&work.failed, memory_order_relaxed)) return -1;
        memcpy(output, staged, out_count * sizeof(*output));
        return 0;
    }
    size_t tiles = (output_width - 1) / 4 + 1;
    ck_checked_range_fn project = project_ordered_tiles;
    int grain = 4;
#ifdef CK_ORDERED_AVX2
    if (avx2 && rows == 1 && output_width >= 8) {
        tiles = (output_width - 1) / 8 + 1;
        project = project_avx2_single_pairs;
        grain = 2;
    } else if (avx2 && rows >= 16 && input_width >= 128 && output_width >= 256) {
        tiles = (output_width-1)/ORDERED_PANEL_N+1;
        project = project_avx2_panels;
        grain = 1;
    }
    if (project == project_avx2_single_pairs && w_count >= (1u << 19) &&
        input_width <= ORDERED_WIDE_ROW_MAX)
        project_avx2_widened_row(&work, tiles, grain);
    else
#endif
    if (w_count >= (1u << 19))
        ck_checked_parallel_for(tiles, grain, project, &work);
    else
        project(0, tiles, &work);
    if (atomic_load_explicit(&work.failed, memory_order_relaxed)) return -1;
    memcpy(output, staged, out_count * sizeof(*output));
    return 0;
}

int ck_linear_rows_bf16_tree64_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width)
{
    return linear_rows_bf16_checked(input, input_elements, weight, weight_elements,
                                    NULL, 0, output, output_elements, staged, staged_elements,
                                    rows, input_width, output_width, 1);
}

int ck_linear_rows_bf16_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width)
{
    return linear_rows_bf16_checked(input, input_elements, weight, weight_elements,
                                    NULL, 0, output, output_elements, staged, staged_elements,
                                    rows, input_width, output_width, 0);
}

int ck_linear_rows_bias_bf16_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width)
{
    if (!bias) return -1;
    return linear_rows_bf16_checked(input, input_elements, weight, weight_elements,
                                    bias, bias_elements, output, output_elements, staged, staged_elements,
                                    rows, input_width, output_width, 0);
}

typedef void (*ck_dgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                           const double *, const double *, const int *, const double *,
                           const int *, const double *, double *, const int *);

static pthread_once_t dgemm_once = PTHREAD_ONCE_INIT;
static ck_dgemm_fn dgemm;

static void bind_dgemm(void)
{
    const char *path = getenv("CK_BLAS_LIBRARY");
    void *library = path && *path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : RTLD_DEFAULT;
    if (path && *path && !library)
        return;
    void *symbol = dlsym(library, "dgemm_");
    _Static_assert(sizeof(symbol) == sizeof(dgemm), "dgemm_ function pointer size");
    memcpy(&dgemm, &symbol, sizeof(dgemm));
}

int ck_linear_rows_bf16_blas_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    uint16_t *output, size_t output_elements, uint16_t *staged, size_t staged_elements,
    double *work, size_t work_elements, size_t rows, size_t input_width, size_t output_width)
{
    if (!rows || !input_width || !output_width || rows > INT_MAX ||
        input_width > INT_MAX || output_width > INT_MAX ||
        rows > SIZE_MAX / input_width || output_width > SIZE_MAX / input_width ||
        rows > SIZE_MAX / output_width)
        return -2;
    const size_t a = rows * input_width, b = output_width * input_width, c = rows * output_width;
    if (a > SIZE_MAX - b || a + b > SIZE_MAX - c)
        return -2;
    const size_t work_count = a + b + c;
    if (a > input_elements || b > weight_elements || c > output_elements ||
        c > staged_elements || work_count > work_elements || !work ||
        (uintptr_t)work % _Alignof(double) || work_count > SIZE_MAX / sizeof(double))
        return -2;
    const size_t work_bits = work_count * (sizeof(double) / sizeof(uint16_t));
    const uint16_t *work_region = (const uint16_t*)work;
    if (!region_valid(input, a) || !region_valid(weight, b) ||
        !region_valid(output, c) || !region_valid(staged, c) ||
        !region_valid(work_region, work_bits) ||
        overlap(output, c, input, a) || overlap(output, c, weight, b) ||
        overlap(staged, c, input, a) || overlap(staged, c, weight, b) ||
        overlap(output, c, staged, c) ||
        overlap(work_region, work_bits, input, a) || overlap(work_region, work_bits, weight, b) ||
        overlap(work_region, work_bits, staged, c) || overlap(work_region, work_bits, output, c))
        return -1;
    pthread_once(&dgemm_once, bind_dgemm);
    if (!dgemm)
        return -4;
    double *matrix_a = work, *matrix_b = work + a, *matrix_c = work + a + b;
    for (size_t i = 0; i < a; ++i) {
        matrix_a[i] = bf16_to_float(input[i]);
        if (!isfinite(matrix_a[i]))
            return -3;
    }
    for (size_t i = 0; i < b; ++i) {
        matrix_b[i] = bf16_to_float(weight[i]);
        if (!isfinite(matrix_b[i]))
            return -3;
    }
    const char trans = 'T', no_trans = 'N';
    const int m = (int)rows, n = (int)output_width, k = (int)input_width;
    const double one = 1.0, zero = 0.0;
    dgemm(&trans, &no_trans, &n, &m, &k, &one, matrix_b, &k, matrix_a, &k, &zero, matrix_c, &n);
    for (size_t i = 0; i < c; ++i) {
        staged[i] = float_to_bf16((float)matrix_c[i]);
        if (!isfinite(bf16_to_float(staged[i])))
            return -3;
    }
    memcpy(output, staged, c * sizeof(*output));
    return 0;
}

typedef void (*ck_bf16_gemm_fn)(int, int, int, int, int, int, float,
                               const uint16_t *, int, const uint16_t *, int, float, float *, int);

static pthread_once_t bf16_gemm_once = PTHREAD_ONCE_INIT;
static ck_bf16_gemm_fn bf16_gemm;

static void bind_bf16_gemm(void)
{
    const char *path = getenv("CK_BLAS_LIBRARY");
    void *library = path && *path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : RTLD_DEFAULT;
    if (path && *path && !library)
        return;
    void *symbol = dlsym(library, "cblas_gemm_bf16bf16f32");
    _Static_assert(sizeof(symbol) == sizeof(bf16_gemm), "CBLAS function pointer size");
    memcpy(&bf16_gemm, &symbol, sizeof(bf16_gemm));
}

int ck_linear_rows_bf16_cblas_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    uint16_t *output, size_t output_elements, float *work, size_t work_elements,
    size_t rows, size_t input_width, size_t output_width)
{
    if (!rows || !input_width || !output_width || rows > INT_MAX ||
        input_width > INT_MAX || output_width > INT_MAX ||
        rows > SIZE_MAX / input_width || output_width > SIZE_MAX / input_width ||
        rows > SIZE_MAX / output_width)
        return -2;
    const size_t a = rows * input_width, b = output_width * input_width, c = rows * output_width;
    if (a > input_elements || b > weight_elements || c > output_elements || c > work_elements ||
        !work || (uintptr_t)work % _Alignof(float) || c > SIZE_MAX / sizeof(float))
        return -2;
    const uint16_t *work_region = (const uint16_t *)work;
    const size_t work_bits = c * (sizeof(float) / sizeof(uint16_t));
    if (!region_valid(input, a) || !region_valid(weight, b) || !region_valid(output, c) ||
        !region_valid(work_region, work_bits) || overlap(output, c, input, a) ||
        overlap(output, c, weight, b) || overlap(work_region, work_bits, input, a) ||
        overlap(work_region, work_bits, weight, b) || overlap(work_region, work_bits, output, c))
        return -1;
    for (size_t i = 0; i < a; ++i)
        if (!isfinite(bf16_to_float(input[i]))) return -3;
    for (size_t i = 0; i < b; ++i)
        if (!isfinite(bf16_to_float(weight[i]))) return -3;
    pthread_once(&bf16_gemm_once, bind_bf16_gemm);
    if (!bf16_gemm)
        return -4;

    enum { ROW_MAJOR = 101, NO_TRANSPOSE = 111, TRANSPOSE = 112 };
    const int m = (int)rows, n = (int)output_width, k = (int)input_width;
    bf16_gemm(ROW_MAJOR, NO_TRANSPOSE, TRANSPOSE, m, n, k,
              1.0f, input, k, weight, k, 0.0f, work, n);
    for (size_t i = 0; i < c; ++i)
        if (!isfinite(bf16_to_float(float_to_bf16(work[i])))) return -3;
    for (size_t i = 0; i < c; ++i)
        output[i] = float_to_bf16(work[i]);
    return 0;
}

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

struct packed_projection {
    const uint16_t *input, *weight, *bias;
    uint16_t *stage;
    size_t rows, channels, width, chunk;
    atomic_int failed;
};

/* Same packed pairs and partition boundaries as VDPBF16PS. Accumulate the
 * high half first, then the low half, with one rounding per FMA. */
__attribute__((target("avx2,fma")))
static void project_packed_avx2(size_t begin, size_t end, void *opaque)
{
    struct packed_projection *p = opaque;
    const size_t pairs = p->width / 2;
    const __m256i high = _mm256_set1_epi32(-65536);
    for (size_t tile = begin; tile < end; ++tile) {
        const size_t n = tile * 16;
        const uint16_t *block = p->weight + n * p->width;
        for (size_t i = 0; i < 16 * p->width; ++i)
            if ((block[i] & 0x7f80u) == 0x7f80u) {
                atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
                return;
            }
        for (size_t r = 0; r < p->rows; ++r) {
            const uint16_t *input = p->input + r * p->width;
            __m256 sums[2] = {0};
            for (size_t start = 0; start < pairs;) {
                const size_t stop = pairs - start < p->chunk ? pairs : start + p->chunk;
                __m256 part[2] = {0};
                for (size_t k = start; k < stop; ++k) {
                    const __m256 odd = _mm256_set1_ps(bf16_to_float(input[2*k+1]));
                    const __m256 even = _mm256_set1_ps(bf16_to_float(input[2*k]));
                    for (int h = 0; h < 2; ++h) {
                        const __m256i w = _mm256_loadu_si256((const __m256i *)(block + 32*k + 16*h));
                        const __m256 hi = _mm256_castsi256_ps(_mm256_and_si256(w, high));
                        const __m256 lo = _mm256_castsi256_ps(_mm256_slli_epi32(w, 16));
                        part[h] = _mm256_fmadd_ps(odd, hi, part[h]);
                        part[h] = _mm256_fmadd_ps(even, lo, part[h]);
                    }
                }
                for (int h = 0; h < 2; ++h)
                    sums[h] = _mm256_add_ps(sums[h], part[h]);
                start = stop;
            }
            float values[16];
            _mm256_storeu_ps(values, sums[0]);
            _mm256_storeu_ps(values + 8, sums[1]);
            for (int i = 0; i < 16; ++i) {
                float v = values[i];
                if (p->bias) v += bf16_to_float(p->bias[n+i]);
                p->stage[r*p->channels+n+i] = float_to_bf16(v);
            }
        }
    }
}

__attribute__((target("avx512f,avx512bf16")))
static void project_packed_bf16(size_t begin, size_t end, void *opaque)
{
    struct packed_projection *p = opaque;
    const uint16_t *input = p->input;
    uint16_t *stage = p->stage;
    const size_t rows = p->rows, channels = p->channels, width = p->width, chunk = p->chunk;
    const size_t pairs = width / 2;
    enum { ROW_TILE = 6 };
    for (size_t tile = begin; tile < end; ++tile) {
        const size_t n = tile * 16;
        const uint16_t *block = p->weight + n * width;
        for (size_t i = 0; i < 16 * width; ++i)
            if ((block[i] & 0x7f80u) == 0x7f80u) {
                atomic_store_explicit(&p->failed, 1, memory_order_relaxed);
                return;
            }
        const __m512 bias = p->bias
            ? _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(p->bias + n))), 16))
            : _mm512_setzero_ps();
        for (size_t r = 0; r < rows; r += ROW_TILE) {
            const size_t valid = rows - r < ROW_TILE ? rows - r : ROW_TILE;
            __m512 sums[ROW_TILE] = {0};
            for (size_t start = 0; start < pairs;) {
                __m512 part[ROW_TILE] = {0};
                const size_t stop = pairs - start < chunk ? pairs : start + chunk;
                for (size_t k = start; k < stop; ++k) {
                    const __m512bh y = (__m512bh)_mm512_loadu_si512(block + 32 * k);
                    for (size_t t = 0; t < valid; ++t) {
                        int32_t pair;
                        memcpy(&pair, input + (r + t) * width + 2 * k, sizeof(pair));
                        const __m512bh x = (__m512bh)_mm512_set1_epi32(pair);
                        part[t] = _mm512_dpbf16_ps(part[t], x, y);
                    }
                }
                for (size_t t = 0; t < valid; ++t) {
                    sums[t] = _mm512_add_ps(sums[t], part[t]);
                }
                start = stop;
            }
            for (size_t t = 0; t < valid; ++t) {
                const __m256bh narrowed = _mm512_cvtneps_pbh(p->bias ? _mm512_add_ps(sums[t], bias) : sums[t]);
                _mm256_storeu_si256((void *)(stage + (r + t) * channels + n),
                                    (__m256i)narrowed);
            }
        }
    }
}
#endif

static int linear_rows_bf16_packed_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight,
    size_t weight_elements, const uint16_t *bias, size_t bias_elements, uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements, size_t rows, size_t input_width,
    size_t output_width, size_t pair_chunk)
{
    if (!rows || !input_width || !output_width || input_width % 2 ||
        output_width % 16 || !pair_chunk || pair_chunk > input_width / 2 ||
        rows > SIZE_MAX / input_width || output_width > SIZE_MAX / input_width ||
        rows > SIZE_MAX / output_width)
        return -2;
    const size_t in = rows * input_width, w = output_width * input_width, out = rows * output_width;
    if (input_elements < in || weight_elements < w || output_elements < out || staged_elements < out ||
        !region_valid(input, in) || !region_valid(weight, w) ||
        !region_valid(output, out) || !region_valid(staged, out) ||
        overlap(output, out, input, in) || overlap(output, out, weight, w) ||
        overlap(output, out, staged, out) || overlap(staged, out, input, in) ||
        overlap(staged, out, weight, w))
        return -2;
    if (bias && (bias_elements < output_width || !region_valid(bias, output_width) ||
                 overlap(output, out, bias, output_width) || overlap(staged, out, bias, output_width)))
        return -2;
#if defined(__x86_64__) && defined(__GNUC__)
    void (*project)(size_t, size_t, void *) = project_packed_bf16;
    if (!__builtin_cpu_supports("avx512bf16")) {
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
            return -4;
        project = project_packed_avx2;
    }
#else
    return -4;
#endif
    for (size_t i = 0; i < in; ++i)
        if (!isfinite(bf16_to_float(input[i]))) return -3;
#if defined(__x86_64__) && defined(__GNUC__)
    if (bias)
        for (size_t i = 0; i < output_width; ++i)
            if (!isfinite(bf16_to_float(bias[i]))) return -3;
    struct packed_projection work = {input, weight, bias, staged, rows, output_width, input_width, pair_chunk, 0};
    const size_t tiles = output_width / 16;
    if (w >= (1u << 19))
        ck_checked_parallel_for(tiles, 4, project, &work);
    else
        project(0, tiles, &work);
    if (atomic_load_explicit(&work.failed, memory_order_relaxed)) return -3;
#endif
    for (size_t i = 0; i < out; ++i)
        if (!isfinite(bf16_to_float(staged[i]))) return -3;
    memcpy(output, staged, out * sizeof(*output));
    return 0;
}

int ck_linear_rows_bf16_packed_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    uint16_t *output, size_t output_elements, uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width, size_t pair_chunk)
{
    return linear_rows_bf16_packed_checked(input, input_elements, weight, weight_elements, NULL, 0,
        output, output_elements, staged, staged_elements, rows, input_width, output_width, pair_chunk);
}

int ck_linear_rows_bias_bf16_packed_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements, uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements, size_t rows, size_t input_width, size_t output_width,
    size_t pair_chunk)
{
    if (!bias) return -2;
    return linear_rows_bf16_packed_checked(input, input_elements, weight, weight_elements, bias, bias_elements,
        output, output_elements, staged, staged_elements, rows, input_width, output_width, pair_chunk);
}

/* Indexed projection of token rows. Each bank matrix is [input, output].
 * Widen BF16 products before reduction, then round the dot and bias stages
 * independently. The caller may mix or repeat bank IDs in any row order. */
int ck_indexed_linear_rows_bf16_checked(
    const uint16_t *input, size_t input_elements, const int32_t *indices,
    size_t index_elements, const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements, uint16_t *output,
    size_t output_elements, uint16_t *staged, size_t staged_elements,
    size_t rows, size_t input_width, size_t output_width, size_t banks)
{
    if (!rows || !input_width || !output_width || !banks ||
        rows > SIZE_MAX / input_width || rows > SIZE_MAX / output_width ||
        banks > SIZE_MAX / input_width || banks * input_width > SIZE_MAX / output_width)
        return -2;

    const size_t in = rows * input_width, out = rows * output_width;
    const size_t b = banks * output_width, w = b * input_width;
    if (input_elements < in || index_elements < rows || weight_elements < w ||
        bias_elements < b || output_elements < out || staged_elements < out)
        return -2;

    if (!region_valid(input, in) || !region_valid(weight, w) || !region_valid(bias, b) ||
        !region_valid(output, out) || !region_valid(staged, out) ||
        !indices || (uintptr_t)indices % _Alignof(int32_t) ||
        rows > (UINTPTR_MAX - (uintptr_t)indices) / sizeof(*indices))
        return -2;

    const uint16_t *ids = (const uint16_t *)(const void *)indices;
    const size_t id_words = rows * (sizeof(*indices) / sizeof(*ids));
    if (overlap(output, out, staged, out) || overlap(output, out, input, in) ||
        overlap(output, out, weight, w) || overlap(output, out, bias, b) ||
        overlap(output, out, ids, id_words) || overlap(staged, out, input, in) ||
        overlap(staged, out, weight, w) || overlap(staged, out, bias, b) ||
        overlap(staged, out, ids, id_words))
        return -2;

    for (size_t r = 0; r < rows; ++r) {
        if (indices[r] < 0 || (size_t)indices[r] >= banks)
            return -2;
    }
    for (size_t r = 0; r < rows; ++r) {
        const size_t bank = (size_t)indices[r];
        const uint16_t *matrix = weight + bank * input_width * output_width;
        const uint16_t *row = input + r * input_width;
        for (size_t o = 0; o < output_width; ++o) {
            double sum = 0.0;
            for (size_t i = 0; i < input_width; ++i) {
                volatile double product =
                    (double)bf16_to_float(row[i]) * bf16_to_float(matrix[i * output_width + o]);
                sum += product;
            }
            const float dot = bf16_to_float(float_to_bf16((float)sum));
            const uint16_t result = float_to_bf16(dot + bf16_to_float(bias[bank * output_width + o]));
            if (!isfinite(dot) || !isfinite(bf16_to_float(result)))
                return -3;
            staged[r * output_width + o] = result;
        }
    }
    memcpy(output, staged, out * sizeof(*output));
    return 0;
}
