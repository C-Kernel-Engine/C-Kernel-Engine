/**
 * @file gemm_kernels_f16.c
 * @brief GEMM kernels with FP16 (half-precision) weights
 *
 * CK-ENGINE KERNEL RULES:
 * =======================
 * 1. NO malloc/free - memory via bump allocator, pointers passed in
 * 2. NO OpenMP - parallelization at orchestrator/codegen layer
 * 3. API must define: inputs, outputs, workspace, and memory layouts
 * 4. Pure computation - deterministic, no side effects
 *
 * After changes: make test && make llamacpp-parity-full
 *
 * Implements matrix multiplication where:
 *   - Weights: FP16 (IEEE half-precision, used by vision encoders)
 *   - Activations: FP32
 *   - Output: FP32
 *
 * Used for multimodal projection layers (mmproj-*.gguf files).
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "ckernel_quant.h"  /* For ck_fp16_to_fp32 */
#include "ckernel_engine.h"
#include "ck_threadpool.h"
#include "ggml_runtime_compat.h"

#include <dlfcn.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX__) || defined(__F16C__)
#include <immintrin.h>
#endif

typedef struct ggml_context *(*ck_f16_ggml_init_fn)(struct ggml_init_params);
typedef void (*ck_f16_ggml_free_fn)(struct ggml_context *);
typedef struct ggml_tensor *(*ck_f16_ggml_new_tensor_2d_fn)(struct ggml_context *, enum ggml_type, int64_t, int64_t);
typedef struct ggml_tensor *(*ck_f16_ggml_mul_mat_fn)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *);
typedef struct ggml_cgraph *(*ck_f16_ggml_new_graph_fn)(struct ggml_context *);
typedef void (*ck_f16_ggml_build_forward_expand_fn)(struct ggml_cgraph *, struct ggml_tensor *);
typedef enum ggml_status (*ck_f16_ggml_graph_compute_with_ctx_fn)(struct ggml_context *, struct ggml_cgraph *, int);
typedef void (*ck_f16_ggml_cpu_init_fn)(void);
typedef void *(*ck_f16_ggml_get_data_fn)(const struct ggml_tensor *);
typedef float *(*ck_f16_ggml_get_data_f32_fn)(const struct ggml_tensor *);

static ck_f16_ggml_init_fn ck_f16_resolve_ggml_init(void)
{
    static int tried = 0;
    static ck_f16_ggml_init_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_init_fn) dlsym(RTLD_DEFAULT, "ggml_init");
    }
    return fn;
}

static ck_f16_ggml_free_fn ck_f16_resolve_ggml_free(void)
{
    static int tried = 0;
    static ck_f16_ggml_free_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_free_fn) dlsym(RTLD_DEFAULT, "ggml_free");
    }
    return fn;
}

static ck_f16_ggml_new_tensor_2d_fn ck_f16_resolve_ggml_new_tensor_2d(void)
{
    static int tried = 0;
    static ck_f16_ggml_new_tensor_2d_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_new_tensor_2d_fn) dlsym(RTLD_DEFAULT, "ggml_new_tensor_2d");
    }
    return fn;
}

static ck_f16_ggml_mul_mat_fn ck_f16_resolve_ggml_mul_mat(void)
{
    static int tried = 0;
    static ck_f16_ggml_mul_mat_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_mul_mat_fn) dlsym(RTLD_DEFAULT, "ggml_mul_mat");
    }
    return fn;
}

static ck_f16_ggml_new_graph_fn ck_f16_resolve_ggml_new_graph(void)
{
    static int tried = 0;
    static ck_f16_ggml_new_graph_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_new_graph_fn) dlsym(RTLD_DEFAULT, "ggml_new_graph");
    }
    return fn;
}

static ck_f16_ggml_build_forward_expand_fn ck_f16_resolve_ggml_build_forward_expand(void)
{
    static int tried = 0;
    static ck_f16_ggml_build_forward_expand_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_build_forward_expand_fn) dlsym(RTLD_DEFAULT, "ggml_build_forward_expand");
    }
    return fn;
}

static ck_f16_ggml_graph_compute_with_ctx_fn ck_f16_resolve_ggml_graph_compute_with_ctx(void)
{
    static int tried = 0;
    static ck_f16_ggml_graph_compute_with_ctx_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_graph_compute_with_ctx_fn) dlsym(RTLD_DEFAULT, "ggml_graph_compute_with_ctx");
    }
    return fn;
}

static ck_f16_ggml_cpu_init_fn ck_f16_resolve_ggml_cpu_init(void)
{
    static int tried = 0;
    static ck_f16_ggml_cpu_init_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_cpu_init_fn) dlsym(RTLD_DEFAULT, "ggml_cpu_init");
    }
    return fn;
}

static ck_f16_ggml_get_data_fn ck_f16_resolve_ggml_get_data(void)
{
    static int tried = 0;
    static ck_f16_ggml_get_data_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_get_data_fn) dlsym(RTLD_DEFAULT, "ggml_get_data");
    }
    return fn;
}

static ck_f16_ggml_get_data_f32_fn ck_f16_resolve_ggml_get_data_f32(void)
{
    static int tried = 0;
    static ck_f16_ggml_get_data_f32_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_f16_ggml_get_data_f32_fn) dlsym(RTLD_DEFAULT, "ggml_get_data_f32");
    }
    return fn;
}

static int gemm_nt_f16_ggml_strict(const float *A,
                                   const void *B,
                                   const float *bias,
                                   float *C,
                                   int M,
                                   int N,
                                   int K)
{
    ck_f16_ggml_cpu_init_fn ggml_cpu_init_fn = ck_f16_resolve_ggml_cpu_init();
    ck_f16_ggml_init_fn ggml_init_fn = ck_f16_resolve_ggml_init();
    ck_f16_ggml_free_fn ggml_free_fn = ck_f16_resolve_ggml_free();
    ck_f16_ggml_new_tensor_2d_fn ggml_new_tensor_2d_fn = ck_f16_resolve_ggml_new_tensor_2d();
    ck_f16_ggml_mul_mat_fn ggml_mul_mat_fn = ck_f16_resolve_ggml_mul_mat();
    ck_f16_ggml_new_graph_fn ggml_new_graph_fn = ck_f16_resolve_ggml_new_graph();
    ck_f16_ggml_build_forward_expand_fn ggml_build_forward_expand_fn = ck_f16_resolve_ggml_build_forward_expand();
    ck_f16_ggml_graph_compute_with_ctx_fn ggml_graph_compute_with_ctx_fn = ck_f16_resolve_ggml_graph_compute_with_ctx();
    ck_f16_ggml_get_data_fn ggml_get_data_fn = ck_f16_resolve_ggml_get_data();
    ck_f16_ggml_get_data_f32_fn ggml_get_data_f32_fn = ck_f16_resolve_ggml_get_data_f32();

    if (!ggml_cpu_init_fn || !ggml_init_fn || !ggml_free_fn || !ggml_new_tensor_2d_fn ||
        !ggml_mul_mat_fn || !ggml_new_graph_fn || !ggml_build_forward_expand_fn ||
        !ggml_graph_compute_with_ctx_fn || !ggml_get_data_fn || !ggml_get_data_f32_fn) {
        return 0;
    }

    ggml_cpu_init_fn();

    const size_t output_bytes = (size_t) M * (size_t) N * sizeof(float);
    const size_t mem_size = ((size_t) 128 * 1024 * 1024) + output_bytes;

    struct ggml_init_params params = {
        .mem_size = mem_size,
        .mem_buffer = NULL,
        .no_alloc = false,
    };
    struct ggml_context *ctx = ggml_init_fn(params);
    if (!ctx) {
        return 0;
    }

    int ok = 0;
    struct ggml_tensor *w = ggml_new_tensor_2d_fn(ctx, GGML_TYPE_F16, K, N);
    struct ggml_tensor *x = ggml_new_tensor_2d_fn(ctx, GGML_TYPE_F32, K, M);
    if (!w || !x) {
        ggml_free_fn(ctx);
        return 0;
    }

    {
        void *w_data = ggml_get_data_fn(w);
        void *x_data = ggml_get_data_fn(x);
        if (!w_data || !x_data) {
            ggml_free_fn(ctx);
            return 0;
        }
        memcpy(w_data, B, (size_t) K * (size_t) N * sizeof(uint16_t));
        memcpy(x_data, A, (size_t) K * (size_t) M * sizeof(float));
    }

    struct ggml_tensor *y = ggml_mul_mat_fn(ctx, w, x);
    if (!y) {
        ggml_free_fn(ctx);
        return 0;
    }

    struct ggml_cgraph *gf = ggml_new_graph_fn(ctx);
    if (!gf) {
        ggml_free_fn(ctx);
        return 0;
    }
    ggml_build_forward_expand_fn(gf, y);
    if (ggml_graph_compute_with_ctx_fn(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        ggml_free_fn(ctx);
        return 0;
    }

    {
        const float *src = ggml_get_data_f32_fn(y);
        if (!src) {
            ggml_free_fn(ctx);
            return 0;
        }
        for (int m = 0; m < M; ++m) {
            memcpy(C + (size_t) m * (size_t) N,
                   src + (size_t) m * (size_t) N,
                   (size_t) N * sizeof(float));
            if (bias) {
                for (int n = 0; n < N; ++n) {
                    C[(size_t) m * (size_t) N + (size_t) n] += bias[n];
                }
            }
        }
    }

    ok = 1;
    ggml_free_fn(ctx);
    return ok;
}

int ck_gemm_nt_f16_ggml_oracle(const float *A,
                               const void *B,
                               const float *bias,
                               float *C,
                               int M,
                               int N,
                               int K)
{
    return gemm_nt_f16_ggml_strict(A, B, bias, C, M, N, K);
}

/* ============================================================================
 * FP16 Conversion Utilities (if not using F16C)
 * ============================================================================ */

#ifndef __F16C__
/* Software FP16 to FP32 conversion (already in ggml_quants.h) */
#define fp16_to_fp32(x) ggml_fp16_to_fp32(x)
#define fp32_to_fp16(x) ggml_fp32_to_fp16(x)
#else
/* Hardware F16C support */
#include <immintrin.h>
static inline float fp16_to_fp32(uint16_t h) {
    return _cvtsh_ss(h);
}
static inline uint16_t fp32_to_fp16(float f) {
    return _cvtss_sh(f, 0);
}
#endif

static inline void ck_f32_to_f16_row_local(uint16_t *dst, const float *src, int n)
{
#ifdef __AVX512F__
    int i = 0;
    const int n16 = (n / 16) * 16;
    for (; i < n16; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256i h = _mm512_cvtps_ph(v, 0);
        _mm256_storeu_si256((__m256i *)(dst + i), h);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
#elif defined(__F16C__) && defined(__AVX__)
    int i = 0;
    const int n8 = (n / 8) * 8;
    for (; i < n8; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, 0);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
#else
    for (int i = 0; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
#endif
}

#if defined(__AVX512F__) && defined(__F16C__)
static inline float ck_dot_f16_f16_avx512(const uint16_t *w,
                                           const uint16_t *x,
                                           int k)
{
    int i = 0;
    const int k16 = (k / 16) * 16;
    __m512 acc = _mm512_setzero_ps();
    for (; i < k16; i += 16) {
        const __m256i wh = _mm256_loadu_si256((const __m256i *)(w + i));
        const __m256i xh = _mm256_loadu_si256((const __m256i *)(x + i));
        const __m512 wf = _mm512_cvtph_ps(wh);
        const __m512 xf = _mm512_cvtph_ps(xh);
#ifdef __FMA__
        acc = _mm512_fmadd_ps(wf, xf, acc);
#else
        acc = _mm512_add_ps(acc, _mm512_mul_ps(wf, xf));
#endif
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < k; ++i) {
        sum += fp16_to_fp32(w[i]) * fp16_to_fp32(x[i]);
    }
    return sum;
}

static inline void ck_dot_f16_f16_avx512_4(const uint16_t *w,
                                            const uint16_t *x,
                                            int k,
                                            float sums[4])
{
    int i = 0;
    const int k16 = (k / 16) * 16;
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    const uint16_t *w1 = w + k;
    const uint16_t *w2 = w1 + k;
    const uint16_t *w3 = w2 + k;

    for (; i < k16; i += 16) {
        const __m512 xf = _mm512_cvtph_ps(
            _mm256_loadu_si256((const __m256i *)(x + i)));
        const __m512 wf0 = _mm512_cvtph_ps(
            _mm256_loadu_si256((const __m256i *)(w + i)));
        const __m512 wf1 = _mm512_cvtph_ps(
            _mm256_loadu_si256((const __m256i *)(w1 + i)));
        const __m512 wf2 = _mm512_cvtph_ps(
            _mm256_loadu_si256((const __m256i *)(w2 + i)));
        const __m512 wf3 = _mm512_cvtph_ps(
            _mm256_loadu_si256((const __m256i *)(w3 + i)));
#ifdef __FMA__
        acc0 = _mm512_fmadd_ps(wf0, xf, acc0);
        acc1 = _mm512_fmadd_ps(wf1, xf, acc1);
        acc2 = _mm512_fmadd_ps(wf2, xf, acc2);
        acc3 = _mm512_fmadd_ps(wf3, xf, acc3);
#else
        acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(wf0, xf));
        acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(wf1, xf));
        acc2 = _mm512_add_ps(acc2, _mm512_mul_ps(wf2, xf));
        acc3 = _mm512_add_ps(acc3, _mm512_mul_ps(wf3, xf));
#endif
    }

    sums[0] = _mm512_reduce_add_ps(acc0);
    sums[1] = _mm512_reduce_add_ps(acc1);
    sums[2] = _mm512_reduce_add_ps(acc2);
    sums[3] = _mm512_reduce_add_ps(acc3);
    for (; i < k; ++i) {
        const float xv = fp16_to_fp32(x[i]);
        sums[0] += fp16_to_fp32(w[i]) * xv;
        sums[1] += fp16_to_fp32(w1[i]) * xv;
        sums[2] += fp16_to_fp32(w2[i]) * xv;
        sums[3] += fp16_to_fp32(w3[i]) * xv;
    }
}
#endif

#if defined(__F16C__) && defined(__AVX__)
static inline float ck_hsum256_ps(__m256 v)
{
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(v, 1),
                            _mm256_castps256_ps128(v));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_movehdup_ps(sum));
    return _mm_cvtss_f32(sum);
}

static inline float ck_dot_f16_f16_avx(const uint16_t *w, const uint16_t *x, int k)
{
    int i = 0;
    const int k8 = (k / 8) * 8;
    __m256 acc = _mm256_setzero_ps();
    for (; i < k8; i += 8) {
        const __m128i wh = _mm_loadu_si128((const __m128i *)(w + i));
        const __m128i xh = _mm_loadu_si128((const __m128i *)(x + i));
        const __m256 wf = _mm256_cvtph_ps(wh);
        const __m256 xf = _mm256_cvtph_ps(xh);
#ifdef __FMA__
        acc = _mm256_fmadd_ps(wf, xf, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(wf, xf));
#endif
    }
    float sum = ck_hsum256_ps(acc);
    for (; i < k; ++i) {
        sum += fp16_to_fp32(w[i]) * fp16_to_fp32(x[i]);
    }
    return sum;
}

static inline void ck_dot_f16_f16_avx4(const uint16_t *w,
                                       const uint16_t *x,
                                       int k,
                                       float sums[4])
{
    int i = 0;
    const int k8 = (k / 8) * 8;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    const uint16_t *w1 = w + k;
    const uint16_t *w2 = w1 + k;
    const uint16_t *w3 = w2 + k;

    for (; i < k8; i += 8) {
        const __m128i xh = _mm_loadu_si128((const __m128i *)(x + i));
        const __m256 xf = _mm256_cvtph_ps(xh);
        const __m256 wf0 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w + i)));
        const __m256 wf1 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w1 + i)));
        const __m256 wf2 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w2 + i)));
        const __m256 wf3 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w3 + i)));
#ifdef __FMA__
        acc0 = _mm256_fmadd_ps(wf0, xf, acc0);
        acc1 = _mm256_fmadd_ps(wf1, xf, acc1);
        acc2 = _mm256_fmadd_ps(wf2, xf, acc2);
        acc3 = _mm256_fmadd_ps(wf3, xf, acc3);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(wf0, xf));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(wf1, xf));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(wf2, xf));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(wf3, xf));
#endif
    }

    sums[0] = ck_hsum256_ps(acc0);
    sums[1] = ck_hsum256_ps(acc1);
    sums[2] = ck_hsum256_ps(acc2);
    sums[3] = ck_hsum256_ps(acc3);
    for (; i < k; ++i) {
        const float xv = fp16_to_fp32(x[i]);
        sums[0] += fp16_to_fp32(w[i]) * xv;
        sums[1] += fp16_to_fp32(w1[i]) * xv;
        sums[2] += fp16_to_fp32(w2[i]) * xv;
        sums[3] += fp16_to_fp32(w3[i]) * xv;
    }
}

static inline void ck_dot_f16_f16_avx_m4n2(const uint16_t *w0,
                                            const uint16_t *w1,
                                            const uint16_t *x0,
                                            const uint16_t *x1,
                                            const uint16_t *x2,
                                            const uint16_t *x3,
                                            int k,
                                            float sums[4][2])
{
    int i = 0;
    const int k8 = (k / 8) * 8;
    __m256 acc00 = _mm256_setzero_ps();
    __m256 acc01 = _mm256_setzero_ps();
    __m256 acc10 = _mm256_setzero_ps();
    __m256 acc11 = _mm256_setzero_ps();
    __m256 acc20 = _mm256_setzero_ps();
    __m256 acc21 = _mm256_setzero_ps();
    __m256 acc30 = _mm256_setzero_ps();
    __m256 acc31 = _mm256_setzero_ps();

    for (; i < k8; i += 8) {
        const __m256 wf0 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w0 + i)));
        const __m256 wf1 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(w1 + i)));
        const __m256 xf0 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(x0 + i)));
        const __m256 xf1 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(x1 + i)));
        const __m256 xf2 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(x2 + i)));
        const __m256 xf3 = _mm256_cvtph_ps(
            _mm_loadu_si128((const __m128i *)(x3 + i)));
#ifdef __FMA__
        acc00 = _mm256_fmadd_ps(wf0, xf0, acc00);
        acc01 = _mm256_fmadd_ps(wf1, xf0, acc01);
        acc10 = _mm256_fmadd_ps(wf0, xf1, acc10);
        acc11 = _mm256_fmadd_ps(wf1, xf1, acc11);
        acc20 = _mm256_fmadd_ps(wf0, xf2, acc20);
        acc21 = _mm256_fmadd_ps(wf1, xf2, acc21);
        acc30 = _mm256_fmadd_ps(wf0, xf3, acc30);
        acc31 = _mm256_fmadd_ps(wf1, xf3, acc31);
#else
        acc00 = _mm256_add_ps(acc00, _mm256_mul_ps(wf0, xf0));
        acc01 = _mm256_add_ps(acc01, _mm256_mul_ps(wf1, xf0));
        acc10 = _mm256_add_ps(acc10, _mm256_mul_ps(wf0, xf1));
        acc11 = _mm256_add_ps(acc11, _mm256_mul_ps(wf1, xf1));
        acc20 = _mm256_add_ps(acc20, _mm256_mul_ps(wf0, xf2));
        acc21 = _mm256_add_ps(acc21, _mm256_mul_ps(wf1, xf2));
        acc30 = _mm256_add_ps(acc30, _mm256_mul_ps(wf0, xf3));
        acc31 = _mm256_add_ps(acc31, _mm256_mul_ps(wf1, xf3));
#endif
    }

    sums[0][0] = ck_hsum256_ps(acc00);
    sums[0][1] = ck_hsum256_ps(acc01);
    sums[1][0] = ck_hsum256_ps(acc10);
    sums[1][1] = ck_hsum256_ps(acc11);
    sums[2][0] = ck_hsum256_ps(acc20);
    sums[2][1] = ck_hsum256_ps(acc21);
    sums[3][0] = ck_hsum256_ps(acc30);
    sums[3][1] = ck_hsum256_ps(acc31);
    for (; i < k; ++i) {
        const float wv0 = fp16_to_fp32(w0[i]);
        const float wv1 = fp16_to_fp32(w1[i]);
        const float xv0 = fp16_to_fp32(x0[i]);
        const float xv1 = fp16_to_fp32(x1[i]);
        const float xv2 = fp16_to_fp32(x2[i]);
        const float xv3 = fp16_to_fp32(x3[i]);
        sums[0][0] += wv0 * xv0;
        sums[0][1] += wv1 * xv0;
        sums[1][0] += wv0 * xv1;
        sums[1][1] += wv1 * xv1;
        sums[2][0] += wv0 * xv2;
        sums[2][1] += wv1 * xv2;
        sums[3][0] += wv0 * xv3;
        sums[3][1] += wv1 * xv3;
    }
}
#endif

static inline float ck_dot_f16_f16_local(const uint16_t *w, const uint16_t *x, int k)
{
#if defined(__AVX512F__) && defined(__F16C__)
    return ck_dot_f16_f16_avx512(w, x, k);
#elif defined(__F16C__) && defined(__AVX__)
    return ck_dot_f16_f16_avx(w, x, k);
#else
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += fp16_to_fp32(w[i]) * fp16_to_fp32(x[i]);
    }
    return sum;
#endif
}

int ck_gemm_nt_f16_simd_lanes(void)
{
#if defined(__AVX512F__) && defined(__F16C__)
    return 16;
#elif defined(__F16C__) && defined(__AVX__)
    return 8;
#else
    return 1;
#endif
}

/* ============================================================================
 * GEMV: y = W @ x  (W is FP16, x and y are FP32)
 * ============================================================================ */

/**
 * @brief Matrix-vector multiply with FP16 weights (scalar reference)
 *
 * @param y Output vector [M]
 * @param W Weight matrix in FP16 [M x K]
 * @param x Input vector [K]
 * @param M Number of output rows
 * @param K Number of columns
 */
void gemv_f16_ref(float *y,
                  const uint16_t *W,
                  const float *x,
                  int M, int K)
{
    for (int row = 0; row < M; row++) {
        float sum = 0.0f;
        const uint16_t *w_row = &W[row * K];

        for (int k = 0; k < K; k++) {
            float w = fp16_to_fp32(w_row[k]);
            sum += w * x[k];
        }

        y[row] = sum;
    }
}

#ifdef __AVX512F__
/**
 * @brief Matrix-vector multiply with FP16 weights (AVX-512)
 *
 * Converts FP16 to FP32 in registers using VCVTPH2PS.
 */
void gemv_f16_avx512(float *y,
                     const uint16_t *W,
                     const float *x,
                     int M, int K)
{
    const int K16 = K / 16 * 16;

    for (int row = 0; row < M; row++) {
        __m512 acc = _mm512_setzero_ps();
        const uint16_t *w_row = &W[row * K];

        /* Process 16 elements at a time */
        for (int k = 0; k < K16; k += 16) {
            /* Load 16 x FP16 weights */
            __m256i w_f16 = _mm256_loadu_si256((const __m256i *)&w_row[k]);

            /* Convert FP16 to FP32 */
            __m512 w_f32 = _mm512_cvtph_ps(w_f16);

            /* Load 16 x FP32 inputs */
            __m512 x_vec = _mm512_loadu_ps(&x[k]);

            /* FMA */
            acc = _mm512_fmadd_ps(w_f32, x_vec, acc);
        }

        /* Horizontal sum */
        float sum = _mm512_reduce_add_ps(acc);

        /* Handle remainder */
        for (int k = K16; k < K; k++) {
            sum += fp16_to_fp32(w_row[k]) * x[k];
        }

        y[row] = sum;
    }
}
#endif /* __AVX512F__ */

/**
 * @brief Auto-dispatch GEMV based on available SIMD
 */
void gemv_f16(float *y,
              const uint16_t *W,
              const float *x,
              int M, int K)
{
#ifdef __AVX512F__
    gemv_f16_avx512(y, W, x, M, K);
#else
    gemv_f16_ref(y, W, x, M, K);
#endif
}

/* ============================================================================
 * GEMM: Y = W @ X  (W is FP16, X and Y are FP32)
 * ============================================================================ */

/**
 * @brief Matrix-matrix multiply with FP16 weights (scalar reference)
 *
 * @param Y Output matrix [M x N]
 * @param W Weight matrix in FP16 [M x K]
 * @param X Input matrix [K x N]
 * @param M Number of output rows
 * @param N Batch size
 * @param K Hidden dimension
 */
void gemm_f16_ref(float *Y,
                  const uint16_t *W,
                  const float *X,
                  int M, int N, int K)
{
    for (int n = 0; n < N; n++) {
        gemv_f16_ref(&Y[n * M], W, &X[n * K], M, K);
    }
}

#ifdef __AVX512F__
/**
 * @brief Matrix-matrix multiply with FP16 weights (AVX-512)
 */
void gemm_f16_avx512(float *Y,
                     const uint16_t *W,
                     const float *X,
                     int M, int N, int K)
{
    const int K16 = K / 16 * 16;

    for (int row = 0; row < M; row++) {
        const uint16_t *w_row = W + (size_t)row*K;
        for (int n = 0; n < N; n++) {
            __m512 acc = _mm512_setzero_ps();
            const float *x_col = &X[n * K];

            for (int k = 0; k < K16; k += 16) {
                __m256i w_f16 = _mm256_loadu_si256((const __m256i *)&w_row[k]);
                __m512 w_f32 = _mm512_cvtph_ps(w_f16);
                __m512 x_vec = _mm512_loadu_ps(&x_col[k]);
                acc = _mm512_fmadd_ps(w_f32, x_vec, acc);
            }

            float sum = _mm512_reduce_add_ps(acc);

            for (int k = K16; k < K; k++) {
                sum += fp16_to_fp32(w_row[k]) * x_col[k];
            }

            Y[n * M + row] = sum;
        }
    }
}
#endif /* __AVX512F__ */

/**
 * @brief Auto-dispatch GEMM based on available SIMD
 */
static void gemm_f16_fp32_input(float *Y,
              const uint16_t *W,
              const float *X,
              int M, int N, int K)
{
#ifdef __AVX512F__
    gemm_f16_avx512(Y, W, X, M, N, K);
#elif defined(__F16C__) && defined(__AVX__) && defined(__FMA__)
    // Match the pinned mixed-input dot. Each lane keeps its own sum until
    // the final AVX reduction. Scalar accumulation changes the rounding.
    const int k8 = K / 8 * 8;
    for (int n = 0; n < N; ++n) {
        const float *x = X + (size_t)n * K;
        for (int row = 0; row < M; ++row) {
            const uint16_t *w = W + (size_t)row * K;
            __m256 acc = _mm256_setzero_ps();
            for (int k = 0; k < k8; k += 8) {
                const __m128i half = _mm_loadu_si128((const __m128i *)(w + k));
                acc = _mm256_fmadd_ps(_mm256_cvtph_ps(half), _mm256_loadu_ps(x + k), acc);
            }
            float sum = ck_hsum256_ps(acc);
            for (int k = k8; k < K; ++k) sum += fp16_to_fp32(w[k]) * x[k];
            Y[(size_t)n * M + row] = sum;
        }
    }
#else
    gemm_f16_ref(Y, W, X, M, N, K);
#endif
}

void gemm_f16(float *Y,
              const uint16_t *W,
              const float *X,
              int M, int N, int K)
{
#if defined(__AVX512F__) || defined(CK_F16_FP32_INPUT)
    gemm_f16_fp32_input(Y, W, X, M, N, K);
#else
    gemm_f16_ref(Y, W, X, M, N, K);
#endif
}

static void gemm_f16_input_fp16_ref(float *Y,
                                    const uint16_t *W,
                                    const float *X,
                                    int M, int N, int K)
{
#pragma omp parallel for schedule(static) if(N > 1)
    for (int n = 0; n < N; ++n) {
        const float *x_row = &X[(size_t)n * (size_t)K];
        uint16_t x_f16[K];

        ck_f32_to_f16_row_local(x_f16, x_row, K);

        int row = 0;
#if defined(__AVX512F__) && defined(__F16C__)
        for (; row + 3 < M; row += 4) {
            float sums[4];
            ck_dot_f16_f16_avx512_4(
                &W[(size_t)row * (size_t)K], x_f16, K, sums);
            Y[(size_t)n * (size_t)M + (size_t)row] = sums[0];
            Y[(size_t)n * (size_t)M + (size_t)row + 1] = sums[1];
            Y[(size_t)n * (size_t)M + (size_t)row + 2] = sums[2];
            Y[(size_t)n * (size_t)M + (size_t)row + 3] = sums[3];
        }
#elif defined(__F16C__) && defined(__AVX__)
        for (; row + 3 < M; row += 4) {
            float sums[4];
            ck_dot_f16_f16_avx4(&W[(size_t)row * (size_t)K], x_f16, K, sums);
            Y[(size_t)n * (size_t)M + (size_t)row] = sums[0];
            Y[(size_t)n * (size_t)M + (size_t)row + 1] = sums[1];
            Y[(size_t)n * (size_t)M + (size_t)row + 2] = sums[2];
            Y[(size_t)n * (size_t)M + (size_t)row + 3] = sums[3];
        }
#endif
        for (; row < M; ++row) {
            const uint16_t *w_row = &W[(size_t)row * (size_t)K];
            const float sum = ck_dot_f16_f16_local(w_row, x_f16, K);
            Y[(size_t)n * (size_t)M + (size_t)row] = sum;
        }
    }
}

typedef struct {
    float *Y;
    const uint16_t *W;
    const float *X;
    int M;
    int N;
    int K;
} ck_gemm_f16_input_fp16_args_t;

#if defined(__F16C__) && defined(__AVX__) && !defined(__AVX512F__)
static int ck_gemm_f16_m4n2_enabled(void);
#endif

static void ck_gemm_f16_input_fp16_work(int ith, int nth, void *opaque)
{
    ck_gemm_f16_input_fp16_args_t *args = (ck_gemm_f16_input_fp16_args_t *) opaque;
    const int M = args->M;
    const int N = args->N;
    const int K = args->K;

#ifdef CK_F16_FP32_INPUT
    const int begin = (int)((int64_t)N * ith / nth);
    const int end = (int)((int64_t)N * (ith + 1) / nth);
    if (begin < end)
        gemm_f16(args->Y + (size_t)begin * M, args->W,
                 args->X + (size_t)begin * K, M, end - begin, K);
    return;
#endif
    const int token_groups = (N + 3) / 4;
    for (int group = ith; group < token_groups; group += nth) {
        const int n0 = group * 4;
        const int token_count = N - n0 < 4 ? N - n0 : 4;
#if defined(__F16C__) && defined(__AVX__) && !defined(__AVX512F__)
        if (token_count == 4 && ck_gemm_f16_m4n2_enabled()) {
            uint16_t x_f16[4][K];
            for (int t = 0; t < 4; ++t) {
                ck_f32_to_f16_row_local(
                    x_f16[t], args->X + (size_t)(n0 + t) * (size_t)K, K);
            }

            int row = 0;
            for (; row + 1 < M; row += 2) {
                float sums[4][2];
                const uint16_t *w0 = args->W + (size_t)row * (size_t)K;
                ck_dot_f16_f16_avx_m4n2(
                    w0, w0 + K,
                    x_f16[0], x_f16[1], x_f16[2], x_f16[3], K, sums);
                for (int t = 0; t < 4; ++t) {
                    float *out = args->Y + (size_t)(n0 + t) * (size_t)M + (size_t)row;
                    out[0] = sums[t][0];
                    out[1] = sums[t][1];
                }
            }
            for (; row < M; ++row) {
                const uint16_t *w = args->W + (size_t)row * (size_t)K;
                for (int t = 0; t < 4; ++t) {
                    args->Y[(size_t)(n0 + t) * (size_t)M + (size_t)row] =
                        ck_dot_f16_f16_local(w, x_f16[t], K);
                }
            }
            continue;
        }
#endif
        for (int n = n0; n < n0 + token_count; ++n) {
        const float *x_row = args->X + (size_t)n * (size_t)K;
        uint16_t x_f16[K];

        ck_f32_to_f16_row_local(x_f16, x_row, K);

        int row = 0;
#if defined(__AVX512F__) && defined(__F16C__)
        for (; row + 3 < M; row += 4) {
            float sums[4];
            ck_dot_f16_f16_avx512_4(
                args->W + (size_t)row * (size_t)K, x_f16, K, sums);
            args->Y[(size_t)n * (size_t)M + (size_t)row] = sums[0];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 1] = sums[1];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 2] = sums[2];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 3] = sums[3];
        }
#elif defined(__F16C__) && defined(__AVX__)
        for (; row + 3 < M; row += 4) {
            float sums[4];
            ck_dot_f16_f16_avx4(
                args->W + (size_t)row * (size_t)K, x_f16, K, sums);
            args->Y[(size_t)n * (size_t)M + (size_t)row] = sums[0];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 1] = sums[1];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 2] = sums[2];
            args->Y[(size_t)n * (size_t)M + (size_t)row + 3] = sums[3];
        }
#endif
        for (; row < M; ++row) {
            const uint16_t *w_row = args->W + (size_t)row * (size_t)K;
            const float sum = ck_dot_f16_f16_local(w_row, x_f16, K);
            args->Y[(size_t)n * (size_t)M + (size_t)row] = sum;
        }
        }
    }
}

static int ck_gemm_f16_threadpool_enabled(int M, int N, int K)
{
    const char *disable = getenv("CK_DISABLE_F16_GEMM_THREADPOOL");
    if (disable && disable[0] && strcmp(disable, "0") != 0) return 0;
    if (M < 256 || N < 16 || K < 256) return 0;
    return 1;
}

#if defined(__F16C__) && defined(__AVX__) && !defined(__AVX512F__)
static int ck_gemm_f16_m4n2_enabled(void)
{
    const char *disable = getenv("CK_DISABLE_F16_GEMM_M4N2");
    return !(disable && disable[0] && strcmp(disable, "0") != 0);
}
#endif

static int ck_gemm_f16_pick_active_threads(const ck_threadpool_t *pool, int M, int N, int K)
{
    int nth = pool ? ck_threadpool_n_threads(pool) : 1;
    if (nth <= 1) return 1;

    const char *cap_env = getenv("CK_F16_GEMM_THREAD_CAP");
    int cap = cap_env && cap_env[0] ? atoi(cap_env) : 24;
    if (cap < 1) cap = 1;
    if (cap > nth) cap = nth;

    int active = N;
    if (M >= 1024 && K >= 1024 && active < 8) active = 8;
    if (active > cap) active = cap;
    if (active > nth) active = nth;
    return active < 1 ? 1 : active;
}

static int gemm_f16_input_fp16_threadpool(float *Y,
                                          const uint16_t *W,
                                          const float *X,
                                          int M, int N, int K)
{
    if (!ck_gemm_f16_threadpool_enabled(M, N, K)) {
        return 0;
    }

    ck_threadpool_t *pool = ck_threadpool_global();
    const int active = ck_gemm_f16_pick_active_threads(pool, M, N, K);
    if (!pool || active <= 1) {
        return 0;
    }

    ck_gemm_f16_input_fp16_args_t args = {
        .Y = Y,
        .W = W,
        .X = X,
        .M = M,
        .N = N,
        .K = K,
    };
    ck_threadpool_dispatch_n(pool, active, ck_gemm_f16_input_fp16_work, &args);
    return 1;
}

#if defined(CK_F16_TILE_4X4) && defined(__AVX512F__)
static void ck_f16_tile_rows(int begin, int end, void *opaque)
{
    const ck_gemm_f16_input_fp16_args_t *args = opaque;
    const int M = args->M, N = end - begin, K = args->K;
    const int K16 = K / 16 * 16;
    const uint16_t *W = args->W;
    const float *X = args->X + (size_t)begin*K;
    float *Y = args->Y + (size_t)begin*M;
    int first = 0;
    /* Reuse each conversion across four inputs. A lane sees exactly the
     * original sequence of FMAs and the same final horizontal reduction. */
    if (K16 == K && M >= 4) {
        for (; first + 3 < N; first += 4) {
#ifdef CK_VISION_TILE_PROBE
            CK_VISION_TILE_PROBE();
#endif
            int row = 0;
            for (; row + 3 < M; row += 4) {
                __m512 acc[4][4] = {0};
                for (int k = 0; k < K; k += 16) {
                    __m512 x[4];
                    for (int t = 0; t < 4; ++t)
                        x[t] = _mm512_loadu_ps(X + (size_t)(first+t)*K + k);
                    for (int r = 0; r < 4; ++r) {
                        const uint16_t *w = W + (size_t)(row+r)*K + k;
                        __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)w));
                        for (int t = 0; t < 4; ++t)
                            acc[r][t] = _mm512_fmadd_ps(v, x[t], acc[r][t]);
                    }
                }
                for (int r = 0; r < 4; ++r)
                    for (int t = 0; t < 4; ++t)
                        Y[(size_t)(first+t)*M + row+r] = _mm512_reduce_add_ps(acc[r][t]);
            }
            for (; row < M; ++row)
                for (int t = 0; t < 4; ++t)
                    gemv_f16_avx512(Y + (size_t)(first+t)*M + row,
                                    W + (size_t)row*K, X + (size_t)(first+t)*K, 1, K);
        }
    }
    if (first < N)
        gemm_f16_avx512(Y + (size_t)first*M, W, X + (size_t)first*K, M, N-first, K);
}
#endif

/* The mixed-input provider is selected by the circuit. It must not
 * change the rounding policy of other FP16 projections in this engine. */
static void ck_f16_wide_rows(int begin, int end, void *opaque)
{
    const ck_gemm_f16_input_fp16_args_t *args = opaque;
    gemm_f16_fp32_input(args->Y + (size_t)begin * args->M, args->W,
                       args->X + (size_t)begin * args->K,
                       args->M, end - begin, args->K);
}

void gemm_nt_f16_fp32_input(const float *A, const void *B, const float *bias,
                            float *C, int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return;
    ck_gemm_f16_input_fp16_args_t args = {
        .Y = C, .W = B, .X = A, .M = N, .N = M, .K = K,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > M) active = M;
    if (active > 1 && !ck_threadpool_in_dispatch(pool) && (size_t)M * N > 4096) {
        void (*work)(int, int, void *) = ck_f16_wide_rows;
        int grain = 1;
#if defined(CK_F16_TILE_4X4) && defined(__AVX512F__)
        if (CK_F16_TILE_4X4(M, N, K, active)) {
            work = ck_f16_tile_rows;
            grain = 4;
        }
#endif
        ck_threadpool_parallel_for_n(pool, active, 0, M, grain, work, &args);
    } else {
        ck_f16_wide_rows(0, M, &args);
    }
    if (bias) {
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j)
                C[(size_t)i * N + j] += bias[j];
    }
}

/**
 * @brief NT GEMM wrapper for FP16 weights with the engine's standard ABI.
 *
 * Contract:
 *   A: [M, K] fp32 activation matrix
 *   B: [N, K] fp16 weight matrix stored row-major (transposed layout)
 *   C: [M, N] fp32 output matrix
 *
 * This wrapper follows llama.cpp's CPU F16 mul_mat contract: activation rows
 * are rounded to FP16 first, then the dot runs as F16 x F16 with FP32 output
 * accumulation. The lower-level gemm_f16() helper remains the direct F16-weight
 * x FP32-activation operator for generic use.
 */
void gemm_nt_f16(const float *A,
                 const void *B,
                 const float *bias,
                 float *C,
                 int M, int N, int K)
{
    if (ck_strict_parity_enabled() &&
        gemm_nt_f16_ggml_strict(A, B, bias, C, M, N, K)) {
        return;
    }

    if (!gemm_f16_input_fp16_threadpool(C, (const uint16_t *)B, A, N, M, K)) {
#ifdef CK_F16_FP32_INPUT
        gemm_f16(C, (const uint16_t *)B, A, N, M, K);
#else
        gemm_f16_input_fp16_ref(C, (const uint16_t *)B, A, N, M, K);
#endif
    }

    if (!bias) {
        return;
    }

#pragma omp parallel for schedule(static) if(M > 1)
    for (int i = 0; i < M; ++i) {
        float *c_row = C + (size_t)i * (size_t)N;
        for (int j = 0; j < N; ++j) {
            c_row[j] += bias[j];
        }
    }
}

void gemm_nt_f16_clipped(const float *A,
                         const void *B,
                         const float *bias,
                         const float *input_min,
                         const float *input_max,
                         const float *output_min,
                         const float *output_max,
                         float *C,
                         int M, int N, int K)
{
    const float in_min = input_min ? input_min[0] : -3.4028234663852886e38f;
    const float in_max = input_max ? input_max[0] : 3.4028234663852886e38f;
    const float out_min = output_min ? output_min[0] : -3.4028234663852886e38f;
    const float out_max = output_max ? output_max[0] : 3.4028234663852886e38f;
    const uint16_t *W = (const uint16_t *)B;

#pragma omp parallel for schedule(static) if(M > 1)
    for (int m = 0; m < M; ++m) {
        const float *a_row = A + (size_t)m * (size_t)K;
        uint16_t a_f16[K];

        for (int k = 0; k < K; ++k) {
            float x = a_row[k];
            if (x < in_min) x = in_min;
            if (x > in_max) x = in_max;
            a_f16[k] = fp32_to_fp16(x);
        }

        float *c_row = C + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const uint16_t *w_row = W + (size_t)n * (size_t)K;
            float sum = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += fp16_to_fp32(w_row[k]) * fp16_to_fp32(a_f16[k]);
            }
            if (sum < out_min) sum = out_min;
            if (sum > out_max) sum = out_max;
            c_row[n] = sum;
        }
    }
}

typedef struct {
    const float *input;
    const uint16_t *weight;
    const float *bias;
    float *output;
    int rows, outputs, width;
    float in_min, in_max, out_min, out_max;
} ck_clipped_f16_n8_args;

static void ck_clipped_f16_n8_rows(int begin, int end, void *opaque)
{
    const ck_clipped_f16_n8_args *args = opaque;
    const float *A = args->input;
    const uint16_t *W = args->weight;
    const float *bias = args->bias;
    float *C = args->output;
    const int N = args->outputs;
    const int K = args->width;
    const float in_min = args->in_min;
    const float in_max = args->in_max;
    const float out_min = args->out_min;
    const float out_max = args->out_max;
    for (int m = begin; m < end; ++m) {
        const float *a_row = A + (size_t)m * (size_t)K;
        float *c_row = C + (size_t)m * (size_t)N;
        for (int n0 = 0; n0 < N; n0 += 8) {
            const int width = N - n0 < 8 ? N - n0 : 8;
            float sums[8];
            for (int j = 0; j < width; ++j) {
                sums[j] = bias ? bias[n0 + j] : 0.0f;
            }
            for (int k = 0; k < K; ++k) {
                float x = a_row[k];
                if (x < in_min) x = in_min;
                if (x > in_max) x = in_max;
                const float a = fp16_to_fp32(fp32_to_fp16(x));
                for (int j = 0; j < width; ++j) {
                    const uint16_t w = W[(size_t)(n0 + j) * (size_t)K + (size_t)k];
                    sums[j] += fp16_to_fp32(w) * a;
                }
            }
            for (int j = 0; j < width; ++j) {
                float sum = sums[j];
                if (sum < out_min) sum = out_min;
                if (sum > out_max) sum = out_max;
                c_row[n0 + j] = sum;
            }
        }
    }
}

static int ck_clipped_f16_n8_disjoint(const void *a, size_t a_bytes,
                                      const void *b, size_t b_bytes)
{
    const uintptr_t a_start = (uintptr_t)a;
    const uintptr_t b_start = (uintptr_t)b;
    return a_start < b_start ? b_start - a_start >= a_bytes
                             : a_start - b_start >= b_bytes;
}

void gemm_nt_f16_clipped_n8(const float *A,
                            const void *B,
                            const float *bias,
                            const float *input_min,
                            const float *input_max,
                            const float *output_min,
                            const float *output_max,
                            float *C,
                            int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return;
    const float in_min = input_min ? input_min[0] : -3.4028234663852886e38f;
    const float in_max = input_max ? input_max[0] : 3.4028234663852886e38f;
    const float out_min = output_min ? output_min[0] : -3.4028234663852886e38f;
    const float out_max = output_max ? output_max[0] : 3.4028234663852886e38f;
    ck_clipped_f16_n8_args args = {
        .input = A, .weight = B, .bias = bias, .output = C,
        .rows = M, .outputs = N, .width = K,
        .in_min = in_min, .in_max = in_max, .out_min = out_min, .out_max = out_max,
    };
    if (ck_gemm_f16_threadpool_enabled(N, M, K) &&
        (size_t)M <= SIZE_MAX / sizeof(float) / (size_t)N &&
        (size_t)M <= SIZE_MAX / sizeof(float) / (size_t)K &&
        (size_t)N <= SIZE_MAX / sizeof(uint16_t) / (size_t)K) {
        const size_t out_bytes = (size_t)M * N * sizeof(float);
        if (ck_clipped_f16_n8_disjoint(C, out_bytes, A, (size_t)M * K * sizeof(float)) &&
            ck_clipped_f16_n8_disjoint(C, out_bytes, B, (size_t)N * K * sizeof(uint16_t)) &&
            (!bias || ck_clipped_f16_n8_disjoint(C, out_bytes, bias, (size_t)N * sizeof(float)))) {
            ck_threadpool_t *pool = ck_threadpool_global();
            const int active = ck_gemm_f16_pick_active_threads(pool, N, M, K);
            if (pool && active > 1 && !ck_threadpool_in_dispatch(pool)) {
                ck_threadpool_parallel_for_n(pool, active, 0, M, 4,
                                              ck_clipped_f16_n8_rows, &args);
                return;
            }
        }
    }
    ck_clipped_f16_n8_rows(0, args.rows, &args);
}


/* ============================================================================
 * FP16 Tensor Conversion Utilities
 * ============================================================================ */

/**
 * @brief Convert FP16 tensor to FP32
 */
void convert_f16_to_f32(float *dst, const uint16_t *src, size_t count)
{
#ifdef __AVX512F__
    const size_t count16 = count / 16 * 16;

    for (size_t i = 0; i < count16; i += 16) {
        __m256i f16 = _mm256_loadu_si256((const __m256i *)&src[i]);
        __m512 f32 = _mm512_cvtph_ps(f16);
        _mm512_storeu_ps(&dst[i], f32);
    }

    for (size_t i = count16; i < count; i++) {
        dst[i] = fp16_to_fp32(src[i]);
    }
#else
    for (size_t i = 0; i < count; i++) {
        dst[i] = fp16_to_fp32(src[i]);
    }
#endif
}

/**
 * @brief Convert FP32 tensor to FP16
 */
void convert_f32_to_f16(uint16_t *dst, const float *src, size_t count)
{
#ifdef __AVX512F__
    const size_t count16 = count / 16 * 16;

    for (size_t i = 0; i < count16; i += 16) {
        __m512 f32 = _mm512_loadu_ps(&src[i]);
        __m256i f16 = _mm512_cvtps_ph(f32, 0);
        _mm256_storeu_si256((__m256i *)&dst[i], f16);
    }

    for (size_t i = count16; i < count; i++) {
        dst[i] = fp32_to_fp16(src[i]);
    }
#else
    for (size_t i = 0; i < count; i++) {
        dst[i] = fp32_to_fp16(src[i]);
    }
#endif
}

/* ============================================================================
 * Backward Pass: Gradient w.r.t. Input
 *
 * Given: dL/dY (gradient of loss w.r.t. output)
 * Compute: dL/dX = W^T @ dL/dY
 *
 * For F16 weights, we convert to FP32 on-the-fly during backprop.
 * ============================================================================ */

/**
 * @brief Backward pass: compute input gradient (scalar reference)
 *
 * @param dX Output gradient w.r.t. input [K]
 * @param W Weight matrix in FP16 format [M x K]
 * @param dY Gradient w.r.t. output [M]
 * @param M Number of output rows
 * @param K Number of columns (input dimension)
 */
void gemv_f16_backward_ref(float *dX,
                           const uint16_t *W,
                           const float *dY,
                           int M, int K)
{
    /* Zero output gradient */
    for (int k = 0; k < K; k++) {
        dX[k] = 0.0f;
    }

    /* Accumulate: dX += W^T @ dY */
    for (int row = 0; row < M; row++) {
        const float dy = dY[row];
        const uint16_t *w_row = &W[(size_t)row * K];

        for (int k = 0; k < K; k++) {
            float w = fp16_to_fp32(w_row[k]);
            dX[k] += w * dy;
        }
    }
}

#ifdef __AVX512F__
/**
 * @brief Backward pass with AVX-512
 */
void gemv_f16_backward_avx512(float *dX,
                              const uint16_t *W,
                              const float *dY,
                              int M, int K)
{
    const int K16 = K / 16 * 16;

    /* Zero output */
    for (int k = 0; k < K16; k += 16) {
        _mm512_storeu_ps(&dX[k], _mm512_setzero_ps());
    }
    for (int k = K16; k < K; k++) {
        dX[k] = 0.0f;
    }

    for (int row = 0; row < M; row++) {
        const __m512 vdy = _mm512_set1_ps(dY[row]);
        const uint16_t *w_row = &W[(size_t)row * K];

        for (int k = 0; k < K16; k += 16) {
            /* Load and convert F16 weights */
            __m256i w_f16 = _mm256_loadu_si256((const __m256i *)&w_row[k]);
            __m512 w_f32 = _mm512_cvtph_ps(w_f16);

            /* Compute gradient */
            __m512 grad = _mm512_mul_ps(w_f32, vdy);

            /* Accumulate */
            __m512 dx_cur = _mm512_loadu_ps(&dX[k]);
            _mm512_storeu_ps(&dX[k], _mm512_add_ps(dx_cur, grad));
        }

        /* Remainder */
        for (int k = K16; k < K; k++) {
            dX[k] += fp16_to_fp32(w_row[k]) * dY[row];
        }
    }
}
#endif

/**
 * @brief Auto-dispatch backward
 */
void gemv_f16_backward(float *dX,
                       const uint16_t *W,
                       const float *dY,
                       int M, int K)
{
    if (!dX || !W || !dY || M <= 0 || K <= 0) {
        return;
    }
#ifdef __AVX512F__
    gemv_f16_backward_avx512(dX, W, dY, M, K);
#else
    gemv_f16_backward_ref(dX, W, dY, M, K);
#endif
}

/**
 * @brief Batched backward pass
 */
void gemm_f16_backward(float *dX,
                       const uint16_t *W,
                       const float *dY,
                       int M, int N, int K)
{
    if (!dX || !W || !dY || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    for (int n = 0; n < N; n++) {
        gemv_f16_backward(&dX[(size_t)n * K], W, &dY[(size_t)n * M], M, K);
    }
}

/* ============================================================================
 * Dot Product Utility
 * ============================================================================ */

float dot_f16(const uint16_t *w_f16, const float *x, int K)
{
    float result;
    gemv_f16(&result, w_f16, x, 1, K);
    return result;
}
