/**
 * @file gemm_kernels_q8_0.c
 * @brief GEMM/GEMV kernels with Q8_0 quantized weights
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
 * Q8_0 Format:
 *   - 32 weights per block
 *   - 1 FP16 scale per block
 *   - 34 bytes per 32 weights = 8.5 bits/weight
 *   - Weights stored as signed 8-bit integers
 *
 * Operations:
 *   Forward:  Y = W @ X  (W is Q8_0, X and Y are FP32)
 *   Backward: dX = W^T @ dY (gradient w.r.t. input)
 *
 * Note: Q8_0 is often used for activation quantization or as an
 * intermediate format. Higher precision than Q4_0/Q4_K.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "ckernel_quant.h"
#include "ck_features.h"
#include "ck_speed_profiles.h"

/* Include SIMD headers based on available extensions */
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__AVX__) || defined(__SSE4_1__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

void quantize_row_q8_k(const float *x, void *vy, int k);

static int ck_q8_0_debug_ref(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("CK_DEBUG_Q8_0_REF");
        cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return cached;
}

static int ck_q8_0_q8_0_debug_ref(void)
{
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("CK_DEBUG_Q8_0_Q8_0_REF");
        cached = (env && env[0] && env[0] != '0') ? 1 : 0;
    }
    return cached;
}

#if defined(__AVX512F__)
static int ck_q8_0_fp32_m4n4_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = ck_env_truthy_or_qwen3vl_ocr_profile("CK_ENABLE_Q80_FP32_M4N4");
    }
    return cached;
}
#endif

static inline int ck_nearest_int_q8_0(float fval) {
    /* Match llama.cpp's deterministic nearest-even helper. */
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

#if defined(__INTEL_LLVM_COMPILER)
#if defined(__clang__)
#define CK_Q80_NOINLINE_OPTNONE __attribute__((noinline, optnone))
#elif defined(__GNUC__)
#define CK_Q80_NOINLINE_OPTNONE __attribute__((noinline, optimize("O0")))
#else
#define CK_Q80_NOINLINE_OPTNONE
#endif

static CK_Q80_NOINLINE_OPTNONE float
ck_q8_0_div_rounded_f32(float numerator, float denominator)
{
    /*
     * Preserve llama.cpp's scalar IEEE-754 division before the FP16 scale
     * conversion.  ICX can otherwise strength-reduce division by 127 at -O3;
     * inputs near an FP16 midpoint then select the adjacent Q8_0 scale.
     */
    volatile float n = numerator;
    volatile float d = denominator;
    volatile float result = n / d;
    return result;
}
#endif

/* ============================================================================
 * Q8_0 Quantization
 *
 * Quantizes FP32 values to Q8_0 format (32 elements per block).
 * Each block has:
 *   - 1 FP16 scale (computed as max abs value / 127)
 *   - 32 int8 quantized values
 *
 * This matches llama.cpp's quantize_row_q8_0.
 * ============================================================================ */

/**
 * @brief Quantize FP32 to Q8_0 format (scalar reference)
 *
 * @param x Input FP32 values
 * @param vy Output Q8_0 blocks
 * @param k Number of elements (must be multiple of 32)
 */
void quantize_row_q8_0(const float *x, void *vy, int k)
{
    block_q8_0 *y = (block_q8_0 *)vy;
    const int nb = k / QK8_0;  /* QK8_0 = 32 */

#if defined(__AVX__)
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);

    for (int i = 0; i < nb; i++) {
        __m256 v0 = _mm256_loadu_ps(x + 0);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += QK8_0;

        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1),
                                 _mm256_castps256_ps128(max_abs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float max_scalar = _mm_cvtss_f32(max4);

#if defined(__INTEL_LLVM_COMPILER)
        const float d = ck_q8_0_div_rounded_f32(max_scalar, 127.0f);
        const float id = max_scalar != 0.0f
            ? ck_q8_0_div_rounded_f32(127.0f, max_scalar)
            : 0.0f;
#else
        const float d = max_scalar / 127.0f;
        const float id = max_scalar != 0.0f ? 127.0f / max_scalar : 0.0f;
#endif
        y[i].d = CK_FP32_TO_FP16(d);

        const __m256 mul = _mm256_set1_ps(id);
        v0 = _mm256_mul_ps(v0, mul);
        v1 = _mm256_mul_ps(v1, mul);
        v2 = _mm256_mul_ps(v2, mul);
        v3 = _mm256_mul_ps(v3, mul);

        /* Match llama.cpp x86 Q8 quantization: nearest-even rounding. */
        v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(v2, _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(v3, _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

#if defined(__AVX2__)
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);

        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
#else
        __m128i ni0 = _mm256_castsi256_si128(i0);
        __m128i ni1 = _mm256_extractf128_si256(i0, 1);
        __m128i ni2 = _mm256_castsi256_si128(i1);
        __m128i ni3 = _mm256_extractf128_si256(i1, 1);
        __m128i ni4 = _mm256_castsi256_si128(i2);
        __m128i ni5 = _mm256_extractf128_si256(i2, 1);
        __m128i ni6 = _mm256_castsi256_si128(i3);
        __m128i ni7 = _mm256_extractf128_si256(i3, 1);

        ni0 = _mm_packs_epi32(ni0, ni1);
        ni2 = _mm_packs_epi32(ni2, ni3);
        ni4 = _mm_packs_epi32(ni4, ni5);
        ni6 = _mm_packs_epi32(ni6, ni7);

        ni0 = _mm_packs_epi16(ni0, ni2);
        ni4 = _mm_packs_epi16(ni4, ni6);

        _mm_storeu_si128((__m128i *)(y[i].qs + 0), ni0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), ni4);
#endif
    }
#else
    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * QK8_0;

        /* Find max absolute value in block */
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) {
            float av = xb[j] >= 0 ? xb[j] : -xb[j];
            if (av > amax) amax = av;
        }

        /* Compute scale: d = max / 127 */
        float d = amax / 127.0f;
        float id = d != 0.0f ? 127.0f / amax : 0.0f;

        /* Store scale as FP16 */
        y[i].d = CK_FP32_TO_FP16(d);

        /* Quantize values */
        for (int j = 0; j < QK8_0; j++) {
            float v = xb[j] * id;
            int q = ck_nearest_int_q8_0(v);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            y[i].qs[j] = (int8_t)q;
        }
    }
#endif
}

/**
 * @brief Batch quantize FP32 to Q8_0 format (row-major output)
 *
 * Quantizes multiple rows of FP32 data to Q8_0 format, placing each row's
 * Q8_0 output at the correct byte offset for GEMM compatibility.
 *
 * Memory layout:
 *   Input:  [num_rows, k] FP32, row-major (stride = k * sizeof(float))
 *   Output: [num_rows, q8_row_bytes] Q8_0, row-major (stride = q8_row_bytes)
 *
 * where q8_row_bytes = (k / 32) * sizeof(block_q8_0) = (k / 32) * 34
 *
 * @param x Input FP32 values [num_rows * k]
 * @param vy Output Q8_0 blocks [num_rows * (k/32) blocks]
 * @param num_rows Number of rows (batch size / tokens)
 * @param k Elements per row (must be multiple of 32)
 */
void quantize_batch_q8_0(const float *x, void *vy, int num_rows, int k)
{
    const size_t row_bytes_in = (size_t)k * sizeof(float);
    const size_t row_bytes_out = (size_t)(k / QK8_0) * sizeof(block_q8_0);

    uint8_t *out = (uint8_t *)vy;
    const uint8_t *in = (const uint8_t *)x;

    for (int row = 0; row < num_rows; ++row) {
        quantize_row_q8_0(
            (const float *)(in + row * row_bytes_in),
            (void *)(out + row * row_bytes_out),
            k
        );
    }
}

/**
 * @brief Batch quantize FP32 to Q8_K format (row-major output)
 *
 * Same as quantize_batch_q8_0 but for Q8_K format (super-blocks).
 *
 * @param x Input FP32 values [num_rows * k]
 * @param vy Output Q8_K blocks
 * @param num_rows Number of rows (batch size / tokens)
 * @param k Elements per row (must be multiple of 256)
 */
void quantize_batch_q8_k(const float *x, void *vy, int num_rows, int k)
{
    /* Q8_K: 256 elements per super-block, each block is larger */
    const size_t row_bytes_in = (size_t)k * sizeof(float);
    /* Q8_K block size = 2 (d) + 256 (qs) + 32 (bsums/2) = ~274 bytes for 256 elements */
    /* Actual: sizeof(block_q8_K) from ckernel_quant.h */
    const size_t row_bytes_out = (size_t)(k / 256) * sizeof(block_q8_K);

    uint8_t *out = (uint8_t *)vy;
    const uint8_t *in = (const uint8_t *)x;

    for (int row = 0; row < num_rows; ++row) {
        quantize_row_q8_k(
            (const float *)(in + row * row_bytes_in),
            (void *)(out + row * row_bytes_out),
            k
        );
    }
}

/* ============================================================================
 * Forward Pass: GEMV y = W @ x
 * ============================================================================ */

/**
 * @brief Matrix-vector multiply with Q8_0 weights (scalar reference)
 *
 * @param y Output vector [M]
 * @param W Weight matrix in Q8_0 format [M x K]
 * @param x Input vector [K]
 * @param M Number of output rows
 * @param K Number of columns (must be multiple of 32)
 */
void gemv_q8_0_ref(float *y,
                   const void *W,
                   const float *x,
                   int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

    for (int row = 0; row < M; row++) {
        float sum = 0.0f;

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const float d = CK_FP16_TO_FP32(block->d);
            const float *xp = &x[b * QK8_0];

            for (int i = 0; i < QK8_0; i++) {
                sum += d * (float)block->qs[i] * xp[i];
            }
        }

        y[row] = sum;
    }
}

#ifdef __AVX512F__
/**
 * @brief Matrix-vector multiply with Q8_0 weights (AVX-512)
 */
void gemv_q8_0_avx512(float *y,
                      const void *W,
                      const float *x,
                      int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

    for (int row = 0; row < M; row++) {
        __m512 acc = _mm512_setzero_ps();

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const __m512 vscale = _mm512_set1_ps(CK_FP16_TO_FP32(block->d));
            const float *xp = &x[b * QK8_0];

            /* Process 32 weights in two batches of 16 */
            for (int chunk = 0; chunk < 2; chunk++) {
                /* Load 16 x int8 weights */
                __m128i q8 = _mm_loadu_si128((const __m128i *)&block->qs[chunk * 16]);

                /* Sign-extend to 32-bit */
                __m512i q32 = _mm512_cvtepi8_epi32(q8);

                /* Convert to float and scale */
                __m512 w = _mm512_mul_ps(_mm512_cvtepi32_ps(q32), vscale);

                /* Load input */
                __m512 x_vec = _mm512_loadu_ps(&xp[chunk * 16]);

                /* FMA */
                acc = _mm512_fmadd_ps(w, x_vec, acc);
            }
        }

        y[row] = _mm512_reduce_add_ps(acc);
    }
}
#endif

/* ============================================================================
 * AVX2 Implementation (Haswell+, 256-bit integer operations)
 *
 * Q8_0 format: 32 signed int8 weights per block
 *   - d: FP16 scale
 *   - qs: 32 int8 weights
 *   - Dequant: w = d * q
 *
 * AVX2 provides _mm256_cvtepi8_epi32 for efficient 8-to-32 sign extension.
 * Processes 8 weights at a time with full 256-bit FMA.
 * ============================================================================ */

#if defined(__AVX2__) && !defined(__AVX512F__)

/* Helper: AVX2 horizontal sum of 8 floats */
static inline float hsum_avx2_q8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);  /* 4 floats */
    __m128 shuf = _mm_shuffle_ps(lo, lo, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/**
 * @brief Matrix-vector multiply with Q8_0 weights (AVX2 optimized)
 *
 * Uses AVX2's _mm256_cvtepi8_epi32 for efficient sign extension.
 * Processes 8 weights at a time with FMA.
 */
void gemv_q8_0_avx2(float *y,
                    const void *W,
                    const float *x,
                    int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;  /* QK8_0 = 32 */

    for (int row = 0; row < M; row++) {
        __m256 acc = _mm256_setzero_ps();

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const float d = CK_FP16_TO_FP32(block->d);
            const __m256 vscale = _mm256_set1_ps(d);
            const float *xp = &x[b * QK8_0];

            /* Process 32 weights in 4 groups of 8 using AVX2 */

            /* Group 0: weights 0-7 */
            {
                __m128i q8 = _mm_loadl_epi64((const __m128i *)&block->qs[0]);
                __m256i q32 = _mm256_cvtepi8_epi32(q8);
                __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vscale);
                __m256 xv = _mm256_loadu_ps(&xp[0]);
                acc = _mm256_fmadd_ps(wf, xv, acc);
            }

            /* Group 1: weights 8-15 */
            {
                __m128i q8 = _mm_loadl_epi64((const __m128i *)&block->qs[8]);
                __m256i q32 = _mm256_cvtepi8_epi32(q8);
                __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vscale);
                __m256 xv = _mm256_loadu_ps(&xp[8]);
                acc = _mm256_fmadd_ps(wf, xv, acc);
            }

            /* Group 2: weights 16-23 */
            {
                __m128i q8 = _mm_loadl_epi64((const __m128i *)&block->qs[16]);
                __m256i q32 = _mm256_cvtepi8_epi32(q8);
                __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vscale);
                __m256 xv = _mm256_loadu_ps(&xp[16]);
                acc = _mm256_fmadd_ps(wf, xv, acc);
            }

            /* Group 3: weights 24-31 */
            {
                __m128i q8 = _mm_loadl_epi64((const __m128i *)&block->qs[24]);
                __m256i q32 = _mm256_cvtepi8_epi32(q8);
                __m256 wf = _mm256_mul_ps(_mm256_cvtepi32_ps(q32), vscale);
                __m256 xv = _mm256_loadu_ps(&xp[24]);
                acc = _mm256_fmadd_ps(wf, xv, acc);
            }
        }

        y[row] = hsum_avx2_q8(acc);
    }
}
#endif /* __AVX2__ && !__AVX512F__ */

/* ============================================================================
 * AVX Implementation with True SIMD (256-bit float + 128-bit integer)
 *
 * Q8_0 format: 32 signed int8 weights per block
 *   - d: FP16 scale
 *   - qs: 32 int8 weights
 *   - Dequant: w = d * q
 *
 * This is much simpler than Q5_0 since weights are already in int8 format.
 * We use SSE for integer-to-float conversion and AVX for accumulation.
 * ============================================================================ */

#if defined(__AVX__) && !defined(__AVX2__) && !defined(__AVX512F__)

/* Helper: SSE horizontal sum of 4 floats */
static inline float hsum_sse_q8(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/**
 * @brief Matrix-vector multiply with Q8_0 weights (AVX + SSE optimized)
 *
 * Uses full SIMD: SSE for int8->float conversion, SSE/AVX for dot product.
 * ~4-6x faster than scalar reference on Ivy Bridge.
 */
void gemv_q8_0_avx(float *y,
                   const void *W,
                   const float *x,
                   int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;  /* QK8_0 = 32 */

    for (int row = 0; row < M; row++) {
        /* Use 4 SSE accumulators for ILP */
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps();
        __m128 acc3 = _mm_setzero_ps();

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const float d = CK_FP16_TO_FP32(block->d);
            const float *xp = &x[b * QK8_0];
            const __m128 vscale = _mm_set1_ps(d);

            /* Load 32 int8 weights in 2 SSE loads of 16 bytes each */
            __m128i q8_0 = _mm_loadu_si128((const __m128i *)&block->qs[0]);
            __m128i q8_1 = _mm_loadu_si128((const __m128i *)&block->qs[16]);

            /* Process first 16 weights: convert int8 -> int16 -> int32 -> float */
            /* Chunk 0: weights 0-3 */
            {
                __m128i q16 = _mm_cvtepi8_epi16(q8_0);  /* 8 int8 -> 8 int16 */
                __m128i q32 = _mm_cvtepi16_epi32(q16);  /* 4 int16 -> 4 int32 */
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[0]);
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(w, vx));
            }

            /* Chunk 1: weights 4-7 */
            {
                __m128i q16 = _mm_cvtepi8_epi16(q8_0);
                __m128i q32 = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[4]);
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(w, vx));
            }

            /* Chunk 2: weights 8-11 */
            {
                __m128i q8_shifted = _mm_srli_si128(q8_0, 8);  /* shift right 8 bytes */
                __m128i q16 = _mm_cvtepi8_epi16(q8_shifted);
                __m128i q32 = _mm_cvtepi16_epi32(q16);
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[8]);
                acc2 = _mm_add_ps(acc2, _mm_mul_ps(w, vx));
            }

            /* Chunk 3: weights 12-15 */
            {
                __m128i q8_shifted = _mm_srli_si128(q8_0, 8);
                __m128i q16 = _mm_cvtepi8_epi16(q8_shifted);
                __m128i q32 = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[12]);
                acc3 = _mm_add_ps(acc3, _mm_mul_ps(w, vx));
            }

            /* Process second 16 weights (16-31) */
            /* Chunk 4: weights 16-19 */
            {
                __m128i q16 = _mm_cvtepi8_epi16(q8_1);
                __m128i q32 = _mm_cvtepi16_epi32(q16);
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[16]);
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(w, vx));
            }

            /* Chunk 5: weights 20-23 */
            {
                __m128i q16 = _mm_cvtepi8_epi16(q8_1);
                __m128i q32 = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[20]);
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(w, vx));
            }

            /* Chunk 6: weights 24-27 */
            {
                __m128i q8_shifted = _mm_srli_si128(q8_1, 8);
                __m128i q16 = _mm_cvtepi8_epi16(q8_shifted);
                __m128i q32 = _mm_cvtepi16_epi32(q16);
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[24]);
                acc2 = _mm_add_ps(acc2, _mm_mul_ps(w, vx));
            }

            /* Chunk 7: weights 28-31 */
            {
                __m128i q8_shifted = _mm_srli_si128(q8_1, 8);
                __m128i q16 = _mm_cvtepi8_epi16(q8_shifted);
                __m128i q32 = _mm_cvtepi16_epi32(_mm_srli_si128(q16, 8));
                __m128 w = _mm_mul_ps(_mm_cvtepi32_ps(q32), vscale);
                __m128 vx = _mm_loadu_ps(&xp[28]);
                acc3 = _mm_add_ps(acc3, _mm_mul_ps(w, vx));
            }
        }

        /* Combine accumulators and reduce */
        __m128 sum01 = _mm_add_ps(acc0, acc1);
        __m128 sum23 = _mm_add_ps(acc2, acc3);
        __m128 sum = _mm_add_ps(sum01, sum23);

        y[row] = hsum_sse_q8(sum);
    }
}
#endif /* __AVX__ && !__AVX512F__ */

#if defined(__SSE4_1__)
#include <immintrin.h>

/* Helper macro: extract 4 int8 weights at byte offset, convert to float, multiply with x */
#define SSE_Q8_BLOCK(q8_reg, offset, xp, d_val, acc) do { \
    __m128 vx = _mm_loadu_ps(&(xp)[offset]); \
    __m128i qw = _mm_cvtepi8_epi32(_mm_srli_si128(q8_reg, offset)); \
    __m128 vw = _mm_cvtepi32_ps(qw); \
    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(vw, vx), _mm_set1_ps(d_val))); \
} while(0)

void gemv_q8_0_sse(float *y,
                   const void *W,
                   const float *x,
                   int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

    for (int row = 0; row < M; row++) {
        __m128 acc = _mm_setzero_ps();

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const float d_val = CK_FP16_TO_FP32(block->d);
            const float *xp = &x[b * QK8_0];

            /* Load 32 weights (signed 8-bit) in two 16-byte chunks */
            __m128i q8_0 = _mm_loadu_si128((const __m128i *)&block->qs[0]);
            __m128i q8_1 = _mm_loadu_si128((const __m128i *)&block->qs[16]);

            /* Process first 16 weights (q8_0) - unrolled with compile-time constants */
            SSE_Q8_BLOCK(q8_0, 0, xp, d_val, acc);
            SSE_Q8_BLOCK(q8_0, 4, xp, d_val, acc);
            SSE_Q8_BLOCK(q8_0, 8, xp, d_val, acc);
            SSE_Q8_BLOCK(q8_0, 12, xp, d_val, acc);

            /* Process second 16 weights (q8_1) - offset xp by 16 */
            const float *xp1 = xp + 16;
            SSE_Q8_BLOCK(q8_1, 0, xp1, d_val, acc);
            SSE_Q8_BLOCK(q8_1, 4, xp1, d_val, acc);
            SSE_Q8_BLOCK(q8_1, 8, xp1, d_val, acc);
            SSE_Q8_BLOCK(q8_1, 12, xp1, d_val, acc);
        }

        /* Horizontal sum */
        acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(1, 0, 3, 2)));
        acc = _mm_add_ps(acc, _mm_shuffle_ps(acc, acc, _MM_SHUFFLE(0, 1, 0, 1)));
        _mm_store_ss(&y[row], acc);
    }
}

#undef SSE_Q8_BLOCK
#endif

/**
 * @brief Auto-dispatch GEMV for Q8_0 weights based on CPU features
 *
 * Dispatch priority (best available):
 *   1. AVX-512 (512-bit vectors) - Intel Skylake-X+
 *   2. AVX2+FMA (256-bit vectors) - Intel Haswell+
 *   3. AVX (256-bit vectors) - Intel Sandy Bridge+
 *   4. SSE4.1 (128-bit vectors) - Intel Nehalem+
 *   5. Reference (scalar) - Fallback
 *
 * Uses ck_features.h for standardized feature detection.
 *
 * @param y Output vector [M]
 * @param W Weight matrix in Q8_0 format [M x K]
 * @param x Input vector [K]
 * @param M Number of output rows
 * @param K Number of input columns (hidden dimension)
 */
void gemv_q8_0(float *y,
               const void *W,
               const float *x,
               int M, int K)
{
    if (ck_q8_0_debug_ref()) {
        gemv_q8_0_ref(y, W, x, M, K);
        return;
    }

// Dispatch order: AVX512 > AVX2 > AVX > SSE > ref
#if defined(__AVX512F__)
    gemv_q8_0_avx512(y, W, x, M, K);
#elif defined(__AVX2__)
    gemv_q8_0_avx2(y, W, x, M, K);
#elif defined(__AVX__)
    gemv_q8_0_avx(y, W, x, M, K);
#elif defined(__SSE4_1__)
    gemv_q8_0_sse(y, W, x, M, K);
#else
    gemv_q8_0_ref(y, W, x, M, K);
#endif
}

/* ============================================================================
 * Forward Pass: GEMM Y = W @ X
 * ============================================================================ */

/**
 * @brief Matrix-matrix multiply with Q8_0 weights
 */
void gemm_q8_0(float *Y,
               const void *W,
               const float *X,
               int M, int N, int K)
{
    for (int n = 0; n < N; n++) {
        gemv_q8_0(&Y[n * M], W, &X[n * K], M, K);
    }
}

/* ============================================================================
 * GEMM NT: C = A @ B^T + bias  (B stored as N rows of K elements)
 * ============================================================================ */

/**
 * @brief Matrix-matrix multiply: C[M,N] = A[M,K] @ B[N,K]^T + bias
 *
 * @param A Input matrix [M x K], row-major FP32
 * @param B Weight matrix in Q8_0 format, [N x K] stored row-major
 * @param bias Optional bias [N], NULL if not used
 * @param C Output [M x N], row-major FP32
 * @param M Batch size (number of tokens)
 * @param N Output dimension (number of rows in B)
 * @param K Input dimension
 */
static void gemm_nt_q8_0_rowloop(const float *A,
                                  const void *B,
                                  const float *bias,
                                  float *C,
                                  int M, int N, int K)
{
    for (int m = 0; m < M; m++) {
        gemv_q8_0(&C[(size_t)m * N], B, &A[(size_t)m * K], N, K);
        if (bias) {
            for (int n = 0; n < N; n++) C[(size_t)m * N + n] += bias[n];
        }
    }
}

#if defined(__AVX512F__)
static inline float hsum512_ps_q80(__m512 v)
{
    return _mm512_reduce_add_ps(v);
}

static void gemm_nt_q8_0_m4n4_avx512(const float *A,
                                      const void *B,
                                      const float *bias,
                                      float *C,
                                      int M, int N, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)B;
    const int blocks_per_row = K / QK8_0;
    const int M4 = M & ~3;
    const int N4 = N & ~3;

    for (int m = 0; m < M4; m += 4) {
        for (int n = 0; n < N4; n += 4) {
            __m512 acc00 = _mm512_setzero_ps(), acc01 = _mm512_setzero_ps();
            __m512 acc02 = _mm512_setzero_ps(), acc03 = _mm512_setzero_ps();
            __m512 acc10 = _mm512_setzero_ps(), acc11 = _mm512_setzero_ps();
            __m512 acc12 = _mm512_setzero_ps(), acc13 = _mm512_setzero_ps();
            __m512 acc20 = _mm512_setzero_ps(), acc21 = _mm512_setzero_ps();
            __m512 acc22 = _mm512_setzero_ps(), acc23 = _mm512_setzero_ps();
            __m512 acc30 = _mm512_setzero_ps(), acc31 = _mm512_setzero_ps();
            __m512 acc32 = _mm512_setzero_ps(), acc33 = _mm512_setzero_ps();

            const block_q8_0 *b0 = blocks + (size_t)(n + 0) * blocks_per_row;
            const block_q8_0 *b1 = blocks + (size_t)(n + 1) * blocks_per_row;
            const block_q8_0 *b2 = blocks + (size_t)(n + 2) * blocks_per_row;
            const block_q8_0 *b3 = blocks + (size_t)(n + 3) * blocks_per_row;
            const float *a0 = A + (size_t)(m + 0) * K;
            const float *a1 = A + (size_t)(m + 1) * K;
            const float *a2 = A + (size_t)(m + 2) * K;
            const float *a3 = A + (size_t)(m + 3) * K;

            for (int ib = 0; ib < blocks_per_row; ++ib) {
                const int k0 = ib * QK8_0;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    const int off = chunk * 16;
                    const __m512 x0 = _mm512_loadu_ps(a0 + k0 + off);
                    const __m512 x1 = _mm512_loadu_ps(a1 + k0 + off);
                    const __m512 x2 = _mm512_loadu_ps(a2 + k0 + off);
                    const __m512 x3 = _mm512_loadu_ps(a3 + k0 + off);

                    __m128i q0 = _mm_loadu_si128((const __m128i *)&b0[ib].qs[off]);
                    __m128i q1 = _mm_loadu_si128((const __m128i *)&b1[ib].qs[off]);
                    __m128i q2 = _mm_loadu_si128((const __m128i *)&b2[ib].qs[off]);
                    __m128i q3 = _mm_loadu_si128((const __m128i *)&b3[ib].qs[off]);

                    __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0)),
                                              _mm512_set1_ps(CK_FP16_TO_FP32(b0[ib].d)));
                    __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1)),
                                              _mm512_set1_ps(CK_FP16_TO_FP32(b1[ib].d)));
                    __m512 w2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q2)),
                                              _mm512_set1_ps(CK_FP16_TO_FP32(b2[ib].d)));
                    __m512 w3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q3)),
                                              _mm512_set1_ps(CK_FP16_TO_FP32(b3[ib].d)));

                    acc00 = _mm512_fmadd_ps(w0, x0, acc00);
                    acc01 = _mm512_fmadd_ps(w1, x0, acc01);
                    acc02 = _mm512_fmadd_ps(w2, x0, acc02);
                    acc03 = _mm512_fmadd_ps(w3, x0, acc03);
                    acc10 = _mm512_fmadd_ps(w0, x1, acc10);
                    acc11 = _mm512_fmadd_ps(w1, x1, acc11);
                    acc12 = _mm512_fmadd_ps(w2, x1, acc12);
                    acc13 = _mm512_fmadd_ps(w3, x1, acc13);
                    acc20 = _mm512_fmadd_ps(w0, x2, acc20);
                    acc21 = _mm512_fmadd_ps(w1, x2, acc21);
                    acc22 = _mm512_fmadd_ps(w2, x2, acc22);
                    acc23 = _mm512_fmadd_ps(w3, x2, acc23);
                    acc30 = _mm512_fmadd_ps(w0, x3, acc30);
                    acc31 = _mm512_fmadd_ps(w1, x3, acc31);
                    acc32 = _mm512_fmadd_ps(w2, x3, acc32);
                    acc33 = _mm512_fmadd_ps(w3, x3, acc33);
                }
            }

            const float b00 = bias ? bias[n + 0] : 0.0f;
            const float b01 = bias ? bias[n + 1] : 0.0f;
            const float b02 = bias ? bias[n + 2] : 0.0f;
            const float b03 = bias ? bias[n + 3] : 0.0f;
            C[(size_t)(m + 0) * N + n + 0] = hsum512_ps_q80(acc00) + b00;
            C[(size_t)(m + 0) * N + n + 1] = hsum512_ps_q80(acc01) + b01;
            C[(size_t)(m + 0) * N + n + 2] = hsum512_ps_q80(acc02) + b02;
            C[(size_t)(m + 0) * N + n + 3] = hsum512_ps_q80(acc03) + b03;
            C[(size_t)(m + 1) * N + n + 0] = hsum512_ps_q80(acc10) + b00;
            C[(size_t)(m + 1) * N + n + 1] = hsum512_ps_q80(acc11) + b01;
            C[(size_t)(m + 1) * N + n + 2] = hsum512_ps_q80(acc12) + b02;
            C[(size_t)(m + 1) * N + n + 3] = hsum512_ps_q80(acc13) + b03;
            C[(size_t)(m + 2) * N + n + 0] = hsum512_ps_q80(acc20) + b00;
            C[(size_t)(m + 2) * N + n + 1] = hsum512_ps_q80(acc21) + b01;
            C[(size_t)(m + 2) * N + n + 2] = hsum512_ps_q80(acc22) + b02;
            C[(size_t)(m + 2) * N + n + 3] = hsum512_ps_q80(acc23) + b03;
            C[(size_t)(m + 3) * N + n + 0] = hsum512_ps_q80(acc30) + b00;
            C[(size_t)(m + 3) * N + n + 1] = hsum512_ps_q80(acc31) + b01;
            C[(size_t)(m + 3) * N + n + 2] = hsum512_ps_q80(acc32) + b02;
            C[(size_t)(m + 3) * N + n + 3] = hsum512_ps_q80(acc33) + b03;
        }
    }

    if (N4 < N) {
        gemm_nt_q8_0_rowloop(A, B, bias, C, M, N, K);
        return;
    }
    for (int m = M4; m < M; ++m) {
        gemv_q8_0(&C[(size_t)m * N], B, &A[(size_t)m * K], N, K);
        if (bias) {
            for (int n = 0; n < N; ++n) C[(size_t)m * N + n] += bias[n];
        }
    }
}
#endif

void gemm_nt_q8_0(const float *A,
                  const void *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K)
{
#if defined(__AVX512F__)
    if (ck_q8_0_fp32_m4n4_enabled() && M >= 4 && N >= 4 && K % QK8_0 == 0) {
        gemm_nt_q8_0_m4n4_avx512(A, B, bias, C, M, N, K);
        return;
    }
#endif
    gemm_nt_q8_0_rowloop(A, B, bias, C, M, N, K);
}

/* ============================================================================
 * Backward Pass: Gradient w.r.t. Input
 * ============================================================================ */

/**
 * @brief Backward pass: compute input gradient (scalar reference)
 *
 * @param dX Output gradient w.r.t. input [K]
 * @param W Weight matrix in Q8_0 format [M x K]
 * @param dY Gradient w.r.t. output [M]
 * @param M Number of output rows
 * @param K Number of columns (input dimension)
 */
void gemv_q8_0_backward_ref(float *dX,
                            const void *W,
                            const float *dY,
                            int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

    /* Zero output gradient */
    memset(dX, 0, K * sizeof(float));

    /* Accumulate: dX += W^T @ dY */
    for (int row = 0; row < M; row++) {
        const float dy = dY[row];

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const float d = CK_FP16_TO_FP32(block->d);
            float *dxp = &dX[b * QK8_0];

            for (int i = 0; i < QK8_0; i++) {
                dxp[i] += d * (float)block->qs[i] * dy;
            }
        }
    }
}

#ifdef __AVX512F__
/**
 * @brief Backward pass with AVX-512
 */
void gemv_q8_0_backward_avx512(float *dX,
                               const void *W,
                               const float *dY,
                               int M, int K)
{
    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

    /* Zero output */
    memset(dX, 0, K * sizeof(float));

    for (int row = 0; row < M; row++) {
        const __m512 vdy = _mm512_set1_ps(dY[row]);

        for (int b = 0; b < blocks_per_row; b++) {
            const block_q8_0 *block = &blocks[row * blocks_per_row + b];
            const __m512 vscale = _mm512_set1_ps(CK_FP16_TO_FP32(block->d));
            float *dxp = &dX[b * QK8_0];

            /* Process 32 weights in two batches of 16 */
            for (int chunk = 0; chunk < 2; chunk++) {
                /* Load and dequantize weights */
                __m128i q8 = _mm_loadu_si128((const __m128i *)&block->qs[chunk * 16]);
                __m512i q32 = _mm512_cvtepi8_epi32(q8);
                __m512 w = _mm512_mul_ps(_mm512_cvtepi32_ps(q32), vscale);

                /* Compute gradient */
                __m512 grad = _mm512_mul_ps(w, vdy);

                /* Accumulate */
                __m512 dx_cur = _mm512_loadu_ps(&dxp[chunk * 16]);
                _mm512_storeu_ps(&dxp[chunk * 16], _mm512_add_ps(dx_cur, grad));
            }
        }
    }
}
#endif

/**
 * @brief Auto-dispatch backward
 */
void gemv_q8_0_backward(float *dX,
                        const void *W,
                        const float *dY,
                        int M, int K)
{
#ifdef __AVX512F__
    gemv_q8_0_backward_avx512(dX, W, dY, M, K);
#else
    gemv_q8_0_backward_ref(dX, W, dY, M, K);
#endif
}

/**
 * @brief Batched backward pass
 */
void gemm_q8_0_backward(float *dX,
                        const void *W,
                        const float *dY,
                        int M, int N, int K)
{
    for (int n = 0; n < N; n++) {
        gemv_q8_0_backward(&dX[n * K], W, &dY[n * M], M, K);
    }
}

/* ============================================================================
 * Dot Product Utility
 * ============================================================================ */

float dot_q8_0(const void *w_q8_0, const float *x, int K)
{
    float result;
    gemv_q8_0(&result, w_q8_0, x, 1, K);
    return result;
}

#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
/* Match ggml x86 horizontal reduction order for Q8_0 x Q8_0 parity. */
static inline float hsum_float_8_q8_0(const __m256 x)
{
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

#if defined(__AVX2__) || defined(__AVX512F__)
static inline __m256 sum_i16_pairs_float_q8_0_avx2(const __m256i x)
{
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i summed_pairs = _mm256_madd_epi16(ones, x);
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_us8_pairs_float_q8_0_avx2(const __m256i ax, const __m256i sy)
{
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#elif defined(__AVXVNNI__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbusd_avx_epi32(zero, ax, sy);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return sum_i16_pairs_float_q8_0_avx2(dot);
#endif
}

static inline __m256 mul_sum_i8_pairs_float_q8_0_avx2(const __m256i x, const __m256i y)
{
#if __AVXVNNIINT8__
    const __m256i zero = _mm256_setzero_si256();
    const __m256i summed_pairs = _mm256_dpbssd_epi32(zero, x, y);
    return _mm256_cvtepi32_ps(summed_pairs);
#else
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return mul_sum_us8_pairs_float_q8_0_avx2(ax, sy);
#endif
}
#elif defined(__AVX__)
static inline __m128i mul_add_epi8_sse_q8_0(const __m128i x, const __m128i y)
{
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    return _mm_maddubs_epi16(ax, sy);
}

static inline __m256 sum_i16_pairs_float_q8_0_avx(const __m128i xh, const __m128i xl)
{
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i summed_pairsl = _mm_madd_epi16(ones, xl);
    const __m128i summed_pairsh = _mm_madd_epi16(ones, xh);
    const __m256i summed_pairs = _mm256_insertf128_si256(
        _mm256_castsi128_si256(summed_pairsl),
        summed_pairsh,
        1
    );
    return _mm256_cvtepi32_ps(summed_pairs);
}

static inline __m256 mul_sum_i8_quad_float_q8_0_avx(const __m128i x_1_0,
                                                    const __m128i x_1_1,
                                                    const __m128i x_2_0,
                                                    const __m128i x_2_1,
                                                    const __m128i y_1_0,
                                                    const __m128i y_1_1,
                                                    const __m128i y_2_0,
                                                    const __m128i y_2_1)
{
    const __m128i mone = _mm_set1_epi16(1);

    const __m128i p16_1_0 = mul_add_epi8_sse_q8_0(x_1_0, y_1_0);
    const __m128i p16_1_1 = mul_add_epi8_sse_q8_0(x_1_1, y_1_1);
    const __m128i p16_2_0 = mul_add_epi8_sse_q8_0(x_2_0, y_2_0);
    const __m128i p16_2_1 = mul_add_epi8_sse_q8_0(x_2_1, y_2_1);
    const __m128i p_1_0 = _mm_madd_epi16(p16_1_0, mone);
    const __m128i p_1_1 = _mm_madd_epi16(p16_1_1, mone);
    const __m128i p_2_0 = _mm_madd_epi16(p16_2_0, mone);
    const __m128i p_2_1 = _mm_madd_epi16(p16_2_1, mone);
    const __m128i p_1 = _mm_add_epi32(p_1_0, p_1_1);
    const __m128i p_2 = _mm_add_epi32(p_2_0, p_2_1);
    const __m256i packed = _mm256_insertf128_si256(_mm256_castsi128_si256(p_1), p_2, 1);
    return _mm256_cvtepi32_ps(packed);
}

static inline __m256 quad_fp16_delta_float_q8_0_avx(uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1)
{
    return _mm256_set_m128(
        _mm_set1_ps(CK_FP16_TO_FP32(x1) * CK_FP16_TO_FP32(y1)),
        _mm_set1_ps(CK_FP16_TO_FP32(x0) * CK_FP16_TO_FP32(y0))
    );
}
#endif
#endif

/* ============================================================================
 * Quantized Dot Product: Q8_0 x Q8_0
 *
 * This matches llama.cpp's ggml_vec_dot_q8_0_q8_0 exactly.
 * Both weights and input are in Q8_0 format, enabling pure integer dot products.
 * Result: sum_blocks( (d_w * d_x) * sum_weights( w8 * x8 ) )
 *
 * Key difference from gemv_q8_0:
 *   - gemv_q8_0: Takes FP32 input, dequantizes weights to FP32, FP32 dot
 *   - vec_dot_q8_0_q8_0: Takes Q8_0 input, does integer dot, scales at end
 *
 * The quantized path is faster and matches llama.cpp for parity testing.
 * ============================================================================ */

/**
 * @brief Quantized dot product: Q8_0 weights x Q8_0 input (scalar reference)
 *
 * @param n Number of elements (must be multiple of 32)
 * @param s Output: scalar dot product result
 * @param vx Q8_0 quantized weights
 * @param vy Q8_0 quantized input
 */
void vec_dot_q8_0_q8_0_ref(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;  /* 32 */
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j] * y[ib].qs[j];
        }

        sumf += sumi * (CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

#if defined(__ARM_NEON) || defined(__aarch64__)
void vec_dot_q8_0_q8_0_neon(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const int8x16_t x0 = vld1q_s8(&x[ib].qs[0]);
        const int8x16_t x1 = vld1q_s8(&x[ib].qs[16]);
        const int8x16_t y0 = vld1q_s8(&y[ib].qs[0]);
        const int8x16_t y1 = vld1q_s8(&y[ib].qs[16]);

        int32x4_t acc = vdupq_n_s32(0);

        const int16x8_t p0 = vmull_s8(vget_low_s8(x0), vget_low_s8(y0));
        const int16x8_t p1 = vmull_s8(vget_high_s8(x0), vget_high_s8(y0));
        const int16x8_t p2 = vmull_s8(vget_low_s8(x1), vget_low_s8(y1));
        const int16x8_t p3 = vmull_s8(vget_high_s8(x1), vget_high_s8(y1));

        acc = vaddq_s32(acc, vpaddlq_s16(p0));
        acc = vaddq_s32(acc, vpaddlq_s16(p1));
        acc = vaddq_s32(acc, vpaddlq_s16(p2));
        acc = vaddq_s32(acc, vpaddlq_s16(p3));

        int32_t lanes[4];
        vst1q_s32(lanes, acc);
        const int sumi = lanes[0] + lanes[1] + lanes[2] + lanes[3];

        sumf += (float)sumi * (CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}
#endif

#if defined(__AVX2__) && !defined(__AVX512F__)
void vec_dot_q8_0_q8_0_avx2(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    int ib = 0;
    float sumf = 0.0f;
    __m256 acc = _mm256_setzero_ps();

    for (; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d));
        const __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
        const __m256 q = mul_sum_i8_pairs_float_q8_0_avx2(qx, qy);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(d, q, acc);
#else
        acc = _mm256_add_ps(_mm256_mul_ps(d, q), acc);
#endif
    }

    sumf = hsum_float_8_q8_0(acc);
    *s = sumf;
}
#endif

#ifdef __AVX512F__
/**
 * @brief Quantized dot product Q8_0 x Q8_0 (AVX-512)
 */
void vec_dot_q8_0_q8_0_avx512(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    /*
     * ggml keeps the Q8_0 dot on its AVX2 eight-lane accumulation tree even
     * in an AVX-512 build. Preserve that numerical contract here: reducing
     * every block to a scalar first changes FP32 addition order and is not
     * bit-exact at production vision widths.
     */
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const __m256 d = _mm256_set1_ps(
            CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d));
        const __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
        const __m256 q = mul_sum_i8_pairs_float_q8_0_avx2(qx, qy);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(d, q, acc);
#else
        acc = _mm256_add_ps(_mm256_mul_ps(d, q), acc);
#endif
    }

    *s = hsum_float_8_q8_0(acc);
}
#endif

#if defined(__AVX__) && !defined(__AVX2__) && !defined(__AVX512F__)
/**
 * @brief Quantized dot product Q8_0 x Q8_0 (AVX + SSE)
 */
void vec_dot_q8_0_q8_0_avx(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    int ib = 0;
    __m256 accum = _mm256_setzero_ps();

    for (; ib + 1 < nb; ib += 2) {
        const __m128i qx_1_0 = _mm_loadu_si128((const __m128i *)x[ib].qs);
        const __m128i qx_1_1 = _mm_loadu_si128((const __m128i *)x[ib].qs + 1);
        const __m128i qx_2_0 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
        const __m128i qx_2_1 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs + 1);
        const __m128i qy_1_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
        const __m128i qy_1_1 = _mm_loadu_si128((const __m128i *)y[ib].qs + 1);
        const __m128i qy_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
        const __m128i qy_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

        const __m256 p = mul_sum_i8_quad_float_q8_0_avx(
            qx_1_0, qx_1_1, qx_2_0, qx_2_1,
            qy_1_0, qy_1_1, qy_2_0, qy_2_1
        );
        const __m256 deltas = quad_fp16_delta_float_q8_0_avx(
            x[ib].d, y[ib].d, x[ib + 1].d, y[ib + 1].d
        );
        accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
    }

    float sumf = hsum_float_8_q8_0(accum);
    for (; ib < nb; ++ib) {
        int sumi = 0;
        for (int j = 0; j < qk; ++j) {
            sumi += x[ib].qs[j] * y[ib].qs[j];
        }
        sumf += (float)sumi * (CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d));
    }
    *s = sumf;
}
#endif

#if defined(__SSE4_1__) && !defined(__AVX__)
/**
 * @brief Quantized dot product Q8_0 x Q8_0 (SSE4.1)
 */
void vec_dot_q8_0_q8_0_sse(int n, float *s, const void *vx, const void *vy)
{
    const int qk = QK8_0;
    const int nb = n / qk;

    const block_q8_0 *x = (const block_q8_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)vy;

    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const float d = CK_FP16_TO_FP32(x[ib].d) * CK_FP16_TO_FP32(y[ib].d);

        __m128i acc_lo = _mm_setzero_si128();
        __m128i acc_hi = _mm_setzero_si128();

        /* Process 32 elements in 4 groups of 8 */
        for (int j = 0; j < 32; j += 8) {
            /* Load 8 int8 values from each */
            __m128i x8 = _mm_loadl_epi64((const __m128i *)&x[ib].qs[j]);
            __m128i y8 = _mm_loadl_epi64((const __m128i *)&y[ib].qs[j]);

            /* Sign-extend to 16-bit */
            __m128i x16 = _mm_cvtepi8_epi16(x8);
            __m128i y16 = _mm_cvtepi8_epi16(y8);

            /* Multiply and add horizontally: (a0*b0 + a1*b1, a2*b2 + a3*b3, ...) */
            __m128i prod = _mm_madd_epi16(x16, y16);

            /* Accumulate */
            acc_lo = _mm_add_epi32(acc_lo, prod);
        }

        /* Horizontal sum */
        acc_lo = _mm_add_epi32(acc_lo, _mm_shuffle_epi32(acc_lo, _MM_SHUFFLE(1, 0, 3, 2)));
        acc_lo = _mm_add_epi32(acc_lo, _mm_shuffle_epi32(acc_lo, _MM_SHUFFLE(0, 1, 0, 1)));
        int sumi = _mm_extract_epi32(acc_lo, 0);

        sumf += d * (float)sumi;
    }

    *s = sumf;
}
#endif

/**
 * @brief Auto-dispatch quantized dot product Q8_0 x Q8_0
 */
void vec_dot_q8_0_q8_0(int n, float *s, const void *vx, const void *vy)
{
    if (ck_q8_0_q8_0_debug_ref()) {
        vec_dot_q8_0_q8_0_ref(n, s, vx, vy);
        return;
    }
#ifdef __AVX512F__
    vec_dot_q8_0_q8_0_avx512(n, s, vx, vy);
#elif defined(__AVX2__)
    vec_dot_q8_0_q8_0_avx2(n, s, vx, vy);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    vec_dot_q8_0_q8_0_neon(n, s, vx, vy);
#elif defined(__AVX__)
    vec_dot_q8_0_q8_0_avx(n, s, vx, vy);
#elif defined(__SSE4_1__)
    vec_dot_q8_0_q8_0_sse(n, s, vx, vy);
#else
    vec_dot_q8_0_q8_0_ref(n, s, vx, vy);
#endif
}

/* ============================================================================
 * Quantized GEMV: y = W @ x where W is Q8_0 and x is Q8_0
 *
 * This is the quantized equivalent of gemv_q8_0, but takes pre-quantized
 * input in Q8_0 format. Used for parity testing with llama.cpp.
 * ============================================================================ */

/**
 * @brief Matrix-vector multiply with Q8_0 weights and Q8_0 input
 *
 * @param y Output vector [M]
 * @param W Weight matrix in Q8_0 format [M x K]
 * @param x_q8 Input vector in Q8_0 format [K]
 * @param M Number of output rows
 * @param K Number of columns (must be multiple of 32)
 */
void gemv_q8_0_q8_0(float *y,
                     const void *W,
                     const void *x_q8,
                     int M, int K)
{
    const block_q8_0 *w_blocks = (const block_q8_0 *)W;
    const block_q8_0 *x_blocks = (const block_q8_0 *)x_q8;
    const int blocks_per_row = K / QK8_0;

    for (int row = 0; row < M; row++) {
        vec_dot_q8_0_q8_0(K, &y[row],
                          &w_blocks[row * blocks_per_row],
                          x_blocks);
    }
}

/*
 * Four-output Q8_0 dot provider.
 *
 * Each output keeps the same eight-lane accumulator and horizontal reduction
 * as vec_dot_q8_0_q8_0(), but four independent rows share the activation load
 * and expose enough independent VNNI chains to hide dot-product latency.
 */
void gemv_q8_0_q8_0_x4(float *y,
                        const void *W,
                        const void *x_q8,
                        int M, int K)
{
#if defined(__AVX2__) || defined(__AVX512F__)
    if (ck_q8_0_q8_0_debug_ref() || (K % QK8_0) != 0) {
        gemv_q8_0_q8_0(y, W, x_q8, M, K);
        return;
    }

    const block_q8_0 *w = (const block_q8_0 *)W;
    const block_q8_0 *x = (const block_q8_0 *)x_q8;
    const int nb = K / QK8_0;
    int row = 0;
    for (; row + 3 < M; row += 4) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        const block_q8_0 *w0 = w + (size_t)(row + 0) * (size_t)nb;
        const block_q8_0 *w1 = w + (size_t)(row + 1) * (size_t)nb;
        const block_q8_0 *w2 = w + (size_t)(row + 2) * (size_t)nb;
        const block_q8_0 *w3 = w + (size_t)(row + 3) * (size_t)nb;

        for (int ib = 0; ib < nb; ++ib) {
            const __m256i qx = _mm256_loadu_si256((const __m256i *)x[ib].qs);
            const float dx = CK_FP16_TO_FP32(x[ib].d);
            const __m256i qw0 = _mm256_loadu_si256((const __m256i *)w0[ib].qs);
            const __m256i qw1 = _mm256_loadu_si256((const __m256i *)w1[ib].qs);
            const __m256i qw2 = _mm256_loadu_si256((const __m256i *)w2[ib].qs);
            const __m256i qw3 = _mm256_loadu_si256((const __m256i *)w3[ib].qs);
            const __m256 p0 = mul_sum_i8_pairs_float_q8_0_avx2(qw0, qx);
            const __m256 p1 = mul_sum_i8_pairs_float_q8_0_avx2(qw1, qx);
            const __m256 p2 = mul_sum_i8_pairs_float_q8_0_avx2(qw2, qx);
            const __m256 p3 = mul_sum_i8_pairs_float_q8_0_avx2(qw3, qx);
            const __m256 d0 = _mm256_set1_ps(CK_FP16_TO_FP32(w0[ib].d) * dx);
            const __m256 d1 = _mm256_set1_ps(CK_FP16_TO_FP32(w1[ib].d) * dx);
            const __m256 d2 = _mm256_set1_ps(CK_FP16_TO_FP32(w2[ib].d) * dx);
            const __m256 d3 = _mm256_set1_ps(CK_FP16_TO_FP32(w3[ib].d) * dx);
#if defined(__FMA__)
            acc0 = _mm256_fmadd_ps(d0, p0, acc0);
            acc1 = _mm256_fmadd_ps(d1, p1, acc1);
            acc2 = _mm256_fmadd_ps(d2, p2, acc2);
            acc3 = _mm256_fmadd_ps(d3, p3, acc3);
#else
            acc0 = _mm256_add_ps(_mm256_mul_ps(d0, p0), acc0);
            acc1 = _mm256_add_ps(_mm256_mul_ps(d1, p1), acc1);
            acc2 = _mm256_add_ps(_mm256_mul_ps(d2, p2), acc2);
            acc3 = _mm256_add_ps(_mm256_mul_ps(d3, p3), acc3);
#endif
        }
        y[row + 0] = hsum_float_8_q8_0(acc0);
        y[row + 1] = hsum_float_8_q8_0(acc1);
        y[row + 2] = hsum_float_8_q8_0(acc2);
        y[row + 3] = hsum_float_8_q8_0(acc3);
    }
    if (row < M) {
        gemv_q8_0_q8_0(y + row, w + (size_t)row * (size_t)nb,
                       x, M - row, K);
    }
#else
    gemv_q8_0_q8_0(y, W, x_q8, M, K);
#endif
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__FMA__) && !defined(__AVXVNNIINT8__)
/* Four already quantized rows. The planner only selects complete octets.
 * Unsigned VNNI inputs encode a + 128. Subtract 128 * sum(w) independently
 * in every group of four bytes, sharing the correction across all rows. */
int ck_q8_try_m4n8(const block_q8_0 *a, const block_q8_0 *w, const float *bias,
                   float *C, int N, int K)
{
    if (N % 8 || K % QK8_0 || ck_q8_0_q8_0_debug_ref()) return 0;
    const int nb = K / QK8_0;
    for (int n = 0; n < N; n += 8) {
        __m512 acc[4][4] = {0};
        for (int ib = 0; ib < nb; ++ib) {
            __m512i qa[4];
            float da[4];
            for (int r = 0; r < 4; ++r) {
                const block_q8_0 *x = a + (size_t)r * nb + ib;
                qa[r] = _mm512_xor_si512(_mm512_set1_epi8(-128),
                        _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->qs)));
                da[r] = CK_FP16_TO_FP32(x->d);
            }
            for (int c = 0; c < 4; ++c) {
                const block_q8_0 *v = w + (size_t)(n + 2*c) * nb + ib;
                const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(
                        _mm256_loadu_si256((const __m256i *)v->qs)),
                        _mm256_loadu_si256((const __m256i *)v[nb].qs), 1);
                const __m512 dw = _mm512_mask_blend_ps(0xff00,
                        _mm512_set1_ps(CK_FP16_TO_FP32(v->d)),
                        _mm512_set1_ps(CK_FP16_TO_FP32(v[nb].d)));
                const __m512i zero = _mm512_setzero_si512();
                const __m512i offset = _mm512_sub_epi32(zero,
                        _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), qw));
                for (int r = 0; r < 4; ++r) {
                    const __m512i dot = _mm512_dpbusd_epi32(offset, qa[r], qw);
                    acc[r][c] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(da[r])),
                                               _mm512_cvtepi32_ps(dot), acc[r][c]);
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float *out = C + (size_t)r * N + n + 2*c;
                out[0] = hsum_float_8_q8_0(_mm512_castps512_ps256(acc[r][c]));
                out[1] = hsum_float_8_q8_0(_mm256_castpd_ps(
                        _mm512_extractf64x4_pd(_mm512_castps_pd(acc[r][c]), 1)));
            }
        }
    }
    if (bias) {
        for (int r = 0; r < 4; ++r)
            for (int n = 0; n < N; ++n)
                C[(size_t)r * N + n] += bias[n];
    }
    return 1;
}

#if defined(CK_EXPERIMENT_Q8_SERIAL_PANEL) && CK_EXPERIMENT_Q8_SERIAL_PANEL
/* Experimental serial route. Expand one octet of weights once per call site
 * and reuse its correction and scales across M/4 tiles. Bound scratch to
 * 48 KiB, independent of the number of tokens and output columns. */
int ck_q8_try_serial_panel(const block_q8_0 *a, const block_q8_0 *w,
                           float *C, int M, int N, int K)
{
    enum { MAX_BLOCKS = 64 };
    if (M < 16 || M % 4 || N <= 0 || N % 8 || K <= 0 || K % QK8_0 ||
        K > MAX_BLOCKS * QK8_0 || ck_q8_0_q8_0_debug_ref()) return 0;
    const int nb = K / QK8_0;

    /* The x4 fallback uses psignb on activations. Negating -128 wraps
     * there, so keep those externally packed inputs on that same path. */
    for (size_t i = 0; i < (size_t)M * nb; ++i) {
        const __m256i bytes = _mm256_loadu_si256((const __m256i *)a[i].qs);
        if (_mm256_cmpeq_epi8_mask(bytes, _mm256_set1_epi8(-128))) return 0;
    }
    struct { __m512i w, offset; __m512 scale; } panel[MAX_BLOCKS][4];
    for (int n = 0; n < N; n += 8) {
        for (int ib = 0; ib < nb; ++ib) {
            for (int c = 0; c < 4; ++c) {
                const block_q8_0 *v = w + (size_t)(n + 2*c) * nb + ib;
                const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(
                        _mm256_loadu_si256((const __m256i *)v->qs)),
                        _mm256_loadu_si256((const __m256i *)v[nb].qs), 1);
                const __m512 dw = _mm512_mask_blend_ps(0xff00,
                        _mm512_set1_ps(CK_FP16_TO_FP32(v->d)),
                        _mm512_set1_ps(CK_FP16_TO_FP32(v[nb].d)));
                const __m512i zero = _mm512_setzero_si512();
                const __m512i offset = _mm512_sub_epi32(zero,
                        _mm512_dpbusd_epi32(zero, _mm512_set1_epi8(-128), qw));
                panel[ib][c].w = qw;
                panel[ib][c].offset = offset;
                panel[ib][c].scale = dw;
            }
        }
        for (int m = 0; m < M; m += 4) {
            __m512 acc[4][4] = {0};
            for (int ib = 0; ib < nb; ++ib) {
                __m512i qa[4];
                float da[4];
                for (int r = 0; r < 4; ++r) {
                    const block_q8_0 *x = a + (size_t)(m + r) * nb + ib;
                    qa[r] = _mm512_xor_si512(_mm512_set1_epi8(-128),
                            _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->qs)));
                    da[r] = CK_FP16_TO_FP32(x->d);
                }
                for (int c = 0; c < 4; ++c) {
                    const __m512i qw = panel[ib][c].w;
                    const __m512i offset = panel[ib][c].offset;
                    const __m512 dw = panel[ib][c].scale;
                    for (int r = 0; r < 4; ++r) {
                        const __m512i dot = _mm512_dpbusd_epi32(offset, qa[r], qw);
                        acc[r][c] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(da[r])),
                                                   _mm512_cvtepi32_ps(dot), acc[r][c]);
                    }
                }
            }
            /* Reduce eight independent columns in the x4 provider's order.
             * Pair 128-bit halves, then lanes two apart, then adjacent lanes. */
            for (int r = 0; r < 4; ++r) {
                const __m512 x = _mm512_add_ps(
                    _mm512_shuffle_f32x4(acc[r][0], acc[r][1], 0x88),
                    _mm512_shuffle_f32x4(acc[r][0], acc[r][1], 0xdd));
                const __m512 y = _mm512_add_ps(
                    _mm512_shuffle_f32x4(acc[r][2], acc[r][3], 0x88),
                    _mm512_shuffle_f32x4(acc[r][2], acc[r][3], 0xdd));
                const __m512 pairs = _mm512_add_ps(_mm512_shuffle_ps(x, y, 0x44),
                                                    _mm512_shuffle_ps(x, y, 0xee));
                const __m512 sums = _mm512_add_ps(pairs, _mm512_movehdup_ps(pairs));
                const __m512i order = _mm512_setr_epi32(0,4,8,12,2,6,10,14,0,0,0,0,0,0,0,0);
                _mm256_storeu_ps(C + (size_t)(m + r) * N + n,
                                 _mm512_castps512_ps256(_mm512_permutexvar_ps(order, sums)));
            }
        }
    }
    return 1;
}
#endif
#endif

/*
 * Two-token by four-output Q8_0 provider.
 *
 * Each output retains the certified eight-lane accumulator, K traversal, FMA
 * order, and horizontal reduction used by gemv_q8_0_q8_0_x4(). Processing two
 * independent token rows together reuses every weight load without coupling
 * their reductions.
 */
void gemm_q8_0_q8_0_m2n4_strided(float *C,
                                  int ldc,
                                  const void *W,
                                  const void *A_q8,
                                  int M, int N, int K)
{
#if defined(__AVX2__) || defined(__AVX512F__)
    if (ck_q8_0_q8_0_debug_ref() || (K % QK8_0) != 0) {
        const int nb = K / QK8_0;
        const block_q8_0 *a = (const block_q8_0 *)A_q8;
        for (int m = 0; m < M; ++m) {
            gemv_q8_0_q8_0(C + (size_t)m * (size_t)ldc, W,
                           a + (size_t)m * (size_t)nb, N, K);
        }
        return;
    }

    const block_q8_0 *w = (const block_q8_0 *)W;
    const block_q8_0 *a = (const block_q8_0 *)A_q8;
    const int nb = K / QK8_0;
    int m = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__FMA__) && !defined(__AVXVNNIINT8__)
    /* Compute two columns per register, retaining the original eight FP32
     * lanes and the per-block FMA order for each output. */
    for (; m + 3 < M; m += 4) {
        int n = 0;
        for (; n + 3 < N; n += 4) {
            __m512 acc[4][2] = {0};
            for (int ib = 0; ib < nb; ++ib) {
                __m512i qa[4];
                float da[4];
                for (int r = 0; r < 4; ++r) {
                    const block_q8_0 *x = a + (size_t)(m + r) * nb + ib;
                    qa[r] = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)x->qs));
                    da[r] = CK_FP16_TO_FP32(x->d);
                }
                for (int c = 0; c < 2; ++c) {
                    const block_q8_0 *v = w + (size_t)(n + 2*c) * nb + ib;
                    const __m512i qw = _mm512_inserti64x4(_mm512_castsi256_si512(
                            _mm256_loadu_si256((const __m256i *)v->qs)),
                            _mm256_loadu_si256((const __m256i *)v[nb].qs), 1);
                    const __m512 dw = _mm512_mask_blend_ps(0xff00,
                            _mm512_set1_ps(CK_FP16_TO_FP32(v->d)),
                            _mm512_set1_ps(CK_FP16_TO_FP32(v[nb].d)));
                    const __m512i zero = _mm512_setzero_si512();
                    const __mmask64 negative = _mm512_movepi8_mask(qw);
                    for (int r = 0; r < 4; ++r) {
                        const __m512i signed_a = _mm512_mask_sub_epi8(qa[r], negative, zero, qa[r]);
                        const __m512i dot = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(qw), signed_a);
                        acc[r][c] = _mm512_fmadd_ps(_mm512_mul_ps(dw, _mm512_set1_ps(da[r])),
                                                   _mm512_cvtepi32_ps(dot), acc[r][c]);
                    }
                }
            }
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 2; ++c) {
                    float *out = C + (size_t)(m + r) * ldc + n + 2*c;
                    out[0] = hsum_float_8_q8_0(_mm512_castps512_ps256(acc[r][c]));
                    out[1] = hsum_float_8_q8_0(_mm256_castpd_ps(
                            _mm512_extractf64x4_pd(_mm512_castps_pd(acc[r][c]), 1)));
                }
            }
        }
        if (n < N) {
            for (int r = 0; r < 4; ++r)
                gemv_q8_0_q8_0(C + (size_t)(m + r) * ldc + n,
                               w + (size_t)n * nb, a + (size_t)(m + r) * nb, N - n, K);
        }
    }
#endif
    for (; m + 1 < M; m += 2) {
        const block_q8_0 *a0 = a + (size_t)(m + 0) * (size_t)nb;
        const block_q8_0 *a1 = a + (size_t)(m + 1) * (size_t)nb;
        int n = 0;
        for (; n + 3 < N; n += 4) {
            const block_q8_0 *w0 = w + (size_t)(n + 0) * (size_t)nb;
            const block_q8_0 *w1 = w + (size_t)(n + 1) * (size_t)nb;
            const block_q8_0 *w2 = w + (size_t)(n + 2) * (size_t)nb;
            const block_q8_0 *w3 = w + (size_t)(n + 3) * (size_t)nb;
            __m256 acc00 = _mm256_setzero_ps();
            __m256 acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps();
            __m256 acc03 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps();
            __m256 acc11 = _mm256_setzero_ps();
            __m256 acc12 = _mm256_setzero_ps();
            __m256 acc13 = _mm256_setzero_ps();

            for (int ib = 0; ib < nb; ++ib) {
                const __m256i qa0 = _mm256_loadu_si256((const __m256i *)a0[ib].qs);
                const __m256i qa1 = _mm256_loadu_si256((const __m256i *)a1[ib].qs);
                const __m256i qw0 = _mm256_loadu_si256((const __m256i *)w0[ib].qs);
                const __m256i qw1 = _mm256_loadu_si256((const __m256i *)w1[ib].qs);
                const __m256i qw2 = _mm256_loadu_si256((const __m256i *)w2[ib].qs);
                const __m256i qw3 = _mm256_loadu_si256((const __m256i *)w3[ib].qs);
                const float da0 = CK_FP16_TO_FP32(a0[ib].d);
                const float da1 = CK_FP16_TO_FP32(a1[ib].d);
                const float dw0 = CK_FP16_TO_FP32(w0[ib].d);
                const float dw1 = CK_FP16_TO_FP32(w1[ib].d);
                const float dw2 = CK_FP16_TO_FP32(w2[ib].d);
                const float dw3 = CK_FP16_TO_FP32(w3[ib].d);
                const __m256 p00 = mul_sum_i8_pairs_float_q8_0_avx2(qw0, qa0);
                const __m256 p01 = mul_sum_i8_pairs_float_q8_0_avx2(qw1, qa0);
                const __m256 p02 = mul_sum_i8_pairs_float_q8_0_avx2(qw2, qa0);
                const __m256 p03 = mul_sum_i8_pairs_float_q8_0_avx2(qw3, qa0);
                const __m256 p10 = mul_sum_i8_pairs_float_q8_0_avx2(qw0, qa1);
                const __m256 p11 = mul_sum_i8_pairs_float_q8_0_avx2(qw1, qa1);
                const __m256 p12 = mul_sum_i8_pairs_float_q8_0_avx2(qw2, qa1);
                const __m256 p13 = mul_sum_i8_pairs_float_q8_0_avx2(qw3, qa1);
#if defined(__FMA__)
                acc00 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * da0), p00, acc00);
                acc01 = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * da0), p01, acc01);
                acc02 = _mm256_fmadd_ps(_mm256_set1_ps(dw2 * da0), p02, acc02);
                acc03 = _mm256_fmadd_ps(_mm256_set1_ps(dw3 * da0), p03, acc03);
                acc10 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * da1), p10, acc10);
                acc11 = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * da1), p11, acc11);
                acc12 = _mm256_fmadd_ps(_mm256_set1_ps(dw2 * da1), p12, acc12);
                acc13 = _mm256_fmadd_ps(_mm256_set1_ps(dw3 * da1), p13, acc13);
#else
                acc00 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw0 * da0), p00), acc00);
                acc01 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw1 * da0), p01), acc01);
                acc02 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw2 * da0), p02), acc02);
                acc03 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw3 * da0), p03), acc03);
                acc10 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw0 * da1), p10), acc10);
                acc11 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw1 * da1), p11), acc11);
                acc12 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw2 * da1), p12), acc12);
                acc13 = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dw3 * da1), p13), acc13);
#endif
            }

            C[(size_t)(m + 0) * (size_t)ldc + (n + 0)] = hsum_float_8_q8_0(acc00);
            C[(size_t)(m + 0) * (size_t)ldc + (n + 1)] = hsum_float_8_q8_0(acc01);
            C[(size_t)(m + 0) * (size_t)ldc + (n + 2)] = hsum_float_8_q8_0(acc02);
            C[(size_t)(m + 0) * (size_t)ldc + (n + 3)] = hsum_float_8_q8_0(acc03);
            C[(size_t)(m + 1) * (size_t)ldc + (n + 0)] = hsum_float_8_q8_0(acc10);
            C[(size_t)(m + 1) * (size_t)ldc + (n + 1)] = hsum_float_8_q8_0(acc11);
            C[(size_t)(m + 1) * (size_t)ldc + (n + 2)] = hsum_float_8_q8_0(acc12);
            C[(size_t)(m + 1) * (size_t)ldc + (n + 3)] = hsum_float_8_q8_0(acc13);
        }
        if (n < N) {
            gemv_q8_0_q8_0(C + (size_t)(m + 0) * (size_t)ldc + n,
                           w + (size_t)n * (size_t)nb, a0, N - n, K);
            gemv_q8_0_q8_0(C + (size_t)(m + 1) * (size_t)ldc + n,
                           w + (size_t)n * (size_t)nb, a1, N - n, K);
        }
    }
    if (m < M) {
        gemv_q8_0_q8_0_x4(C + (size_t)m * (size_t)ldc, W,
                          a + (size_t)m * (size_t)nb, N, K);
    }
#else
    const int nb = K / QK8_0;
    const block_q8_0 *a = (const block_q8_0 *)A_q8;
    for (int m = 0; m < M; ++m) {
        gemv_q8_0_q8_0(C + (size_t)m * (size_t)ldc, W,
                       a + (size_t)m * (size_t)nb, N, K);
    }
#endif
}

#ifdef CK_Q8_TILE_4X4
void ck_q80_four_rows_strided(float *C, const void *W, const void *A_q8, int N, int K)
{
#if defined(CK_Q8_TILE_4X4) && defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__FMA__)
    /* Share each weight block across four rows, preserving m2n4 dot order. */
    if (!ck_q8_0_q8_0_debug_ref() && N % 4 == 0) {
        const int M = 4, ldc = N, nb = K / QK8_0;
        const block_q8_0 *w = W, *a = A_q8;
        int m = 0;
        for (; m + 3 < M; m += 4) {
#ifdef CK_VISION_TILE_PROBE
            CK_VISION_TILE_PROBE();
#endif
            for (int n = 0; n < N; n += 4) {
                __m256 sums[4][4] = {0};
                for (int ib = 0; ib < nb; ++ib) {
                    __m256i x[4];
                    float d[4];
                    for (int r = 0; r < 4; ++r) {
                        const block_q8_0 *b = a + (size_t)(m+r)*nb + ib;
                        x[r] = _mm256_loadu_si256((const __m256i *)b->qs);
                        d[r] = CK_FP16_TO_FP32(b->d);
                    }
                    for (int j = 0; j < 4; ++j) {
                        const block_q8_0 *b = w + (size_t)(n+j)*nb + ib;
                        const __m256i q = _mm256_loadu_si256((const __m256i *)b->qs);
                        const float dw = CK_FP16_TO_FP32(b->d);
                        for (int r = 0; r < 4; ++r)
                            sums[r][j] = _mm256_fmadd_ps(_mm256_set1_ps(dw*d[r]),
                                mul_sum_i8_pairs_float_q8_0_avx2(q, x[r]), sums[r][j]);
                    }
                }
                for (int r = 0; r < 4; ++r)
                    for (int j = 0; j < 4; ++j)
                        C[(size_t)(m+r)*ldc+n+j] = hsum_float_8_q8_0(sums[r][j]);
            }
        }
        return;
    }
#endif
    gemm_q8_0_q8_0_m2n4_strided(C, N, W, A_q8, 4, N, K);
}
#endif


void gemm_q8_0_q8_0_m2n4(float *C,
                          const void *W,
                          const void *A_q8,
                          int M, int N, int K)
{
    gemm_q8_0_q8_0_m2n4_strided(C, N, W, A_q8, M, N, K);
}

/* ============================================================================
 * PARALLEL VERSIONS (for thread pool orchestration)
 *
 * These receive ith (thread index) and nth (total threads) from the
 * thread pool. OpenMP / pthreads live in the orchestration layer, NOT here.
 * ============================================================================ */

/**
 * @brief Parallel reference GEMV for Q8_0 x Q8_0
 */
void gemv_q8_0_q8_0_parallel(float *y,
                              const void *W,
                              const void *x_q8,
                              int M, int K,
                              int ith, int nth)
{
    if (!y || !W || !x_q8 || M <= 0 || K <= 0) return;
    if (ith < 0 || nth <= 0 || ith >= nth) return;

    const int dr = (M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = (r0 + dr < M) ? (r0 + dr) : M;

    if (r0 >= M) return;

    const block_q8_0 *w_blocks = (const block_q8_0 *)W;
    const block_q8_0 *x_blocks = (const block_q8_0 *)x_q8;
    const int blocks_per_row = K / QK8_0;

    for (int row = r0; row < r1; row++) {
        vec_dot_q8_0_q8_0(K, &y[row],
                          &w_blocks[row * blocks_per_row],
                          x_blocks);
    }
}

/**
 * @brief Parallel SIMD GEMV for Q8_0 x Q8_0 with prefetching
 *
 * Each thread processes rows [r0, r1) where r0 = ith * ceil(M/nth).
 * Prefetches upcoming weight rows to hide memory latency.
 */
void gemv_q8_0_q8_0_parallel_simd(float *y,
                                   const void *W,
                                   const void *x_q8,
                                   int M, int K,
                                   int ith, int nth)
{
    if (!y || !W || !x_q8 || M <= 0 || K <= 0) return;
    if (ith < 0 || nth <= 0 || ith >= nth) return;

    const int dr = (M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = (r0 + dr < M) ? (r0 + dr) : M;

    if (r0 >= M) return;

    const block_q8_0 *w_blocks = (const block_q8_0 *)W;
    const block_q8_0 *x_blocks = (const block_q8_0 *)x_q8;
    const int blocks_per_row = K / QK8_0;

#if defined(__AVX__) || defined(__SSE4_1__)
    /* Prefetch first few rows */
    const int PREFETCH_ROWS = 4;
    for (int p = 0; p < PREFETCH_ROWS && r0 + p < r1; ++p) {
        const char *row_ptr = (const char *)(w_blocks + (r0 + p) * blocks_per_row);
        _mm_prefetch(row_ptr, _MM_HINT_T0);
        _mm_prefetch(row_ptr + 64, _MM_HINT_T0);
    }

    for (int row = r0; row < r1; ++row) {
        /* Prefetch upcoming rows */
        if (row + PREFETCH_ROWS < r1) {
            const char *pf = (const char *)(w_blocks + (row + PREFETCH_ROWS) * blocks_per_row);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
        }

        vec_dot_q8_0_q8_0(K, &y[row],
                          &w_blocks[row * blocks_per_row],
                          x_blocks);
    }
#else
    /* Fallback: no prefetching */
    for (int row = r0; row < r1; row++) {
        vec_dot_q8_0_q8_0(K, &y[row],
                          &w_blocks[row * blocks_per_row],
                          x_blocks);
    }
#endif
}

/**
 * @brief Parallel SIMD GEMV for Q8_0 weights x FP32 input with prefetching
 */
void gemv_q8_0_parallel_simd(float *y,
                              const void *W,
                              const float *x,
                              int M, int K,
                              int ith, int nth)
{
    if (!y || !W || !x || M <= 0 || K <= 0) return;
    if (ith < 0 || nth <= 0 || ith >= nth) return;

    const int dr = (M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = (r0 + dr < M) ? (r0 + dr) : M;

    if (r0 >= M) return;

    const block_q8_0 *blocks = (const block_q8_0 *)W;
    const int blocks_per_row = K / QK8_0;

#if defined(__AVX__) || defined(__SSE4_1__)
    const int PREFETCH_ROWS = 4;
    for (int p = 0; p < PREFETCH_ROWS && r0 + p < r1; ++p) {
        const char *row_ptr = (const char *)(blocks + (r0 + p) * blocks_per_row);
        _mm_prefetch(row_ptr, _MM_HINT_T0);
        _mm_prefetch(row_ptr + 64, _MM_HINT_T0);
    }

    for (int row = r0; row < r1; ++row) {
        if (row + PREFETCH_ROWS < r1) {
            const char *pf = (const char *)(blocks + (row + PREFETCH_ROWS) * blocks_per_row);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 64, _MM_HINT_T0);
        }

        /* Dispatch to best available SIMD for single row */
#if defined(__AVX512F__)
        gemv_q8_0_avx512(&y[row],
                          (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                          x, 1, K);
#elif defined(__AVX2__)
        gemv_q8_0_avx2(&y[row],
                        (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                        x, 1, K);
#elif defined(__AVX__)
        gemv_q8_0_avx(&y[row],
                       (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                       x, 1, K);
#elif defined(__SSE4_1__)
        gemv_q8_0_sse(&y[row],
                       (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                       x, 1, K);
#else
        gemv_q8_0_ref(&y[row],
                       (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                       x, 1, K);
#endif
    }
#else
    for (int row = r0; row < r1; row++) {
        gemv_q8_0_ref(&y[row],
                       (const char *)blocks + row * blocks_per_row * sizeof(block_q8_0),
                       x, 1, K);
    }
#endif
}
