/**
 * @file gemm_kernels_amx.c
 * @brief AMX (Advanced Matrix Extensions) GEMM kernels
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
 * Intel AMX provides dedicated matrix multiply hardware:
 *   - 8 tile registers (TMM0-TMM7), each up to 1KB
 *   - TDPBSSD: INT8 signed dot product (A signed, B signed)
 *   - TDPBSUD: INT8 mixed sign (A signed, B unsigned)
 *   - TDPBUSD: INT8 mixed sign (A unsigned, B signed)
 *   - TDPBUUD: INT8 unsigned dot product
 *   - TDPBF16PS: BF16 dot product to FP32
 *
 * Tile dimensions:
 *   - Max: 16 rows x 64 bytes (1024 bytes per tile)
 *   - For INT8: 16x64 elements
 *   - For BF16: 16x32 elements
 *
 * Performance:
 *   - AMX INT8: ~2000 INT8 ops/cycle (vs ~256 for AVX-512 VNNI)
 *   - AMX BF16: ~1000 BF16 ops/cycle
 *   - Expected 8-16x speedup over AVX-512 for large GEMM
 *
 * Requirements:
 *   - Sapphire Rapids or newer (4th Gen Xeon)
 *   - Linux kernel 5.16+ with AMX support
 *   - Compiler: GCC 11+, Clang 12+, ICX 2022+
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdbool.h>

#include "ckernel_quant.h"

/* AMX requires specific compiler support */
#if defined(__AMX_INT8__) || defined(__AMX_TILE__)

#include <immintrin.h>

/* Tile configuration structure */
typedef struct __tile_config {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];  /* Columns in bytes for each tile */
    uint8_t rows[16];    /* Rows for each tile */
} __tile_config;

/* AMX tile dimensions for our use case */
#define AMX_TILE_M 16      /* Rows per tile (matches hardware max) */
#define AMX_TILE_N 16      /* Output columns (16 int32 = 64 bytes) */
#define AMX_TILE_K 64      /* K dimension (64 int8 = 64 bytes) */

/* Tile register assignments for GEMM:
 * TMM0: A tile (activations)
 * TMM1: B tile (weights)
 * TMM2: C tile (accumulator)
 * TMM3-7: Reserved for larger blocking
 */
#define TILE_A 0
#define TILE_B 1
#define TILE_C 2

/**
 * @brief Configure AMX tiles for GEMM operation
 *
 * Must be called before using tile instructions.
 * Tiles:
 *   - TILE_A: M x K bytes (activations, INT8)
 *   - TILE_B: K/4 x 4N bytes (groups of four signed bytes)
 *   - TILE_C: M x (N*4) bytes (accumulator, INT32)
 */
static void configure_tiles_gemm(int M, int N, int K) {
    __tile_config config = {0};

    config.palette_id = 1;  /* Use palette 1 (standard) */

    /* Tile A: M rows, K columns (K bytes per row) */
    int tile_m = (M > AMX_TILE_M) ? AMX_TILE_M : M;
    int tile_k = (K > AMX_TILE_K) ? AMX_TILE_K : K;
    int tile_n = (N > AMX_TILE_N) ? AMX_TILE_N : N;

    /* TILE_A: Input activations (INT8) */
    config.rows[TILE_A] = tile_m;
    config.colsb[TILE_A] = tile_k;

    /* TILE_B: Weights (INT8) - note: for TDPBSSD, B has K/4 rows, 4*N bytes per row */
    config.rows[TILE_B] = tile_k / 4;
    config.colsb[TILE_B] = tile_n * 4;  /* N int32 outputs = N*4 bytes */

    /* TILE_C: Accumulator (INT32) */
    config.rows[TILE_C] = tile_m;
    config.colsb[TILE_C] = tile_n * 4;  /* N int32 outputs = N*4 bytes */

    _tile_loadconfig(&config);
}

/**
 * @brief Release AMX tile configuration
 */
static void release_tiles(void) {
    _tile_release();
}

/**
 * @brief AMX INT8 GEMM: C[M,N] = A[M,K] @ B[K,N]
 *
 * Uses TDPBSSD (signed int8 x signed int8 -> int32 accumulate)
 *
 * @param A      INT8 activations [M, K], row-major
 * @param B      INT8 weights [K, N], column-major (transposed for efficiency)
 * @param C      INT32 accumulator [M, N], row-major
 * @param M      Output rows
 * @param N      Output columns
 * @param K      Inner dimension
 */
void gemm_amx_int8_core(
    const int8_t *A,
    const int8_t *B,
    int32_t *C,
    int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return;
    for (int m = 0; m < M; m += AMX_TILE_M) {
        const int rows = M - m < AMX_TILE_M ? M - m : AMX_TILE_M;
        for (int n = 0; n < N; n += AMX_TILE_N) {
            const int cols = N - n < AMX_TILE_N ? N - n : AMX_TILE_N;
            configure_tiles_gemm(rows, cols, AMX_TILE_K);
            _tile_zero(2);
            for (int k = 0; k < K; k += AMX_TILE_K) {
                const int depth = K - k < AMX_TILE_K ? K - k : AMX_TILE_K;
                /* Keep K fixed while accumulating. Zero pad the last group so
                 * neither load can cross an input row or the allocation. */
                int8_t a[AMX_TILE_M][AMX_TILE_K] = {0};
                int8_t b[AMX_TILE_K / 4][AMX_TILE_N][4] = {0};
                for (int r = 0; r < rows; ++r)
                    memcpy(a[r], A + (size_t)(m + r) * K + k, depth);
                for (int c = 0; c < cols; ++c)
                    for (int t = 0; t < depth; ++t)
                        b[t / 4][c][t % 4] = B[(size_t)(n + c) * K + k + t];
                /* GCC tile loads take register operands for the addresses. */
                __asm__ volatile("" : : "m"(a), "m"(b) : "memory");
                _tile_loadd(0, a, sizeof a[0]);
                _tile_loadd(1, b, sizeof b[0]);
                _tile_dpbssd(2, 0, 1);
            }
            _tile_stored(2, C + (size_t)m * N + n, (size_t)N * sizeof(*C));
            __asm__ volatile("" : : : "memory");
        }
    }
    release_tiles();
}

/**
 * @brief AMX GEMV for Q4_K x Q8_K: y[M] = W[M,K] @ x[K]
 *
 * Adapts the tile-based AMX for vector operations by treating the vector
 * as a 1-row matrix.
 *
 * For decode (single token), M=1, so we batch multiple output rows together
 * to better utilize AMX tiles.
 *
 * @param y         Output (FP32), shape [M]
 * @param W         Weights in Q4_K format, shape [M, K]
 * @param x_q8      Input in Q8_K format, shape [K]
 * @param M         Output dimension
 * @param K         Input dimension (must be multiple of 256)
 */
/* Forward declarations for fallback chain: VNNI → AVX2 → AVX → ref */
void gemv_q4_k_q8_k_vnni(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_avx2(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_avx(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_ref(float *y, const void *W, const void *x_q8, int M, int K);

void gemv_q4_k_q8_k_amx(float *y,
                         const void *W,
                         const void *x_q8,
                         int M, int K)
{
    /* AMX is best for Q8_0 x Q8_0 (uniform INT8).
     * For Q4_K x Q8_K, the per-block scales make AMX less efficient.
     * Fall back through: VNNI → AVX2 → AVX → ref
     *
     * TODO: Implement true AMX path by dequantizing Q4_K to INT8 first
     */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    gemv_q4_k_q8_k_vnni(y, W, x_q8, M, K);
#elif defined(__AVX2__)
    gemv_q4_k_q8_k_avx2(y, W, x_q8, M, K);
#elif defined(__AVX__)
    gemv_q4_k_q8_k_avx(y, W, x_q8, M, K);
#else
    gemv_q4_k_q8_k_ref(y, W, x_q8, M, K);
#endif
}

/* NOTE: gemm_nt_q8_0_q8_0_amx is defined in gemm_batch_int8.c */

/**
 * @brief Check if AMX is available at runtime
 */
bool amx_available(void) {
    /* Check CPUID for AMX support */
    unsigned int eax, ebx, ecx, edx;

    /* CPUID leaf 7, subleaf 0 */
    __asm__ __volatile__(
        "cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(7), "c"(0)
    );

    /* AMX-TILE: EDX bit 24 */
    /* AMX-INT8: EDX bit 25 */
    /* AMX-BF16: EDX bit 22 */
    bool has_amx_tile = (edx >> 24) & 1;
    bool has_amx_int8 = (edx >> 25) & 1;

    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__(
        ".byte 0x0f, 0x01, 0xd0"
        : "=a"(xcr0_lo), "=d"(xcr0_hi)
        : "c"(0)
    );
    uint64_t xcr0 = ((uint64_t)xcr0_hi << 32) | xcr0_lo;
    bool os_tile_state_enabled = (xcr0 & 0x60000) == 0x60000;

    return has_amx_tile && has_amx_int8 && os_tile_state_enabled;
}

#else /* No AMX support */

#include <stdbool.h>

/* Fallback declarations - use weak symbols to avoid link errors */
void gemv_q4_k_q8_k_vnni(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_avx2(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_avx(float *y, const void *W, const void *x_q8, int M, int K);
void gemv_q4_k_q8_k_ref(float *y, const void *W, const void *x_q8, int M, int K);

void gemv_q4_k_q8_k_amx(float *y, const void *W, const void *x_q8, int M, int K) {
    /* No AMX support - cascade through fallbacks: AVX-512 VNNI → AVX2 → AVX → ref */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    gemv_q4_k_q8_k_vnni(y, W, x_q8, M, K);
#elif defined(__AVX2__)
    gemv_q4_k_q8_k_avx2(y, W, x_q8, M, K);
#elif defined(__AVX__)
    gemv_q4_k_q8_k_avx(y, W, x_q8, M, K);
#else
    gemv_q4_k_q8_k_ref(y, W, x_q8, M, K);
#endif
}

/* NOTE: gemm_nt_q8_0_q8_0_amx is defined in gemm_batch_int8.c */

bool amx_available(void) {
    return false;
}

#endif /* __AMX_INT8__ */
