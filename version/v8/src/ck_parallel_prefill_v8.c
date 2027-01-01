/**
 * @file ck_parallel_prefill.c
 * @brief Thread-pool-parallel GEMM dispatch for v7 prefill
 *
 * Wraps each GEMM kernel call in a threadpool dispatch, splitting work
 * across the M (tokens) dimension. Each thread processes rows [r0, r1):
 *
 *   int dr = (M + nth - 1) / nth;
 *   int r0 = dr * ith;
 *   int r1 = min(r0 + dr, M);
 *   serial_gemm(A + r0 * A_row_bytes, B, bias, C + r0 * N, r1-r0, N, K);
 *
 * B (weights) and bias are shared read-only across all threads.
 *
 * Fast path: if M <= 1 or pool has <= 1 thread, calls serial directly.
 *
 * Q6_K x Q8_K prefill scheduling note:
 * ------------------------------------
 * The 2D scheduler is a load-balancing tool, not a universally faster
 * Q6 kernel. Row splitting reuses each Q8_K activation row across the full N
 * output dimension. Splitting N into tiles creates more independent jobs, but
 * rereads the same activation tile once per N tile and adds scheduler work.
 *
 * Local i7 roofline-style sweeps on 2026-06-09 showed:
 *   - Qwen2-like MLP-down (N=896, K=4864): 2D was slower through M=256 and
 *     only +1.4% at M=512.
 *   - Nanbeige/large-Q6-like MLP-down (N=2560, K=10240): 2D was faster from
 *     M=16 onward, +5% to +23% depending on M.
 *
 * Production therefore follows the kernel-map shape contract: wide Q6 shapes
 * use output tiles, while narrow shapes retain independent-row scheduling.
 * CK_FORCE_Q6K_Q8K_2D_PREFILL and CK_DISABLE_Q6K_Q8K_2D_PREFILL are benchmark
 * controls only; generated model code does not need either flag.
 *
 * Reuses the same global thread pool as decode (ck_threadpool_global()).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "ck_parallel_prefill_v8.h"
#include "ck_threadpool.h"
#include "ckernel_quant.h"
#include "ck_speed_profiles.h"
#include "ckernel_engine.h"

#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
#include <stdlib.h>
#include <pthread.h>
#include <time.h>

extern void mamba2_conv1d_decode_f32(
    const float *state_in, const float *x, const float *weight,
    const float *bias, float *conv_out, float *state_out,
    int rows, int conv_dim, int kernel_size);
extern void qk_norm_forward_llama_production(
    float *q, float *k, const float *q_gamma, const float *k_gamma,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim, float eps);
extern void mamba2_conv1d_f32_channel_range(
    const float *state_in, const float *x, const float *weight,
    const float *bias, float *conv_out, float *state_out,
    int rows, int conv_dim, int kernel_size,
    int channel_begin, int channel_end);
extern void mamba2_selective_scan_f32(
    const float *state_init, const float *x, const float *dt,
    const float *a, const float *b, const float *c, const float *d,
    float *state_out, float *y, int batch, int seq_len, int num_heads,
    int head_dim, int state_dim, int num_groups);
extern void mamba2_selective_scan_f32_head_range(
    const float *state_init, const float *x, const float *dt,
    const float *a, const float *b, const float *c, const float *d,
    float *state_out, float *y, int batch, int seq_len, int num_heads,
    int head_dim, int state_dim, int num_groups,
    int head_begin, int head_end);
extern void moe_swiglu_expert_forward_bf16(
    const float *, const int *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, int, int, int, int, int);
extern void moe_swiglu_expert_forward_bf16_row_range(
    const float *, const int *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, int, int, int, int, int,
    int, int);
extern void moe_swiglu_shared_forward_bf16(
    const float *, const float *, const uint16_t *, const uint16_t *,
    const uint16_t *, float *, int, int, int);
extern void moe_swiglu_shared_forward_bf16_row_range(
    const float *, const float *, const uint16_t *, const uint16_t *,
    const uint16_t *, float *, int, int, int, int, int);
extern void moe_swiglu_shared_forward_bf16_gated(
    const float *, const float *, const uint16_t *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, int, int, int);
extern void moe_swiglu_shared_forward_bf16_gated_row_range(
    const float *, const float *, const uint16_t *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, int, int, int, int, int);
extern void farskip_swiglu_shared_combine_bf16(
    const float *, const float *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, float *, int, int, int);
extern void farskip_swiglu_shared_combine_bf16_row_range(
    const float *, const float *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, float *, int, int, int,
    int, int);
extern void farskip_swiglu_shared_combine_pytorch_bf16_storage(
    const float *, const float *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, float *, int, int, int);
extern void farskip_swiglu_shared_combine_pytorch_bf16_storage_row_range(
    const float *, const float *, const float *, const uint16_t *,
    const uint16_t *, const uint16_t *, float *, float *, int, int, int,
    int, int);

enum {
    CK_GEMM_ROUTE_OUTPUT_TILES = 1 << 0,
    CK_GEMM_ROUTE_COMPACT_M4 = 1 << 1,
    CK_GEMM_ROUTE_BATCHED_TAIL = 1 << 2,
};

typedef struct {
    int min_m;
    int max_m;
    int min_n;
    int max_n;
    int min_k;
    int max_k;
    int tile_m;
    int tile_n;
    int max_threads;
    unsigned int flags;
} ck_gemm_route_v8;

#include "ck_kernel_dispatch_policy_v8.inc"

static const ck_gemm_route_v8 *ck_find_gemm_route_v8(
        const ck_gemm_route_v8 *routes, size_t route_count,
        int M, int N, int K)
{
    if (!routes || M <= 0 || N <= 0 || K <= 0) return NULL;
    for (size_t index = 0; index < route_count; ++index) {
        const ck_gemm_route_v8 *route = &routes[index];
        if (M >= route->min_m && M <= route->max_m &&
            N >= route->min_n && N <= route->max_n &&
            K >= route->min_k && K <= route->max_k) {
            return route;
        }
    }
    return NULL;
}

/* Serial GEMM kernels (defined in src/kernels/) */
extern void gemm_nt_q5_0_q8_0(const void *A, const void *B, const float *bias,
                                float *C, int M, int N, int K);
extern void gemm_nt_q5_0_q8_0_m2n4(const void *A, const void *B,
                                    const float *bias, float *C,
                                    int M, int N, int K);
extern void gemm_nt_q5_0_q8_0_m2n4_tile(const void *A, const void *B,
                                         const float *bias, float *C,
                                         int M, int N, int K, int ldc);
extern void gemm_nt_q5_0_q8_0_m4n2(const void *A, const void *B,
                                    const float *bias, float *C,
                                    int M, int N, int K);
extern void gemm_nt_q5_0_q8_0_m4n2_tile(const void *A, const void *B,
                                         const float *bias, float *C,
                                         int M, int N, int K, int ldc);
extern void gemm_nt_q8_0_q8_0(const void *A, const void *B, const float *bias,
                                float *C, int M, int N, int K);
extern void gemm_nt_f32_llama_production(const float *A, const float *B,
                                          const float *bias, float *C,
                                          int M, int N, int K);
extern void gemm_nt_f32_llama_production_output_range(
    const float *A, const float *B, const float *bias, float *C,
    int M, int N, int K, int output_begin, int output_end);
extern void gemm_nt_q8_0_q8_0_m2n4(const void *A, const void *B,
                                     const float *bias, float *C,
                                     int M, int N, int K);
extern void gemm_nt_q8_0_q8_0_m2n4_tile(const void *A, const void *B,
                                         const float *bias, float *C,
                                         int M, int N, int K, int ldc);
extern void gemm_nt_q4_k_q8_k(const void *A, const void *B, const float *bias,
                                float *C, int M, int N, int K);
extern void gemv_q4_k_q8_k(float *y, const void *W, const void *x_q8, int M, int K);
extern size_t q4_k_packed_meta_block_size(void);
extern size_t q4_k_packed_meta_x8_block_size(void);
extern size_t q4_k_packed_meta_x16_block_size(void);
extern void pack_q4_k_to_packed_meta(const void *src, void *dst, int N, int K);
extern void pack_q4_k_to_packed_meta_x8(const void *src, void *dst, int N, int K);
extern void pack_q4_k_to_packed_meta_x16(const void *src, void *dst, int N, int K);
extern void gemm_nt_q4_k_packed_meta_q8_k_threaded(const void *A_q8,
                                                    const void *B_packed,
                                                    const float *bias,
                                                    float *C,
                                                    int M, int N, int K,
                                                    int threads);
extern void gemm_nt_q4_k_packed_meta_q8_k_threaded_nsplit(const void *A_q8,
                                                          const void *B_packed,
                                                          const float *bias,
                                                          float *C,
                                                          int M, int N, int K,
                                                          int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_nsplit(const void *A_q8,
                                                             const void *B_packed_x8,
                                                             const float *bias,
                                                             float *C,
                                                             int M, int N, int K,
                                                             int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mtile(const void *A_q8,
                                                            const void *B_packed_x8,
                                                            const float *bias,
                                                            float *C,
                                                            int M, int N, int K,
                                                            int tile_m,
                                                            int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mreuse(const void *A_q8,
                                                             const void *B_packed_x8,
                                                             const float *bias,
                                                             float *C,
                                                             int M, int N, int K,
                                                             int tile_m,
                                                             int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_mreuse(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K, int tile_m, int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_4m(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K, int threads);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_8m(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K, int threads);
extern size_t q4_k_packed_vnni_x8_block_size(void);
extern int ck_q4k_packed_vnni_x8_available(void);
extern int ck_q4k_packed_vnni_x8_compact_order_available(void);
extern void pack_q4_k_to_packed_vnni_x8(
    const void *src, void *dst, int N, int K);
extern void gemm_nt_q4_k_packed_vnni_x8_q8_k_split_min_threaded_4m(
    const void *A_q8, const void *B_packed_vnni_x8, const float *bias,
    float *C, int M, int N, int K, int threads);
extern void ck_q4_vnni_x8_decode(const void *, const void *, float *, int, int);
extern size_t q4_k_packed_vnni_x16_block_size(void);
extern int ck_q4k_packed_vnni_x16_available(void);
extern void pack_q4_k_to_packed_vnni_x16(
    const void *src, void *dst, int N, int K);
extern void gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_4m(
    const void *A_q8, const void *B_packed_vnni_x16, const float *bias,
    float *C, int M, int N, int K, int threads);
extern void gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_16m(
    const void *A_q8, const void *B_packed_vnni_x16, const float *bias,
    float *C, int M, int N, int K, int threads);
extern void gemm_nt_q4_k_packed_vnni_x16_q8_k_gemv_order(
    const void *A_q8, const void *B_packed_vnni_x16,
    const float *bias, float *C, int M, int N, int K);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_superblock_order(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K);
extern void gemm_nt_q4_k_packed_meta_x16_q8_k_llama_order(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order(
    const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
    int M, int N, int K);
extern void gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order_m2_strided(
        const void *A_q8, const void *B_packed_x8, const float *bias, float *C,
        int M, int N, int K, int output_stride);
extern void gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mreuse(const void *A_q8,
                                                              const void *B_packed_x16,
                                                              const float *bias,
                                                              float *C,
                                                              int M, int N, int K,
                                                              int tile_m,
                                                              int active_threads);
extern void gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mtile(const void *A_q8,
                                                             const void *B_packed_x16,
                                                             const float *bias,
                                                             float *C,
                                                             int M, int N, int K,
                                                             int tile_m,
                                                             int active_threads);
extern void gemm_nt_q4_k_packed_meta_x16_gateup_swiglu_fused_vnni(const void *A_q8,
                                                                   const void *B_packed_x16,
                                                                   const float *bias,
                                                                   float *C,
                                                                   int M, int D, int K,
                                                                   int tile_m,
                                                                   int active_threads);
extern int moe_swiglu_expert_forward_q4k_q5k_parallel_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);
extern int moe_swiglu_expert_forward_q4k_q5k_bucketed_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);
extern int moe_swiglu_expert_forward_q4k_q5k_bucketed_prepared_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    const void *expert_gate_packed, const void *expert_up_packed,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);
extern void gemm_nt_q4_k_packed_meta_q8_k_tile(const void *A_q8,
                                               const void *B_packed,
                                               const float *bias,
                                               float *C,
                                               int M, int N, int K,
                                               int m0, int m1, int n0, int n1);
extern void gemm_nt_q6_k_q8_k(const void *A, const void *B, const float *bias,
                                float *C, int M, int N, int K);
#ifdef CK_Q6_SLAB_M4
extern void ck_q6_slab_m4_tile(const void *, const void *, const float *, float *,
                               int, int, int, int, int, int, int);
#endif
extern void gemm_nt_q6_k_q8_k_tiled_parity(const void *A, const void *B,
                                            const float *bias, float *C,
                                            int M, int N, int K);
extern void gemm_nt_q6_k_q8_k_tiled_parity_tile(const void *A, const void *B,
                                                 const float *bias, float *C,
                                                 int M, int N, int K,
                                                 int m0, int m1, int n0, int n1);
#if defined(__AVX2__) && defined(__FMA__)
#define CK_Q6_TILED_PARITY_AVAILABLE 1
#else
#define CK_Q6_TILED_PARITY_AVAILABLE 0
#endif
extern void gemm_nt_q8_0_q8_0_contract(const float *A, const void *B,
                                        const float *bias, float *C,
                                        int M, int N, int K);
extern void gemm_nt_q8_0_q8_0_contract_m2(const float *, const void *, const float *,
                                            float *, int, int, int);
extern void gemv_q8_0_q8_0_contract(float *y, const void *W,
                                     const float *x, int M, int K);
extern int ck_strict_parity_enabled(void);
extern void swiglu_forward_exact(const float *input, float *output, int tokens, int dim);
extern void geglu_forward_exact(const float *input, float *output, int tokens, int dim);
extern void gemm_nt_q6_k_q8_k_tile(const void *A, const void *B, const float *bias,
                                    float *C, int M, int N, int K,
                                    int m0, int m1, int n0, int n1);
extern void gemm_nt_q6_k_q8_k_m4_tile(const void *A, const void *B, const float *bias,
                                      float *C, int M, int N, int K,
                                      int m0, int m1, int n0, int n1);
extern void gemm_nt_q6_k_q8_k_tiled(const void *A, const void *B, const float *bias,
                                      float *C, int M, int N, int K);
extern size_t ck_q6_k_prepared_block_size(void);
extern void ck_q6_k_prepare_weight(const void *src, void *dst, int N, int K);
extern void gemm_nt_q6_k_q8_k_prepared(const void *A, const void *B_prepared,
                                        const float *bias, float *C,
                                        int M, int N, int K);
extern void gemm_nt_q6_k_q8_k_prepared_tile(
    const void *A, const void *B_prepared, const float *bias, float *C,
    int M, int N, int K, int m0, int m1, int n0, int n1);
extern void gemm_nt_q5_1_q8_1(const float *A, const void *B, const float *bias,
                                float *C, int M, int N, int K);
extern void gemm_nt_q5_1_q8_1_m4(const float *A, const void *B, const float *bias,
                                   float *C, int M, int N, int K);
extern void gemm_nt_q5_1_q8_1_m8(const float *A, const void *B, const float *bias,
                                   float *C, int M, int N, int K);
extern void gemm_nt_q5_k(const float *A, const void *B, const float *bias,
                          float *C, int M, int N, int K);
extern size_t ck_q5_k_prepared_block_size(void);
extern void ck_q5_k_prepare_weight(const void *src, void *dst, int N, int K);
extern void gemm_nt_q5_k_prepared(const float *A, const void *B_prepared,
                                  const float *bias, float *C,
                                  int M, int N, int K);
extern void gemm_nt_q5_k_prepared_m4(const float *A, const void *B_prepared,
                                     const float *bias, float *C,
                                     int M, int N, int K);
extern void quantize_row_q8_k(const float *x, void *y, int k);
extern void quantize_batch_q8_k_4row_nearest_even(
    const float *x, void *y, int num_rows, int k);
extern void quantize_batch_q8_k(
    const float *x, void *y, int num_rows, int k);
extern void rmsnorm_forward_llama_production(
    const float *input, const float *gamma, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps);
extern void rmsnorm_forward(
    const float *input, const float *gamma, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps);
extern void rmsnorm_forward_no_weight(
    const float *input, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps);
extern void rmsnorm_forward_no_weight_llama_production(
    const float *input, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps);
extern void gemma4_v_norm_forward(
    const float *input, float *output, float *rstd_cache,
    int tokens, int num_kv_heads, int head_dim, float eps);
extern void qk_norm_forward(
    float *q, float *k, const float *q_gamma, const float *k_gamma,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim, float eps);
extern void ck_residual_add_token_major(
    const float *a, const float *b, float *out,
    int tokens, int aligned_embed_dim);
extern void recurrent_norm_gate_llama_avx2_forward(
    const float *x, const float *gate, const float *weight, float *out,
    int rows, int num_heads, int head_dim, float eps);
extern void recurrent_norm_sigmoid_gate_llama_avx2_forward(
    const float *x, const float *gate, const float *weight, float *out,
    int rows, int num_heads, int head_dim, float eps);
extern void gemm_nt_q5_k_prepared_q8_m4_nrange(
    const void *A_q8, const void *B_prepared, const float *bias, float *C,
    int M, int N, int K, int n_begin, int n_end);
extern void gated_deltanet_llama_avx2_prefill_forward(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int rows, int num_heads, int group_count, int state_dim, float norm_eps);
extern void gated_deltanet_llama_avx2_forward_head_range(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int num_heads, int group_count, int state_dim, float norm_eps,
    int head_begin, int head_end);
extern void gated_deltanet_llama_chunk64_head_forward(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int rows, int num_heads, int group_count, int head, int state_dim);
extern void gated_deltanet_llama_chunk64_prefill_forward(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int rows, int num_heads, int group_count, int state_dim, float norm_eps);
extern void rope_forward_qk_split_direct_f32(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base);
extern void rope_forward_qk_split_direct_token_range_f32(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base,
    int token_begin, int token_end);

/* ============================================================================
 * Lifecycle
 * ============================================================================ */

void ck_parallel_prefill_init(void)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (pool) {
        fprintf(stderr, "[CK parallel prefill] Initialized with %d threads\n",
                ck_threadpool_n_threads(pool));
    }
}

/* ============================================================================
 * Argument Packing Struct
 * ============================================================================ */

typedef struct {
    const void  *A;           /* Input activations (quantized) */
    const void  *B;           /* Weight matrix (quantized, read-only) */
    const float *bias;        /* Optional bias vector (read-only) */
    float       *C;           /* Output matrix [M x N] */
    int          M;           /* Number of tokens (rows to split) */
    int          N;           /* Output dimension */
    int          K;           /* Input dimension */
    size_t       A_row_bytes; /* Bytes per row of A (for pointer arithmetic) */
    int          tile_m;      /* 2D scheduler token tile height */
    int          tile_n;      /* 2D scheduler output tile width */
    int          use_q6_m4;   /* Reuse Q6 unpack across four token rows */
    int          use_q5_slab;
    int          use_q6_tiled_parity; /* Batched GGML integer-slab reduction */
#ifdef CK_Q6_SLAB_M4
    int          use_q6_slab_m4;
#endif
    int          use_q6_prepared; /* B is expanded Q6 integer metadata */
} gemm_args_t;

typedef struct {
    const void  *A;
    const void  *B_packed_x8;
    const float *bias;
    float       *C;
    int          M;
    int          N;
    int          K;
    size_t       A_row_bytes;
} q4k_repacked_gemv_args_t;

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    const float *g;
    const float *beta;
    const float *state_in;
    float *state_out;
    float *out;
    int rows;
    int num_heads;
    int group_count;
    int state_dim;
    float norm_eps;
} deltanet_prefill_args_t;

typedef struct {
    const float *input;
    float *output;
    int tokens;
    int dim;
} geglu_args_t;

typedef struct {
    float *q;
    float *k;
    const float *freq_factors;
    int use_freq_factors;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int pos_offset;
    int rotary_dim;
    float freq_base;
} rope_split_direct_args_t;

typedef struct {
    const float *input;
    void *output;
    int rows;
    int k;
} q8_k_quantize_args_t;

typedef struct {
    const float *input;
    const float *gamma;
    float *output;
    float *rstd_cache;
    int tokens;
    int d_model;
    int aligned_embed_dim;
    float eps;
} rmsnorm_exact_args_t;

typedef struct {
    const float *input;
    float *output;
    float *rstd_cache;
    int head_dim;
    float eps;
} rmsnorm_no_weight_args_t;

typedef struct {
    const float *a;
    const float *b;
    float *output;
    int tokens;
    int aligned_embed_dim;
} residual_add_args_t;

typedef struct {
    unsigned char *dst;
    const unsigned char *src;
    size_t size;
} memcpy_args_t;

typedef struct {
    const float *x;
    const float *gate;
    const float *weight;
    float *out;
    int rows;
    int num_heads;
    int head_dim;
    float eps;
} recurrent_norm_gate_args_t;

typedef struct {
    const float *state_in;
    const float *x;
    const float *weight;
    const float *bias;
    float *conv_out;
    float *state_out;
    int rows;
    int conv_dim;
    int kernel_size;
} mamba2_conv_args_t;

typedef struct {
    const float *state_init;
    const float *x;
    const float *dt;
    const float *a;
    const float *b;
    const float *c;
    const float *d;
    float *state_out;
    float *y;
    int batch;
    int seq_len;
    int num_heads;
    int head_dim;
    int state_dim;
    int num_groups;
} mamba2_scan_args_t;

typedef struct {
    const float *hidden;
    const int *indices;
    const float *routing_weights;
    const uint16_t *expert_gate;
    const uint16_t *expert_up;
    const uint16_t *expert_down;
    float *output;
    int rows;
    int hidden_dim;
    int intermediate_dim;
    int n_experts;
    int top_k;
} bf16_moe_expert_args_t;

typedef struct {
    const float *hidden;
    const float *routed;
    const uint16_t *shared_gate;
    const uint16_t *shared_up;
    const uint16_t *shared_down;
    float *output;
    int rows;
    int hidden_dim;
    int intermediate_dim;
} bf16_moe_shared_args_t;

typedef struct {
    const float *hidden;
    const float *routed;
    const uint16_t *shared_gate;
    const uint16_t *shared_up;
    const uint16_t *shared_down;
    const uint16_t *shared_router;
    float *output;
    int rows;
    int hidden_dim;
    int intermediate_dim;
} bf16_moe_shared_gated_args_t;

typedef struct {
    const float *hidden;
    const float *routed;
    const float *post_attn_residual;
    const uint16_t *shared_gate;
    const uint16_t *shared_up;
    const uint16_t *shared_down;
    float *main_output;
    float *routed_free_output;
    int rows;
    int hidden_dim;
    int intermediate_dim;
} bf16_farskip_shared_args_t;

static int ck_min_int(int a, int b) { return a < b ? a : b; }
static int ck_env_enabled(const char *name);

static int ck_independent_row_active_threads(
        ck_threadpool_t *pool, int rows, int grain_size)
{
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    const int jobs = (rows + grain_size - 1) / grain_size;
    if (active > jobs) active = jobs;
    return active > 0 ? active : 1;
}

static void work_mamba2_conv_channels(int begin, int end, void *userdata)
{
    const mamba2_conv_args_t *args = (const mamba2_conv_args_t *)userdata;
    mamba2_conv1d_f32_channel_range(
        args->state_in, args->x, args->weight, args->bias,
        args->conv_out, args->state_out, args->rows, args->conv_dim,
        args->kernel_size, begin, end);
}

void mamba2_conv1d_f32_parallel_dispatch(const float *state_in,
                                         const float *x,
                                         const float *weight,
                                         const float *bias,
                                         float *conv_out,
                                         float *state_out,
                                         int rows,
                                         int conv_dim,
                                         int kernel_size)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_MAMBA2_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 8 ||
        conv_dim < 16) {
        mamba2_conv1d_decode_f32(
            state_in, x, weight, bias, conv_out, state_out,
            rows, conv_dim, kernel_size);
        return;
    }

    mamba2_conv_args_t args = {
        .state_in = state_in,
        .x = x,
        .weight = weight,
        .bias = bias,
        .conv_out = conv_out,
        .state_out = state_out,
        .rows = rows,
        .conv_dim = conv_dim,
        .kernel_size = kernel_size,
    };
    int active = ck_threadpool_n_threads(pool);
    if (active > conv_dim) active = conv_dim;
    int grain = conv_dim / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, conv_dim, grain,
        work_mamba2_conv_channels, &args);
}

static void work_mamba2_scan_heads(int begin, int end, void *userdata)
{
    const mamba2_scan_args_t *args = (const mamba2_scan_args_t *)userdata;
    mamba2_selective_scan_f32_head_range(
        args->state_init, args->x, args->dt, args->a, args->b, args->c,
        args->d, args->state_out, args->y, args->batch, args->seq_len,
        args->num_heads, args->head_dim, args->state_dim, args->num_groups,
        begin, end);
}

void mamba2_selective_scan_f32_parallel_dispatch(const float *state_init,
                                                  const float *x,
                                                  const float *dt,
                                                  const float *a,
                                                  const float *b,
                                                  const float *c,
                                                  const float *d,
                                                  float *state_out,
                                                  float *y,
                                                  int batch,
                                                  int seq_len,
                                                  int num_heads,
                                                  int head_dim,
                                                  int state_dim,
                                                  int num_groups)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_MAMBA2_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || seq_len < 8 ||
        num_heads <= 1) {
        mamba2_selective_scan_f32(
            state_init, x, dt, a, b, c, d, state_out, y,
            batch, seq_len, num_heads, head_dim, state_dim, num_groups);
        return;
    }

    mamba2_scan_args_t args = {
        .state_init = state_init,
        .x = x,
        .dt = dt,
        .a = a,
        .b = b,
        .c = c,
        .d = d,
        .state_out = state_out,
        .y = y,
        .batch = batch,
        .seq_len = seq_len,
        .num_heads = num_heads,
        .head_dim = head_dim,
        .state_dim = state_dim,
        .num_groups = num_groups,
    };
    int active = ck_threadpool_n_threads(pool);
    if (active > num_heads) active = num_heads;
    ck_threadpool_parallel_for_n(
        pool, active, 0, num_heads, 1,
        work_mamba2_scan_heads, &args);
}

static void work_bf16_moe_expert_rows(int begin, int end, void *userdata)
{
    const bf16_moe_expert_args_t *args =
        (const bf16_moe_expert_args_t *)userdata;
    moe_swiglu_expert_forward_bf16_row_range(
        args->hidden, args->indices, args->routing_weights,
        args->expert_gate, args->expert_up, args->expert_down, args->output,
        args->rows, args->hidden_dim, args->intermediate_dim,
        args->n_experts, args->top_k, begin, end);
}

void moe_swiglu_expert_forward_bf16_parallel_dispatch(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_BF16_MOE_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 2) {
        moe_swiglu_expert_forward_bf16(
            hidden, indices, routing_weights, expert_gate, expert_up,
            expert_down, output, rows, hidden_dim, intermediate_dim,
            n_experts, top_k);
        return;
    }

    bf16_moe_expert_args_t args = {
        hidden, indices, routing_weights, expert_gate, expert_up, expert_down,
        output, rows, hidden_dim, intermediate_dim, n_experts, top_k,
    };
    const int active = ck_independent_row_active_threads(pool, rows, 1);
    int grain = rows / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, rows, grain, work_bf16_moe_expert_rows, &args);
}

static void work_bf16_moe_shared_rows(int begin, int end, void *userdata)
{
    const bf16_moe_shared_args_t *args =
        (const bf16_moe_shared_args_t *)userdata;
    moe_swiglu_shared_forward_bf16_row_range(
        args->hidden, args->routed, args->shared_gate, args->shared_up,
        args->shared_down, args->output, args->rows, args->hidden_dim,
        args->intermediate_dim, begin, end);
}

void moe_swiglu_shared_forward_bf16_parallel_dispatch(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down, float *output,
    int rows, int hidden_dim, int intermediate_dim)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_BF16_MOE_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 2) {
        moe_swiglu_shared_forward_bf16(
            hidden, routed, shared_gate, shared_up, shared_down, output,
            rows, hidden_dim, intermediate_dim);
        return;
    }

    bf16_moe_shared_args_t args = {
        hidden, routed, shared_gate, shared_up, shared_down, output,
        rows, hidden_dim, intermediate_dim,
    };
    const int active = ck_independent_row_active_threads(pool, rows, 1);
    int grain = rows / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, rows, grain, work_bf16_moe_shared_rows, &args);
}

static void work_bf16_moe_shared_gated_rows(
    int begin, int end, void *userdata)
{
    const bf16_moe_shared_gated_args_t *args =
        (const bf16_moe_shared_gated_args_t *)userdata;
    moe_swiglu_shared_forward_bf16_gated_row_range(
        args->hidden, args->routed, args->shared_gate, args->shared_up,
        args->shared_down, args->shared_router, args->output, args->rows,
        args->hidden_dim, args->intermediate_dim, begin, end);
}

void moe_swiglu_shared_forward_bf16_gated_parallel_dispatch(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    const uint16_t *shared_router, float *output, int rows, int hidden_dim,
    int intermediate_dim)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_BF16_MOE_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 2) {
        moe_swiglu_shared_forward_bf16_gated(
            hidden, routed, shared_gate, shared_up, shared_down,
            shared_router, output, rows, hidden_dim, intermediate_dim);
        return;
    }

    bf16_moe_shared_gated_args_t args = {
        hidden, routed, shared_gate, shared_up, shared_down, shared_router,
        output, rows, hidden_dim, intermediate_dim,
    };
    const int active = ck_independent_row_active_threads(pool, rows, 1);
    int grain = rows / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, rows, grain,
        work_bf16_moe_shared_gated_rows, &args);
}

static void work_bf16_farskip_shared_rows(int begin, int end, void *userdata)
{
    const bf16_farskip_shared_args_t *args =
        (const bf16_farskip_shared_args_t *)userdata;
    farskip_swiglu_shared_combine_bf16_row_range(
        args->hidden, args->routed, args->post_attn_residual,
        args->shared_gate, args->shared_up, args->shared_down,
        args->main_output, args->routed_free_output, args->rows,
        args->hidden_dim, args->intermediate_dim, begin, end);
}

void farskip_swiglu_shared_combine_bf16_parallel_dispatch(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_BF16_MOE_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 2) {
        farskip_swiglu_shared_combine_bf16(
            hidden, routed, post_attn_residual, shared_gate, shared_up,
            shared_down, main_output, routed_free_output, rows, hidden_dim,
            intermediate_dim);
        return;
    }

    bf16_farskip_shared_args_t args = {
        hidden, routed, post_attn_residual, shared_gate, shared_up, shared_down,
        main_output, routed_free_output, rows, hidden_dim, intermediate_dim,
    };
    const int active = ck_independent_row_active_threads(pool, rows, 1);
    int grain = rows / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, rows, grain, work_bf16_farskip_shared_rows, &args);
}

static void work_pytorch_bf16_farskip_shared_rows(
    int begin, int end, void *userdata)
{
    const bf16_farskip_shared_args_t *args =
        (const bf16_farskip_shared_args_t *)userdata;
    farskip_swiglu_shared_combine_pytorch_bf16_storage_row_range(
        args->hidden, args->routed, args->post_attn_residual,
        args->shared_gate, args->shared_up, args->shared_down,
        args->main_output, args->routed_free_output, args->rows,
        args->hidden_dim, args->intermediate_dim, begin, end);
}

void farskip_swiglu_shared_combine_pytorch_bf16_storage_parallel_dispatch(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_BF16_MOE_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || rows < 2) {
        farskip_swiglu_shared_combine_pytorch_bf16_storage(
            hidden, routed, post_attn_residual, shared_gate, shared_up,
            shared_down, main_output, routed_free_output, rows, hidden_dim,
            intermediate_dim);
        return;
    }

    bf16_farskip_shared_args_t args = {
        hidden, routed, post_attn_residual, shared_gate, shared_up, shared_down,
        main_output, routed_free_output, rows, hidden_dim, intermediate_dim,
    };
    const int active = ck_independent_row_active_threads(pool, rows, 1);
    int grain = rows / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(pool, active, 0, rows, grain,
                                 work_pytorch_bf16_farskip_shared_rows, &args);
}

static void work_quantize_q8_k_rows(int begin, int end, void *userdata)
{
    q8_k_quantize_args_t *args = (q8_k_quantize_args_t *)userdata;
    const size_t input_row_elems = (size_t)args->k;
    const size_t output_row_bytes =
        (size_t)(args->k / QK_K) * sizeof(block_q8_K);
    quantize_batch_q8_k_4row_nearest_even(
        args->input + (size_t)begin * input_row_elems,
        (unsigned char *)args->output + (size_t)begin * output_row_bytes,
        end - begin, args->k);
}

static void work_quantize_q8_k_canonical_rows(
    int begin, int end, void *userdata)
{
    q8_k_quantize_args_t *args = (q8_k_quantize_args_t *)userdata;
    const size_t input_row_elems = (size_t)args->k;
    const size_t output_row_bytes =
        (size_t)(args->k / QK_K) * sizeof(block_q8_K);
    quantize_batch_q8_k(
        args->input + (size_t)begin * input_row_elems,
        (unsigned char *)args->output + (size_t)begin * output_row_bytes,
        end - begin, args->k);
}

static void work_rmsnorm_exact_rows(int begin, int end, void *userdata)
{
    rmsnorm_exact_args_t *args = (rmsnorm_exact_args_t *)userdata;
    const size_t offset = (size_t)begin * (size_t)args->aligned_embed_dim;
    rmsnorm_forward_llama_production(
        args->input + offset, args->gamma, args->output + offset,
        args->rstd_cache ? args->rstd_cache + begin : NULL,
        end - begin, args->d_model, args->aligned_embed_dim, args->eps);
}

static void work_rmsnorm_rows(int begin, int end, void *userdata)
{
    rmsnorm_exact_args_t *args = (rmsnorm_exact_args_t *)userdata;
    const size_t offset = (size_t)begin * (size_t)args->aligned_embed_dim;
    rmsnorm_forward(
        args->input + offset, args->gamma, args->output + offset,
        args->rstd_cache ? args->rstd_cache + begin : NULL,
        end - begin, args->d_model, args->aligned_embed_dim, args->eps);
}

static void work_rmsnorm_no_weight_rows(int begin, int end, void *userdata)
{
    rmsnorm_no_weight_args_t *args =
        (rmsnorm_no_weight_args_t *)userdata;
    const size_t offset = (size_t)begin * (size_t)args->head_dim;
    rmsnorm_forward_no_weight_llama_production(
        args->input + offset, args->output + offset,
        args->rstd_cache ? args->rstd_cache + begin : NULL,
        end - begin, args->head_dim, args->head_dim, args->eps);
}

static void work_residual_add_rows(int begin, int end, void *userdata)
{
    residual_add_args_t *args = (residual_add_args_t *)userdata;
    const size_t offset =
        (size_t)begin * (size_t)args->aligned_embed_dim;
    ck_residual_add_token_major(
        args->a + offset, args->b + offset, args->output + offset,
        end - begin, args->aligned_embed_dim);
}

static int ck_ranges_overlap(const void *a, size_t na, const void *b, size_t nb)
{
    if (!a || !b || !na || !nb) return 0;
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? y - x < na : x - y < nb;
}

typedef struct {
    const float *input, *gamma, *beta;
    float *output, *mean, *rstd;
    int dim;
    float eps;
} ck_layernorm_rows_args;

static void ck_layernorm_rows(int begin, int end, void *opaque)
{
    ck_layernorm_rows_args *a = opaque;
    const size_t offset = (size_t)begin * a->dim;
    layernorm_naive_serial_matched_precision(
        a->input + offset, a->gamma, a->beta, a->output + offset,
        a->mean ? a->mean + begin : NULL, a->rstd ? a->rstd + begin : NULL,
        end - begin, a->dim, a->eps);
}

void layernorm_fp32_exact_parallel_dispatch(
    const float *input, const float *gamma, const float *beta, float *output,
    float *mean, float *rstd, int tokens, int dim, float eps)
{
    int safe = input && output && tokens >= 256 && dim > 0 &&
        (size_t)tokens <= SIZE_MAX / sizeof(float) / (size_t)dim;
    if (safe) {
        const size_t bytes = (size_t)tokens * dim * sizeof(float);
        const size_t row = (size_t)dim * sizeof(float);
        const size_t cache = (size_t)tokens * sizeof(float);
        safe = (input == output || !ck_ranges_overlap(input, bytes, output, bytes)) &&
            !ck_ranges_overlap(output, bytes, gamma, row) &&
            !ck_ranges_overlap(output, bytes, beta, row) &&
            !ck_ranges_overlap(mean, cache, rstd, cache);
        float *caches[2] = {mean, rstd};
        for (int i = 0; i < 2 && safe; ++i) {
            safe = !ck_ranges_overlap(caches[i], cache, input, bytes) &&
                !ck_ranges_overlap(caches[i], cache, output, bytes) &&
                !ck_ranges_overlap(caches[i], cache, gamma, row) &&
                !ck_ranges_overlap(caches[i], cache, beta, row);
        }
    }
    ck_threadpool_t *pool = safe ? ck_threadpool_global() : NULL;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || ck_threadpool_in_dispatch(pool)) {
        layernorm_naive_serial_matched_precision(input, gamma, beta, output,
                                                mean, rstd, tokens, dim, eps);
        return;
    }
    ck_layernorm_rows_args args = {input, gamma, beta, output, mean, rstd, dim, eps};
    ck_threadpool_parallel_for_n(pool, ck_independent_row_active_threads(pool, tokens, 16),
                                0, tokens, 16, ck_layernorm_rows, &args);
}

typedef void (*ck_vision_rope_fn)(float *, float *, const int32_t *,
    int, int, int, int, int, int, int, int, int, int, int,
    float, float, float, float, float, float);
typedef struct {
    ck_vision_rope_fn fn;
    float *q, *k;
    const int32_t *positions;
    int tokens, dim, aligned, dims, sections[4], context;
    float base, scale, ext, attn, fast, slow;
} ck_vision_rope_args;

static void ck_vision_rope_heads(int begin, int end, void *opaque)
{
    ck_vision_rope_args *a = opaque;
    const size_t offset = (size_t)begin * a->tokens * a->aligned;
    a->fn(a->q + offset, a->k + offset, a->positions, end - begin, end - begin,
          a->tokens, a->dim, a->aligned, a->dims,
          a->sections[0], a->sections[1], a->sections[2], a->sections[3],
          a->context, a->base, a->scale, a->ext, a->attn, a->fast, a->slow);
}

/* Keep the strict oracle bridge serial: its setup is not a worker contract.
 * Storage wrappers are called on whole head slices, preserving every cast. */
#define CK_VISION_ROPE_DISPATCH(NAME) \
void NAME##_parallel_dispatch(float *q, float *k, const int32_t *positions, \
    int heads, int kvheads, int tokens, int dim, int aligned, int dims, \
    int s0, int s1, int s2, int s3, int context, \
    float base, float scale, float ext, float attn, float fast, float slow) \
{ \
    int safe = q && k && positions && heads > 1 && heads == kvheads && \
        tokens >= 256 && dim > 0 && aligned >= dim && \
        (size_t)tokens <= SIZE_MAX / (4 * sizeof(int32_t)) && \
        (size_t)tokens <= SIZE_MAX / sizeof(float) / (size_t)aligned / (size_t)heads; \
    if (safe) { \
        const size_t bytes = (size_t)heads * tokens * aligned * sizeof(float); \
        const size_t posbytes = (size_t)tokens * 4 * sizeof(int32_t); \
        safe = !ck_ranges_overlap(q, bytes, k, bytes) && \
            !ck_ranges_overlap(q, bytes, positions, posbytes) && \
            !ck_ranges_overlap(k, bytes, positions, posbytes) && \
            !ck_strict_parity_enabled(); \
    } \
    ck_threadpool_t *pool = safe ? ck_threadpool_global() : NULL; \
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || ck_threadpool_in_dispatch(pool)) { \
        NAME(q,k,positions,heads,kvheads,tokens,dim,aligned,dims,s0,s1,s2,s3,context, \
             base,scale,ext,attn,fast,slow); \
        return; \
    } \
    ck_vision_rope_args args = {NAME,q,k,positions,tokens,dim,aligned,dims, \
                               {s0,s1,s2,s3},context,base,scale,ext,attn,fast,slow}; \
    ck_threadpool_parallel_for_n(pool, ck_independent_row_active_threads(pool, heads, 1), \
                                0, heads, 1, ck_vision_rope_heads, &args); \
}
CK_VISION_ROPE_DISPATCH(mrope_qk_vision)
CK_VISION_ROPE_DISPATCH(mrope_qk_vision_fp16_storage)
CK_VISION_ROPE_DISPATCH(mrope_qk_vision_bf16_storage)
#undef CK_VISION_ROPE_DISPATCH

static void work_memcpy_jobs(int begin, int end, void *userdata)
{
    enum { CHUNK_BYTES = 1 << 20 };
    memcpy_args_t *args = (memcpy_args_t *)userdata;
    const size_t offset = (size_t)begin * CHUNK_BYTES;
    size_t limit = (size_t)end * CHUNK_BYTES;
    if (limit > args->size) limit = args->size;
    memcpy(args->dst + offset, args->src + offset, limit - offset);
}

static void work_recurrent_norm_gate_rows(int begin, int end, void *userdata)
{
    recurrent_norm_gate_args_t *args =
        (recurrent_norm_gate_args_t *)userdata;
    const size_t row_elems =
        (size_t)args->num_heads * (size_t)args->head_dim;
    const size_t offset = (size_t)begin * row_elems;
    recurrent_norm_gate_llama_avx2_forward(
        args->x + offset, args->gate + offset, args->weight,
        args->out + offset, end - begin, args->num_heads,
        args->head_dim, args->eps);
}

static void work_recurrent_norm_sigmoid_gate_rows(int begin, int end, void *userdata)
{
    recurrent_norm_gate_args_t *args =
        (recurrent_norm_gate_args_t *)userdata;
    const size_t row_elems =
        (size_t)args->num_heads * (size_t)args->head_dim;
    const size_t offset = (size_t)begin * row_elems;
    recurrent_norm_sigmoid_gate_llama_avx2_forward(
        args->x + offset, args->gate + offset, args->weight,
        args->out + offset, end - begin, args->num_heads,
        args->head_dim, args->eps);
}

void quantize_batch_q8_k_4row_nearest_even_parallel_dispatch(
    const float *x, void *y, int num_rows, int k)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 16;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || num_rows < grain * 2 ||
        k <= 0 || (k % QK_K) != 0) {
        quantize_batch_q8_k_4row_nearest_even(x, y, num_rows, k);
        return;
    }

    q8_k_quantize_args_t args = {
        .input = x,
        .output = y,
        .rows = num_rows,
        .k = k,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, num_rows, grain),
        0, num_rows, grain, work_quantize_q8_k_rows, &args);
}

void quantize_batch_q8_k_parallel_dispatch(
    const float *x, void *y, int num_rows, int k)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 16;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || num_rows < grain * 2 ||
        k <= 0 || (k % QK_K) != 0) {
        quantize_batch_q8_k(x, y, num_rows, k);
        return;
    }

    q8_k_quantize_args_t args = {
        .input = x,
        .output = y,
        .rows = num_rows,
        .k = k,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, num_rows, grain),
        0, num_rows, grain, work_quantize_q8_k_canonical_rows, &args);
}

void rmsnorm_forward_llama_production_parallel_dispatch(
    const float *input, const float *gamma, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 8;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || tokens < grain * 2 ||
        d_model <= 0 || aligned_embed_dim < d_model) {
        rmsnorm_forward_llama_production(
            input, gamma, output, rstd_cache,
            tokens, d_model, aligned_embed_dim, eps);
        return;
    }

    rmsnorm_exact_args_t args = {
        .input = input,
        .gamma = gamma,
        .output = output,
        .rstd_cache = rstd_cache,
        .tokens = tokens,
        .d_model = d_model,
        .aligned_embed_dim = aligned_embed_dim,
        .eps = eps,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, tokens, grain),
        0, tokens, grain, work_rmsnorm_exact_rows, &args);
}

void rmsnorm_forward_parallel_dispatch(
    const float *input, const float *gamma, float *output, float *rstd_cache,
    int tokens, int d_model, int aligned_embed_dim, float eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 8;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || tokens < grain * 2 ||
        d_model <= 0 || aligned_embed_dim < d_model) {
        rmsnorm_forward(
            input, gamma, output, rstd_cache,
            tokens, d_model, aligned_embed_dim, eps);
        return;
    }

    rmsnorm_exact_args_t args = {
        .input = input,
        .gamma = gamma,
        .output = output,
        .rstd_cache = rstd_cache,
        .tokens = tokens,
        .d_model = d_model,
        .aligned_embed_dim = aligned_embed_dim,
        .eps = eps,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, tokens, grain),
        0, tokens, grain, work_rmsnorm_rows, &args);
}

void qk_norm_forward_parallel_dispatch(
    float *q, float *k, const float *q_gamma, const float *k_gamma,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim, float eps)
{
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0 ||
        head_dim <= 0 || num_tokens > INT_MAX / num_heads ||
        num_tokens > INT_MAX / num_kv_heads) {
        qk_norm_forward(
            q, k, q_gamma, k_gamma, num_heads, num_kv_heads,
            num_tokens, head_dim, eps);
        return;
    }
    rmsnorm_forward_parallel_dispatch(
        q, q_gamma, q, NULL, num_heads * num_tokens,
        head_dim, head_dim, eps);
    rmsnorm_forward_parallel_dispatch(
        k, k_gamma, k, NULL, num_kv_heads * num_tokens,
        head_dim, head_dim, eps);
}

void qk_norm_forward_llama_production_parallel_dispatch(
    float *q, float *k, const float *q_gamma, const float *k_gamma,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim, float eps)
{
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0 ||
        head_dim <= 0 || num_tokens > INT_MAX / num_heads ||
        num_tokens > INT_MAX / num_kv_heads) {
        qk_norm_forward_llama_production(
            q, k, q_gamma, k_gamma, num_heads, num_kv_heads,
            num_tokens, head_dim, eps);
        return;
    }
    rmsnorm_forward_llama_production_parallel_dispatch(
        q, q_gamma, q, NULL, num_heads * num_tokens,
        head_dim, head_dim, eps);
    rmsnorm_forward_llama_production_parallel_dispatch(
        k, k_gamma, k, NULL, num_kv_heads * num_tokens,
        head_dim, head_dim, eps);
}

void gemma4_v_norm_forward_parallel_dispatch(
    const float *input, float *output, float *rstd_cache,
    int tokens, int num_kv_heads, int head_dim, float eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 8;
    if (tokens <= 0 || num_kv_heads <= 0 ||
        tokens > INT_MAX / num_kv_heads) {
        gemma4_v_norm_forward(
            input, output, rstd_cache,
            tokens, num_kv_heads, head_dim, eps);
        return;
    }
    const int rows = tokens * num_kv_heads;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 ||
        rows < grain * 2 || head_dim <= 0) {
        gemma4_v_norm_forward(
            input, output, rstd_cache,
            tokens, num_kv_heads, head_dim, eps);
        return;
    }

    rmsnorm_no_weight_args_t args = {
        .input = input,
        .output = output,
        .rstd_cache = rstd_cache,
        .head_dim = head_dim,
        .eps = eps,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, rows, grain),
        0, rows, grain, work_rmsnorm_no_weight_rows, &args);
}

void ck_residual_add_token_major_parallel_dispatch(
    const float *a, const float *b, float *out,
    int tokens, int aligned_embed_dim)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 16;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || tokens < grain * 2 ||
        aligned_embed_dim <= 0) {
        ck_residual_add_token_major(a, b, out, tokens, aligned_embed_dim);
        return;
    }

    residual_add_args_t args = {
        .a = a,
        .b = b,
        .output = out,
        .tokens = tokens,
        .aligned_embed_dim = aligned_embed_dim,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, tokens, grain),
        0, tokens, grain, work_residual_add_rows, &args);
}

void *ck_memcpy_parallel_dispatch(void *dst, const void *src, size_t size)
{
    enum {
        CHUNK_BYTES = 1 << 20,
        MIN_PARALLEL_BYTES = 4 << 20,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    const size_t job_count = size ? 1 + (size - 1) / CHUNK_BYTES : 0;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 ||
        size < MIN_PARALLEL_BYTES || job_count > INT_MAX) {
        return memcpy(dst, src, size);
    }

    memcpy_args_t args = {
        .dst = (unsigned char *)dst,
        .src = (const unsigned char *)src,
        .size = size,
    };
    const int jobs = (int)job_count;
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, jobs, 1),
        0, jobs, 1, work_memcpy_jobs, &args);
    return dst;
}

void recurrent_norm_gate_llama_avx2_parallel_dispatch(
    const float *x, const float *gate, const float *weight, float *out,
    int rows, int num_heads, int head_dim, float eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 4;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || rows < grain * 2 ||
        num_heads <= 0 || head_dim <= 0) {
        recurrent_norm_gate_llama_avx2_forward(
            x, gate, weight, out, rows, num_heads, head_dim, eps);
        return;
    }

    recurrent_norm_gate_args_t args = {
        .x = x,
        .gate = gate,
        .weight = weight,
        .out = out,
        .rows = rows,
        .num_heads = num_heads,
        .head_dim = head_dim,
        .eps = eps,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, rows, grain),
        0, rows, grain, work_recurrent_norm_gate_rows, &args);
}

void recurrent_norm_sigmoid_gate_llama_avx2_parallel_dispatch(
    const float *x, const float *gate, const float *weight, float *out,
    int rows, int num_heads, int head_dim, float eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int grain = 4;
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || rows < grain * 2 ||
        num_heads <= 0 || head_dim <= 0) {
        recurrent_norm_sigmoid_gate_llama_avx2_forward(
            x, gate, weight, out, rows, num_heads, head_dim, eps);
        return;
    }

    recurrent_norm_gate_args_t args = {
        .x = x,
        .gate = gate,
        .weight = weight,
        .out = out,
        .rows = rows,
        .num_heads = num_heads,
        .head_dim = head_dim,
        .eps = eps,
    };
    ck_threadpool_parallel_for_n(
        pool, ck_independent_row_active_threads(pool, rows, grain),
        0, rows, grain, work_recurrent_norm_sigmoid_gate_rows, &args);
}

static int ck_deltanet_chunk64_available(void)
{
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

static void work_deltanet_chunk64_heads(int ith, int nth, void *userdata)
{
    deltanet_prefill_args_t *args = (deltanet_prefill_args_t *)userdata;
    for (int head = ith; head < args->num_heads; head += nth) {
        gated_deltanet_llama_chunk64_head_forward(
            args->q, args->k, args->v, args->g, args->beta,
            args->state_in, args->state_out, args->out,
            args->rows, args->num_heads, args->group_count,
            head, args->state_dim);
    }
}

static void work_deltanet_chunk64_head_range(int begin, int end, void *userdata)
{
    deltanet_prefill_args_t *args = (deltanet_prefill_args_t *)userdata;
    if (!args || begin < 0 || begin >= end || end > args->num_heads) return;

    for (int head = begin; head < end; ++head) {
        gated_deltanet_llama_chunk64_head_forward(
            args->q, args->k, args->v, args->g, args->beta,
            args->state_in, args->state_out, args->out,
            args->rows, args->num_heads, args->group_count,
            head, args->state_dim);
    }
}

/*
 * Preserve the llama.cpp fused recurrent arithmetic while amortizing one
 * thread-pool dispatch across the whole prompt.  Every worker owns disjoint
 * heads and advances those heads through all rows in order, so there are no
 * cross-worker state dependencies and each per-head reduction tree is
 * identical to gated_deltanet_llama_avx2_prefill_forward().
 */
static void work_deltanet_exact_prefill_heads(int ith, int nth, void *userdata)
{
    deltanet_prefill_args_t *args = (deltanet_prefill_args_t *)userdata;
    const int head_begin = (args->num_heads * ith) / nth;
    const int head_end = (args->num_heads * (ith + 1)) / nth;
    const size_t qk_stride =
        (size_t)args->group_count * (size_t)args->state_dim;
    const size_t value_stride =
        (size_t)args->num_heads * (size_t)args->state_dim;
    const size_t gate_stride = (size_t)args->num_heads;

    for (int row = 0; row < args->rows; ++row) {
        gated_deltanet_llama_avx2_forward_head_range(
            args->q + (size_t)row * qk_stride,
            args->k + (size_t)row * qk_stride,
            args->v + (size_t)row * value_stride,
            args->g + (size_t)row * gate_stride,
            args->beta + (size_t)row * gate_stride,
            row == 0 ? args->state_in : args->state_out,
            args->state_out,
            args->out + (size_t)row * value_stride,
            args->num_heads, args->group_count, args->state_dim,
            args->norm_eps, head_begin, head_end);
    }
}

void gated_deltanet_llama_chunk64_prefill_parallel_dispatch(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int rows, int num_heads, int group_count, int state_dim, float norm_eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 ||
        rows <= 1 || num_heads <= 1 || group_count <= 0 ||
        num_heads % group_count != 0 || state_dim <= 0 || state_dim > 256 ||
        !ck_deltanet_chunk64_available()) {
        gated_deltanet_llama_chunk64_prefill_forward(
            q, k, v, g, beta, state_in, state_out, out,
            rows, num_heads, group_count, state_dim, norm_eps);
        return;
    }

    deltanet_prefill_args_t args = {
        .q = q,
        .k = k,
        .v = v,
        .g = g,
        .beta = beta,
        .state_in = state_in,
        .state_out = state_out,
        .out = out,
        .rows = rows,
        .num_heads = num_heads,
        .group_count = group_count,
        .state_dim = state_dim,
        .norm_eps = norm_eps,
    };
    int active = ck_threadpool_n_threads(pool);
    if (rows <= 128) {
        const int paired_head_workers = (num_heads + 1) / 2;
        if (active > paired_head_workers) active = paired_head_workers;
    } else if (active > num_heads) {
        active = num_heads;
    }
    ck_threadpool_parallel_for_n(
        pool, active, 0, num_heads, 1,
        work_deltanet_chunk64_head_range, &args);
}

void gated_deltanet_llama_prefill_parallel_dispatch(
    const float *q, const float *k, const float *v,
    const float *g, const float *beta,
    const float *state_in, float *state_out, float *out,
    int rows, int num_heads, int group_count, int state_dim, float norm_eps)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 ||
        rows <= 1 || num_heads <= 1 || group_count <= 0 ||
        num_heads % group_count != 0 || state_dim <= 0 || state_dim > 256) {
        gated_deltanet_llama_avx2_prefill_forward(
            q, k, v, g, beta, state_in, state_out, out,
            rows, num_heads, group_count, state_dim, norm_eps);
        return;
    }

    deltanet_prefill_args_t args = {
        .q = q,
        .k = k,
        .v = v,
        .g = g,
        .beta = beta,
        .state_in = state_in,
        .state_out = state_out,
        .out = out,
        .rows = rows,
        .num_heads = num_heads,
        .group_count = group_count,
        .state_dim = state_dim,
        .norm_eps = norm_eps,
    };
    int active = ck_threadpool_n_threads(pool);
    if (active > num_heads) active = num_heads;
    if (ck_env_enabled("CK_ENABLE_DELTANET_CHUNK64_PREFILL") &&
        ck_deltanet_chunk64_available()) {
        ck_threadpool_dispatch_n(
            pool, active, work_deltanet_chunk64_heads, &args);
    } else {
        ck_threadpool_dispatch_n(
            pool, active, work_deltanet_exact_prefill_heads, &args);
    }
}

static int ck_env_enabled(const char *name)
{
    const char *v = getenv(name);
    return v && v[0] && strcmp(v, "0") != 0;
}

#ifdef CK_MIXED_PREFILL_PROBE
/* Only the isolated planner DSO exposes these controls. They apply to the
 * submitting thread and never change a worker's arithmetic or reduction. */
static _Thread_local int probe_columns, probe_parallel, probe_active;
static _Thread_local const char *probe_path;
void ck_mixed_probe_reset(int columns, int parallel)
{
    probe_columns = columns;
    probe_parallel = parallel;
    probe_active = 0;
    probe_path = NULL;
}
const char *ck_mixed_probe_path(void) { return probe_path; }
int ck_mixed_probe_active(void) { return probe_active; }
int ck_mixed_probe_columns(void) { return probe_columns; }
int ck_mixed_probe_parallel(void) { return probe_parallel; }
#endif

static void ck_q4k_prefill_debug_dispatch(const char *path, int M, int N, int K, int active)
{
#ifdef CK_MIXED_PREFILL_PROBE
    if (!probe_path) {
        probe_path = path;
        probe_active = active;
    }
#endif
    if (!ck_env_enabled("CK_DEBUG_Q4K_PREFILL_DISPATCH")) return;
    fprintf(stderr, "[CK q4k prefill] path=%s M=%d N=%d K=%d active=%d\n",
            path, M, N, K, active);
}

static int ck_env_int_or2(const char *primary, const char *secondary, int fallback)
{
    const char *v = getenv(primary);
    if ((!v || !v[0]) && secondary) v = getenv(secondary);
    if (!v || !v[0]) return fallback;
    int parsed = atoi(v);
    return parsed > 0 ? parsed : fallback;
}

static int ck_ceil_div_int(int a, int b)
{
    return (a + b - 1) / b;
}

static int ck_select_gemm_active_threads(const ck_threadpool_t *pool, int M, int N, int K);

static int ck_q6k_q8k_2d_prefill_forced(void)
{
    return ck_env_enabled("CK_FORCE_Q6K_Q8K_2D_PREFILL");
}

typedef struct ck_q4k_packed_meta_cache_entry {
    const void *src;
    int N;
    int K;
    void *packed;
    struct ck_q4k_packed_meta_cache_entry *next;
} ck_q4k_packed_meta_cache_entry_t;

static pthread_mutex_t ck_q4k_packed_meta_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q4k_packed_meta_cache_entry_t *ck_q4k_packed_meta_cache_head = NULL;

typedef struct ck_q4k_packed_meta_x8_cache_entry {
    const void *src;
    int N;
    int K;
    void *packed;
    struct ck_q4k_packed_meta_x8_cache_entry *next;
} ck_q4k_packed_meta_x8_cache_entry_t;

static pthread_mutex_t ck_q4k_packed_meta_x8_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q4k_packed_meta_x8_cache_entry_t *ck_q4k_packed_meta_x8_cache_head = NULL;

typedef struct ck_q4k_packed_vnni_x8_cache_entry {
    const void *src;
    int N;
    int K;
    void *packed;
    int resident; /* Only immutable weights explicitly prepared at load. */
    struct ck_q4k_packed_vnni_x8_cache_entry *next;
} ck_q4k_packed_vnni_x8_cache_entry_t;

static pthread_mutex_t ck_q4k_packed_vnni_x8_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q4k_packed_vnni_x8_cache_entry_t *ck_q4k_packed_vnni_x8_cache_head = NULL;

typedef struct ck_q4k_packed_vnni_x16_cache_entry {
    const void *src;
    int N;
    int K;
    void *packed;
    struct ck_q4k_packed_vnni_x16_cache_entry *next;
} ck_q4k_packed_vnni_x16_cache_entry_t;

static pthread_mutex_t ck_q4k_packed_vnni_x16_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q4k_packed_vnni_x16_cache_entry_t *ck_q4k_packed_vnni_x16_cache_head = NULL;


typedef struct ck_q4k_packed_meta_x16_cache_entry {
    const void *src;
    int N;
    int K;
    void *packed;
    struct ck_q4k_packed_meta_x16_cache_entry *next;
} ck_q4k_packed_meta_x16_cache_entry_t;

static pthread_mutex_t ck_q4k_packed_meta_x16_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q4k_packed_meta_x16_cache_entry_t *ck_q4k_packed_meta_x16_cache_head = NULL;

typedef struct ck_q5_0_q8_0_cache_entry {
    const void *src;
    int N;
    int K;
    block_q8_0 *prepared;
    struct ck_q5_0_q8_0_cache_entry *next;
} ck_q5_0_q8_0_cache_entry_t;

static pthread_mutex_t ck_q5_0_q8_0_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q5_0_q8_0_cache_entry_t *ck_q5_0_q8_0_cache_head = NULL;

typedef struct ck_q5_k_prepared_cache_entry {
    const void *src;
    int N;
    int K;
    void *prepared;
    struct ck_q5_k_prepared_cache_entry *next;
} ck_q5_k_prepared_cache_entry_t;

static pthread_mutex_t ck_q5_k_prepared_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q5_k_prepared_cache_entry_t *ck_q5_k_prepared_cache_head = NULL;

typedef struct ck_q6_k_prepared_cache_entry {
    const void *src;
    int N;
    int K;
    void *prepared;
    struct ck_q6_k_prepared_cache_entry *next;
} ck_q6_k_prepared_cache_entry_t;

static pthread_mutex_t ck_q6_k_prepared_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static ck_q6_k_prepared_cache_entry_t *ck_q6_k_prepared_cache_head = NULL;

#if defined(__AVX2__)
static void ck_q5_0_expand_exact_q8_0(
        const block_q5_0 *src, block_q8_0 *dst, size_t blocks)
{
    for (size_t block = 0; block < blocks; ++block) {
        uint32_t high_bits;
        memcpy(&high_bits, src[block].qh, sizeof(high_bits));
        dst[block].d = src[block].d;
        for (int lane = 0; lane < QK5_0 / 2; ++lane) {
            const uint8_t packed = src[block].qs[lane];
            dst[block].qs[lane] = (int8_t)(
                ((packed & 0x0f) | (((high_bits >> lane) & 1u) << 4)) - 16);
            dst[block].qs[lane + QK5_0 / 2] = (int8_t)(
                ((packed >> 4) | (((high_bits >> (lane + 16)) & 1u) << 4)) - 16);
        }
    }
}
#endif

static block_q8_0 *ck_find_prepared_q5_0_q8_0(
        const void *B, int N, int K)
{
    block_q8_0 *prepared = NULL;
    pthread_mutex_lock(&ck_q5_0_q8_0_cache_mu);
    for (ck_q5_0_q8_0_cache_entry_t *entry = ck_q5_0_q8_0_cache_head;
         entry; entry = entry->next) {
        if (entry->src == B && entry->N == N && entry->K == K) {
            prepared = entry->prepared;
            break;
        }
    }
    pthread_mutex_unlock(&ck_q5_0_q8_0_cache_mu);
    return prepared;
}

int ck_q5_0_prepare_q8_0_weight(const void *B, int N, int K)
{
#if !defined(__AVX2__)
    (void)B;
    (void)N;
    (void)K;
    return 0;
#else
    if (!B || N <= 0 || K <= 0 || (K % QK5_0) != 0) return 0;
    if (ck_find_prepared_q5_0_q8_0(B, N, K)) return 1;

    const size_t blocks_per_row = (size_t)K / QK5_0;
    if ((size_t)N > SIZE_MAX / blocks_per_row) return 0;
    const size_t blocks = (size_t)N * blocks_per_row;
    if (blocks > SIZE_MAX / sizeof(block_q8_0)) return 0;
    block_q8_0 *prepared = (block_q8_0 *)malloc(blocks * sizeof(*prepared));
    ck_q5_0_q8_0_cache_entry_t *entry =
        (ck_q5_0_q8_0_cache_entry_t *)malloc(sizeof(*entry));
    if (!prepared || !entry) {
        free(prepared);
        free(entry);
        return 0;
    }
    ck_q5_0_expand_exact_q8_0((const block_q5_0 *)B, prepared, blocks);
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->prepared = prepared;

    pthread_mutex_lock(&ck_q5_0_q8_0_cache_mu);
    for (ck_q5_0_q8_0_cache_entry_t *existing = ck_q5_0_q8_0_cache_head;
         existing; existing = existing->next) {
        if (existing->src == B && existing->N == N && existing->K == K) {
            pthread_mutex_unlock(&ck_q5_0_q8_0_cache_mu);
            free(prepared);
            free(entry);
            return 1;
        }
    }
    entry->next = ck_q5_0_q8_0_cache_head;
    ck_q5_0_q8_0_cache_head = entry;
    pthread_mutex_unlock(&ck_q5_0_q8_0_cache_mu);
    return 1;
#endif
}

static void ck_q5_0_q8_0_cache_clear(void)
{
    pthread_mutex_lock(&ck_q5_0_q8_0_cache_mu);
    while (ck_q5_0_q8_0_cache_head) {
        ck_q5_0_q8_0_cache_entry_t *entry = ck_q5_0_q8_0_cache_head;
        ck_q5_0_q8_0_cache_head = entry->next;
        free(entry->prepared);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q5_0_q8_0_cache_mu);
}

static void *ck_find_prepared_q5_k(const void *B, int N, int K)
{
    void *prepared = NULL;
    pthread_mutex_lock(&ck_q5_k_prepared_cache_mu);
    for (ck_q5_k_prepared_cache_entry_t *entry = ck_q5_k_prepared_cache_head;
         entry; entry = entry->next) {
        if (entry->src == B && entry->N == N && entry->K == K) {
            prepared = entry->prepared;
            break;
        }
    }
    pthread_mutex_unlock(&ck_q5_k_prepared_cache_mu);
    return prepared;
}

int ck_q5_k_prepare_expanded_weight(const void *B, int N, int K)
{
#if !defined(__AVX2__)
    (void)B; (void)N; (void)K;
    return 0;
#else
    if (!B || N <= 0 || K <= 0 || (K % 256) != 0) return 0;
    if (ck_find_prepared_q5_k(B, N, K)) return 1;
    const size_t block_size = ck_q5_k_prepared_block_size();
    const size_t blocks_per_row = (size_t)K / 256u;
    if ((size_t)N > SIZE_MAX / blocks_per_row) return 0;
    const size_t blocks = (size_t)N * blocks_per_row;
    if (block_size == 0 || blocks > SIZE_MAX / block_size) return 0;

    void *prepared = malloc(blocks * block_size);
    ck_q5_k_prepared_cache_entry_t *entry =
        (ck_q5_k_prepared_cache_entry_t *)malloc(sizeof(*entry));
    if (!prepared || !entry) {
        free(prepared);
        free(entry);
        return 0;
    }
    ck_q5_k_prepare_weight(B, prepared, N, K);
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->prepared = prepared;

    pthread_mutex_lock(&ck_q5_k_prepared_cache_mu);
    for (ck_q5_k_prepared_cache_entry_t *existing = ck_q5_k_prepared_cache_head;
         existing; existing = existing->next) {
        if (existing->src == B && existing->N == N && existing->K == K) {
            pthread_mutex_unlock(&ck_q5_k_prepared_cache_mu);
            free(prepared);
            free(entry);
            return 1;
        }
    }
    entry->next = ck_q5_k_prepared_cache_head;
    ck_q5_k_prepared_cache_head = entry;
    pthread_mutex_unlock(&ck_q5_k_prepared_cache_mu);
    return 1;
#endif
}

static void ck_q5_k_prepared_cache_clear(void)
{
    pthread_mutex_lock(&ck_q5_k_prepared_cache_mu);
    while (ck_q5_k_prepared_cache_head) {
        ck_q5_k_prepared_cache_entry_t *entry = ck_q5_k_prepared_cache_head;
        ck_q5_k_prepared_cache_head = entry->next;
        free(entry->prepared);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q5_k_prepared_cache_mu);
}

static void *ck_find_prepared_q6_k(const void *B, int N, int K)
{
    void *prepared = NULL;
    pthread_mutex_lock(&ck_q6_k_prepared_cache_mu);
    for (ck_q6_k_prepared_cache_entry_t *entry = ck_q6_k_prepared_cache_head;
         entry; entry = entry->next) {
        if (entry->src == B && entry->N == N && entry->K == K) {
            prepared = entry->prepared;
            break;
        }
    }
    pthread_mutex_unlock(&ck_q6_k_prepared_cache_mu);
    return prepared;
}

int ck_q6_k_prepare_expanded_weight(const void *B, int N, int K)
{
#if !defined(__AVX2__)
    (void)B; (void)N; (void)K;
    return 0;
#else
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;
    if (ck_find_prepared_q6_k(B, N, K)) return 1;
    const size_t block_size = ck_q6_k_prepared_block_size();
    const size_t blocks_per_row = (size_t)K / QK_K;
    if ((size_t)N > SIZE_MAX / blocks_per_row) return 0;
    const size_t blocks = (size_t)N * blocks_per_row;
    if (block_size == 0 || blocks > SIZE_MAX / block_size) return 0;

    void *prepared = malloc(blocks * block_size);
    ck_q6_k_prepared_cache_entry_t *entry =
        (ck_q6_k_prepared_cache_entry_t *)malloc(sizeof(*entry));
    if (!prepared || !entry) {
        free(prepared);
        free(entry);
        return 0;
    }
    ck_q6_k_prepare_weight(B, prepared, N, K);
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->prepared = prepared;

    pthread_mutex_lock(&ck_q6_k_prepared_cache_mu);
    for (ck_q6_k_prepared_cache_entry_t *existing = ck_q6_k_prepared_cache_head;
         existing; existing = existing->next) {
        if (existing->src == B && existing->N == N && existing->K == K) {
            pthread_mutex_unlock(&ck_q6_k_prepared_cache_mu);
            free(prepared);
            free(entry);
            return 1;
        }
    }
    entry->next = ck_q6_k_prepared_cache_head;
    ck_q6_k_prepared_cache_head = entry;
    pthread_mutex_unlock(&ck_q6_k_prepared_cache_mu);
    return 1;
#endif
}

static void ck_q6_k_prepared_cache_clear(void)
{
    pthread_mutex_lock(&ck_q6_k_prepared_cache_mu);
    while (ck_q6_k_prepared_cache_head) {
        ck_q6_k_prepared_cache_entry_t *entry = ck_q6_k_prepared_cache_head;
        ck_q6_k_prepared_cache_head = entry->next;
        free(entry->prepared);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q6_k_prepared_cache_mu);
}

static void ck_q4k_clear_packs(int release_resident)
{
    pthread_mutex_lock(&ck_q4k_packed_meta_cache_mu);
    while (ck_q4k_packed_meta_cache_head) {
        ck_q4k_packed_meta_cache_entry_t *entry = ck_q4k_packed_meta_cache_head;
        ck_q4k_packed_meta_cache_head = entry->next;
        free(entry->packed);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q4k_packed_meta_cache_mu);

    pthread_mutex_lock(&ck_q4k_packed_meta_x8_cache_mu);
    while (ck_q4k_packed_meta_x8_cache_head) {
        ck_q4k_packed_meta_x8_cache_entry_t *entry = ck_q4k_packed_meta_x8_cache_head;
        ck_q4k_packed_meta_x8_cache_head = entry->next;
        free(entry->packed);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);

    pthread_mutex_lock(&ck_q4k_packed_vnni_x8_cache_mu);
    ck_q4k_packed_vnni_x8_cache_entry_t **link = &ck_q4k_packed_vnni_x8_cache_head;
    while (*link) {
        ck_q4k_packed_vnni_x8_cache_entry_t *entry = *link;
        if (entry->resident && !release_resident) {
            link = &entry->next;
            continue;
        }
        *link = entry->next;
        free(entry->packed);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);

    pthread_mutex_lock(&ck_q4k_packed_vnni_x16_cache_mu);
    while (ck_q4k_packed_vnni_x16_cache_head) {
        ck_q4k_packed_vnni_x16_cache_entry_t *entry =
                ck_q4k_packed_vnni_x16_cache_head;
        ck_q4k_packed_vnni_x16_cache_head = entry->next;
        free(entry->packed);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);

    pthread_mutex_lock(&ck_q4k_packed_meta_x16_cache_mu);
    while (ck_q4k_packed_meta_x16_cache_head) {
        ck_q4k_packed_meta_x16_cache_entry_t *entry = ck_q4k_packed_meta_x16_cache_head;
        ck_q4k_packed_meta_x16_cache_head = entry->next;
        free(entry->packed);
        free(entry);
    }
    pthread_mutex_unlock(&ck_q4k_packed_meta_x16_cache_mu);
}

void ck_q4k_packed_weight_cache_clear(void)
{
    ck_q4k_clear_packs(1);
}

void ck_parallel_prefill_shutdown(void)
{
    /* Pool ownership remains with decode; prefill owns packed-weight caches. */
    ck_q4k_packed_weight_cache_clear();
    ck_q5_0_q8_0_cache_clear();
    ck_q5_k_prepared_cache_clear();
    ck_q6_k_prepared_cache_clear();
}

void ck_parallel_prefill_release_transient_caches(void)
{
    /* Keep only explicitly retained model-load entries across requests. */
    ck_q4k_clear_packs(0);
}

/* Q4_K packed-meta prefill experiment
 * -----------------------------------
 * This is intentionally kept in the v8 prefill dispatcher for now instead of
 * being promoted to a default src/kernels entry point. The pure kernel pieces
 * live in gemm_kernels_q4k_q8k_vnni.c, but this code owns runtime policy:
 * shape gating, thread selection, and temporary packed-weight lifetime.
 *
 * What we tested locally on the i7 laptop (2026-06-11):
 *   - Standalone Qwen3.5-like Q4_K x Q8_K shapes (N=3584,K=1024) improved
 *     about 1.2x-1.4x across M=128..1024, depending on thread count.
 *   - Nanbeige-like large Q4_K shapes (N=10496,K=2560) usually improved, but
 *     N-split ownership regressed at some early 12-thread M=512 experiments,
 *     but the later dispatch matrix showed it was the best measured candidate
 *     for the Qwen3.5-like shapes used by the v8 prompt path.
 *   - Full-model Qwen3.5 prefill improved at prompt 128 and 256 tokens
 *     (roughly 1.10x-1.13x), while prompt 512 was only a small full-model win
 *     because other operators became the bottleneck.
 *   - Kernel-level parity stayed tight in the standalone benchmark
 *     (max abs around 6e-05 to 1.2e-04), and v8/threadpool quick gates passed.
 *
 * What is still missing before promotion:
 *   - Packed weights should be produced at model-load/conversion time or stored
 *     in the model runtime layout. This lazy cache is acceptable for profiling,
 *     but it is not the final ownership model and currently leaks until process
 *     exit.
 *   - The dispatch rule must be hardware-swept on Xeon/AVX-512 and lower-core
 *     AVX2 machines. The current i7 data supports Qwen3.5-like M-split, not a
 *     universal Q4_K policy.
 *   - N-split should remain a profiling option until it is consistently faster
 *     on a target platform. On this laptop it was mixed.
 *   - Model-level profiling must show that the full prompt path benefits after
 *     other bottlenecks such as Q5_K recurrent projection, SSM conv, attention,
 *     and Q6/Q4 down projection are accounted for.
 *
 * Promotion criteria:
 *   1. Add a real packed-weight layout to the v8 model/load path, with explicit
 *      memory accounting and cleanup.
 *   2. Keep canonical GGUF-layout Q4_K kernels as the parity fallback.
 *   3. Select packed-meta only through shape/hardware dispatch after benchmark
 *      sweeps pass for the target CPU class.
 *   4. Add nightly sweep coverage so CK can learn/verify which Q4_K prefill
 *      policy is best per hardware/model shape.
 */
static void *ck_get_q4k_packed_meta_cached(const void *B, int N, int K)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_meta_cache_mu);
    for (ck_q4k_packed_meta_cache_entry_t *e = ck_q4k_packed_meta_cache_head; e; e = e->next) {
        if (e->src == B && e->N == N && e->K == K) {
            void *packed = e->packed;
            pthread_mutex_unlock(&ck_q4k_packed_meta_cache_mu);
            return packed;
        }
    }

    const size_t blocks = (size_t)N * (size_t)(K / QK_K);
    const size_t bytes = blocks * q4_k_packed_meta_block_size();
    void *packed = malloc(bytes);
    ck_q4k_packed_meta_cache_entry_t *entry =
        (ck_q4k_packed_meta_cache_entry_t *)malloc(sizeof(*entry));
    if (!packed || !entry) {
        free(packed);
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_meta_cache_mu);
        return NULL;
    }

    pack_q4_k_to_packed_meta(B, packed, N, K);
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->packed = packed;
    entry->next = ck_q4k_packed_meta_cache_head;
    ck_q4k_packed_meta_cache_head = entry;
    pthread_mutex_unlock(&ck_q4k_packed_meta_cache_mu);
    return packed;
}

/* Split only at packed group boundaries. Each worker runs the canonical packer
 * over disjoint storage, including zero padding for the final partial group. */
typedef struct {
    const block_q4_K *src;
    unsigned char *dst;
    int n, k;
    size_t groups, group_bytes, lanes;
    void (*pack)(const void *, void *, int, int);
} ck_q4_pack_job;

static void work_q4_pack(int ith, int nth, void *opaque)
{
    const ck_q4_pack_job *job = opaque;
    const size_t first = job->groups * ith / nth;
    const size_t end = job->groups * (ith + 1) / nth;
    const size_t row = first * job->lanes;
    const size_t stop = end == job->groups ? (size_t)job->n : end * job->lanes;
    job->pack(job->src + row * (job->k / QK_K),
              job->dst + first * job->group_bytes,
              (int)(stop - row), job->k);
}

/* Count completed ownership transfers on the submitting thread only. */
static _Thread_local size_t ck_tail_releases;
static _Thread_local size_t ck_tail_reused_rows;

size_t ck_q4k_reused_tail_rows(void)
{
    return ck_tail_reused_rows;
}

size_t ck_q4k_transient_tail_releases(void)
{
    return ck_tail_releases;
}

static void *ck_get_q4k_packed_meta_x8(const void *B, int N, int K, void **owned)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    ck_threadpool_t *pool = ck_threadpool_global();
    pthread_mutex_lock(&ck_q4k_packed_meta_x8_cache_mu);
    for (ck_q4k_packed_meta_x8_cache_entry_t *e = ck_q4k_packed_meta_x8_cache_head; e; e = e->next) {
        if (e->src == B && e->N == N && e->K == K) {
            void *packed = e->packed;
            pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
            return packed;
        }
    }

    const size_t groups = ((size_t)N + 7) / 8;
    const size_t group_bytes = (size_t)(K / QK_K) * q4_k_packed_meta_x8_block_size();
    if (!group_bytes || groups > SIZE_MAX / group_bytes) {
        pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
        return NULL;
    }
    const size_t bytes = groups * group_bytes;
    void *packed = malloc(bytes);
    ck_q4k_packed_meta_x8_cache_entry_t *entry =
        (ck_q4k_packed_meta_x8_cache_entry_t *)malloc(sizeof(*entry));
    if (!packed || !entry) {
        free(packed);
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
        return NULL;
    }

    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    /* Match the VNNI pack grain. Dispatch outside the cache lock and
     * recheck before publishing in case a concurrent caller won the race. */
    if (active > 1 && bytes >= (512u << 10) && !ck_threadpool_in_dispatch(pool)) {
        if (groups < (size_t)active) active = (int)groups;
        if ((bytes >> 18) < (size_t)active) active = (int)(bytes >> 18);
        ck_q4_pack_job job = {B, packed, N, K, groups, group_bytes, 8,
                              pack_q4_k_to_packed_meta_x8};
        pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
        ck_threadpool_dispatch_n(pool, active, work_q4_pack, &job);
        pthread_mutex_lock(&ck_q4k_packed_meta_x8_cache_mu);
        for (ck_q4k_packed_meta_x8_cache_entry_t *e = ck_q4k_packed_meta_x8_cache_head; e; e = e->next) {
            if (e->src == B && e->N == N && e->K == K) {
                free(entry);
                free(packed);
                packed = e->packed;
                pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
                return packed;
            }
        }
    } else {
        pack_q4_k_to_packed_meta_x8(B, packed, N, K);
    }
    /* A cache hit is borrowed. Only transfer a new, unpublished pack to
     * this call after the duplicate-publisher check above. */
    if (owned) {
        *owned = packed;
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
        return packed;
    }
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->packed = packed;
    entry->next = ck_q4k_packed_meta_x8_cache_head;
    ck_q4k_packed_meta_x8_cache_head = entry;
    pthread_mutex_unlock(&ck_q4k_packed_meta_x8_cache_mu);
    return packed;
}

static void *ck_get_q4k_packed_meta_x8_cached(const void *B, int N, int K)
{
    return ck_get_q4k_packed_meta_x8(B, N, K, NULL);
}

static void *ck_get_q4k_packed_vnni_x8_cached(const void *B, int N, int K,
                                               ck_threadpool_t *pool, int active,
                                               void **temporary)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_vnni_x8_cache_mu);
    for (ck_q4k_packed_vnni_x8_cache_entry_t *e =
                 ck_q4k_packed_vnni_x8_cache_head; e; e = e->next) {
        if (e->src == B && e->N == N && e->K == K) {
            void *packed = e->packed;
            pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
            return packed;
        }
    }

    const size_t groups = ((size_t)N + 7) / 8;
    const size_t block_bytes = q4_k_packed_vnni_x8_block_size();
    const size_t blocks_per_row = (size_t)(K / QK_K);
    if (!block_bytes || SIZE_MAX / block_bytes / blocks_per_row < groups) {
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
        return NULL;
    }
    const size_t group_bytes = blocks_per_row * block_bytes;
    const size_t bytes = groups * group_bytes;
    void *packed = malloc(bytes);
    ck_q4k_packed_vnni_x8_cache_entry_t *entry = malloc(sizeof(*entry));
    if (!packed || !entry) {
        free(packed);
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
        return NULL;
    }

    /* Avoid starting a worker for less than 256 KiB of output. Never wait
     * for the pool while holding the cache lock. Recheck before publishing. */
    if (pool && active > 1 && bytes >= (512u << 10) && !ck_threadpool_in_dispatch(pool)) {
        if (groups < (size_t)active) active = (int)groups;
        if ((bytes >> 18) < (size_t)active) active = (int)(bytes >> 18);
        ck_q4_pack_job job = {B, packed, N, K, groups, group_bytes, 8,
                              pack_q4_k_to_packed_vnni_x8};
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
        ck_threadpool_dispatch_n(pool, active, work_q4_pack, &job);
        pthread_mutex_lock(&ck_q4k_packed_vnni_x8_cache_mu);
        for (ck_q4k_packed_vnni_x8_cache_entry_t *e =
                 ck_q4k_packed_vnni_x8_cache_head; e; e = e->next) {
            if (e->src == B && e->N == N && e->K == K) {
                free(entry);
                free(packed);
                packed = e->packed;
                pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
                return packed;
            }
        }
    } else {
        pack_q4_k_to_packed_vnni_x8(B, packed, N, K);
    }
    /* Only cache misses may become call-owned. Hits (including prepared
     * weights and concurrent insertions) remain owned by the cache. */
    if (temporary) {
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
        free(entry);
        *temporary = packed;
        return packed;
    }
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->packed = packed;
    entry->resident = 0;
    entry->next = ck_q4k_packed_vnni_x8_cache_head;
    ck_q4k_packed_vnni_x8_cache_head = entry;
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
    return packed;
}

static int ck_prepare_x8_entry(const void *B, int N, int K, int retain)
{
    if (!ck_q4k_packed_vnni_x8_available()) return 0;
    ck_threadpool_t *pool = ck_threadpool_global();
    void *packed = ck_get_q4k_packed_vnni_x8_cached(
            B, N, K, pool, pool ? ck_threadpool_n_threads(pool) : 1, NULL);
    if (packed && retain) {
        /* The compiler already admits these weights under the map budget.
         * Never retain lazy or expert packs just because they share a format. */
        pthread_mutex_lock(&ck_q4k_packed_vnni_x8_cache_mu);
        for (ck_q4k_packed_vnni_x8_cache_entry_t *e = ck_q4k_packed_vnni_x8_cache_head;
             e; e = e->next) {
            if (e->packed == packed && e->src == B && e->N == N && e->K == K) {
                e->resident = 1;
                break;
            }
        }
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
    }
    return packed != NULL;
}

int ck_q4k_prepare_vnni_x8_weight(const void *B, int N, int K)
{
#ifdef CK_Q4_SEGMENTS_V1
    /* A different segment can still materialize x8 lazily. Expert preparation
     * is independent of the dense projection schedule. */
    ck_threadpool_t *pool = ck_threadpool_global();
    if (pool && ck_q4k_packed_vnni_x16_available() &&
        !ck_env_enabled("CK_DISABLE_Q4K_AVX512_X16_PREFILL") &&
        ck_q4_segments_v1(0, N, K, ck_threadpool_n_threads(pool))) return 0;
#endif
    return ck_prepare_x8_entry(B, N, K, ck_env_enabled("CK_PREFILL_RETAIN_Q4_X8"));
}

static const void *ck_find_prepared_q4k_packed_vnni_x8(
        const void *B, int N, int K)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_vnni_x8_cache_mu);
    for (ck_q4k_packed_vnni_x8_cache_entry_t *entry =
             ck_q4k_packed_vnni_x8_cache_head;
         entry; entry = entry->next) {
        if (entry->src == B && entry->N == N && entry->K == K) {
            const void *packed = entry->packed;
            pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
            return packed;
        }
    }
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x8_cache_mu);
    return NULL;
}

int ck_moe_prepare_q4k_gate_up_vnni_x8(
    const void *gate,
    const void *up,
    int intermediate_dim,
    int hidden_dim,
    int n_experts)
{
    if (!gate || !up || intermediate_dim <= 0 || hidden_dim <= 0 ||
        n_experts <= 0 || intermediate_dim > INT_MAX / n_experts ||
        !ck_q4k_packed_vnni_x8_compact_order_available()) {
        return 0;
    }
    const int output_rows = intermediate_dim * n_experts;
    return ck_prepare_x8_entry(gate, output_rows, hidden_dim, 0) +
           ck_prepare_x8_entry(up, output_rows, hidden_dim, 0);
}

int moe_swiglu_expert_forward_q4k_q5k_auto_prepared_workspace(
    const float *hidden,
    const int *indices,
    const float *routing_weights,
    const void *expert_gate,
    const void *expert_up,
    const void *expert_down,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    int n_experts,
    int top_k,
    void *workspace,
    size_t workspace_bytes)
{
    if (rows < 512 || intermediate_dim <= 0 || n_experts <= 0 ||
        intermediate_dim > INT_MAX / n_experts) {
        return moe_swiglu_expert_forward_q4k_q5k_parallel_workspace(
            hidden, indices, routing_weights,
            expert_gate, expert_up, expert_down, output,
            rows, hidden_dim, intermediate_dim, n_experts, top_k,
            workspace, workspace_bytes);
    }

    const int output_rows = intermediate_dim * n_experts;
    const void *gate_packed = ck_find_prepared_q4k_packed_vnni_x8(
        expert_gate, output_rows, hidden_dim);
    const void *up_packed = ck_find_prepared_q4k_packed_vnni_x8(
        expert_up, output_rows, hidden_dim);
    if (!gate_packed || !up_packed) {
        return moe_swiglu_expert_forward_q4k_q5k_bucketed_workspace(
            hidden, indices, routing_weights,
            expert_gate, expert_up, expert_down, output,
            rows, hidden_dim, intermediate_dim, n_experts, top_k,
            workspace, workspace_bytes);
    }
    return moe_swiglu_expert_forward_q4k_q5k_bucketed_prepared_workspace(
        hidden, indices, routing_weights,
        expert_gate, expert_up, expert_down, gate_packed, up_packed, output,
        rows, hidden_dim, intermediate_dim, n_experts, top_k,
        workspace, workspace_bytes);
}

static void *ck_get_q4k_packed_vnni_x16_cached(const void *B, int N, int K)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_vnni_x16_cache_mu);
    for (ck_q4k_packed_vnni_x16_cache_entry_t *e =
                 ck_q4k_packed_vnni_x16_cache_head;
         e; e = e->next) {
        if (e->src == B && e->N == N && e->K == K) {
            void *packed = e->packed;
            pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
            return packed;
        }
    }

    const size_t groups = ((size_t)N + 15) / 16;
    const size_t group_bytes = (size_t)(K / QK_K) * q4_k_packed_vnni_x16_block_size();
    if (!group_bytes || groups > SIZE_MAX / group_bytes) {
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
        return NULL;
    }
    const size_t bytes = groups * group_bytes;
    void *packed = malloc(bytes);
    ck_q4k_packed_vnni_x16_cache_entry_t *entry = malloc(sizeof(*entry));
    if (!packed || !entry) {
        free(packed);
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
        return NULL;
    }
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    /* Avoid starting a worker for less than 256 KiB of output. Never wait
     * for the pool while holding the cache lock. Recheck before publishing. */
    if (pool && active > 1 && bytes >= (512u << 10) && !ck_threadpool_in_dispatch(pool)) {
        if (groups < (size_t)active) active = (int)groups;
        if ((bytes >> 18) < (size_t)active) active = (int)(bytes >> 18);
        ck_q4_pack_job job = {B, packed, N, K, groups, group_bytes, 16,
                              pack_q4_k_to_packed_vnni_x16};
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
        ck_threadpool_dispatch_n(pool, active, work_q4_pack, &job);
        pthread_mutex_lock(&ck_q4k_packed_vnni_x16_cache_mu);
        for (ck_q4k_packed_vnni_x16_cache_entry_t *e =
                 ck_q4k_packed_vnni_x16_cache_head; e; e = e->next) {
            if (e->src == B && e->N == N && e->K == K) {
                free(entry);
                free(packed);
                packed = e->packed;
                pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
                return packed;
            }
        }
    } else {
        pack_q4_k_to_packed_vnni_x16(B, packed, N, K);
    }
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->packed = packed;
    entry->next = ck_q4k_packed_vnni_x16_cache_head;
    ck_q4k_packed_vnni_x16_cache_head = entry;
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
    return packed;
}

/* Return a view into an x16 weight that model initialization already packed.
 * A row-aligned projection subrange can reuse a combined x16 allocation
 * without repacking or changing arithmetic. Do not create a cache entry here:
 * the prepared entry is the capability signal for this dispatch.
 */
static void *ck_find_prepared_q4k_packed_vnni_x16(
        const void *B, int N, int K)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0 || (N % 16) != 0) {
        return NULL;
    }

    const size_t raw_row_bytes =
            (size_t)(K / QK_K) * sizeof(block_q4_K);
    const size_t query_bytes = (size_t)N * raw_row_bytes;
    const uintptr_t query_begin = (uintptr_t)B;
    const uintptr_t query_end = query_begin + query_bytes;
    if (query_end < query_begin) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_vnni_x16_cache_mu);
    for (ck_q4k_packed_vnni_x16_cache_entry_t *e =
                 ck_q4k_packed_vnni_x16_cache_head;
         e; e = e->next) {
        if (e->K != K) continue;

        const uintptr_t entry_begin = (uintptr_t)e->src;
        const size_t entry_bytes = (size_t)e->N * raw_row_bytes;
        const uintptr_t entry_end = entry_begin + entry_bytes;
        if (entry_end < entry_begin || query_begin < entry_begin ||
            query_end > entry_end) {
            continue;
        }

        const size_t byte_offset = (size_t)(query_begin - entry_begin);
        if ((byte_offset % raw_row_bytes) != 0) continue;
        const size_t row_offset = byte_offset / raw_row_bytes;
        if ((row_offset % 16u) != 0) continue;

        const size_t packed_group_bytes =
                (size_t)(K / QK_K) *
                q4_k_packed_vnni_x16_block_size();
        void *packed = (unsigned char *)e->packed +
                (row_offset / 16u) * packed_group_bytes;
        pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
        return packed;
    }
    pthread_mutex_unlock(&ck_q4k_packed_vnni_x16_cache_mu);
    return NULL;
}


static void *ck_get_q4k_packed_meta_x16_cached(const void *B, int N, int K)
{
    if (!B || N <= 0 || K <= 0 || (K % QK_K) != 0) return NULL;

    pthread_mutex_lock(&ck_q4k_packed_meta_x16_cache_mu);
    for (ck_q4k_packed_meta_x16_cache_entry_t *e = ck_q4k_packed_meta_x16_cache_head; e; e = e->next) {
        if (e->src == B && e->N == N && e->K == K) {
            void *packed = e->packed;
            pthread_mutex_unlock(&ck_q4k_packed_meta_x16_cache_mu);
            return packed;
        }
    }

    const size_t groups = (size_t)((N + 15) / 16);
    const size_t blocks = groups * (size_t)(K / QK_K);
    const size_t bytes = blocks * q4_k_packed_meta_x16_block_size();
    void *packed = malloc(bytes);
    ck_q4k_packed_meta_x16_cache_entry_t *entry =
        (ck_q4k_packed_meta_x16_cache_entry_t *)malloc(sizeof(*entry));
    if (!packed || !entry) {
        free(packed);
        free(entry);
        pthread_mutex_unlock(&ck_q4k_packed_meta_x16_cache_mu);
        return NULL;
    }

    pack_q4_k_to_packed_meta_x16(B, packed, N, K);
    entry->src = B;
    entry->N = N;
    entry->K = K;
    entry->packed = packed;
    entry->next = ck_q4k_packed_meta_x16_cache_head;
    ck_q4k_packed_meta_x16_cache_head = entry;
    pthread_mutex_unlock(&ck_q4k_packed_meta_x16_cache_mu);
    return packed;
}

static int ck_should_use_q4k_packed_meta_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q4K_PACKED_META_PREFILL")) return 0;
    if (!ck_env_enabled("CK_ENABLE_Q4K_PACKED_META_PREFILL") &&
        !ck_env_enabled("CK_FORCE_Q4K_PACKED_META_PREFILL") &&
        !ck_speed_profile_qwen3vl_ocr_fast()) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int min_m = ck_env_int_or2("CK_Q4K_PACKED_META_MIN_M", NULL, 32);
    if (M < min_m) return 0;

    if (getenv("CK_FORCE_Q4K_PACKED_META_PREFILL")) return 1;

    /* On the 24-physical-core Xeon Qwen3-VL OCR path, short-prefix wide
     * projections such as M=79,N=24576,K=4096 and N=4096,K=4096 are faster
     * through the canonical output-row Q4_K schedule than the lazy packed-meta
     * N-split cache path. Keep packed-meta available through FORCE/env, but do
     * not select it by default for this wide short-prefix family. */
    if (M < 128 && N >= 4096 && K >= 4096) return 0;

    /* The dispatch matrix benchmark tracks canonical serial, canonical pool,
     * packed M-split, packed N-split, and a llama.cpp shim. Local AVX2 data
     * shows packed N-split is the best measured Q4_K prefill candidate for
     * Qwen-like shapes:
     *   - M=32,N=1024,K=1024:  ~1.36x over canonical
     *   - M=32,N=896,K=4864:   ~1.25x over canonical
     *   - M=128,N=896,K=4864:  ~1.33x over canonical
     *
     * Keep decode on GEMV. This gate is prefill-only because M > 1 and is
     * still shape-gated; use CK_DISABLE_Q4K_PACKED_META_PREFILL=1 to force
     * canonical Q4_K while validating a new CPU. */
    /* Local i7 sweeps show that narrow output projections do not reliably
     * recover the packed-meta scheduling cost:
     *   - N=512,K=1024 regresses/slightly loses at M=128.
     *   - N=896,K=4864 was slower than canonical pool in the dispatch matrix.
     * Keep packed-meta on the wider Qwen3.5 gate/up style shapes that win, and
     * let force/env tuning override this when collecting new hardware data. */
    if (N >= 512 && K >= 1024) return 1;
    if (K <= 2048 && N >= 1024 && N <= 8192) return 1;
    return 0;
}

static int ck_should_use_q4k_packed_meta_x16_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q4K_PACKED_META_X16_PREFILL")) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int min_m = ck_env_int_or2("CK_Q4K_PACKED_META_X16_MIN_M", NULL, 16);
    if (M < min_m) return 0;
    if (ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X16_PREFILL")) return 1;

    /* Default prefill path for wide Q4_K x Q8_K projections.
     *
     * The canonical v8 fallback is intentionally safe, but it implements GEMM
     * as row-split GEMV calls. That is appropriate for decode (M == 1), but it
     * destroys prefill reuse and shows up in Advisor/VTune as a low-AI
     * gemv_q4_k_q8_k_avx2 hotspot. The packed x16 path keeps a small token tile
     * hot across 16 output rows and is the measured win for Nanbeige/Qwen-style
     * prefill shapes on AVX2. Keep CK_DISABLE_Q4K_PACKED_META_X16_PREFILL as
     * the production escape hatch for new CPUs or model-specific regressions. */
    if (N >= 512 && K >= 1024) return 1;
    return 0;
}

static int ck_should_use_q4k_packed_meta_x8_mreuse_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q4K_PACKED_META_X8_MREUSE_PREFILL")) return 0;
    if (!ck_env_enabled("CK_ENABLE_Q4K_PACKED_META_X8_MREUSE_PREFILL") &&
        !ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X8_MREUSE_PREFILL") &&
        !ck_speed_profile_qwen3vl_ocr_fast()) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int min_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8_MREUSE_MIN_M", NULL, 128);
    if (M < min_m) return 0;
    if (ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X8_MREUSE_PREFILL")) return 1;

    /* Measured on Qwen3-VL OCR mixed-prefill shapes:
     *   proj/down M ~= 1028, N=4096, K=4096/11008.
     * The M-reuse path keeps one x8 packed output group hot across a small
     * token tile and avoids the large-shape reread cost of plain N-split. */
    if (N >= 768 && K >= 1024) return 1;
    return 0;
}

static int ck_should_use_q4k_packed_meta_x8_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q4K_PACKED_META_X8_PREFILL")) return 0;
    if (!ck_env_enabled("CK_ENABLE_Q4K_PACKED_META_X8_PREFILL") &&
        !ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X8_PREFILL") &&
        !ck_speed_profile_qwen3vl_ocr_fast()) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int min_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8_MIN_M", NULL, 16);
    if (M < min_m) return 0;
    if (getenv("CK_FORCE_Q4K_PACKED_META_X8_PREFILL")) return 1;
    const int x8_max_m_default = ck_speed_profile_qwen3vl_ocr_fast() ? 2048 : 64;
    const int max_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8_MAX_M", NULL, x8_max_m_default);
    if (max_m > 0 && M > max_m) return 0;

    /* Experimental x8 prefill gate, derived from the dispatch matrix:
     *   small:        M=8,  N=256,  K=256   -> useful microbench, not model-critical
     *   qwen35_qkv:   M=32, N=1024, K=1024  -> x8 wins over packed-N locally
     *   qwen35_down:  M=32, N=896,  K=4864  -> x8 wins over packed-N locally
     *   wide:         M=64, N=1024, K=2560  -> x8 wins over packed-N locally
     *   prefill128:   M=128,N=896,  K=4864  -> x8 loses locally; use canonical pool
     *
     * Keep the gate on measured short/medium Qwen/Nemotron-family prefill shapes and retain
     * CK_DISABLE_Q4K_PACKED_META_X8_PREFILL as the production escape hatch. */
    if (N >= 768 && K >= 1024) return 1;
    return 0;
}

static int ck_should_use_q4k_packed_meta_x8mt_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q4K_PACKED_META_X8MT_PREFILL")) return 0;
    if (!ck_env_enabled("CK_ENABLE_Q4K_PACKED_META_X8MT_PREFILL") &&
        !ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X8MT_PREFILL")) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int min_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8MT_MIN_M", NULL, 16);
    if (M < min_m) return 0;
    if (ck_env_enabled("CK_FORCE_Q4K_PACKED_META_X8MT_PREFILL")) return 1;

    /* Token-tile x output-tile path is still experimental. It is measured via
     * the dispatch matrix and model perf-stat lane before shape promotion. */
    if (N >= 768 && K >= 1024) return 1;
    return 0;
}

static int ck_should_use_q4k_packed_meta_2d_prefill(const ck_threadpool_t *pool,
                                                     int M, int N, int K,
                                                     int tile_m, int tile_n)
{
    if (!ck_env_enabled("CK_ENABLE_Q4K_PACKED_META_2D_PREFILL")) return 0;
    if (!pool || ck_threadpool_n_threads(pool) <= 1) return 0;
    if (M <= 1 || N <= 0 || K <= 0 || (K % QK_K) != 0) return 0;

    const int tm = tile_m > 0 ? tile_m : 16;
    const int tn = tile_n > 0 ? tile_n : 256;
    const int mt = ck_ceil_div_int(M, tm);
    const int nt = ck_ceil_div_int(N, tn);
    const int jobs = mt * nt;
    const int active = ck_select_gemm_active_threads(pool, M, N, K);

    if (jobs < active * 2) return 0;
    if (getenv("CK_FORCE_Q4K_PACKED_META_2D_PREFILL")) return 1;

    /* Experimental path: measure before promotion. The current packed-meta dot
     * loop still computes one output at a time, so 2D scheduling improves job
     * balance but can reread activation tiles. */
    return 0;
}

static int ck_should_use_q6k_q8k_2d_prefill(const ck_threadpool_t *pool,
                                             int M, int N, int K,
                                             int tile_m, int tile_n)
{
    if (ck_env_enabled("CK_DISABLE_Q6K_Q8K_2D_PREFILL")) return 0;
    if (ck_q6k_q8k_2d_prefill_forced()) return 1;
    if (!pool || ck_threadpool_n_threads(pool) <= 1) return 0;
    if (M <= 1 || N <= 0 || K <= 0) return 0;
    if (K % QK_K != 0) return 0;

    const int tm = tile_m > 0 ? tile_m : 16;
    const int tn = tile_n > 0 ? tile_n : 256;
    const int mt = ck_ceil_div_int(M, tm);
    const int nt = ck_ceil_div_int(N, tn);
    const int jobs = mt * nt;
    const int active = ck_select_gemm_active_threads(pool, M, N, K);

    if (jobs < active * 2) return 0;

    const ck_gemm_route_v8 *route = ck_find_gemm_route_v8(
        ck_policy_gemm_nt_q6_k_q8_k_prefill_schedule,
        CK_POLICY_GEMM_NT_Q6_K_Q8_K_PREFILL_SCHEDULE_COUNT,
        M, N, K);
    return route && (route->flags & CK_GEMM_ROUTE_OUTPUT_TILES) != 0;
}

static int ck_should_use_q6k_q8k_m4_prefill(int M, int N, int K)
{
    if (ck_env_enabled("CK_DISABLE_Q6K_Q8K_M4_PREFILL")) return 0;
    if (ck_env_enabled("CK_ENABLE_Q6K_Q8K_M4_PREFILL")) return 1;

    const ck_gemm_route_v8 *route = ck_find_gemm_route_v8(
        ck_policy_gemm_nt_q6_k_q8_k_prefill_schedule,
        CK_POLICY_GEMM_NT_Q6_K_Q8_K_PREFILL_SCHEDULE_COUNT,
        M, N, K);
    return route && (route->flags & CK_GEMM_ROUTE_COMPACT_M4) != 0;
}

static int ck_shape_aware_enabled(const ck_threadpool_t *pool)
{
    const int pool_threads = ck_threadpool_n_threads(pool);
    if (ck_env_enabled("CK_DISABLE_SHAPE_AWARE_THREADPOOL")) return 0;
    if (getenv("CK_GEMM_THREAD_CAP") || getenv("CK_GEMV_THREAD_CAP")) return 1;
    return pool_threads > 16;
}

static int ck_select_gemm_active_threads(const ck_threadpool_t *pool, int M, int N, int K)
{
    const int pool_threads = ck_threadpool_n_threads(pool);
    if (pool_threads <= 1 || M <= 1 || N <= 0 || K <= 0) return 1;
    if (!ck_shape_aware_enabled(pool)) return pool_threads;

    if (getenv("CK_GEMM_THREAD_CAP") || getenv("CK_GEMV_THREAD_CAP")) {
        return ck_min_int(pool_threads,
                          ck_env_int_or2("CK_GEMM_THREAD_CAP", "CK_GEMV_THREAD_CAP", pool_threads));
    }

    if (N >= 4096 || K >= 4096) return ck_min_int(pool_threads, ck_env_int_or2("CK_GEMM_THREAD_CAP", "CK_GEMV_THREAD_CAP", 24));
    if (M >= 512) return ck_min_int(pool_threads, 24);
    return pool_threads;
}

static int ck_select_q4k_vnni_active_threads(
        const ck_threadpool_t *pool, int M, int N, int K)
{
    const int base = ck_select_gemm_active_threads(pool, M, N, K);
    const int capacity = ck_threadpool_capacity(pool);
    if (capacity <= base || M < 512 || N < 4096 || K < 4096) {
        return base;
    }

    /* The pool capacity already represents the bounded SMT extension selected
     * at initialization. Ordinary kernels continue to see the physical-core
     * default through ck_threadpool_n_threads(). */
    return capacity;
}

static const ck_gemm_route_v8 *ck_q4k_avx512_x16_prefill_route(
        int M, int N, int K)
{
    /*
     * Keep the AVX-512 provider sweep-only until a real generated graph shows
     * a stable end-to-end win. The isolated and live batched GEMMs win, but a
     * complete hybrid graph can have a different numerical trajectory.
     */
    if (!ck_env_enabled("CK_ENABLE_Q4K_AVX512_X16_EXPERIMENTAL") &&
        !ck_env_enabled("CK_V8_FORCE_BATCHED_PREFILL")) {
        return NULL;
    }
    if (ck_env_enabled("CK_DISABLE_Q4K_AVX512_X16_PREFILL")) return NULL;
    if (!ck_q4k_packed_vnni_x16_available()) return NULL;
    return ck_find_gemm_route_v8(
        ck_policy_gemm_nt_q4_k_q8_k_avx512_vnni_x16_prefill,
        CK_POLICY_GEMM_NT_Q4_K_Q8_K_AVX512_VNNI_X16_PREFILL_COUNT,
        M, N, K);
}

int ck_q4k_prepare_vnni_x16_weight(const void *B, int N, int K)
{
    /*
     * Reuse production eligibility so initialization cannot create a second,
     * subtly different provider-selection policy.
     */
    if (!ck_q4k_avx512_x16_prefill_route(16, N, K)) return 0;
    return ck_get_q4k_packed_vnni_x16_cached(B, N, K) != NULL;
}

static int ck_select_q4k_avx512_x16_threads(
        const ck_threadpool_t *pool, int M, int N, int K,
        const ck_gemm_route_v8 *route)
{
    int active = ck_select_gemm_active_threads(pool, M, N, K);
    if (route && route->max_threads > 0 && active > route->max_threads) {
        active = route->max_threads;
    }
    return active;
}

static int ck_should_run_gemm_serial(const ck_threadpool_t *pool, int M, int N, int K)
{
    if (!ck_shape_aware_enabled(pool)) return 0;
    const int threshold = ck_env_int_or2("CK_GEMM_SMALL_SERIAL_THRESHOLD", NULL, 16);
    return M < threshold && N < 512 && K < 512;
}

/* ============================================================================
 * Work Functions (called on each thread)
 *
 * Each computes rows [r0, r1) of the output by calling the serial GEMM
 * on a sub-range of A and C.
 * ============================================================================ */

static void work_gemm_nt_q5_0_q8_0(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    gemm_nt_q5_0_q8_0(
        (const char *)a->A + (size_t)r0 * a->A_row_bytes,
        a->B,
        a->bias,
        a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K
    );
}

#if defined(__AVX2__)
static void work_gemm_nt_q5_0_q8_0_m4n2_range(int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || end > a->M) return;

    gemm_nt_q5_0_q8_0_m4n2(
        (const char *)a->A + (size_t)begin * a->A_row_bytes,
        a->B, a->bias, a->C + (size_t)begin * a->N,
        end - begin, a->N, a->K);
}

static void work_gemm_nt_q5_0_q8_0_m4n2_output_tiles(
        int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || a->tile_n <= 0) return;

    const size_t weight_row_bytes =
        (size_t)(a->K / QK5_0) * sizeof(block_q5_0);
    for (int job = begin; job < end; ++job) {
        const int n0 = job * a->tile_n;
        if (n0 >= a->N) break;
        const int n1 = ck_min_int(n0 + a->tile_n, a->N);
        gemm_nt_q5_0_q8_0_m4n2_tile(
            a->A,
            (const char *)a->B + (size_t)n0 * weight_row_bytes,
            a->bias ? a->bias + n0 : NULL,
            a->C + n0,
            a->M, n1 - n0, a->K, a->N);
    }
}

static void work_gemm_nt_q5_0_q8_0_m4n2_tiles(
        int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int column_tiles = 1 + (a->N - 1) / a->tile_n;
    const size_t weight_row_bytes =
        (size_t)(a->K / QK5_0) * sizeof(block_q5_0);
    for (int job = begin; job < end; ++job) {
        const int m0 = (job / column_tiles) * a->tile_m;
        const int n0 = (job % column_tiles) * a->tile_n;
        gemm_nt_q5_0_q8_0_m4n2_tile(
            (const char *)a->A + (size_t)m0 * a->A_row_bytes,
            (const char *)a->B + (size_t)n0 * weight_row_bytes,
            a->bias ? a->bias + n0 : NULL,
            a->C + (size_t)m0 * a->N + n0,
            ck_min_int(a->M - m0, a->tile_m),
            ck_min_int(a->N - n0, a->tile_n), a->K, a->N);
    }
}
#endif

static void work_gemm_nt_q8_0_q8_0(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    gemm_nt_q8_0_q8_0(
        (const char *)a->A + (size_t)r0 * a->A_row_bytes,
        a->B,
        a->bias,
        a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K
    );
}

static void work_gemm_nt_q8_0_q8_0_m2n4(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    gemm_nt_q8_0_q8_0_m2n4(
        (const char *)a->A + (size_t)r0 * a->A_row_bytes,
        a->B,
        a->bias,
        a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K
    );
}

static void work_gemm_nt_q8_0_q8_0_range(int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || end > a->M) return;

    gemm_nt_q8_0_q8_0(
        (const char *)a->A + (size_t)begin * a->A_row_bytes,
        a->B,
        a->bias,
        a->C + (size_t)begin * a->N,
        end - begin, a->N, a->K
    );
}

static void work_gemm_nt_q8_0_q8_0_m2n4_range(int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || end > a->M) return;

    gemm_nt_q8_0_q8_0_m2n4(
        (const char *)a->A + (size_t)begin * a->A_row_bytes,
        a->B,
        a->bias,
        a->C + (size_t)begin * a->N,
        end - begin, a->N, a->K
    );
}

static void work_gemm_nt_q8_0_q8_0_m2n4_output_tiles(
        int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || a->tile_n <= 0) return;

    const size_t weight_row_bytes =
        (size_t)(a->K / QK8_0) * sizeof(block_q8_0);
    for (int job = begin; job < end; ++job) {
        const int n0 = job * a->tile_n;
        if (n0 >= a->N) break;
        const int n1 = ck_min_int(n0 + a->tile_n, a->N);
        gemm_nt_q8_0_q8_0_m2n4_tile(
            a->A,
            (const char *)a->B + (size_t)n0 * weight_row_bytes,
            a->bias ? a->bias + n0 : NULL,
            a->C + n0,
            a->M, n1 - n0, a->K, a->N);
    }
}

#ifdef CK_Q8_COLUMNS_V1
extern int ck_q8_try_m4n8(const block_q8_0 *, const block_q8_0 *, const float *,
                          float *, int, int);
#endif

static inline void work_gemm_nt_q8_0_q8_0_contract_rows(
        const gemm_args_t *a, int begin, int end)
{
    int m = begin;
    if (a->K > 0 && a->K <= 8192 && a->K % 32 == 0) {
#ifdef CK_Q8_TILE_4X4
        if (a->tile_m == 4) {
            extern void ck_q80_contract_four_rows(const float *, const void *,
                                                   const float *, float *, int, int);
            for (; m + 3 < end; m += 4)
                ck_q80_contract_four_rows((const float *)a->A + (size_t)m*a->K,
                    a->B, a->bias, a->C + (size_t)m*a->N, a->N, a->K);
        }
#elif defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__FMA__) && !defined(__AVXVNNIINT8__)
        /* Strict parity exits before worker selection. Quantize four rows
         * into less stack space than the existing two-row contract uses. */
#ifdef CK_Q8_PLAN_V1
        const int wide = ck_q8_wide_v1(a->M, a->N, a->K,
                                       ck_threadpool_n_threads(ck_threadpool_global()));
#else
        const int wide = 1;
#endif
#ifdef CK_Q8_COLUMNS_V1
        const int octets = ck_q8_octets_v1(a->M, a->N, a->K,
                                            ck_threadpool_n_threads(ck_threadpool_global()));
#endif
        for (; wide && m + 3 < end; m += 4) {
            block_q8_0 panel[4 * (8192 / QK8_0)];
            for (int r = 0; r < 4; ++r)
                quantize_row_q8_0((const float *)a->A + (size_t)(m + r) * a->K,
                                  panel + r * (a->K / QK8_0), a->K);
#ifdef CK_Q8_COLUMNS_V1
            if (octets && ck_q8_try_m4n8(panel, a->B, a->bias,
                    a->C + (size_t)m * a->N, a->N, a->K)) continue;
#endif
            gemm_nt_q8_0_q8_0_m2n4_tile(panel, a->B, a->bias,
                    a->C + (size_t)m * a->N, 4, a->N, a->K, a->N);
        }
#endif
        for (; m + 1 < end; m += 2) {
            gemm_nt_q8_0_q8_0_contract_m2(
                (const float *)a->A + (size_t)m * a->K, a->B, a->bias,
                a->C + (size_t)m * a->N, 2, a->N, a->K);
        }
    }
    for (; m < end; ++m) {
        float *output = a->C + (size_t)m * (size_t)a->N;
        gemv_q8_0_q8_0_contract(
            output, a->B,
            (const float *)a->A + (size_t)m * (size_t)a->K,
            a->N, a->K);
        if (a->bias) {
            for (int n = 0; n < a->N; ++n) output[n] += a->bias[n];
        }
    }
}

static void work_gemm_nt_q8_0_q8_0_contract(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int dr = (a->M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = ck_min_int(r0 + dr, a->M);
    if (r0 >= a->M) return;

    work_gemm_nt_q8_0_q8_0_contract_rows(a, r0, r1);
}

static void work_gemm_nt_q8_0_q8_0_contract_range(
        int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end || end > a->M) return;
    work_gemm_nt_q8_0_q8_0_contract_rows(a, begin, end);
}

static void work_gemm_nt_q4_k_q8_k(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    /* Do not call gemm_nt_q4_k_q8_k() here: that raw implementation can
     * start its own internal output-row threadpool for large Q4_K shapes.
     * This worker already runs inside the v8 prefill pool, so nesting the
     * same pool can corrupt scheduling and parity. Use the one-token GEMV
     * primitive directly for each assigned token row. */
    for (int m = r0; m < r1; ++m) {
        const void *x_row = (const char *)a->A + (size_t)m * a->A_row_bytes;
        float *c_row = a->C + (size_t)m * (size_t)a->N;
        gemv_q4_k_q8_k(c_row, a->B, x_row, a->N, a->K);
        if (a->bias) {
            for (int n = 0; n < a->N; ++n) {
                c_row[n] += a->bias[n];
            }
        }
    }
}

static void work_gemm_nt_q4_k_q8_k_pairwise_split_min(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int dr = (a->M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    if ((a->N % 16) == 0) {
        gemm_nt_q4_k_packed_meta_x16_q8_k_llama_order(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B,
            a->bias,
            a->C + (size_t)r0 * (size_t)a->N,
            r1 - r0, a->N, a->K
        );
    } else {
        gemm_nt_q4_k_packed_meta_x8_q8_k_superblock_order(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B,
            a->bias,
            a->C + (size_t)r0 * (size_t)a->N,
            r1 - r0, a->N, a->K
        );
    }
}

static void work_gemv_q4_k_q8_k_repacked(int ith, int nth, void *args)
{
    const q4k_repacked_gemv_args_t *a = (const q4k_repacked_gemv_args_t *)args;
    const int groups = (a->N + 7) / 8;
    const int dg = (groups + nth - 1) / nth;
    const int g0 = dg * ith;
    const int g1 = ck_min_int(g0 + dg, groups);
    if (g0 >= groups) return;

    const int n0 = g0 * 8;
    const int n1 = ck_min_int(g1 * 8, a->N);
    const size_t packed_group_bytes =
            (size_t)(a->K / QK_K) * q4_k_packed_meta_x8_block_size();
    gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order(
        a->A,
        (const char *)a->B_packed_x8 + (size_t)g0 * packed_group_bytes,
        a->bias ? a->bias + n0 : NULL,
        a->C + n0,
        1, n1 - n0, a->K
    );
}

static void work_gemv_q4_k_q8_k_repacked_m2(int ith, int nth, void *args)
{
    const q4k_repacked_gemv_args_t *a = (const q4k_repacked_gemv_args_t *)args;
    const int groups = (a->N + 7) / 8;
    const int dg = (groups + nth - 1) / nth;
    const int g0 = dg * ith;
    const int g1 = ck_min_int(g0 + dg, groups);
    if (g0 >= groups) return;

    const int n0 = g0 * 8;
    const int n1 = ck_min_int(g1 * 8, a->N);
    const size_t packed_group_bytes =
            (size_t)(a->K / QK_K) * q4_k_packed_meta_x8_block_size();
    gemm_nt_q4_k_packed_meta_x8_q8_k_gemv_order_m2_strided(
        a->A,
        (const char *)a->B_packed_x8 + (size_t)g0 * packed_group_bytes,
        a->bias ? a->bias + n0 : NULL,
        a->C + n0, 2, n1 - n0, a->K, a->N);
}

static void work_gemv_q4_k_q8_k_repacked_x16(int ith, int nth, void *args)
{
    const q4k_repacked_gemv_args_t *a =
            (const q4k_repacked_gemv_args_t *)args;
    const int groups = (a->N + 15) / 16;
    const int dg = (groups + nth - 1) / nth;
    const int g0 = dg * ith;
    const int g1 = ck_min_int(g0 + dg, groups);
    if (g0 >= groups) return;

    const int n0 = g0 * 16;
    const int n1 = ck_min_int(g1 * 16, a->N);
    const size_t packed_group_bytes =
            (size_t)(a->K / QK_K) *
            q4_k_packed_vnni_x16_block_size();
    for (int row = 0; row < a->M; ++row) {
        gemm_nt_q4_k_packed_vnni_x16_q8_k_gemv_order(
                (const char *)a->A + (size_t)row * a->A_row_bytes,
                (const char *)a->B_packed_x8 +
                        (size_t)g0 * packed_group_bytes,
                a->bias ? a->bias + n0 : NULL,
                a->C + (size_t)row * (size_t)a->N + n0,
                1,
                n1 - n0,
                a->K);
    }
}

static void run_gemv_q4_k_q8_k_repacked_parallel(
        ck_threadpool_t *pool,
        const void *A, const void *B_packed_x8, const float *bias, float *C,
        int N, int K, int thread_cap)
{
    q4k_repacked_gemv_args_t args = {
        .A = A,
        .B_packed_x8 = B_packed_x8,
        .bias = bias,
        .C = C,
        .M = 1,
        .N = N,
        .K = K,
        .A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K),
    };
    const int groups = (N + 7) / 8;
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (thread_cap > 0 && active > thread_cap) active = thread_cap;
    if (active > groups) active = groups;
    if (active <= 1 || !pool) {
        work_gemv_q4_k_q8_k_repacked(0, 1, &args);
        return;
    }
    ck_threadpool_dispatch_n(
            pool, active, work_gemv_q4_k_q8_k_repacked, &args);
}

static void run_gemv_q4_k_q8_k_repacked_x16_parallel(
        ck_threadpool_t *pool,
        const void *A, const void *B_packed_x16,
        const float *bias, float *C,
        int M, int N, int K, int thread_cap)
{
    q4k_repacked_gemv_args_t args = {
        .A = A,
        .B_packed_x8 = B_packed_x16,
        .bias = bias,
        .C = C,
        .M = M,
        .N = N,
        .K = K,
        .A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K),
    };
    const int groups = (N + 15) / 16;
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (thread_cap > 0 && active > thread_cap) active = thread_cap;
    if (active > groups) active = groups;
    if (active <= 1 || !pool) {
        work_gemv_q4_k_q8_k_repacked_x16(0, 1, &args);
        return;
    }
    ck_threadpool_dispatch_n(
            pool, active, work_gemv_q4_k_q8_k_repacked_x16, &args);
}

static void work_gemm_nt_q6_k_q8_k(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    if (a->use_q6_tiled_parity) {
#ifdef CK_Q6_SLAB_M4
        if (a->use_q6_slab_m4) {
            ck_q6_slab_m4_tile(a->A, a->B, a->bias, a->C,
                               a->M, a->N, a->K, r0, r1, 0, a->N);
            return;
        }
#endif
        gemm_nt_q6_k_q8_k_tiled_parity(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B, a->bias, a->C + (size_t)r0 * a->N,
            r1 - r0, a->N, a->K);
    } else if (a->use_q6_prepared) {
        gemm_nt_q6_k_q8_k_prepared(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B,
            a->bias,
            a->C + (size_t)r0 * a->N,
            r1 - r0, a->N, a->K
        );
    } else if (ck_env_enabled("CK_ENABLE_Q6K_Q8K_TILED_PREFILL")) {
        gemm_nt_q6_k_q8_k_tiled(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B,
            a->bias,
            a->C + (size_t)r0 * a->N,
            r1 - r0, a->N, a->K
        );
    } else {
        gemm_nt_q6_k_q8_k(
            (const char *)a->A + (size_t)r0 * a->A_row_bytes,
            a->B,
            a->bias,
            a->C + (size_t)r0 * a->N,
            r1 - r0, a->N, a->K
        );
    }
}

static inline void work_gemm_nt_q6_k_q8_k_2d_job(
        const gemm_args_t *a, int job, int mt, int tile_m, int tile_n)
{
    const int jm = job % mt;
    const int jn = job / mt;
    const int m0 = jm * tile_m;
    const int m1 = ck_min_int(m0 + tile_m, a->M);
    const int n0 = jn * tile_n;
    const int n1 = ck_min_int(n0 + tile_n, a->N);
    if (a->use_q6_tiled_parity) {
#ifdef CK_Q6_SLAB_M4
        if (a->use_q6_slab_m4) {
            ck_q6_slab_m4_tile(a->A, a->B, a->bias, a->C,
                               a->M, a->N, a->K, m0, m1, n0, n1);
            return;
        }
#endif
        gemm_nt_q6_k_q8_k_tiled_parity_tile(a->A, a->B, a->bias, a->C,
                                             a->M, a->N, a->K, m0, m1, n0, n1);
    } else if (a->use_q6_prepared) {
        gemm_nt_q6_k_q8_k_prepared_tile(
            a->A, a->B, a->bias, a->C,
            a->M, a->N, a->K, m0, m1, n0, n1);
    } else if (a->use_q6_m4) {
        gemm_nt_q6_k_q8_k_m4_tile(a->A, a->B, a->bias, a->C,
                                  a->M, a->N, a->K, m0, m1, n0, n1);
    } else {
        gemm_nt_q6_k_q8_k_tile(a->A, a->B, a->bias, a->C,
                               a->M, a->N, a->K, m0, m1, n0, n1);
    }
}

static void work_gemm_nt_q6_k_q8_k_2d(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || ith < 0 || nth <= 0 || ith >= nth) return;

    const int tile_m = a->tile_m > 0 ? a->tile_m : 16;
    const int tile_n = a->tile_n > 0 ? a->tile_n : 256;
    const int mt = ck_ceil_div_int(a->M, tile_m);
    const int total = mt * ck_ceil_div_int(a->N, tile_n);
    for (int job = ith; job < total; job += nth) {
        work_gemm_nt_q6_k_q8_k_2d_job(a, job, mt, tile_m, tile_n);
    }
}

static void work_gemm_nt_q6_k_q8_k_2d_range(int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end) return;
    const int tile_m = a->tile_m > 0 ? a->tile_m : 16;
    const int tile_n = a->tile_n > 0 ? a->tile_n : 256;
    const int mt = ck_ceil_div_int(a->M, tile_m);
    for (int job = begin; job < end; ++job) {
        work_gemm_nt_q6_k_q8_k_2d_job(a, job, mt, tile_m, tile_n);
    }
}

static void work_gemm_nt_q4_k_packed_meta_q8_k_2d(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || ith < 0 || nth <= 0 || ith >= nth) return;

    const int tile_m = a->tile_m > 0 ? a->tile_m : 16;
    const int tile_n = a->tile_n > 0 ? a->tile_n : 256;
    const int mt = ck_ceil_div_int(a->M, tile_m);
    const int nt = ck_ceil_div_int(a->N, tile_n);
    const int total = mt * nt;

    for (int job = ith; job < total; job += nth) {
        const int jm = job % mt;
        const int jn = job / mt;
        const int m0 = jm * tile_m;
        const int m1 = ck_min_int(m0 + tile_m, a->M);
        const int n0 = jn * tile_n;
        const int n1 = ck_min_int(n0 + tile_n, a->N);
        gemm_nt_q4_k_packed_meta_q8_k_tile(a->A, a->B, a->bias, a->C,
                                           a->M, a->N, a->K, m0, m1, n0, n1);
    }
}

static void work_gemm_nt_q5_1_q8_1(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    gemm_nt_q5_1_q8_1_m4(
        (const float *)((const char *)a->A + (size_t)r0 * a->A_row_bytes),
        a->B,
        a->bias,
        a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K
    );
}

static void work_gemm_nt_q5_1_q8_1_reuse_range(int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end) return;
    const int group_rows = a->tile_m == 8 ? 8 : 4;

    for (int job = begin; job < end; ++job) {
        const int r0 = job * group_rows;
        if (r0 >= a->M) break;
        const int rows = ck_min_int(group_rows, a->M - r0);
        const float *input = (const float *)((const char *)a->A +
                                              (size_t)r0 * a->A_row_bytes);
        float *output = a->C + (size_t)r0 * a->N;
        if (group_rows == 8) {
            gemm_nt_q5_1_q8_1_m8(
                input, a->B, a->bias, output, rows, a->N, a->K);
        } else {
            gemm_nt_q5_1_q8_1_m4(
                input, a->B, a->bias, output, rows, a->N, a->K);
        }
    }
}

static void work_geglu_exact_rows(int ith, int nth, void *args)
{
    const geglu_args_t *a = (const geglu_args_t *)args;
    const int rows = ck_ceil_div_int(a->tokens, nth);
    const int begin = rows * ith;
    const int end = ck_min_int(begin + rows, a->tokens);
    if (begin >= end) return;

    geglu_forward_exact(
        a->input + (size_t)begin * (size_t)(2 * a->dim),
        a->output + (size_t)begin * (size_t)a->dim,
        end - begin, a->dim);
}

static void work_geglu_exact_range(int begin, int end, void *args)
{
    const geglu_args_t *a = (const geglu_args_t *)args;
    if (!a || begin < 0 || begin >= end || end > a->tokens) return;

    geglu_forward_exact(
        a->input + (size_t)begin * (size_t)(2 * a->dim),
        a->output + (size_t)begin * (size_t)a->dim,
        end - begin, a->dim);
}

extern void rope_forward_qk_split_llama_token_range_f32(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base,
    int token_begin, int token_end);

static void work_rope_split_llama_token_range(int begin, int end, void *userdata)
{
    const rope_split_direct_args_t *a = (const rope_split_direct_args_t *)userdata;
    rope_forward_qk_split_llama_token_range_f32(
        a->q, a->k, a->freq_factors, a->use_freq_factors,
        a->num_heads, a->num_kv_heads, a->num_tokens,
        a->head_dim, a->aligned_head_dim, a->pos_offset,
        a->rotary_dim, a->freq_base, begin, end);
}

static void work_rope_split_direct_token_range(
    int begin, int end, void *userdata)
{
    const rope_split_direct_args_t *args =
        (const rope_split_direct_args_t *)userdata;
    rope_forward_qk_split_direct_token_range_f32(
        args->q, args->k, args->freq_factors, args->use_freq_factors,
        args->num_heads, args->num_kv_heads, args->num_tokens,
        args->head_dim, args->aligned_head_dim, args->pos_offset,
        args->rotary_dim, args->freq_base, begin, end);
}

extern void gemm_nt_q5_k_slab(const float *, const void *, const float *, float *, int, int, int);

static void work_gemm_nt_q5_k(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    int dr = (a->M + nth - 1) / nth;
    int r0 = dr * ith;
    int r1 = (r0 + dr < a->M) ? (r0 + dr) : a->M;
    if (r0 >= a->M) return;

    (a->use_q5_slab ? gemm_nt_q5_k_slab : gemm_nt_q5_k)(
        (const float *)((const char *)a->A + (size_t)r0 * a->A_row_bytes),
        a->B,
        a->bias,
        a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K
    );
}

static void work_gemm_nt_q5_k_prepared(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int dr = (a->M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = ck_min_int(r0 + dr, a->M);
    if (r0 >= r1) return;
    gemm_nt_q5_k_prepared(
        (const float *)((const char *)a->A + (size_t)r0 * a->A_row_bytes),
        a->B, a->bias, a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K);
}

static void work_gemm_nt_q5_k_prepared_m4(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int dr = (a->M + nth - 1) / nth;
    const int r0 = dr * ith;
    const int r1 = ck_min_int(r0 + dr, a->M);
    if (r0 >= r1) return;
    gemm_nt_q5_k_prepared_m4(
        (const float *)((const char *)a->A + (size_t)r0 * a->A_row_bytes),
        a->B, a->bias, a->C + (size_t)r0 * a->N,
        r1 - r0, a->N, a->K);
}

static void work_gemm_nt_q5_k_prepared_nrange(
    int begin, int end, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    if (!a || begin < 0 || begin >= end) return;
    const int tile_n = a->tile_n > 0 ? a->tile_n : 64;
    for (int job = begin; job < end; ++job) {
        const int n0 = job * tile_n;
        const int n1 = ck_min_int(n0 + tile_n, a->N);
        if (n0 >= n1) break;
        gemm_nt_q5_k_prepared_q8_m4_nrange(
            a->A, a->B, a->bias, a->C,
            a->M, a->N, a->K, n0, n1);
    }
}

static void work_gemm_nt_f32_llama_production(int ith, int nth, void *args)
{
    const gemm_args_t *a = (const gemm_args_t *)args;
    const int total = a->M * a->N;
    const int chunk = (total + nth - 1) / nth;
    const int begin = chunk * ith;
    const int end = ck_min_int(begin + chunk, total);
    if (begin >= end) return;
    gemm_nt_f32_llama_production_output_range(
        (const float *)a->A, (const float *)a->B, a->bias, a->C,
        a->M, a->N, a->K, begin, end);
}

#define CK_F32_GEMM_PROFILE_CAPACITY 128

typedef struct {
    int M;
    int N;
    int K;
    int active_threads;
    int parallel;
    uint64_t calls;
    uint64_t elapsed_ns;
} ck_f32_gemm_profile_entry_t;

static pthread_mutex_t ck_f32_gemm_profile_mutex = PTHREAD_MUTEX_INITIALIZER;
static ck_f32_gemm_profile_entry_t
    ck_f32_gemm_profile_entries[CK_F32_GEMM_PROFILE_CAPACITY];
static size_t ck_f32_gemm_profile_entry_count;
static uint64_t ck_f32_gemm_profile_dropped_calls;
static atomic_int ck_f32_gemm_profile_enabled;

static uint64_t ck_f32_gemm_profile_now_ns(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

void ck_f32_gemm_profile_reset(void)
{
    pthread_mutex_lock(&ck_f32_gemm_profile_mutex);
    memset(ck_f32_gemm_profile_entries, 0, sizeof(ck_f32_gemm_profile_entries));
    ck_f32_gemm_profile_entry_count = 0;
    ck_f32_gemm_profile_dropped_calls = 0;
    atomic_store_explicit(&ck_f32_gemm_profile_enabled, 1, memory_order_release);
    pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
}

size_t ck_f32_gemm_profile_count(void)
{
    size_t count;
    pthread_mutex_lock(&ck_f32_gemm_profile_mutex);
    count = ck_f32_gemm_profile_entry_count;
    pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
    return count;
}

uint64_t ck_f32_gemm_profile_overflow_calls(void)
{
    uint64_t calls;
    pthread_mutex_lock(&ck_f32_gemm_profile_mutex);
    calls = ck_f32_gemm_profile_dropped_calls;
    pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
    return calls;
}

int ck_f32_gemm_profile_get(
    size_t index, int *M, int *N, int *K, int *active_threads,
    int *parallel, uint64_t *calls, uint64_t *elapsed_ns)
{
    ck_f32_gemm_profile_entry_t entry;
    if (!M || !N || !K || !active_threads || !parallel || !calls || !elapsed_ns) {
        return -1;
    }
    pthread_mutex_lock(&ck_f32_gemm_profile_mutex);
    if (index >= ck_f32_gemm_profile_entry_count) {
        pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
        return -2;
    }
    entry = ck_f32_gemm_profile_entries[index];
    pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
    *M = entry.M;
    *N = entry.N;
    *K = entry.K;
    *active_threads = entry.active_threads;
    *parallel = entry.parallel;
    *calls = entry.calls;
    *elapsed_ns = entry.elapsed_ns;
    return 0;
}

static void ck_f32_gemm_profile_record(
    int M, int N, int K, int active_threads, int parallel, uint64_t elapsed_ns)
{
    if (!atomic_load_explicit(&ck_f32_gemm_profile_enabled, memory_order_acquire)) return;
    pthread_mutex_lock(&ck_f32_gemm_profile_mutex);
    for (size_t index = 0; index < ck_f32_gemm_profile_entry_count; ++index) {
        ck_f32_gemm_profile_entry_t *entry = &ck_f32_gemm_profile_entries[index];
        if (entry->M == M && entry->N == N && entry->K == K &&
            entry->active_threads == active_threads && entry->parallel == parallel) {
            entry->calls++;
            entry->elapsed_ns += elapsed_ns;
            pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
            return;
        }
    }
    if (ck_f32_gemm_profile_entry_count < CK_F32_GEMM_PROFILE_CAPACITY) {
        ck_f32_gemm_profile_entry_t *entry =
            &ck_f32_gemm_profile_entries[ck_f32_gemm_profile_entry_count++];
        entry->M = M;
        entry->N = N;
        entry->K = K;
        entry->active_threads = active_threads;
        entry->parallel = parallel;
        entry->calls = 1;
        entry->elapsed_ns = elapsed_ns;
    } else {
        ck_f32_gemm_profile_dropped_calls++;
    }
    pthread_mutex_unlock(&ck_f32_gemm_profile_mutex);
}

/* ============================================================================
 * Parallel Dispatch Wrappers
 *
 * Same signature as serial GEMM functions. Pack args, dispatch to pool.
 * Small workloads or a single thread call the serial provider directly.
 * ============================================================================ */

void gemm_nt_q5_0_q8_0_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const block_q8_0 *prepared = ck_find_prepared_q5_0_q8_0(B, N, K);
    if (prepared) {
        gemm_nt_q8_0_q8_0_parallel_dispatch(A, prepared, bias, C, M, N, K);
        return;
    }
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        gemm_nt_q5_0_q8_0(A, B, bias, C, M, N, K);
        return;
    }

    /* A is Q8_0: row_bytes = (K / QK8_0) * sizeof(block_q8_0) */
    size_t A_row_bytes = (size_t)(K / QK8_0) * sizeof(block_q8_0);

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes,
        .tile_n = 32,
    };
    const int active = ck_select_gemm_active_threads(pool, M, N, K);
#if defined(__AVX2__)
    if (ck_gemm_dynamic_schedule_enabled()) {
        if (M < 256) {
            const int jobs = ck_ceil_div_int(N, args.tile_n);
            ck_threadpool_parallel_for_n(
                pool, active, 0, jobs, 1,
                work_gemm_nt_q5_0_q8_0_m4n2_output_tiles, &args);
            return;
        }
        if (N >= 4096 && K >= 4096 && ck_env_enabled("CK_FORCE_Q5_0_2D_PREFILL")) {
            /* Reuse a bounded panel of raw weights across token tiles.
             * Align both axes to complete microkernel groups. */
            args.tile_m = 32;
            args.tile_n = 64;
            const int row_tiles = 1 + (M - 1) / args.tile_m;
            const int column_tiles = 1 + (N - 1) / args.tile_n;
            if (row_tiles <= INT_MAX / column_tiles) {
                ck_threadpool_parallel_for_n(
                    pool, active, 0, row_tiles * column_tiles, 1,
                    work_gemm_nt_q5_0_q8_0_m4n2_tiles, &args);
                return;
            }
        }
        ck_threadpool_parallel_for_n(
            pool, active, 0, M, 4,
            work_gemm_nt_q5_0_q8_0_m4n2_range, &args);
        return;
    }
#endif
    ck_threadpool_dispatch_n(pool, active, work_gemm_nt_q5_0_q8_0, &args);
}

void gemm_nt_f32_llama_production_parallel_dispatch(
    const float *A, const float *B, const float *bias, float *C,
    int M, int N, int K)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int total = M > 0 && N > 0 ? M * N : 0;
    const size_t decode_work = M == 1 && N > 0 && K > 0
        ? (size_t)N * (size_t)K : 0;
    const int serial = !pool || ck_threadpool_n_threads(pool) <= 1 || total < 96 ||
        (M == 1 && decode_work < 512u * 1024u);
    const uint64_t profile_started = atomic_load_explicit(
        &ck_f32_gemm_profile_enabled, memory_order_acquire)
        ? ck_f32_gemm_profile_now_ns() : 0;
    if (serial) {
        gemm_nt_f32_llama_production(A, B, bias, C, M, N, K);
        if (profile_started) {
            ck_f32_gemm_profile_record(
                M, N, K, 1, 0, ck_f32_gemm_profile_now_ns() - profile_started);
        }
        return;
    }

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
    };
    int active = ck_threadpool_n_threads(pool);
    if (active > total) active = total;
    ck_threadpool_dispatch_n(
        pool, active, work_gemm_nt_f32_llama_production, &args);
    if (profile_started) {
        ck_f32_gemm_profile_record(
            M, N, K, active, 1, ck_f32_gemm_profile_now_ns() - profile_started);
    }
}

void gemm_nt_q8_0_q8_0_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        gemm_nt_q8_0_q8_0(A, B, bias, C, M, N, K);
        return;
    }

    /* A is Q8_0: row_bytes = (K / QK8_0) * sizeof(block_q8_0) */
    size_t A_row_bytes = (size_t)(K / QK8_0) * sizeof(block_q8_0);

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes,
        .tile_n = 32,
    };
    const int active = ck_select_gemm_active_threads(pool, M, N, K);
#if defined(__AVX2__)
    const int use_m2n4 = M >= 2;
#else
    const int use_m2n4 = 0;
#endif
    if (ck_gemm_dynamic_schedule_enabled()) {
        if (use_m2n4 && M < 256) {
            const int jobs = ck_ceil_div_int(N, args.tile_n);
            ck_threadpool_parallel_for_n(
                pool, active, 0, jobs, 1,
                work_gemm_nt_q8_0_q8_0_m2n4_output_tiles, &args);
        } else if (use_m2n4 && M >= 256) {
            ck_threadpool_parallel_for_n(
                pool, active, 0, M, 2,
                work_gemm_nt_q8_0_q8_0_m2n4_range, &args);
        } else {
            ck_threadpool_parallel_for_n(
                pool, active, 0, M, 1,
                work_gemm_nt_q8_0_q8_0_range, &args);
        }
    } else {
        ck_threadpool_dispatch_n(
            pool, active,
            (use_m2n4 && M >= 64) ? work_gemm_nt_q8_0_q8_0_m2n4
                                  : work_gemm_nt_q8_0_q8_0,
            &args);
    }
}

void gemm_nt_q8_0_q8_0_contract_parallel_dispatch(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_strict_parity_enabled() ||
        ck_env_enabled("CK_DISABLE_Q80_CONTRACT_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 ||
        ck_should_run_gemm_serial(pool, M, N, K)) {
        gemm_nt_q8_0_q8_0_contract(A, B, bias, C, M, N, K);
        return;
    }

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = (size_t)K * sizeof(float),
    };
    int active = ck_select_gemm_active_threads(pool, M, N, K);
    if (active > M) active = M;
#ifdef CK_Q8_TILE_4X4
    if (N % 4 == 0 && CK_Q8_TILE_4X4(M, N, K, active)) args.tile_m = 4;
#endif
    if (ck_gemm_dynamic_schedule_enabled()) {
        const int grain = 4;
        ck_threadpool_parallel_for_n(
            pool, active, 0, M, grain,
            work_gemm_nt_q8_0_q8_0_contract_range, &args);
    } else {
        ck_threadpool_dispatch_n(
            pool, active, work_gemm_nt_q8_0_q8_0_contract, &args);
    }
}


void gemm_nt_q4_k_q8_k_gateup_swiglu_x16_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int D, int K)
{
    if (!A || !B || !C || M <= 0 || D <= 0 || K <= 0 || (K % QK_K) != 0) return;

    const int N = D * 2;
    ck_threadpool_t *pool = ck_threadpool_global();
    void *packed = ck_get_q4k_packed_meta_x16_cached(B, N, K);
    if (packed) {
        const int tile_m = ck_env_int_or2("CK_Q4K_GATEUP_SWIGLU_X16_TILE_M", "CK_PREFILL_TILE_M", 8);
        int active = pool ? ck_threadpool_n_threads(pool) : 1;
        const int cap = ck_env_int_or2("CK_Q4K_GATEUP_SWIGLU_X16_THREAD_CAP", "CK_GEMM_THREAD_CAP", 20);
        if (cap > 0 && active > cap) active = cap;
        gemm_nt_q4_k_packed_meta_x16_gateup_swiglu_fused_vnni(
            A, packed, bias, C, M, D, K, tile_m, active);
        return;
    }

    /* Correctness fallback for allocation/packing failure. This path is not
     * performance-critical because the fused call is env-gated by codegen. */
    float *tmp = (float *)malloc((size_t)M * (size_t)N * sizeof(float));
    if (!tmp) return;
    gemm_nt_q4_k_q8_k_parallel_dispatch(A, B, bias, tmp, M, N, K);
    swiglu_forward_exact(tmp, C, M, D);
    free(tmp);
}

void gemm_nt_q4_k_q8_k_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (pool && ck_should_use_q4k_packed_meta_x16_prefill(M, N, K)) {
        void *packed_x16 = ck_get_q4k_packed_meta_x16_cached(B, N, K);
        if (packed_x16) {
            int active = ck_select_gemm_active_threads(pool, M, N, K);
            const int cap = ck_env_int_or2("CK_Q4K_PACKED_META_X16_THREAD_CAP", "CK_GEMM_THREAD_CAP", 20);
            if (cap > 0 && active > cap) active = cap;
            const int tile_m = ck_env_int_or2("CK_Q4K_PACKED_META_X16_TILE_M", "CK_PREFILL_TILE_M", 8);
            if (ck_env_enabled("CK_Q4K_PACKED_META_X16_MTILE")) {
                ck_q4k_prefill_debug_dispatch("x16_mtile", M, N, K, active);
                gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mtile(
                    A, packed_x16, bias, C, M, N, K,
                    tile_m,
                    active
                );
            } else {
                ck_q4k_prefill_debug_dispatch("x16_mreuse", M, N, K, active);
                gemm_nt_q4_k_packed_meta_x16_q8_k_threaded_mreuse(
                    A, packed_x16, bias, C, M, N, K,
                    tile_m,
                    active
                );
            }
            return;
        }
    }

    if (pool && ck_should_use_q4k_packed_meta_x8_mreuse_prefill(M, N, K)) {
        void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(B, N, K);
        if (packed_x8) {
            int active = ck_select_gemm_active_threads(pool, M, N, K);
            const int cap = ck_env_int_or2("CK_Q4K_PACKED_META_X8_MREUSE_THREAD_CAP", "CK_GEMM_THREAD_CAP", 20);
            if (cap > 0 && active > cap) active = cap;
            const int tile_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8_MREUSE_TILE_M", "CK_PREFILL_TILE_M", 4);
            ck_q4k_prefill_debug_dispatch("x8_mreuse", M, N, K, active);
            gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mreuse(
                A, packed_x8, bias, C, M, N, K,
                tile_m,
                active
            );
            return;
        }
    }

    if (pool && ck_should_use_q4k_packed_meta_x8mt_prefill(M, N, K)) {
        void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(B, N, K);
        if (packed_x8) {
            const int active = ck_select_gemm_active_threads(pool, M, N, K);
            const int tile_m = ck_env_int_or2("CK_Q4K_PACKED_META_X8MT_TILE_M", "CK_PREFILL_TILE_M", 2);
            ck_q4k_prefill_debug_dispatch("x8_mtile", M, N, K, active);
            gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_mtile(
                A, packed_x8, bias, C, M, N, K,
                tile_m,
                active
            );
            return;
        }
    }

    if (pool && ck_should_use_q4k_packed_meta_x8_prefill(M, N, K)) {
        void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(B, N, K);
        if (packed_x8) {
            const int active = ck_select_gemm_active_threads(pool, M, N, K);
            ck_q4k_prefill_debug_dispatch("x8_nsplit", M, N, K, active);
            gemm_nt_q4_k_packed_meta_x8_q8_k_threaded_nsplit(
                A, packed_x8, bias, C, M, N, K,
                active
            );
            return;
        }
    }

    if (pool && ck_should_use_q4k_packed_meta_prefill(M, N, K)) {
        void *packed = ck_get_q4k_packed_meta_cached(B, N, K);
        if (packed) {
            const int active = ck_select_gemm_active_threads(pool, M, N, K);
            gemm_args_t args = {
                .A = A, .B = packed, .bias = bias, .C = C,
                .M = M, .N = N, .K = K,
                .A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K),
                .tile_m = ck_env_int_or2("CK_Q4K_PACKED_META_TILE_M", "CK_PREFILL_TILE_M", 16),
                .tile_n = ck_env_int_or2("CK_Q4K_PACKED_META_TILE_N", "CK_PREFILL_TILE_N", 256)
            };
            if (ck_should_use_q4k_packed_meta_2d_prefill(pool, M, N, K, args.tile_m, args.tile_n)) {
                ck_q4k_prefill_debug_dispatch("packed_meta_2d", M, N, K, active);
                ck_threadpool_dispatch_n(pool, active, work_gemm_nt_q4_k_packed_meta_q8_k_2d, &args);
                return;
            }
            ck_q4k_prefill_debug_dispatch("packed_meta_nsplit", M, N, K, active);
            gemm_nt_q4_k_packed_meta_q8_k_threaded_nsplit(
                A, packed, bias, C, M, N, K,
                active
            );
            return;
        }
    }

    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        ck_q4k_prefill_debug_dispatch("serial", M, N, K, 1);
        gemm_nt_q4_k_q8_k(A, B, bias, C, M, N, K);
        return;
    }

    /* A is Q8_K: row_bytes = (K / QK_K) * sizeof(block_q8_K) */
    size_t A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K);

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes
    };

    /* Canonical fallback safety path:
     * CK_DISABLE_Q4K_PACKED_META_PREFILL must be a reliable escape hatch for
     * debugging a new packed layout. Do not fall back to the raw Q4_K GEMM for
     * prefill M>1 here; that implementation can start its own internal
     * scheduling for large Q4_K shapes. This v8 dispatcher already owns the
     * active threadpool, so the safe canonical path is row splitting with the
     * one-token Q4_K GEMV primitive in work_gemm_nt_q4_k_q8_k().
     */
    const int active = ck_select_gemm_active_threads(pool, M, N, K);
    ck_q4k_prefill_debug_dispatch("fallback_row_gemv", M, N, K, active);
    ck_threadpool_dispatch_n(pool, active, work_gemm_nt_q4_k_q8_k, &args);
}

void gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || (K % QK_K) != 0) return;

    ck_threadpool_t *pool = ck_threadpool_global();
    const size_t row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K);
    const int packed_rows = M - (M % 4);
    const int serial = packed_rows > 0 &&
            (!pool || ck_threadpool_n_threads(pool) <= 1 ||
             ck_should_run_gemm_serial(pool, packed_rows, N, K));
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && !defined(CK_NO_AVX512_VNNI)
    /* Opt in only for the serial x16 llama-order route. Parallel routes
     * and segmented tails retain their existing provider contracts. */
    extern int ck_q4_serial16(const float *, float *, int, const void *,
                              const block_q8_K *, int, int, int);
    if (serial && M == packed_rows && M >= 16 && M <= 128 && N % 16 == 0 &&
#ifdef CK_Q4_SERIAL_PROFILE_V1
        /* An explicit zero still disables the compiled profile. Only the
         * no-bias, vector-packed, single-worker regime was measured. */
        !bias && (!getenv("CK_ENABLE_Q4K_SERIAL_PANEL16") ||
                  ck_env_enabled("CK_ENABLE_Q4K_SERIAL_PANEL16")) &&
        getenv("CK_ENABLE_Q8K_VECTOR_PACK") &&
        strcmp(getenv("CK_ENABLE_Q8K_VECTOR_PACK"), "1") == 0 &&
        !ck_env_enabled("CK_DEBUG_Q8K_REF") &&
        ck_q4_serial_profile_v1(M, N, K, pool ? ck_threadpool_n_threads(pool) : 0) &&
#else
        ck_env_enabled("CK_ENABLE_Q4K_SERIAL_PANEL16") &&
#endif
        !ck_env_enabled("CK_DISABLE_Q4K_AVX512_X16_PREFILL") &&
        ck_q4k_packed_vnni_x16_available()) {
        const void *panel = ck_get_q4k_packed_vnni_x16_cached(B, N, K);
        if (panel && ck_q4_serial16(bias, C, N, panel, A, M, N, K / QK_K)) {
            ck_q4k_prefill_debug_dispatch("pairwise_serial_panel16", M, N, K, 1);
            return;
        }
    }
#endif
    const ck_gemm_route_v8 *x16_route = !serial
        ? ck_q4k_avx512_x16_prefill_route(packed_rows, N, K)
        : NULL;
    void *packed_vnni_x16 = NULL;
    /* Profiles are optional and match an exact measured geometry. Avoid
     * changing the provider for any residual rows or existing map route. */
    int planned_four = 0;
#if defined(CK_Q4_GEOMETRY_V1) || defined(CK_MIXED_PREFILL_PROBE)
    if (!serial && !x16_route && M == packed_rows && M >= 16 &&
            !ck_env_enabled("CK_DISABLE_Q4K_AVX512_X16_PREFILL") &&
            ck_q4k_packed_vnni_x16_available()) {
#ifdef CK_Q4_GEOMETRY_V1
        planned_four = ck_q4_geometry_v1(M, N, K, ck_select_gemm_active_threads(pool, M, N, K));
#else
        planned_four = probe_columns == 16;
#endif
    }
#endif
#ifdef CK_Q4_SEGMENTS_V1
    /* Segment profiles also certify the GEMV-order tail against default
     * dispatch. Keep the existing map and full-row profile precedence. */
    if (!serial && !x16_route && !planned_four && packed_rows >= 4 &&
            !ck_env_enabled("CK_DISABLE_Q4K_AVX512_X16_PREFILL") &&
            ck_q4k_packed_vnni_x16_available()) {
        planned_four = ck_q4_segments_v1(M, N, K,
                ck_select_gemm_active_threads(pool, packed_rows, N, K));
    }
#endif
    if (x16_route || planned_four) {
        packed_vnni_x16 =
                ck_get_q4k_packed_vnni_x16_cached(B, N, K);
    }
    void *temporary_x8 = NULL;
    void *packed_vnni_x8 = NULL;
    if (!packed_vnni_x16 &&
        !serial && packed_rows >= 16 && N >= 512 && K >= 1024 &&
        ck_q4k_packed_vnni_x8_available() &&
        !ck_env_enabled("CK_DISABLE_Q4K_VNNI_X8_PREFILL")) {
        packed_vnni_x8 = ck_get_q4k_packed_vnni_x8_cached(
                B, N, K, pool, ck_select_gemm_active_threads(pool, packed_rows, N, K),
                ck_env_enabled("CK_EXPERIMENTAL_TRANSIENT_Q4_X8") ? &temporary_x8 : NULL);
    }
    void *packed_x8 = NULL;
    void *owned_tail = NULL;
    /* Reuse the exact panel returned to this call, including a call-owned
     * allocation. Bias and strict parity retain their established route. */
    const int reuse_tail = packed_rows < M && packed_vnni_x8 && !bias &&
            ck_env_enabled("CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE") && !ck_strict_parity_enabled();
    if ((!packed_vnni_x16 && !packed_vnni_x8) ||
        (packed_rows < M && !packed_vnni_x16 && !reuse_tail)) {
        /* Only a VNNI body with a residual needs two different layouts.
         * Keep the reusable body and bound the tail to this projection. */
        const int transient = packed_vnni_x8 &&
                ck_env_enabled("CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL");
        packed_x8 = ck_get_q4k_packed_meta_x8(B, N, K, transient ? &owned_tail : NULL);
        if (!packed_x8) {
            free(temporary_x8);
            return;
        }
    }

    if (packed_rows > 0 &&
        serial) {
        ck_q4k_prefill_debug_dispatch(
                (N % 16) == 0 ? "pairwise_serial_x16" : "pairwise_serial_x8",
                packed_rows, N, K, 1);
        if ((N % 16) == 0) {
            gemm_nt_q4_k_packed_meta_x16_q8_k_llama_order(
                A, packed_x8, bias, C, packed_rows, N, K);
        } else {
            gemm_nt_q4_k_packed_meta_x8_q8_k_superblock_order(
                A, packed_x8, bias, C, packed_rows, N, K);
        }
    } else if (packed_rows > 0) {
        int active = ck_select_gemm_active_threads(pool, packed_rows, N, K);
        /* The map-selected x16 route preserves the same pairwise split-min
         * arithmetic as x8 while doubling output lanes per dot product. */
        if (packed_vnni_x16 && planned_four) {
#ifdef CK_Q4_SEGMENT_PROBE
            ++ck_q4_segment_calls;
#endif
            ck_q4k_prefill_debug_dispatch("avx512_vnni_x16_4m", M, N, K, active);
            gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_4m(
                    A, packed_vnni_x16, bias, C, packed_rows, N, K, active);
        } else if (packed_vnni_x16) {
            active = ck_select_q4k_avx512_x16_threads(
                    pool, packed_rows, N, K, x16_route);
            ck_q4k_prefill_debug_dispatch(
                    "avx512_vnni_x16_16m", M, N, K, active);
            gemm_nt_q4_k_packed_vnni_x16_q8_k_split_min_threaded_16m(
                    A, packed_vnni_x16, bias, C,
                    packed_rows, N, K, active);
        } else
        if (packed_vnni_x8) {
            active = ck_select_q4k_vnni_active_threads(
                    pool, packed_rows, N, K);
            ck_q4k_prefill_debug_dispatch("vnni_x8_4m", M, N, K, active);
            gemm_nt_q4_k_packed_vnni_x8_q8_k_split_min_threaded_4m(
                    A, packed_vnni_x8, bias, C,
                    packed_rows, N, K, active);
        } else
        if (packed_rows >= 16 && N >= 512 && (N % 16) == 0) {
            ck_q4k_prefill_debug_dispatch(
                    "pairwise_x8_8m", packed_rows, N, K, active);
            gemm_nt_q4_k_packed_meta_x8_q8_k_split_min_threaded_8m(
                    A, packed_x8, bias, C, packed_rows, N, K, active);
        } else {
            ck_q4k_prefill_debug_dispatch(
                    "pairwise_row_split", packed_rows, N, K, active);
            gemm_args_t args = {
                .A = A, .B = packed_x8, .bias = bias, .C = C,
                .M = packed_rows, .N = N, .K = K, .A_row_bytes = row_bytes
            };
            ck_threadpool_dispatch_n(
                pool, active, work_gemm_nt_q4_k_q8_k_pairwise_split_min, &args);
        }
    }


    /* The loaded CPU provider executes complete four-row groups through its
     * repacked matrix kernel and routes residual rows through its repacked
     * GEMV order. The two reduction boundaries are numerically distinct. */
    if (packed_rows < M) {
        const int tail_rows = M - packed_rows;
        const int tail_thread_cap = x16_route ? x16_route->max_threads : 0;
        ck_q4k_prefill_debug_dispatch(
                "pairwise_residual_gemv_parallel",
                tail_rows, N, K,
                pool ? ck_threadpool_n_threads(pool) : 1);
        /* The route metadata enables batched residual rows only where the
         * measured cache schedule wins; all paths retain exact GEMV order. */
        if (packed_vnni_x16 && x16_route &&
            (x16_route->flags & CK_GEMM_ROUTE_BATCHED_TAIL) != 0 &&
            !ck_env_enabled("CK_DISABLE_Q4K_X16_BATCHED_TAIL")) {
            run_gemv_q4_k_q8_k_repacked_x16_parallel(
                    pool,
                    (const char *)A + (size_t)packed_rows * row_bytes,
                    packed_vnni_x16,
                    bias,
                    C + (size_t)packed_rows * (size_t)N,
                    tail_rows, N, K, tail_thread_cap);
        } else {
            for (int row = 0; row < tail_rows; ++row) {
                const void *a_row =
                        (const char *)A +
                        (size_t)(packed_rows + row) * row_bytes;
                float *c_row =
                        C + (size_t)(packed_rows + row) * (size_t)N;
                if (reuse_tail) {
                    ck_q4_vnni_x8_decode(a_row, packed_vnni_x8, c_row, N, K);
                    ++ck_tail_reused_rows;
                } else if (packed_vnni_x16) {
                    run_gemv_q4_k_q8_k_repacked_x16_parallel(
                            pool, a_row, packed_vnni_x16, bias, c_row,
                            1, N, K, tail_thread_cap);
                } else {
                    run_gemv_q4_k_q8_k_repacked_parallel(
                            pool, a_row, packed_x8, bias, c_row,
                            N, K, tail_thread_cap);
                }
            }
        }
    }
    /* All residual GEMV dispatches have joined. Never free a borrowed hit. */
    free(temporary_x8);
    if (owned_tail) {
        free(owned_tail);
        ++ck_tail_releases;
    }
}

typedef void (*ck_quantized_gemm_dispatch_t)(
    const void *, const void *, const float *, float *, int, int, int);

static void ck_quantized_gemm_singleton_tail_dispatch(
    ck_quantized_gemm_dispatch_t dispatch,
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, const int *segment_lengths, int num_segments)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 || K % QK_K != 0 ||
        !segment_lengths || num_segments != 3 ||
        segment_lengths[0] < 0 || segment_lengths[0] > M ||
        segment_lengths[1] < 0 || segment_lengths[1] > M - segment_lengths[0] ||
        segment_lengths[2] != M - segment_lengths[0] - segment_lengths[1]) {
        dispatch(A, B, bias, C, M, N, K);
        return;
    }

    const size_t a_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K);
    int row = 0;
    for (int group = 0; group < 2; ++group) {
        const int count = segment_lengths[group];
        if (count > 0) {
            dispatch((const uint8_t *)A + (size_t)row * a_row_bytes,
                     B, bias, C + (size_t)row * (size_t)N, count, N, K);
        }
        row += count;
    }
    for (; row < M; ++row) {
        dispatch((const uint8_t *)A + (size_t)row * a_row_bytes,
                 B, bias, C + (size_t)row * (size_t)N, 1, N, K);
    }
}

void gemm_nt_q4_k_q8_k_segmented_singleton_tail_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, const int *segment_lengths, int num_segments)
{
    ck_quantized_gemm_singleton_tail_dispatch(
        gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch,
        A, B, bias, C, M, N, K, segment_lengths, num_segments);
}

void gemm_nt_q4_k_q8_k_segmented_pairwise_split_min_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, const int *segment_lengths, int num_segments)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 ||
        !segment_lengths || num_segments <= 0) {
        gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
            A, B, bias, C, M, N, K);
        return;
    }

    int total_rows = 0;
    for (int segment = 0; segment < num_segments; ++segment) {
        const int rows = segment_lengths[segment];
        if (rows < 0 || rows > M - total_rows) {
            gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
                A, B, bias, C, M, N, K);
            return;
        }
        total_rows += rows;
    }
    if (total_rows != M) {
        gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
            A, B, bias, C, M, N, K);
        return;
    }

    const size_t a_row_bytes =
        (size_t)(K / QK_K) * sizeof(block_q8_K);
    int row_offset = 0;
    for (int segment = 0; segment < num_segments; ++segment) {
        const int rows = segment_lengths[segment];
        if (rows > 0) {
            gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
                (const uint8_t *)A + (size_t)row_offset * a_row_bytes,
                B,
                bias,
                C + (size_t)row_offset * (size_t)N,
                rows,
                N,
                K);
        }
        row_offset += rows;
    }
}

#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512BW__) && defined(__FMA__)
#include "ck_direct_q4_gemv.h"
#endif

void gemv_q4_k_q8_k_repacked_parallel_dispatch(
    float *y, const void *W, const void *x_q8, int N, int K)
{
    if (!y || !W || !x_q8 || N <= 0 || K <= 0 || (K % QK_K) != 0) return;

    /* A map route or explicit planner trial may reuse an existing view.
     * Never allocate x16 weights on the decode path. */
    const ck_gemm_route_v8 *decode_route = ck_find_gemm_route_v8(
        ck_policy_gemm_nt_q4_k_q8_k_avx512_vnni_x16_decode_prepared,
        CK_POLICY_GEMM_NT_Q4_K_Q8_K_AVX512_VNNI_X16_DECODE_PREPARED_COUNT,
        1, N, K);
    int reuse = decode_route != NULL;
    int probe_x8 = 0;
#ifdef CK_Q4_DECODE_PROBE_V1
    ck_threadpool_t *probe_pool = ck_threadpool_global();
    if (!reuse && probe_pool && !ck_strict_parity_enabled() &&
            !ck_env_enabled("CK_DISABLE_Q4K_X16_DECODE_PROBE")) {
        reuse = ck_q4_decode_probe_v1(N, K, ck_threadpool_n_threads(probe_pool));
        probe_x8 = reuse;
    }
#endif
    if (reuse && ck_q4k_packed_vnni_x16_available()) {
        void *packed_x16 =
                ck_find_prepared_q4k_packed_vnni_x16(W, N, K);
        if (packed_x16) {
            run_gemv_q4_k_q8_k_repacked_x16_parallel(
                    ck_threadpool_global(), x_q8, packed_x16, NULL, y,
                    1, N, K, 0);
            return;
        }
    }

#ifdef CK_DIRECT_Q4_GEMV_H
    if (ck_env_enabled("CK_EXPERIMENTAL_DIRECT_Q4_DECODE") &&
        !ck_strict_parity_enabled() &&
        ck_find_gemm_route_v8(ck_policy_gemm_nt_q4_k_q8_k_avx512_vnni_direct_decode,
            CK_POLICY_GEMM_NT_Q4_K_Q8_K_AVX512_VNNI_DIRECT_DECODE_COUNT, 1, N, K)) {
        ck_direct_q4_job job = {y, W, x_q8, N, K / QK_K};
        ck_threadpool_t *pool = ck_threadpool_global();
        if (!pool || ck_threadpool_in_dispatch(pool))
            ck_direct_q4_rows(0, 1, &job);
        else
            ck_threadpool_dispatch(pool, ck_direct_q4_rows, &job);
        return;
    }
#endif

    if (!ck_strict_parity_enabled() && (probe_x8 || ck_env_enabled("CK_EXPERIMENTAL_Q4_X8_DECODE_REUSE")) &&
            ck_q4k_packed_vnni_x8_available()) {
        const void *panel = ck_find_prepared_q4k_packed_vnni_x8(W, N, K);
        if (panel) {
            ck_q4_vnni_x8_decode(x_q8, panel, y, N, K);
            return;
        }
    }
    void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(W, N, K);
    if (!packed_x8) {
        fprintf(stderr, "Q4_K repacked decode contract: weight packing failed\n");
        abort();
    }

    ck_threadpool_t *pool = ck_threadpool_global();
    run_gemv_q4_k_q8_k_repacked_parallel(
            pool, x_q8, packed_x8, NULL, y, N, K, 0);
}

/* Map-selected decode-only two-row provider. The existing weight-identity
 * cache owns the x8 packed view for the lifetime of the loaded model. The
 * generated batch entry supplies checked row extents and nonaliasing output. */
void gemm_nt_q4_k_q8_k_decode_m2(
    const void *A_q8, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    if (!A_q8 || !B || !C || M != 2 || N <= 0 || K <= 0 || (K % QK_K) != 0) return;
    void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(B, N, K);
    if (!packed_x8) {
        fprintf(stderr, "Q4_K two-row decode contract: weight packing failed\n");
        abort();
    }
    q4k_repacked_gemv_args_t args = {
        .A = A_q8,
        .B_packed_x8 = packed_x8,
        .bias = bias,
        .C = C,
        .M = 2,
        .N = N,
        .K = K,
        .A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K),
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    const int groups = (N + 7) / 8;
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > groups) active = groups;
    if (active <= 1 || !pool) {
        work_gemv_q4_k_q8_k_repacked_m2(0, 1, &args);
    } else {
        ck_threadpool_dispatch_n(pool, active, work_gemv_q4_k_q8_k_repacked_m2, &args);
    }
}

/* A prefill continuation has one query row but must retain the full-prefill
 * packed-meta superblock reduction. The ordinary decode GEMV deliberately
 * keeps its own reduction contract. The map selects this entry only when the
 * prefill projection is the matching Q4_K x Q8_K provider. */
void gemv_q4_k_q8_k_prefill_order_parallel_dispatch(
    float *y, const void *W, const void *x_q8, const float *bias, int N, int K)
{
    if (!y || !W || !x_q8 || N <= 0 || K <= 0 || (K % QK_K) != 0) return;
    void *packed_x8 = ck_get_q4k_packed_meta_x8_cached(W, N, K);
    if (!packed_x8) {
        fprintf(stderr, "Q4_K prefill continuation: weight packing failed\n");
        abort();
    }
    gemm_nt_q4_k_packed_meta_x8_q8_k_superblock_order(
        x_q8, packed_x8, bias, y, 1, N, K);
}

/* Preserve the selected prefill provider's residual-row arithmetic, including
 * its ISA-specific repacked GEMV route and optional bias. */
void gemv_q4_k_q8_k_prefill_tail_parallel_dispatch(
    float *y, const void *W, const void *x_q8, const float *bias, int N, int K)
{
    gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
        x_q8, W, bias, y, 1, N, K);
}

/* Observation only in a separately built benchmark shim. No production state. */
#ifdef CK_Q6_BENCH_TRACE
_Static_assert(QK_K == 256 && sizeof(block_q6_K) == 210 && sizeof(block_q8_K) == 292,
               "Update Q6 planner payload model for changed block layout");
static _Thread_local int q6_bench_route[5];
const int *ck_q6_bench_last_route(void) { return q6_bench_route; }
static void ck_q6_bench_record(int workers, int tm, int tn, int m4, int parity) {
    const int route[] = {workers, tm, tn, m4, parity};
    memcpy(q6_bench_route, route, sizeof(route));
}
#else
#define ck_q6_bench_record(...) ((void)0)
#endif

static void dispatch_q6_k(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, int slab)
{
    void *prepared = slab || ck_strict_parity_enabled()
        ? NULL : ck_find_prepared_q6_k(B, N, K);
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        ck_q6_bench_record(1, 0, 0, 0, slab);
        if (slab) {
            gemm_nt_q6_k_q8_k_tiled_parity(A, B, bias, C, M, N, K);
        } else if (prepared) {
            gemm_nt_q6_k_q8_k_prepared(A, prepared, bias, C, M, N, K);
        } else {
            gemm_nt_q6_k_q8_k(A, B, bias, C, M, N, K);
        }
        return;
    }

    /* A is Q8_K: row_bytes = (K / QK_K) * sizeof(block_q8_K) */
    size_t A_row_bytes = (size_t)(K / QK_K) * sizeof(block_q8_K);

    const ck_gemm_route_v8 *schedule = ck_find_gemm_route_v8(
        ck_policy_gemm_nt_q6_k_q8_k_prefill_schedule,
        CK_POLICY_GEMM_NT_Q6_K_Q8_K_PREFILL_SCHEDULE_COUNT,
        M, N, K);
    const int default_tile_m = schedule && schedule->tile_m > 0
        ? schedule->tile_m : 16;
    const int default_tile_n = schedule && schedule->tile_n > 0
        ? schedule->tile_n : 256;
    gemm_args_t args = {
        .A = A, .B = prepared ? prepared : B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes,
        .tile_m = ck_env_int_or2("CK_PREFILL_TILE_M", NULL, default_tile_m),
        .tile_n = ck_env_int_or2("CK_PREFILL_TILE_N", NULL, default_tile_n),
        .use_q6_m4 = !prepared && ck_should_use_q6k_q8k_m4_prefill(M, N, K),
        .use_q6_tiled_parity = slab || (CK_Q6_TILED_PARITY_AVAILABLE &&
                              !prepared && ck_strict_parity_enabled() && M >= 8),
        .use_q6_prepared = prepared != NULL
    };
    int active = ck_select_gemm_active_threads(pool, M, N, K);
    if (!getenv("CK_GEMM_THREAD_CAP") && !getenv("CK_GEMV_THREAD_CAP")) {
        const int q6_profile_cap = (ck_speed_profile_qwen3vl_ocr_fast() && M >= 512 && N == 4096 && K == 12288) ? 16 : active;
        const int q6_cap = ck_env_int_or2("CK_Q6K_Q8K_THREAD_CAP", NULL, q6_profile_cap);
        active = ck_min_int(active, q6_cap);
    }
#ifdef CK_Q6_SLAB_M4
    args.use_q6_slab_m4 = slab && !ck_strict_parity_enabled() &&
        CK_Q6_SLAB_M4(M, N, K, active);
#endif
    /* A build can explicitly include a calibrated, exact-shape schedule.
     * Never substitute it for prepared weights or another reduction. */
    int planned = 0;
#ifdef CK_Q6_GEOMETRY_V1
    if (!prepared && !slab && !args.use_q6_tiled_parity && !ck_strict_parity_enabled() &&
        !getenv("CK_PREFILL_TILE_M") && !getenv("CK_PREFILL_TILE_N") &&
        !getenv("CK_DISABLE_Q6K_Q8K_2D_PREFILL") && !getenv("CK_FORCE_Q6K_Q8K_2D_PREFILL") &&
        !getenv("CK_DISABLE_Q6K_Q8K_M4_PREFILL") && !getenv("CK_ENABLE_Q6K_Q8K_M4_PREFILL")) {
        planned = ck_q6_geometry_v1(M, N, K, active, &args.tile_m, &args.tile_n);
        if (planned) args.use_q6_m4 = 1;
    }
#endif
    if (planned || ck_should_use_q6k_q8k_2d_prefill(pool, M, N, K, args.tile_m, args.tile_n)) {
        ck_q6_bench_record(active, args.tile_m, args.tile_n,
                           args.use_q6_m4 && !args.use_q6_tiled_parity, args.use_q6_tiled_parity);
        if (ck_gemm_dynamic_schedule_enabled()) {
            const int mt = ck_ceil_div_int(M, args.tile_m);
            const int nt = ck_ceil_div_int(N, args.tile_n);
            const int grain = 1;
            ck_threadpool_parallel_for_n(
                pool, active, 0, mt * nt, grain,
                work_gemm_nt_q6_k_q8_k_2d_range, &args);
        } else {
            ck_threadpool_dispatch_n(
                pool, active, work_gemm_nt_q6_k_q8_k_2d, &args);
        }
    } else {
        ck_q6_bench_record(active, 0, 0, 0, args.use_q6_tiled_parity);
        ck_threadpool_dispatch_n(pool, active, work_gemm_nt_q6_k_q8_k, &args);
    }
}

void gemm_nt_q6_k_q8_k_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    dispatch_q6_k(A, B, bias, C, M, N, K, 0);
}

void gemm_nt_q6_k_q8_k_slab_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    dispatch_q6_k(A, B, bias, C, M, N, K, M >= 8);
}

void gemm_nt_q6_k_q8_k_segmented_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, const int *segment_lengths, int num_segments)
{
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0 ||
        !segment_lengths || num_segments <= 0) {
        gemm_nt_q6_k_q8_k_parallel_dispatch(A, B, bias, C, M, N, K);
        return;
    }

    int total_rows = 0;
    for (int segment = 0; segment < num_segments; ++segment) {
        const int rows = segment_lengths[segment];
        if (rows < 0 || rows > M - total_rows) {
            gemm_nt_q6_k_q8_k_parallel_dispatch(A, B, bias, C, M, N, K);
            return;
        }
        total_rows += rows;
    }
    if (total_rows != M) {
        gemm_nt_q6_k_q8_k_parallel_dispatch(A, B, bias, C, M, N, K);
        return;
    }

    const size_t a_row_bytes =
        (size_t)(K / QK_K) * sizeof(block_q8_K);
    int row_offset = 0;
    for (int segment = 0; segment < num_segments; ++segment) {
        const int rows = segment_lengths[segment];
        if (rows > 0) {
            gemm_nt_q6_k_q8_k_parallel_dispatch(
                (const uint8_t *)A + (size_t)row_offset * a_row_bytes,
                B,
                bias,
                C + (size_t)row_offset * (size_t)N,
                rows,
                N,
                K);
        }
        row_offset += rows;
    }
}

void gemm_nt_q6_k_q8_k_segmented_singleton_tail_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K, const int *segment_lengths, int num_segments)
{
    ck_quantized_gemm_singleton_tail_dispatch(
        gemm_nt_q6_k_q8_k_parallel_dispatch,
        A, B, bias, C, M, N, K, segment_lengths, num_segments);
}

void gemm_nt_q5_1_q8_1_parallel_dispatch(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        gemm_nt_q5_1_q8_1_m4(A, B, bias, C, M, N, K);
        return;
    }

    /* A is FP32 token-major [M, K] */
    size_t A_row_bytes = (size_t)K * sizeof(float);

    gemm_args_t args = {
        .A = A, .B = B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes,
        .tile_m = M >= 64 ? 8 : 4
    };
    int active = ck_select_gemm_active_threads(pool, M, N, K);
    if (ck_gemm_dynamic_schedule_enabled()) {
        const int jobs = ck_ceil_div_int(M, args.tile_m);
        active = ck_min_int(active, jobs);
        ck_threadpool_parallel_for_n(
            pool, active, 0, jobs, 1,
            work_gemm_nt_q5_1_q8_1_reuse_range, &args);
    } else {
        ck_threadpool_dispatch_n(
            pool, active, work_gemm_nt_q5_1_q8_1, &args);
    }
}

void geglu_forward_exact_parallel_dispatch(
    const float *input, float *output, int tokens, int dim)
{
    if (!input || !output || tokens <= 0 || dim <= 0) return;

    const size_t input_bytes = (size_t)tokens * 2u * (size_t)dim * sizeof(*input);
    const size_t output_bytes = (size_t)tokens * (size_t)dim * sizeof(*output);
    const uintptr_t input_begin = (uintptr_t)input;
    const uintptr_t input_end = input_begin + input_bytes;
    const uintptr_t output_begin = (uintptr_t)output;
    const uintptr_t output_end = output_begin + output_bytes;
    const int buffers_overlap = output_begin < input_end && input_begin < output_end;

    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || tokens <= 1 || buffers_overlap) {
        geglu_forward_exact(input, output, tokens, dim);
        return;
    }

    geglu_args_t args = {
        .input = input,
        .output = output,
        .tokens = tokens,
        .dim = dim,
    };
    const int active = ck_min_int(ck_threadpool_n_threads(pool), tokens);
    if (ck_gemm_dynamic_schedule_enabled()) {
        ck_threadpool_parallel_for_n(
            pool, active, 0, tokens, 1,
            work_geglu_exact_range, &args);
    } else {
        ck_threadpool_dispatch_n(
            pool, active, work_geglu_exact_rows, &args);
    }
}

void rope_forward_qk_split_llama_parallel_dispatch(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base)
{
    rope_split_direct_args_t args = {
        .q=q, .k=k, .freq_factors=freq_factors, .use_freq_factors=use_freq_factors,
        .num_heads=num_heads, .num_kv_heads=num_kv_heads, .num_tokens=num_tokens,
        .head_dim=head_dim, .aligned_head_dim=aligned_head_dim, .pos_offset=pos_offset,
        .rotary_dim=rotary_dim, .freq_base=freq_base,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || num_tokens <= 1) {
        work_rope_split_llama_token_range(0, num_tokens, &args);
        return;
    }
    const int active = ck_independent_row_active_threads(pool, num_tokens, 1);
    int grain = num_tokens / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(pool, active, 0, num_tokens, grain,
                               work_rope_split_llama_token_range, &args);
}

void rope_forward_qk_split_direct_parallel_dispatch(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    if (ck_env_enabled("CK_DISABLE_ROPE_SPLIT_DIRECT_PARALLEL_PREFILL") ||
        !pool || ck_threadpool_n_threads(pool) <= 1 || num_tokens <= 1) {
        rope_forward_qk_split_direct_f32(
            q, k, freq_factors, use_freq_factors, num_heads, num_kv_heads,
            num_tokens, head_dim, aligned_head_dim, pos_offset, rotary_dim,
            freq_base);
        return;
    }

    rope_split_direct_args_t args = {
        .q = q,
        .k = k,
        .freq_factors = freq_factors,
        .use_freq_factors = use_freq_factors,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
        .head_dim = head_dim,
        .aligned_head_dim = aligned_head_dim,
        .pos_offset = pos_offset,
        .rotary_dim = rotary_dim,
        .freq_base = freq_base,
    };
    const int active =
        ck_independent_row_active_threads(pool, num_tokens, 1);
    int grain = num_tokens / (active * 4);
    if (grain < 1) grain = 1;
    ck_threadpool_parallel_for_n(
        pool, active, 0, num_tokens, grain,
        work_rope_split_direct_token_range, &args);
}

static void gemm_nt_q5_k_parallel_dispatch_impl(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K, void *scratch, size_t scratch_bytes, int slab)
{
    void *prepared = slab ? NULL : ck_find_prepared_q5_k(B, N, K);
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || ck_threadpool_n_threads(pool) <= 1 || M <= 1 || ck_should_run_gemm_serial(pool, M, N, K)) {
        if (prepared) {
            if (M <= 256) gemm_nt_q5_k_prepared_m4(A, prepared, bias, C, M, N, K);
            else gemm_nt_q5_k_prepared(A, prepared, bias, C, M, N, K);
        }
        else if (slab) gemm_nt_q5_k_slab(A, B, bias, C, M, N, K);
        else gemm_nt_q5_k(A, B, bias, C, M, N, K);
        return;
    }

    /* A is FP32 token-major [M, K]. Prepared medium/long prefill quantizes
     * it once, then partitions output columns so each worker repeatedly uses
     * a cache-sized weight slice across all rows. */
    size_t A_row_bytes = (size_t)K * sizeof(float);

    if (prepared && M >= 64 && M <= 256 && (K % QK_K) == 0) {
        const int blocks_per_row = K / QK_K;
        const size_t q8_bytes =
            (size_t)M * (size_t)blocks_per_row * sizeof(block_q8_K);
        if (scratch && scratch_bytes >= q8_bytes) {
            block_q8_K *A_q8 = (block_q8_K *)scratch;
            int columns = 64, parallel = 0;
#ifdef CK_Q5_GEOMETRY_V1
            /* Local builds only. Keep the canonical reduction, scratch,
             * prepared-weight and serial fallback boundaries above. */
            if (!bias && !ck_strict_parity_enabled() &&
                !getenv("CK_GEMM_THREAD_CAP") && !getenv("CK_GEMV_THREAD_CAP") &&
                !getenv("CK_PREFILL_TILE_N") && !getenv("CK_PREFILL_TILE_M")) {
                ck_q5_geometry_v1(M, N, K, ck_threadpool_n_threads(pool),
                                  &columns, &parallel);
            }
#elif defined(CK_MIXED_PREFILL_PROBE)
            if (probe_columns == 16 || probe_columns == 32 || probe_columns == 128)
                columns = probe_columns;
            parallel = probe_parallel;
#endif
            if (parallel) {
                quantize_batch_q8_k_parallel_dispatch(A, A_q8, M, K);
            } else {
                for (int m = 0; m < M; ++m) {
                    quantize_row_q8_k(
                        A + (size_t)m * K,
                        A_q8 + (size_t)m * blocks_per_row, K);
                }
            }
            gemm_args_t nsplit_args = {
                .A = A_q8, .B = prepared, .bias = bias, .C = C,
                .M = M, .N = N, .K = K,
                .tile_n = columns,
            };
            const int jobs = ck_ceil_div_int(N, nsplit_args.tile_n);
            const int active = ck_min_int(
                ck_select_gemm_active_threads(pool, M, N, K), jobs);
#ifdef CK_MIXED_PREFILL_PROBE
            probe_path = "prepared_q5_m4";
            probe_columns = columns;
            probe_parallel = parallel;
            probe_active = active;
#endif
            ck_threadpool_parallel_for_n(
                pool, active, 0, jobs, 1,
                work_gemm_nt_q5_k_prepared_nrange, &nsplit_args);
            return;
        }
    }

    gemm_args_t args = {
        .use_q5_slab = slab,
        .A = A, .B = prepared ? prepared : B, .bias = bias, .C = C,
        .M = M, .N = N, .K = K,
        .A_row_bytes = A_row_bytes
    };
    ck_threadpool_dispatch_n(
        pool, ck_select_gemm_active_threads(pool, M, N, K),
        prepared ? (M <= 256 ? work_gemm_nt_q5_k_prepared_m4
                             : work_gemm_nt_q5_k_prepared)
                 : work_gemm_nt_q5_k,
        &args);
}

void gemm_nt_q5_k_parallel_dispatch_with_scratch(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K, void *scratch, size_t scratch_bytes)
{
    gemm_nt_q5_k_parallel_dispatch_impl(
        A, B, bias, C, M, N, K, scratch, scratch_bytes, 0);
}

void gemm_nt_q5_k_slab_dispatch_with_scratch(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K, void *scratch, size_t scratch_bytes)
{
    gemm_nt_q5_k_parallel_dispatch_impl(
        A, B, bias, C, M, N, K, scratch, scratch_bytes, M >= 8);
}

void gemm_nt_q5_k_parallel_dispatch(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K)
{
    /* Compatibility callers remain allocation-free. Generated runtimes pass
     * planner-owned scratch through the map-owned ABI above. */
    gemm_nt_q5_k_parallel_dispatch_impl(A, B, bias, C, M, N, K, NULL, 0, 0);
}
