#ifndef CKERNEL_ENGINE_H
#define CKERNEL_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "ckernel_audio.h"
#include "cpu_features.h"
#include "ckernel_quant.h"  /* INT8 block types (block_q8_0, block_q8_K, etc.) */
#include "mega_fused_attention.h"
#include "ckernel_rwkv7_decode.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Core math backend interface for C-Kernel-Engine.
 *
 * This is intentionally minimal and matches the conventions already used
 * in C-Transformer for GEMM kernels.
 *
 * Layout assumptions (LLM-style shapes):
 *  - A: [M x K], row-major,       A(i,k) = A[i*K + k]
 *  - B: [N x K], row-major,       B(j,k) = B[j*K + k]
 *  - C: [M x N], row-major,       C(i,j) = C[i*N + j]
 *  - bias: optional [N], added per output column j
 */
typedef struct {
    void (*sgemm)(int M, int N, int K,
                  const float *A, int lda,
                  const float *B, int ldb,
                  const float *bias,
                  float *C, int ldc);
} CKMathBackend;

/**
 * Obtain the built-in native backend (single-node CPU, C + intrinsics).
 */
CKMathBackend ckernel_backend_native(void);

// Enable stricter numeric parity (single-thread + double-accumulation GEMM).
void ck_set_strict_parity(int enabled);
int ck_strict_parity_enabled(void);

void layernorm_fp32_exact_parallel_dispatch(const float *input, const float *gamma,
    const float *beta, float *output, float *mean_cache, float *rstd_cache,
    int tokens, int d_model, float eps);
void mrope_qk_vision_parallel_dispatch(float *q, float *k, const int32_t *positions, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int n_dims, int section_0, int section_1, int section_2, int section_3, int n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
void mrope_qk_vision_fp16_storage_parallel_dispatch(float *q, float *k, const int32_t *positions, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int n_dims, int section_0, int section_1, int section_2, int section_3, int n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
void mrope_qk_vision_bf16_storage_parallel_dispatch(float *q, float *k, const int32_t *positions, int num_heads, int num_kv_heads, int num_tokens, int head_dim, int aligned_head_dim, int n_dims, int section_0, int section_1, int section_2, int section_3, int n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
void ck_strict_store_next_gemm_a(const float *data, size_t elems);
const float *ck_strict_consume_next_gemm_a(size_t elems);
int ck_strict_mtmd_clip_encode_planar_f32(const float *planar,
                                          int channels,
                                          int height,
                                          int width,
                                          float *out,
                                          size_t out_elems);

// Thread configuration - call once at startup
// num_threads: 0 = auto-detect physical cores, >0 = use specified count
void ck_set_num_threads(int num_threads);
int ck_get_num_threads(void);
int ck_get_physical_cores(void);

void hyper_stream_expand_bf16(const float *input,
                              float *output,
                              int rows,
                              int streams,
                              int hidden_dim);
void hyper_stream_expand_f32(const float *input,
                             float *output,
                             int rows,
                             int streams,
                             int hidden_dim);
int hyper_connection_mix_f32(const float *x, const float *gamma,
                              const float *down, const float *up, const float *inject,
                              float *mixed, float *routing, float *normalized,
                              float *pre, float *gates, int rows, int streams,
                              int hidden_dim, int rank, float eps);
int hyper_connection_mix_backward_f32(const float *d_mixed, const float *d_routing,
        const float *x, const float *gamma, const float *down, const float *up,
        const float *inject, const float *normalized, const float *pre,
        const float *gates, const float *routing, float *d_x, float *d_gamma,
        float *d_down, float *d_up, float *d_inject, float *d_pre,
        int rows, int streams, int hidden_dim, int rank, float eps);
void hyper_stream_expand_backward_f32(const float *d_output, float *d_input,
                                      int rows, int streams, int hidden_dim);
void hyper_stream_inject_backward_f32(const float *d_output, const float *block_output,
        const float *injection_weight, float *d_hyper_input, float *d_block_output,
        float *d_injection_weight, int rows, int streams, int hidden_dim);
void hyper_connection_mix_bf16(const float *hyper_input,
                               const float *norm_weight,
                               const uint16_t *mix_down_weight,
                               const uint16_t *mix_up_weight,
                               const uint16_t *inject_weight,
                               float *mixed_output,
                               float *injection_output,
                               float *normalized_scratch,
                               float *dynamic_scratch,
                               float *mix_scratch,
                               int rows,
                               int streams,
                               int hidden_dim,
                               int dynamic_dim,
                               float eps,
                               int emit_injection);
void hyper_connection_mix_q4k_q5_0_q4k(const float *hyper_input,
                                       const float *norm_weight,
                                       const void *mix_down_weight,
                                       const void *mix_up_weight,
                                       const void *inject_weight,
                                       float *mixed_output,
                                       float *injection_output,
                                       float *normalized_scratch,
                                       float *dynamic_scratch,
                                       float *mix_scratch,
                                       int rows,
                                       int streams,
                                       int hidden_dim,
                                       int dynamic_dim,
                                       float eps,
                                       int emit_injection);
void hyper_connection_mix_q6k_q5_0_q4k(const float *hyper_input,
                                       const float *norm_weight,
                                       const void *mix_down_weight,
                                       const void *mix_up_weight,
                                       const void *inject_weight,
                                       float *mixed_output,
                                       float *injection_output,
                                       float *normalized_scratch,
                                       float *dynamic_scratch,
                                       float *mix_scratch,
                                       int rows,
                                       int streams,
                                       int hidden_dim,
                                       int dynamic_dim,
                                       float eps,
                                       int emit_injection);
void hyper_stream_inject_bf16(const float *hyper_input,
                              const float *block_output,
                              const float *injection_weight,
                              float *output,
                              int rows,
                              int streams,
                              int hidden_dim);
void hyper_stream_inject_f32(const float *hyper_input,
                             const float *block_output,
                             const float *injection_weight,
                             float *output,
                             int rows,
                             int streams,
                             int hidden_dim);

void qwen4_ple_ngram_embed_bf16(const int32_t *token_ids,
                                const uint16_t *embedding,
                                const int64_t *layer_multipliers,
                                const int64_t *head_offsets,
                                const int64_t *head_vocab_sizes,
                                float *output,
                                const float *token_state_in,
                                float *token_state_out,
                                int rows,
                                int ngram_size,
                                int heads_per_ngram,
                                int head_dim,
                                int eos_token_id,
                                int position);
void qwen4_ple_ngram_embed_q5_0(const int32_t *token_ids,
                                const void *embedding,
                                const int64_t *layer_multipliers,
                                const int64_t *head_offsets,
                                const int64_t *head_vocab_sizes,
                                float *output,
                                const float *token_state_in,
                                float *token_state_out,
                                int rows,
                                int ngram_size,
                                int heads_per_ngram,
                                int head_dim,
                                int eos_token_id,
                                int position);
void qwen4_ple_gate_conv_inject_bf16(
    const float *hyper_input,
    const float *key_projected,
    const float *value_projected,
    const float *norm_key_weight,
    const float *norm_query_weight,
    const float *norm_conv_weight,
    const uint16_t *conv_weight,
    float *hyper_output,
    float *key_norm_scratch,
    float *query_norm_scratch,
    float *gated_scratch,
    float *conv_norm_scratch,
    const float *conv_state_in,
    float *conv_state_out,
    int rows,
    int streams,
    int hidden_dim,
    int kernel_size,
    int dilation,
    float eps);
void qwen4_ple_gate_conv_inject_fp16(
    const float *hyper_input,
    const float *key_projected,
    const float *value_projected,
    const float *norm_key_weight,
    const float *norm_query_weight,
    const float *norm_conv_weight,
    const uint16_t *conv_weight,
    float *hyper_output,
    float *key_norm_scratch,
    float *query_norm_scratch,
    float *gated_scratch,
    float *conv_norm_scratch,
    const float *conv_state_in,
    float *conv_state_out,
    int rows,
    int streams,
    int hidden_dim,
    int kernel_size,
    int dilation,
    float eps);
void qwen4_ple_gate_conv_inject_llama_fp16(
    const float *hyper_input,
    const float *key_projected,
    const float *value_projected,
    const float *norm_key_weight,
    const float *norm_query_weight,
    const float *norm_conv_weight,
    const uint16_t *conv_weight,
    float *hyper_output,
    float *key_norm_scratch,
    float *query_norm_scratch,
    float *gated_scratch,
    float *conv_norm_scratch,
    const float *conv_state_in,
    float *conv_state_out,
    int rows,
    int streams,
    int hidden_dim,
    int kernel_size,
    int dilation,
    float eps);
void qwen4_ple_gate_conv_inject_llama_bf16(
    const float *hyper_input,
    const float *key_projected,
    const float *value_projected,
    const float *norm_key_weight,
    const float *norm_query_weight,
    const float *norm_conv_weight,
    const uint16_t *conv_weight,
    float *hyper_output,
    float *key_norm_scratch,
    float *query_norm_scratch,
    float *gated_scratch,
    float *conv_norm_scratch,
    const float *conv_state_in,
    float *conv_state_out,
    int rows,
    int streams,
    int hidden_dim,
    int kernel_size,
    int dilation,
    float eps);
void qwen4_qsa_index_select_bf16(
    const float *projected_qk, const float *index_key_cache_in,
    const float *q_norm_weight, const float *k_norm_weight,
    float *selected_indices, float *index_key_cache_out,
    float *q_norm_scratch, float *pooled_key_scratch,
    float *block_score_scratch, int32_t *block_index_scratch,
    int rows, int query_heads, int index_head_dim, int token_budget,
    int compress_ratio, int rotary_dim, int context_length,
    int position, float rope_theta, float eps);
// Residual kernels used by IR/codegen runtime paths.
void ck_residual_add_token_major(const float *a,
                                 const float *b,
                                 float *out,
                                 int tokens,
                                 int aligned_embed_dim);
void ck_residual_add_token_major_parallel_dispatch(
    const float *a,
    const float *b,
    float *out,
    int tokens,
    int aligned_embed_dim);
void *ck_memcpy_parallel_dispatch(void *dst, const void *src, size_t size);
void ck_residual_add_token_major_bf16_storage(const float *a,
                                                  const float *b,
                                                  float *out,
                                                  int tokens,
                                                  int aligned_embed_dim);
void ck_residual_add_backward(const float *d_out,
                              float *d_a,
                              float *d_b,
                              int tokens,
                              int aligned_embed_dim);

// Expose the individual GEMM kernels copied from C-Transformer.
void gemm_naive_parallel(const float *A,
                         const float *B,
                         const float *bias,
                         float *C,
                         int M, int N, int K);
void gemm_nt_fp32_exact_parallel_dispatch(const float *A,
                                          const float *B,
                                          const float *bias,
                                          float *C,
                                          int M, int N, int K);

void gemm_avx512_parallel(const float *A,
                          const float *B,
                          const float *bias,
                          float *C,
                          int M, int N, int K);

void gemm_fine_grained_parallel(const float *A,
                                const float *B,
                                const float *bias,
                                float *C,
                                int M, int N, int K);

	void gemm_blocked_serial(const float *A,
	                         const float *B,
	                         const float *bias,
	                         float *C,
	                         int M, int N, int K);

	void gemm_nt_f32_llama_production(const float *A,
	                                  const float *B,
	                                  const float *bias,
	                                  float *C,
	                                  int M, int N, int K);

	void gemm_nt_f32_llama_production_output_range(const float *A,
	                                               const float *B,
	                                               const float *bias,
	                                               float *C,
	                                               int M, int N, int K,
	                                               int output_begin,
	                                               int output_end);

	/* Training dispatch wrapper: same contract as gemm_blocked_serial.
	 * Uses CK threadpool for row/column partitioning and falls back to serial. */
	void gemm_blocked_serial_train_parallel_dispatch(const float *A,
	                                               const float *B,
	                                               const float *bias,
	                                               float *C,
	                                               int M, int N, int K);

	/* Training backward GEMM dispatch wrapper.
	 * Contract matches fc2_backward_kernel/fc1_backward_kernel and uses
	 * CK threadpool for deterministic row/column partitioning. */
	void gemm_backward_f32_train_parallel_dispatch(const float *d_output,
	                                             const float *input,
	                                             const float *W,
	                                             float *d_input,
	                                             float *d_W,
	                                             float *d_b,
	                                             int T,
	                                             int aligned_in,
	                                             int aligned_out,
	                                             int num_threads);

	/* v2 wrapper: more aggressive threadpool dispatch for training backward GEMM
	 * (especially T=1 microstep shapes). Keeps kernel math unchanged. */
	void gemm_backward_f32_train_parallel_dispatch_v2(const float *d_output,
	                                               const float *input,
	                                               const float *W,
	                                               float *d_input,
	                                               float *d_W,
	                                               float *d_b,
	                                               int T,
	                                               int aligned_in,
	                                               int aligned_out,
	                                               int num_threads);

/* d_input[T,I] = d_output[T,O] @ weight[O,I].
 * Buffers are contiguous and disjoint. FP64 accumulation, FP32 output. */
int ck_gemm_backward_input_accum64_f32(const float *d_output, const float *weight,
                                       float *d_input, int tokens, int input_width,
                                       int output_width);

/* Optimizer / gradient update kernels used by v7 train runtime. */
void adamw_update_f32(const float *grad,
                      float *weight,
                      float *m,
                      float *v,
                      size_t numel,
                      float lr,
                      float beta1,
                      float beta2,
                      float eps,
                      float weight_decay,
                      int step);

void adamw_clip_update_multi_f32(float *const *grads,
                                 float *const *weights,
                                 float *const *m_states,
                                 float *const *v_states,
                                 const size_t *numels,
                                 int tensor_count,
                                 float lr,
                                 float beta1,
                                 float beta2,
                                 float eps,
                                 float weight_decay,
                                 float max_grad_norm,
                                 int step);

void gradient_accumulate_f32(float *dst, const float *src, size_t numel);
void gradient_accumulate_multi_f32(float *const *dsts,
                                   const float *const *srcs,
                                   const size_t *numels,
                                   int tensor_count);
void gradient_scale_f32(float *grad, size_t numel, float scale);
float gradient_clip_norm_f32(float *grad, size_t numel, float max_norm);
float gradient_global_norm_multi_f32(const float *const *grads,
                                     const size_t *numels,
                                     int tensor_count);

	// Reference BF16 GEMM (A/B/bias in BF16, output BF16).
void gemm_blocked_serial_bf16(const uint16_t *A,
                              const uint16_t *B,
                              const uint16_t *bias,
                              uint16_t *C,
                              int M, int N, int K);

// BF16 storage, FP32 gradient accumulation for linear backward.
void gemm_backward_bf16_mixed(const uint16_t *d_output,
                              const uint16_t *input,
                              const uint16_t *weight,
                              float *d_input,
                              float *d_weight,
                              float *d_bias,
                              int tokens,
                              int in_dim,
                              int out_dim);

void gemm_nt_f16(const float *A,
                 const void *B,
                 const float *bias,
                 float *C,
                 int M, int N, int K);
// FP16 weights with FP32 activations retained through the dot product.
void gemm_nt_f16_fp32_input(const float *A, const void *B, const float *bias,
                            float *C, int M, int N, int K);
// SIMD lane count used by the compile-time llama-compatible FP16 dot provider.
int ck_gemm_nt_f16_simd_lanes(void);

// Diagnostic oracle backed by the dynamically loaded ggml mul_mat graph.
// Returns zero instead of falling back when the independent oracle is unavailable.
int ck_gemm_nt_f16_ggml_oracle(const float *A,
                               const void *B,
                               const float *bias,
                               float *C,
                               int M, int N, int K);

void gemm_nt_f16_clipped(const float *A,
                         const void *B,
                         const float *bias,
                         const float *input_min,
                         const float *input_max,
                         const float *output_min,
                         const float *output_max,
                         float *C,
                         int M, int N, int K);
void gemm_nt_f16_clipped_n8(const float *A,
                            const void *B,
                            const float *bias,
                            const float *input_min,
                            const float *input_max,
                            const float *output_min,
                            const float *output_max,
                            float *C,
                            int M, int N, int K);

void gemv_bf16(float *y,
               const void *W,
               const float *x,
               int M, int K);
void gemv_bf16_parallel_dispatch(float *y,
                                 const void *W,
                                 const float *x,
                                 int M, int K);
void gemv_bf16_bf16_storage(float *y,
                            const void *W,
                            const float *x,
                            int M, int K);
void gemv_bf16_bf16_storage_parallel_dispatch(float *y,
                                               const void *W,
                                               const float *x,
                                               int M, int K);

void gemm_nt_bf16(const float *A,
                  const void *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K);
void gemm_nt_bf16_row_range(const float *A,
                            const void *B,
                            const float *bias,
                            float *C,
                            int M, int N, int K,
                            int row_begin, int row_end);
void gemm_nt_bf16_parallel_dispatch(const float *A,
                                    const void *B,
                                    const float *bias,
                                    float *C,
                                    int M, int N, int K);
void gemm_nt_bf16_bf16_storage(const float *A,
                                const void *B,
                                const float *bias,
                                float *C,
                                int M, int N, int K);
void gemm_nt_bf16_bf16_storage_row_range(const float *A,
                                          const void *B,
                                          const float *bias,
                                          float *C,
                                          int M, int N, int K,
                                          int row_begin, int row_end);
void gemm_nt_bf16_bf16_storage_parallel_dispatch(const float *A,
                                                  const void *B,
                                                  const float *bias,
                                                  float *C,
                                                  int M, int N, int K);
void gemm_nt_bf16_accurate_storage(const float *A,
                                   const void *B,
                                   const float *bias,
                                   float *C,
                                   int M, int N, int K);
void gemm_nt_bf16_accurate_storage_row_range(const float *A,
                                              const void *B,
                                              const float *bias,
                                              float *C,
                                              int M, int N, int K,
                                              int row_begin, int row_end);
void gemm_nt_bf16_accurate_storage_parallel_dispatch(const float *A,
                                                       const void *B,
                                                       const float *bias,
                                                       float *C,
                                                       int M, int N, int K);

void gemm_nt_bf16_native_bf16_storage(const float *A,
                                      const void *B,
                                      const float *bias,
                                      float *C,
                                      int M, int N, int K);
void gemm_nt_bf16_amx_bf16_storage(const float *A,
                                    const void *B,
                                    const float *bias,
                                    float *C,
                                    int M, int N, int K);
void gemm_nt_bf16_amx_bf16_storage_workspace(const float *A,
                                              const void *B,
                                              const float *bias,
                                              float *C,
                                              int M, int N, int K,
                                              uint16_t *a_bf16,
                                              size_t a_bf16_bytes);
void gemm_nt_bf16_prefill_shape_safe_bf16_storage(const float *A,
                                                   const void *B,
                                                   const float *bias,
                                                   float *C,
                                                   int M, int N, int K);
void gemm_nt_bf16_prefill_shape_safe_bf16_storage_workspace(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K, uint16_t *a_bf16, size_t a_bf16_bytes);
void gemm_nt_bf16_pytorch_onednn_brgemm_bf16_storage(const float *A,
                                                       const void *B,
                                                       const float *bias,
                                                       float *C,
                                                       int M, int N, int K);
void gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K);
void gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace(
    const float *A, const void *B, const float *bias, float *C,
    int M, int N, int K,
    uint16_t *input_bf16, size_t input_bf16_bytes,
    uint16_t *output_bf16, size_t output_bf16_bytes,
    uint16_t *bias_bf16, size_t bias_bf16_bytes);
void patch_projection_bf16_pytorch_onednn_conv3d_storage(
    const float *input, const void *weights, const float *bias, float *output,
    int batch, int out_channels, int in_channels, int temporal,
    int patch_h, int patch_w);
void patch_projection_image_bf16_pytorch_onednn_conv3d_storage(
    const float *image, const void *weights_t0, const void *weights_t1,
    const float *bias, float *output, int channels, int image_h, int image_w,
    int patch_size, int out_channels, int merge_size);

void patch_projection_image_bf16_native_storage(
    const float *image, const void *weights_t0, const void *weights_t1,
    const float *bias, float *output, int channels, int image_h, int image_w,
    int patch_size, int out_channels, int merge_size);
int ck_gemm_bf16_amx_available(void);
float ck_attention_pytorch_sdpa_scale_f32(int head_dim);
size_t attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
    int q_tokens, int kv_tokens, int head_dim);
int attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int q_tokens, int kv_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    void *workspace, size_t workspace_bytes);
int attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int tokens,
    int head_dim, int aligned_head_dim,
    void *workspace, size_t workspace_bytes);
void attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens);
void attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage_token_output(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens);
int ck_gemm_bf16_fp32out_amx_raw(const uint16_t *A,
                                 const uint16_t *B,
                                 float *C,
                                 int M, int N, int K,
                                 int accumulate);

// =============================================================================
// Quantized (GGML-style) GEMM/GEMV helpers
// =============================================================================
//
// These kernels are used for weight-only quantized inference (e.g. Q4_K_M).
// The "NT" wrapper matches the engine's common layout:
//   A: [M x K] fp32 (token-major)
//   B: [N x K] quantized (row-major by output channel)
//   C: [M x N] fp32
//
// NOTE: Q4_K requires K to be a multiple of 256 (QK_K).

void gemv_q4_k(float *y,
               const void *W,
               const float *x,
               int M, int K);

void gemm_q4_k(float *Y,
               const void *W,
               const float *X,
               int M, int N, int K);

void gemm_nt_q4_k(const float *A,
                  const void *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K);

void dequant_q4_k_row(const void *src, float *dst, size_t n_elements);
void dequant_q5_k_row(const void *src, float *dst, size_t n_elements);

void gemv_q6_k(float *y,
               const void *W,
               const float *x,
               int M, int K);

void gemm_q6_k(float *Y,
               const void *W,
               const float *X,
               int M, int N, int K);

void gemm_nt_q6_k(const float *A,
                  const void *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K);

// Simple quant GEMM (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0)
void gemm_nt_q4_0(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q4_1(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_0(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_1(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_1_q8_1(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
/* Exactly two rows; each packed Q5_1 weight block is reused for both rows. */
void gemm_nt_q5_1_q8_1_m2(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_1_q8_1_ref(const void *A_q8, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_k(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_k_q8_k(const void *A_q8, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q5_k_q8_k_m2(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q8_0(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q8_0_q8_0_contract(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);
void gemm_nt_q8_0_q8_0_contract_m2(const float *A, const void *B, const float *bias, float *C, int M, int N, int K);

// GEMV versions (for decode mode - single token)
void gemv_q4_0(float *y, const void *W, const float *x, int M, int K);
void gemv_q5_0(float *y, const void *W, const float *x, int M, int K);
void gemv_q5_1(float *y, const void *W, const float *x, int M, int K);
void gemv_q5_1_q8_1(float *y, const void *W, const float *x, int M, int K);
void gemv_q5_1_q8_1_ref(float *y, const void *W, const void *x_q8, int M, int K);
void quantize_row_q8_1(const float *x, void *y, int k);
const char *ck_quantize_row_q8_1_provider_name(void);
const char *ck_q5_1_q8_1_provider_name(void);
void gemv_q5_k(float *y, const void *W, const float *x, int M, int K);
void gemv_q5_k_q8_k(float *y, const void *W, const void *x_q8, int M, int K);
const char *ck_q5_k_provider_name(void);
void gemv_q8_0(float *y, const void *W, const float *x, int M, int K);
void gemv_q8_0_q8_0_contract(float *y, const void *W, const float *x, int M, int K);
void gemv_q8_0_q8_0_x4(float *y, const void *W, const void *x_q8, int M, int K);

/* Parallel Q5_0 versions - caller provides ith/nth from OpenMP region */
void gemv_q5_0_parallel(float *y, const void *W, const float *x,
                        int M, int K, int ith, int nth);
void gemv_q5_0_parallel_simd(float *y, const void *W, const float *x,
                              int M, int K, int ith, int nth);

void dequant_q6_k_row(const void *src, float *dst, size_t n_elements);

// Simple quant dequantization (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0)
void dequant_q4_0_row(const void *src, float *dst, size_t n_elements);
void dequant_q4_1_row(const void *src, float *dst, size_t n_elements);
void dequant_q5_0_row(const void *src, float *dst, size_t n_elements);
void dequant_q5_1_row(const void *src, float *dst, size_t n_elements);
void dequant_q8_0_row(const void *src, float *dst, size_t n_elements);

// ============================================================================
// INT8 ACTIVATION KERNELS
// ============================================================================

// Q8_0 quantization (32 elements per block, 34 bytes: 2-byte scale + 32 int8)
void quantize_row_q8_0(const float *x, void *y, int k);

// Batch Q8_0 quantization (row-major output for GEMM compatibility)
// Output: each row at offset row * ((k/32) * 34) bytes
void quantize_batch_q8_0(const float *x, void *y, int num_rows, int k);

// Q5_0 weights x Q8_0 activations
void gemv_q5_0_q8_0(float *y, const void *W, const void *x_q8, int M, int K);
const char *ck_q5_0_q8_0_provider_name(void);

// Q8_0 weights x Q8_0 activations
void gemv_q8_0_q8_0(float *y, const void *W, const void *x_q8, int M, int K);

// Fused GEMV: quantize(FP32->Q8_0) + GEMV(Q5_0 weights) + bias add
void gemv_fused_q5_0_bias_dispatch(float *y, const void *W, const float *x,
                                    const float *bias, int M, int K);

// Fused GEMV: quantize(FP32->Q8_0) + GEMV(Q8_0 weights) + bias add
void gemv_fused_q8_0_bias_dispatch(float *y, const void *W, const float *x,
                                    const float *bias, int M, int K);

// Q8_K quantization (256 elements per block, super-block format)
void quantize_row_q8_k(const float *x, void *y, int k);

// Batch Q8_K quantization (row-major output for GEMM compatibility)
void quantize_batch_q8_k(const float *x, void *y, int num_rows, int k);
void quantize_batch_q8_k_4row_nearest_even(const float *x, void *y,
                                            int num_rows, int k);

void gemv_q4_k_q8_k(float *y,
                    const void *W,
                    const void *x_q8,
                    int M, int K);

/* Reference implementation (no SIMD) - for testing/comparison */
void gemv_q4_k_q8_k_ref(float *y,
                        const void *W,
                        const void *x_q8,
                        int M, int K);

/* Parallel version: receives ith (thread index) and nth (total threads).
 * OpenMP is at orchestration level, kernel processes only rows [r0, r1). */
void gemv_q4_k_q8_k_parallel(float *y,
                             const void *W,
                             const void *x_q8,
                             int M, int K,
                             int ith, int nth);

/* Parallel SIMD version: combines AVX with parallel row splitting.
 * Includes row-ahead prefetching to hide memory latency (~50-70ns).
 * This is the fastest option for multi-threaded decode. */
void gemv_q4_k_q8_k_parallel_simd(float *y,
                                   const void *W,
                                   const void *x_q8,
                                   int M, int K,
                                   int ith, int nth);

void gemm_q4_k_q8_k(float *Y,
                    const void *W,
                    const void *X_q8,
                    int M, int N, int K);

void gemm_nt_q4_k_q8_k(const void *A_q8,
                       const void *B,
                       const float *bias,
                       float *C,
                       int M, int N, int K);

// Q6_K x Q8_K quantized kernels
void vec_dot_q6_k_q8_k(int n, float *s, const void *vx, const void *vy);

void gemv_q6_k_q8_k(float *y,
                    const void *W,
                    const void *x_q8,
                    int M, int K);
const char *ck_q6_k_q8_k_provider_name(void);
const char *ck_q6_k_prepared_provider_name(void);

/* Parallel Q6_K versions - caller provides ith/nth from OpenMP region */
void gemv_q6_k_q8_k_parallel(float *y, const void *W, const void *x_q8,
                              int M, int K, int ith, int nth);
void gemv_q6_k_q8_k_parallel_simd(float *y, const void *W, const void *x_q8,
                                   int M, int K, int ith, int nth);

void gemm_q6_k_q8_k(float *Y,
                    const void *W,
                    const void *X_q8,
                    int M, int N, int K);

void gemm_nt_q6_k_q8_k(const void *A_q8,
                       const void *B,
                       const float *bias,
                       float *C,
                       int M, int N, int K);

void gemm_nt_q6_k_q8_k_tile(const void *A_q8,
                            const void *B,
                            const float *bias,
                            float *C,
                            int M, int N, int K,
                            int m0, int m1,
                            int n0, int n1);

void gemm_nt_q6_k_q8_k_m4_tile(const void *A_q8,
                                const void *B,
                                const float *bias,
                                float *C,
                                int M, int N, int K,
                                int m0, int m1,
                                int n0, int n1);

void gemm_nt_q6_k_q8_k_m2(const void *A_q8, const void *B,
                           const float *bias, float *C, int M, int N, int K);

void gemm_nt_q6_k_q8_k_tiled(const void *A_q8,
                             const void *B,
                             const float *bias,
                             float *C,
                             int M, int N, int K);

void gemm_nt_q8_0_q8_0(const void *A_q8,
                       const void *B,
                       const float *bias,
                       float *C,
                       int M, int N, int K);

void gemm_nt_q8_0_q8_0_m2n4(const void *A_q8,
                            const void *B,
                            const float *bias,
                            float *C,
                            int M, int N, int K);
void gemm_nt_q8_0_q8_0_m2n4_tile(const void *A_q8,
                                 const void *B,
                                 const float *bias,
                                 float *C,
                                 int M, int N, int K, int ldc);

// GEMM_NN: C[M,N] = A[M,K] @ B[K,N] + bias[N]
// B is stored row-major as [K,N] (no transpose on B)
// Used for backward d_input = d_output @ W
void gemm_nn_parallel(const float *A,
                      const float *B,
                      const float *bias,
                      float *C,
                      int M, int N, int K);

void gemm_nn_avx512(const float *A,
                    const float *B,
                    const float *bias,
                    float *C,
                    int M, int N, int K);

/* ISA-neutral wrapper (dispatches to the best compiled SIMD path). */
void gemm_nn_simd(const float *A,
                  const float *B,
                  const float *bias,
                  float *C,
                  int M, int N, int K);

void gemm_nn_blocked(const float *A,
                     const float *B,
                     const float *bias,
                     float *C,
                     int M, int N, int K);

// Head-major output projection (reads attention output directly, no flatten)
// Reads attn_out [num_heads, tokens, head_dim] with strided access
void ck_gemm_nt_head_major_q5_0(const float *attn_out,
                                  const void *wo,
                                  const float *bias,
                                  float *output,
                                  int tokens,
                                  int embed_dim,
                                  int num_heads,
                                  int head_dim);

void ck_gemm_nt_head_major_q8_0(const float *attn_out,
                                  const void *wo,
                                  const float *bias,
                                  float *output,
                                  int tokens,
                                  int embed_dim,
                                  int num_heads,
                                  int head_dim);

/* Exact physical-layout providers. Logical values and reduction order are unchanged. */
void ck_layout_token_to_head_f32(const float *src, float *dst,
                                 int tokens, int heads, int head_dim);
void ck_layout_head_to_token_f32(const float *src, float *dst,
                                 int heads, int tokens, int head_dim);

// GEMM_TN: C[M,N] = A[K,M].T @ B[K,N] + bias[N]
// A is stored row-major as [K,M], B is stored row-major as [K,N]
// Used for backward d_W = d_output.T @ input
void gemm_tn_parallel(const float *A,
                      const float *B,
                      const float *bias,
                      float *C,
                      int M, int N, int K);

void gemm_tn_avx512(const float *A,
                    const float *B,
                    const float *bias,
                    float *C,
                    int M, int N, int K);

void gemm_tn_blocked(const float *A,
                     const float *B,
                     const float *bias,
                     float *C,
                     int M, int N, int K);

// Fused GEMM operations (GEMM + bias + activation in one pass)
void gemm_bias_relu_fused(const float *A,
                          const float *B,
                          const float *bias,
                          float *C,
                          int M, int N, int K);

void gemm_bias_gelu_fused(const float *A,
                          const float *B,
                          const float *bias,
                          float *C,
                          int M, int N, int K);

void gemm_bias_silu_fused(const float *A,
                          const float *B,
                          const float *bias,
                          float *C,
                          int M, int N, int K);

// Fused GEMM + SwiGLU (LLaMA/SmolLM MLP gate+up projection)
// Computes: output = SiLU(x @ W_gate + b_gate) * (x @ W_up + b_up)
// Two GEMMs + SwiGLU fused into one pass - intermediates stay in registers
void gemm_swiglu_fused(const float *x,
                       const float *W_gate,
                       const float *W_up,
                       const float *b_gate,  // can be NULL
                       const float *b_up,    // can be NULL
                       float *output,
                       int M, int N, int K);

// =============================================================================
// Fully Fused MLP Decode Kernels (T=1 token generation)
// =============================================================================
// These kernels fuse the ENTIRE MLP block: Gate + Up + SwiGLU + Down
// Key benefit: Intermediate swiglu values stay in L1/L2, never touch DRAM
// Target: AVX-512 / Intel Xeon 5th Gen (Sapphire/Emerald Rapids)

// Version 1: Tiled fusion with thread-local accumulators
// Best for: Small number of cores, when critical section overhead is low
void fused_mlp_swiglu_decode(
    const float *x,           // [D] input
    const float *W_gate,      // [Hff, D] gate projection
    const float *W_up,        // [Hff, D] up projection
    const float *W_down,      // [D, Hff] down projection
    const float *b_gate,      // [Hff] or NULL
    const float *b_up,        // [Hff] or NULL
    const float *b_down,      // [D] or NULL
    float *output,            // [D] output
    int D,                    // hidden dimension
    int Hff);                 // intermediate dimension

// Version 2: Two-phase (swiglu then down projection)
// Best for: Many cores (24+), avoids critical section, better parallelism
void fused_mlp_swiglu_decode_v2(
    const float *x,
    const float *W_gate,
    const float *W_up,
    const float *W_down,
    const float *b_gate,
    const float *b_up,
    const float *b_down,
    float *output,
    int D,
    int Hff);

// Version 3: Tiled with atomic accumulation
// Best for: Large L2 cache (2MB+), good cache reuse
void fused_mlp_swiglu_decode_tiled(
    const float *x,
    const float *W_gate,
    const float *W_up,
    const float *W_down,
    const float *b_gate,
    const float *b_up,
    const float *b_down,
    float *output,
    int D,
    int Hff);

/* ============================================================================
 * PREFILL FUSION KERNELS
 * ============================================================================
 * These kernels fuse operations for prefill (large batch/sequence) to avoid
 * writing intermediate activations to DRAM. Fusion helps when activations
 * exceed L3 cache size.
 *
 * For decode (single token), use the non-fused kernels as activations
 * easily fit in L2 cache anyway.
 */

/**
 * @brief Fused RMSNorm + QKV projection for prefill
 *
 * Tiles along token dimension to keep intermediate x_norm in L2 cache.
 * Avoids ~7MB DRAM traffic per layer for seq_len=1024, hidden=896.
 *
 * @param scratch Temporary buffer from fused_rmsnorm_qkv_scratch_size()
 */
void fused_rmsnorm_qkv_prefill(
    const float *x,        /* [seq_len × hidden] input */
    const float *gamma,    /* [hidden] RMSNorm weights */
    const float *Wq,       /* [q_dim × hidden] Q weights (transposed) */
    const float *Wk,       /* [kv_dim × hidden] K weights (transposed) */
    const float *Wv,       /* [kv_dim × hidden] V weights (transposed) */
    float *Q,              /* [seq_len × q_dim] output */
    float *K,              /* [seq_len × kv_dim] output */
    float *V,              /* [seq_len × kv_dim] output */
    int seq_len,
    int hidden,
    int q_dim,
    int kv_dim,
    float eps,
    float *scratch);

/**
 * @brief Fused RMSNorm + QKV projection for prefill (head-major outputs)
 *
 * Writes Q as [num_heads, seq_len, aligned_head_dim] and K/V with stride
 * kv_stride_tokens for KV-cache compatibility.
 */
void fused_rmsnorm_qkv_prefill_head_major(
    const float *x,
    const float *gamma,
    const float *Wq, const float *Bq,
    const float *Wk, const float *Bk,
    const float *Wv, const float *Bv,
    float *Q,
    float *K,
    float *V,
    int seq_len,
    int embed_dim,
    int aligned_embed_dim,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    float eps,
    float *scratch);

/**
 * @brief Fused RMSNorm + QKV projection for prefill (head-major, Q8 activations)
 *
 * Supports Q5_0 or Q8_0 weights with Q8_0 activations.
 */
void fused_rmsnorm_qkv_prefill_head_major_quant(
    const float *x,
    const float *gamma,
    const void *Wq, const float *Bq, CKDataType wq_dt,
    const void *Wk, const float *Bk, CKDataType wk_dt,
    const void *Wv, const float *Bv, CKDataType wv_dt,
    float *Q,
    float *K,
    float *V,
    int seq_len,
    int embed_dim,
    int aligned_embed_dim,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    float eps,
    void *scratch);

/** @brief Unfused version for benchmarking comparison */
void unfused_rmsnorm_qkv_prefill(
    const float *x,
    const float *gamma,
    const float *Wq,
    const float *Wk,
    const float *Wv,
    float *x_norm,         /* [seq_len × hidden] intermediate buffer */
    float *Q,
    float *K,
    float *V,
    int seq_len,
    int hidden,
    int q_dim,
    int kv_dim,
    float eps);

/** @brief Get scratch buffer size for fused_rmsnorm_qkv_prefill */
size_t fused_rmsnorm_qkv_scratch_size(int hidden);

/** @brief Get scratch buffer size for fused_rmsnorm_qkv_prefill_head_major_quant */
size_t fused_rmsnorm_qkv_prefill_head_major_quant_scratch_size(int aligned_embed_dim);

/**
 * @brief Fused MLP (Gate + Up + SwiGLU + Down) for prefill
 *
 * Tiles along token dimension to keep gate/up/hidden in L3 cache.
 *
 * @param scratch Temporary buffer from fused_mlp_swiglu_scratch_size()
 */
void fused_mlp_swiglu_prefill(
    const float *x,        /* [seq_len × hidden] input */
    const float *W_gate,   /* [intermediate × hidden] (transposed) */
    const float *W_up,     /* [intermediate × hidden] (transposed) */
    const float *W_down,   /* [hidden × intermediate] (transposed) */
    float *output,         /* [seq_len × hidden] output */
    int seq_len,
    int hidden,
    int intermediate,
    float *scratch);

/**
 * @brief Fused MLP (Gate + Up + SwiGLU + Down) for prefill with biases
 */
void fused_mlp_swiglu_prefill_bias(
    const float *x,
    const float *W_gate,
    const float *W_up,
    const float *W_down,
    const float *B_gate,
    const float *B_up,
    const float *B_down,
    float *output,
    int seq_len,
    int hidden,
    int intermediate,
    float *scratch);

/** @brief Get scratch buffer size for fused_mlp_swiglu_prefill */
size_t fused_mlp_swiglu_scratch_size(int intermediate);

/**
 * @brief Quantized fused MLP for prefill (W1=gate+up, W2=down)
 *
 * W1 uses Q8_0 activations (Q5_0/Q8_0 weights), W2 uses Q8_K activations
 * (Q4_K/Q6_K weights).
 */
void fused_mlp_swiglu_prefill_w1w2_quant(
    const float *x,
    const void *W1,
    const float *B1,
    CKDataType w1_dt,
    const void *W2,
    const float *B2,
    CKDataType w2_dt,
    float *output,
    int seq_len,
    int embed_dim,
    int aligned_embed_dim,
    int intermediate_dim,
    int aligned_intermediate_dim,
    void *scratch);

/** @brief Get scratch buffer size for fused_mlp_swiglu_prefill_w1w2_quant */
size_t fused_mlp_swiglu_prefill_w1w2_quant_scratch_size(int aligned_embed_dim,
                                                        int aligned_intermediate_dim);

// High-performance GEMM microkernel with 8x8 register blocking
// Inspired by oneDNN/BLIS - keeps all 64 accumulator values in registers
// C[M,N] = A[M,K] @ B[K,N] or C[M,N] = A[M,K] @ B[N,K].T
// B_transposed: 0 = B is [K,N], 1 = B is [N,K] (transposed, common in NN weights)
void gemm_microkernel(const float *A,
                      const float *B,
                      float *C,
                      int M, int N, int K,
                      int B_transposed);

// Cache-blocked GEMM using 8x8 microkernels (B not transposed)
void gemm_microkernel_blocked(const float *A,
                              const float *B,
                              float *C,
                              int M, int N, int K);

// Cache-blocked GEMM for B transposed (common in NN)
void gemm_microkernel_blocked_bt(const float *A,
                                 const float *B,
                                 float *C,
                                 int M, int N, int K);

// Optimized GEMM with matrix packing (best for large matrices)
// Packs A and B into contiguous layouts for optimal cache access
void gemm_microkernel_packed(const float *A,
                             const float *B,
                             float *C,
                             int M, int N, int K);

// LayerNorm forward kernels, copied from C-Transformer.
void layernorm_naive_serial(const float *input,
                            const float *gamma,
                            const float *beta,
                            float *output,
                            float *mean_cache,
                            float *rstd_cache,
                            int tokens, int d_model, int aligned_embed_dim,
                            float eps);

void layernorm_forward_rolled_slice(const float *__restrict input_slice_base,
                                    const float *__restrict gamma,
                                    const float *__restrict beta,
                                    float *__restrict output_slice_base,
                                    float *__restrict mean_cache_slice,
                                    float *__restrict rstd_cache_slice,
                                    int num_tokens_in_slice,
                                    int d_model,
                                    int aligned_embed_dim,
                                    float eps);

/* BF16 LayerNorm forward (rolled) - caller provides scratch buffers */
void layernorm_forward_rolled_slice_bf16(const uint16_t *__restrict input_slice_base,
                                         const float *__restrict gamma,
                                         const float *__restrict beta,
                                         uint16_t *__restrict output_slice_base,
                                         float *__restrict mean_cache_slice,
                                         float *__restrict rstd_cache_slice,
                                         int num_tokens_in_slice,
                                         int d_model,
                                         int aligned_embed_dim,
                                         float eps,
                                         float *scratch_input,   /* [num_tokens * aligned_embed_dim] */
                                         float *scratch_output); /* [num_tokens * aligned_embed_dim] */

void layernorm_forward_unrolled_slice(const float *__restrict input_slice_base,
                                      const float *__restrict gamma,
                                      const float *__restrict beta,
                                      float *__restrict output_slice_base,
                                      float *__restrict mean_cache_slice,
                                      float *__restrict rstd_cache_slice,
                                      int num_tokens_in_slice,
                                      int d_model,
                                      float eps);

/* BF16 LayerNorm forward (unrolled) - caller provides scratch buffers */
void layernorm_forward_unrolled_slice_bf16(const uint16_t *__restrict input_slice_base,
                                           const float *__restrict gamma,
                                           const float *__restrict beta,
                                           uint16_t *__restrict output_slice_base,
                                           float *__restrict mean_cache_slice,
                                           float *__restrict rstd_cache_slice,
                                           int num_tokens_in_slice,
                                           int d_model,
                                           float eps,
                                           float *scratch_input,   /* [num_tokens * d_model] */
                                           float *scratch_output); /* [num_tokens * d_model] */

void layernorm_naive_serial_matched_precision(const float *input,
                                              const float *gamma,
                                              const float *beta,
                                              float *output,
                                              float *mean_cache,
                                              float *rstd_cache,
                                              int tokens, int d_model, float eps);
void layernorm_naive_serial_bf16_storage(const float *input,
                                         const float *gamma,
                                         const float *beta,
                                         float *output,
                                         float *mean_cache,
                                         float *rstd_cache,
                                         int tokens, int d_model, float eps);
void layernorm_pytorch_welford_bf16_storage(const float *input,
                                             const float *gamma,
                                             const float *beta,
                                             float *output,
                                             float *mean_cache,
                                             float *rstd_cache,
                                             int tokens, int d_model, float eps);

void layernorm_backward_kernel(const float *d_output,
                               const float *input,
                               const float *gamma,
                               const float *mean,
                               const float *rstd,
                               float *d_input,
                               float *d_gamma,
                               float *d_beta,
                               int tokens, int d_model, int aligned_embed_dim);

/* BF16 LayerNorm backward - caller provides scratch buffers */
void layernorm_backward_kernel_bf16(const uint16_t *d_output,
                                    const uint16_t *input,
                                    const float *gamma,
                                    const float *mean,
                                    const float *rstd,
                                    uint16_t *d_input,
                                    float *d_gamma,
                                    float *d_beta,
                                    int tokens, int d_model, int aligned_embed_dim,
                                    float *scratch_d_output, /* [tokens * aligned_embed_dim] */
                                    float *scratch_input,    /* [tokens * aligned_embed_dim] */
                                    float *scratch_d_input); /* [tokens * aligned_embed_dim] */

void feature_slice_copy(const float *src,
                        float *dst,
                        int rows,
                        int src_dim,
                        int dst_dim,
                        int dst_feature_offset);

void feature_concat(const float *main_input,
                    const float *branch_input,
                    float *output,
                    int rows,
                    int main_dim,
                    int branch_slice_dim,
                    int num_branch_slices);

// RMSNorm forward/backward kernels.
void rmsnorm_forward(const float *input,
                     const float *gamma,
                     float *output,
                     float *rstd_cache,
                     int tokens,
                     int d_model,
                     int aligned_embed_dim,
                     float eps);
void rmsnorm_forward_parallel_dispatch(
    const float *input,
    const float *gamma,
    float *output,
    float *rstd_cache,
    int tokens,
    int d_model,
    int aligned_embed_dim,
    float eps);
void rmsnorm_forward_fp64_sum(const float *input,
                              const float *gamma,
                              float *output,
                              float *rstd_cache,
                              int tokens,
                              int d_model,
                              int aligned_embed_dim,
                              float eps);
void rmsnorm_forward_llama_production(const float *input,
                                      const float *gamma,
                                      float *output,
                                      float *rstd_cache,
                                      int tokens,
                                      int d_model,
                                      int aligned_embed_dim,
                                      float eps);
void rmsnorm_forward_pytorch_bf16_storage(const float *input,
                                          const float *gamma,
                                          float *output,
                                          float *rstd_cache,
                                          int tokens,
                                          int d_model,
                                          int aligned_embed_dim,
                                          float eps);
void rmsnorm_forward_strided_pytorch_bf16_storage(const float *input,
                                                   const float *gamma,
                                                   float *output,
                                                   float *rstd_cache,
                                                   int tokens,
                                                   int d_model,
                                                   int input_stride,
                                                   int output_stride,
                                                   float eps);
void rmsnorm_forward_qwen3next_pytorch_bf16_storage(const float *input,
                                                     const float *gamma,
                                                     float *output,
                                                     float *rstd_cache,
                                                     int tokens,
                                                     int d_model,
                                                     int aligned_embed_dim,
                                                     float eps);
void rmsnorm_forward_muse_centered_pytorch_bf16_storage(
    const float *input,
    const float *zero_centered_weight,
    float *output,
    float *rstd_cache,
    int tokens,
    int d_model,
    int aligned_embed_dim,
    float eps);
void rmsnorm_forward_muse_weighted_pytorch_bf16_storage(
    const float *input,
    const float *weight,
    float *output,
    float *rstd_cache,
    int tokens,
    int d_model,
    int aligned_embed_dim,
    float eps);
void rmsnorm_forward_muse_unweighted_pytorch_bf16_storage(
    const float *input,
    float *output,
    float *rstd_cache,
    int tokens,
    int d_model,
    int aligned_embed_dim,
    float eps);
void rmsnorm_forward_fp32_square_fp64_sum(const float *input,
                                          const float *gamma,
                                          float *output,
                                          float *rstd_cache,
                                          int tokens,
                                          int d_model,
                                          int aligned_embed_dim,
                                          float eps);
void rmsnorm_forward_strided_f32(const float *input,
                                 const float *gamma,
                                 float *output,
                                 float *rstd_cache,
                                 int tokens,
                                 int d_model,
                                 int input_stride,
                                 int output_stride,
                                 float eps);
void rmsnorm_forward_kv_lora(const float *input,
                             const float *gamma,
                             float *output,
                             float *rstd_cache,
                             int tokens,
                             int d_model,
                             int aligned_embed_dim,
                             float eps);
void rmsnorm_forward_no_weight(const float *input,
                               float *output,
                               float *rstd_cache,
                               int tokens,
                               int d_model,
                               int aligned_embed_dim,
                               float eps);
void rmsnorm_forward_no_weight_llama_production(const float *input,
                                                 float *output,
                                                 float *rstd_cache,
                                                 int tokens,
                                                 int d_model,
                                                 int aligned_embed_dim,
                                                 float eps);
void gemma4_v_norm_forward(const float *input,
                           float *output,
                           float *rstd_cache,
                           int tokens,
                           int num_kv_heads,
                           int head_dim,
                           float eps);
void gemma4_v_norm_forward_parallel_dispatch(const float *input,
                                             float *output,
                                             float *rstd_cache,
                                             int tokens,
                                             int num_kv_heads,
                                             int head_dim,
                                             float eps);

void rmsnorm_backward(const float *d_output,
                      const float *input,
                      const float *gamma,
                      const float *rstd_cache,
                      float *d_input,
                      float *d_gamma,
                      int tokens,
                      int d_model,
                      int aligned_embed_dim);

/* QK norm kernels (Qwen-style per-head RMSNorm before RoPE). */
void qk_norm_forward(float *q,
                     float *k,
                     const float *q_gamma,
                     const float *k_gamma,
                     int num_heads,
                     int num_kv_heads,
                     int num_tokens,
                     int head_dim,
                     float eps);
void qk_norm_forward_parallel_dispatch(float *q,
                                       float *k,
                                       const float *q_gamma,
                                       const float *k_gamma,
                                       int num_heads,
                                       int num_kv_heads,
                                       int num_tokens,
                                       int head_dim,
                                       float eps);
void qk_norm_forward_llama_production_parallel_dispatch(
    float *q,
    float *k,
    const float *q_gamma,
    const float *k_gamma,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    float eps);
void qk_norm_forward_fp64_sum(float *q,
                              float *k,
                              const float *q_gamma,
                              const float *k_gamma,
                              int num_heads,
                              int num_kv_heads,
                              int num_tokens,
                              int head_dim,
                              float eps);
void qk_norm_forward_llama_production(float *q,
                                      float *k,
                                      const float *q_gamma,
                                      const float *k_gamma,
                                      int num_heads,
                                      int num_kv_heads,
                                      int num_tokens,
                                      int head_dim,
                                      float eps);
void qk_norm_forward_pytorch_bf16_storage(float *q,
                                          float *k,
                                          const float *q_gamma,
                                          const float *k_gamma,
                                          int num_heads,
                                          int num_kv_heads,
                                          int num_tokens,
                                          int head_dim,
                                          float eps);
void qk_norm_forward_qwen4_pytorch_bf16_storage(float *q,
                                                float *k,
                                                const float *q_gamma,
                                                const float *k_gamma,
                                                int num_heads,
                                                int num_kv_heads,
                                                int num_tokens,
                                                int head_dim,
                                                float eps);
void qk_norm_forward_muse_unweighted_scaled_pytorch_bf16_storage(
    float *q,
    float *k,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    float eps,
    float q_scale);
void qk_norm_forward_prefill_exact(float *q, float *k,
                                   const float *q_gamma, const float *k_gamma,
                                   int num_heads, int num_kv_heads,
                                   int num_tokens, int head_dim, float eps);
void qk_norm_forward_decode_exact(float *q, float *k,
                                  const float *q_gamma, const float *k_gamma,
                                  int num_heads, int num_kv_heads,
                                  int num_tokens, int head_dim, float eps);
void q_norm_forward(float *q,
                    const float *q_gamma,
                    int num_heads,
                    int num_tokens,
                    int head_dim,
                    float eps);


void gemma4_per_layer_prepare_forward(float *per_layer_input,
                                      const float *hidden,
                                      const int32_t *token_ids,
                                      const void *per_layer_token_emb,
                                      const uint16_t *per_layer_model_proj,
                                      const float *per_layer_proj_norm,
                                      int tokens,
                                      int num_layers,
                                      int embed_dim,
                                      int per_layer_dim,
                                      int vocab_size,
                                      float eps);

void gemma4_per_layer_prepare_q6_k_forward(float *per_layer_input,
                                      const float *hidden,
                                      const int32_t *token_ids,
                                      const void *per_layer_token_emb,
                                      const uint16_t *per_layer_model_proj,
                                      const float *per_layer_proj_norm,
                                      int tokens,
                                      int num_layers,
                                      int embed_dim,
                                      int per_layer_dim,
                                      int vocab_size,
                                      float eps);

void gemma4_per_layer_prepare_q8_0_forward(float *per_layer_input,
                                      const float *hidden,
                                      const int32_t *token_ids,
                                      const void *per_layer_token_emb,
                                      const uint16_t *per_layer_model_proj,
                                      const float *per_layer_proj_norm,
                                      int tokens,
                                      int num_layers,
                                      int embed_dim,
                                      int per_layer_dim,
                                      int vocab_size,
                                      float eps);

void gemma4_per_layer_prepare_bf16_forward(float *per_layer_input,
                                           const float *hidden,
                                           const int32_t *token_ids,
                                           const uint16_t *per_layer_token_emb,
                                           const uint16_t *per_layer_model_proj,
                                           const float *per_layer_proj_norm,
                                           int tokens,
                                           int num_layers,
                                           int embed_dim,
                                           int per_layer_dim,
                                           int vocab_size,
                                           float eps);

void gemma4_per_layer_embed_forward(float *hidden,
                                    const float *per_layer_input,
                                    const float *inp_gate,
                                    const float *proj,
                                    const float *post_norm,
                                    const float *out_scale,
                                    int tokens,
                                    int layer,
                                    int num_layers,
                                    int embed_dim,
                                    int per_layer_dim,
                                    float eps,
                                    const int *segment_lengths,
                                    int num_segments,
                                    int singleton_tail);

void assistant_layer_scale_forward(float *hidden,
                                   const float *scale,
                                   int tokens,
                                   int embed_dim);

void gemma4_final_logit_softcap_forward(float *logits,
                                        int tokens,
                                        int vocab_size,
                                        float cap);
void final_logit_scale_f32(float *logits,
                           int tokens,
                           int vocab_size,
                           float scale);
void final_logit_scale_muse_pytorch_bf16_storage(float *logits,
                                                  int tokens,
                                                  int vocab_size,
                                                  float scale);
void final_logit_softcap_muse_pytorch_bf16_storage(float *logits,
                                                    int tokens,
                                                    int vocab_size,
                                                    float cap);
void qk_norm_backward(const float *d_q_out,
                      const float *d_k_out,
                      const float *q_in,
                      const float *k_in,
                      const float *q_gamma,
                      const float *k_gamma,
                      float *d_q_in,
                      float *d_k_in,
                      float *d_q_gamma,
                      float *d_k_gamma,
                      int num_heads,
                      int num_kv_heads,
                      int num_tokens,
                      int head_dim,
                      float eps);

/* Last selected qk_norm_backward ISA: scalar=0, avx=1, avx2=2, avx_vnni=3. */
int qk_norm_backward_last_isa(void);

void rmsnorm_forward_bf16(const uint16_t *input,
                          const float *gamma,
                          uint16_t *output,
                          float *rstd_cache,
                          int tokens,
                          int d_model,
                          int aligned_embed_dim,
                          float eps);

void rmsnorm_backward_bf16(const uint16_t *d_output,
                           const uint16_t *input,
                           const float *gamma,
                           const float *rstd_cache,
                           uint16_t *d_input,
                           float *d_gamma,
                           int tokens,
                           int d_model,
                           int aligned_embed_dim);

/* INT8 RMSNorm forward - caller provides scratch buffers */
void rmsnorm_forward_int8(const int8_t *input,
                          const float *gamma,
                          int8_t *output,
                          float *rstd_cache,
                          int tokens,
                          int d_model,
                          int aligned_embed_dim,
                          float eps,
                          float *scratch_input,   /* [tokens * aligned_embed_dim] */
                          float *scratch_output); /* [tokens * aligned_embed_dim] */

/* INT8 RMSNorm backward - caller provides scratch buffers */
void rmsnorm_backward_int8(const int8_t *d_output,
                           const int8_t *input,
                           const float *gamma,
                           const float *rstd_cache,
                           int8_t *d_input,
                           float *d_gamma,
                           int tokens,
                           int d_model,
                           int aligned_embed_dim,
                           float *scratch_d_output, /* [tokens * aligned_embed_dim] */
                           float *scratch_input,    /* [tokens * aligned_embed_dim] */
                           float *scratch_d_input); /* [tokens * aligned_embed_dim] */

/* INT4 RMSNorm forward - caller provides scratch buffers */
void rmsnorm_forward_int4(const uint8_t *input,
                          const float *gamma,
                          uint8_t *output,
                          float *rstd_cache,
                          int tokens,
                          int d_model,
                          int aligned_embed_dim,
                          float eps,
                          float *scratch_input,   /* [tokens * aligned_embed_dim] */
                          float *scratch_output); /* [tokens * aligned_embed_dim] */

/* INT4 RMSNorm backward - caller provides scratch buffers */
void rmsnorm_backward_int4(const uint8_t *d_output,
                           const uint8_t *input,
                           const float *gamma,
                           const float *rstd_cache,
                           uint8_t *d_input,
                           float *d_gamma,
                           int tokens,
                           int d_model,
                           int aligned_embed_dim,
                           float *scratch_d_output, /* [tokens * aligned_embed_dim] */
                           float *scratch_input,    /* [tokens * aligned_embed_dim] */
                           float *scratch_d_input); /* [tokens * aligned_embed_dim] */

// GELU forward kernel (fast approximation), copied from C-Transformer.
void gelu_fast_inplace(float *data, size_t n);

// Scalar-only exact GELU forward using standard library tanhf.
// Slower but provides maximum accuracy. Used by BF16 wrapper.
void gelu_exact_inplace(float *data, size_t n);
void gelu_erf_fp64_f32_inplace(float *data, size_t n);
void gelu_erf_fp64_f32_parallel_dispatch(float *data, size_t n);
void gelu_pytorch_erf_f32_inplace(float *data, size_t n);

// GGML-compatible GELU forward matching llama.cpp's FP16 table semantics.
void gelu_ggml_inplace(float *data, size_t n);
void gelu_pytorch_tanh_bf16_storage(float *data, size_t n);
void gelu_erf_bf16_storage(float *data, size_t n);
void gelu_pytorch_erf_sleef_bf16_storage(float *data, size_t n);

// GELU backward using tanh-based derivative (vectorized, uses fast tanh approx).
void gelu_backward_exact(const float *input,
                         const float *d_output,
                         float *d_input,
                         size_t n);

// Scalar-only exact GELU backward using standard library tanhf.
// Slower but provides maximum accuracy. Used by BF16 wrapper.
void gelu_backward_scalar(const float *input,
                          const float *d_output,
                          float *d_input,
                          size_t n);

void gelu_backward_fast(const float *input,
                        const float *d_output,
                        float *d_input,
                        size_t n);

// BF16 variants relying on the same floating-point logic.
/* BF16 GELU - caller provides scratch buffer [n] floats */
void gelu_fast_inplace_bf16(uint16_t *data, size_t n, float *scratch);
void gelu_backward_exact_bf16(const uint16_t *input,
                              const uint16_t *d_output,
                              uint16_t *d_input,
                              size_t n,
                              float *scratch_input,
                              float *scratch_d_output,
                              float *scratch_d_input);
void gelu_backward_fast_bf16(const uint16_t *input,
                             const uint16_t *d_output,
                             uint16_t *d_input,
                             size_t n,
                             float *scratch_input,
                             float *scratch_d_output,
                             float *scratch_d_input);

// GeGLU: out = GELU(a) * b where x = [a, b] along last dimension
// Input shape: [tokens, 2 * dim], Output shape: [tokens, dim]
void geglu_forward_fp32(const float *x, float *out, int tokens, int dim);
void geglu_forward_exact(const float *x, float *out, int tokens, int dim);
void geglu_forward_quick(const float *x, float *out, int tokens, int dim);
void geglu_forward_quick_fp16_table(const float *x, float *out, int tokens, int dim);
void geglu_forward_ggml_native(const float *x, float *out, int tokens, int dim);
void gelu_ggml_native_inplace(float *data, size_t n);
void geglu_forward_bf16(const uint16_t *x, uint16_t *out, int tokens, int dim, float *scratch);
void geglu_backward_fp32(const float *x,
                         const float *d_out,
                         float *d_x,
                         int tokens,
                         int dim);
void geglu_backward_bf16_mixed(const uint16_t *x,
                               const uint16_t *d_out,
                               float *d_x,
                               int tokens,
                               int dim);

	// ReLU kernels.
	void relu_forward(const float *input, float *output, size_t n);
	void relu_forward_inplace(float *data, size_t n);
	void relu_backward(const float *input,
	                   const float *d_output,
	                   float *d_input,
	                   size_t n);
	void relu2_forward(const float *input, float *output, size_t n);
	void relu2_backward(const float *input,
	                    const float *d_output,
	                    float *d_input,
	                    size_t n);

	void relu_forward_bf16(const uint16_t *input, uint16_t *output, size_t n);
	void relu_forward_inplace_bf16(uint16_t *data, size_t n);
	void relu_backward_bf16(const uint16_t *input,
	                        const uint16_t *d_output,
	                        uint16_t *d_input,
	                        size_t n);

	// Causal softmax kernel on head-major attention scores, copied from C-Transformer.
	void causal_softmax_head_major(float *scores,
	                               int num_heads,
	                               int num_tokens,
	                               int aligned_context_window);

	// Scalar-only exact causal softmax using standard library expf.
	// Slower but provides maximum accuracy. Used by BF16 attention wrapper.
	void causal_softmax_head_major_exact(float *scores,
	                                      int num_heads,
	                                      int num_tokens,
	                                      int aligned_context_window);

	void backward_causal_softmax_head_major(float *d_scores,
	                                        const float *weights,
	                                        int num_heads,
	                                        int num_tokens,
	                                        int aligned_context_window);

	/* BF16 causal softmax - caller provides scratch buffer */
	void causal_softmax_head_major_bf16(uint16_t *scores,
	                                   int num_heads,
	                                   int num_tokens,
	                                   int aligned_context_window,
	                                   float *scratch); /* [num_heads * aligned_context_window * aligned_context_window] */

	/* BF16 backward causal softmax - caller provides scratch buffers */
	void backward_causal_softmax_head_major_bf16(uint16_t *d_scores,
	                                            const uint16_t *weights,
	                                            int num_heads,
	                                            int num_tokens,
	                                            int aligned_context_window,
	                                            float *scratch_d_scores,  /* [num_heads * aligned_context_window * aligned_context_window] */
	                                            float *scratch_weights);  /* [num_heads * aligned_context_window * aligned_context_window] */

// Scaled dot-product attention (causal) in head-major layout.
// Q/K/V layout: [head][token][head_dim] with stride aligned_head_dim.
// scores: [head][query_token][key_token] with stride aligned_context_window.
// output: same layout as Q/V.
void attention_forward_causal_head_major(const float *q,
                                         const float *k,
                                         const float *v,
                                         float *scores,
                                         float *output,
                                         int num_heads,
                                         int num_tokens,
                                         int head_dim,
                                         int aligned_head_dim,
                                         int aligned_context_window);

// Exact version using standard library expf (slower but accurate).
void attention_forward_causal_head_major_exact(const float *q,
                                                const float *k,
                                                const float *v,
                                                float *scores,
                                                float *output,
                                                int num_heads,
                                                int num_tokens,
                                                int head_dim,
                                                int aligned_head_dim,
                                                int aligned_context_window);

// GQA-aware attention: Q has num_heads, K/V have num_kv_heads.
void attention_forward_causal_head_major_gqa(const float *q,
                                             const float *k,
                                             const float *v,
                                             float *scores,
                                             float *output,
                                             int num_heads,
                                             int num_kv_heads,
                                             int num_tokens,
                                             int head_dim,
                                             int aligned_head_dim,
                                             int aligned_context_window);

// Exact GQA version using standard library expf (slower but accurate).
void attention_forward_causal_head_major_gqa_exact(const float *q,
                                                    const float *k,
                                                    const float *v,
                                                    float *scores,
                                                    float *output,
                                                    int num_heads,
                                                    int num_kv_heads,
                                                    int num_tokens,
                                                    int head_dim,
                                                    int aligned_head_dim,
                                                    int aligned_context_window);

/* BF16 attention forward - caller provides scratch buffers (no internal malloc) */
void attention_forward_causal_head_major_gqa_bf16(const uint16_t *q,
                                                  const uint16_t *k,
                                                  const uint16_t *v,
                                                  float *scores,
                                                  float *output,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int num_tokens,
                                                  int head_dim,
                                                  int aligned_head_dim,
                                                  int aligned_context_window,
                                                  float *scratch_q,   /* [num_heads * num_tokens * aligned_head_dim] */
                                                  float *scratch_k,   /* [num_kv_heads * num_tokens * aligned_head_dim] */
                                                  float *scratch_v);  /* [num_kv_heads * num_tokens * aligned_head_dim] */

// Flash-style causal attention forward (no score/weight matrix materialization).
// Head-major layout:
//   Q: [num_heads, num_tokens, aligned_head_dim]
//   K/V: [num_kv_heads, num_tokens, aligned_head_dim]
//   out: [num_heads, num_tokens, aligned_head_dim]
void attention_forward_causal_head_major_gqa_flash(const float *q,
                                                   const float *k,
                                                   const float *v,
                                                   float *output,
                                                   int num_heads,
                                                   int num_kv_heads,
                                                   int num_tokens,
                                                   int head_dim,
                                                   int aligned_head_dim);

// Flash-style full / bidirectional attention for encoder-style prefill.
void attention_forward_full_head_major_gqa_flash(const float *q,
                                                 const float *k,
                                                 const float *v,
                                                 float *output,
                                                 int num_heads,
                                                 int num_kv_heads,
                                                 int num_tokens,
                                                 int head_dim,
                                                 int aligned_head_dim);


void deepseek_mla_attention_f32(const float *q,
                                const float *k,
                                const float *v,
                                float *output,
                                int num_heads,
                                int num_kv_heads,
                                int num_tokens,
                                int qk_head_dim,
                                int v_head_dim);
void deepseek_mla_attention_f32_workspace(const float *q,
                                          const float *k,
                                          const float *v,
                                          float *output,
                                          int num_heads,
                                          int num_kv_heads,
                                          int num_tokens,
                                          int qk_head_dim,
                                          int v_head_dim,
                                          float scale,
                                          float *scores,
                                          size_t scores_bytes);
void deepseek_mla_attention_f32_parallel_dispatch(const float *q,
                                                   const float *k,
                                                   const float *v,
                                                   float *output,
                                                   int num_heads,
                                                   int num_kv_heads,
                                                   int num_tokens,
                                                   int qk_head_dim,
                                                   int v_head_dim,
                                                   float scale,
                                                   float *scores,
                                                   size_t scores_bytes);
/* Publisher eager BF16 arithmetic phases over FP32 storage buffers. */
void deepseek_mla_attention_bf16_phases_workspace(const float *q,
                                                  const float *k,
                                                  const float *v,
                                                  float *output,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int num_tokens,
                                                  int qk_head_dim,
                                                  int v_head_dim,
                                                  float scale,
                                                  float *scores,
                                                  size_t scores_bytes);
void deepseek_mla_attention_bf16_phases_parallel_dispatch(const float *q,
                                                           const float *k,
                                                           const float *v,
                                                           float *output,
                                                           int num_heads,
                                                           int num_kv_heads,
                                                           int num_tokens,
                                                           int qk_head_dim,
                                                           int v_head_dim,
                                                           float scale,
                                                           float *scores,
                                                           size_t scores_bytes);

void deepseek_mla_kv_cache_batch_store_f32(float *k_cache,
                                           float *v_cache,
                                           const float *k,
                                           const float *v,
                                           int num_tokens,
                                           int num_kv_heads,
                                           int qk_head_dim,
                                           int v_head_dim,
                                           int max_seq_len,
                                           int cache_stride);

void deepseek_mla_kv_cache_store_f32(float *k_cache,
                                     float *v_cache,
                                     const float *k,
                                     const float *v,
                                     int pos,
                                     int num_kv_heads,
                                     int qk_head_dim,
                                     int v_head_dim,
                                     int max_seq_len,
                                     int cache_stride);

void deepseek_mla_attention_decode_f32(const float *q,
                                       const float *k_cache,
                                       const float *v_cache,
                                       float *output,
                                       int num_heads,
                                       int num_kv_heads,
                                       int cache_len,
                                       int qk_head_dim,
                                       int v_head_dim,
                                       int max_seq_len,
                                       int cache_stride);
void deepseek_mla_attention_decode_f32_workspace(const float *q,
                                                 const float *k_cache,
                                                 const float *v_cache,
                                                 float *output,
                                                 int num_heads,
                                                 int num_kv_heads,
                                                 int cache_len,
                                                 int qk_head_dim,
                                                 int v_head_dim,
                                                 int max_seq_len,
                                                 int cache_stride,
                                                 float scale,
                                                 float *scores,
                                                 size_t scores_bytes);
void deepseek_mla_attention_decode_bf16_phases_workspace(const float *q,
                                                          const float *k_cache,
                                                          const float *v_cache,
                                                          float *output,
                                                          int num_heads,
                                                          int num_kv_heads,
                                                          int cache_len,
                                                          int qk_head_dim,
                                                          int v_head_dim,
                                                          int max_seq_len,
                                                          int cache_stride,
                                                          float scale,
                                                          float *scores,
                                                          size_t scores_bytes);

void attention_forward_causal_head_major_gqa_flash_strided(const float *q,
                                                           const float *k,
                                                           const float *v,
                                                           float *output,
                                                           int num_heads,
                                                           int num_kv_heads,
                                                           int num_tokens,
                                                           int head_dim,
                                                           int aligned_head_dim,
                                                           int kv_stride_tokens);
void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes);
void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_sliding(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes);
void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_append(
    const float *q, const float *k_new, const float *v_new,
    const float *k_cache, const float *v_cache, float *output,
    int num_heads, int num_kv_heads, int query_tokens, int past_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes);

void attention_forward_causal_head_major_gqa_flash_strided_token_output(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens);

void attention_forward_full_head_major_gqa_flash_strided(const float *q,
                                                         const float *k,
                                                         const float *v,
                                                         float *output,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int num_tokens,
                                                         int head_dim,
                                                         int aligned_head_dim,
                                                         int kv_stride_tokens);

void attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens);

void attention_forward_full_head_major_gqa_tiled64_f16kv_fp32_strided(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens);

void attention_forward_full_head_major_gqa_tiled336_f16kv_fp32_strided(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens);

void attention_forward_full_head_major_gqa_flash_strided_bf16_storage(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens);

void attention_forward_full_head_major_gqa_sdpa_bf16_storage(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens);

void attention_forward_causal_head_major_gqa_flash_strided_gemma4(const float *q,
                                                                  const float *k,
                                                                  const float *v,
                                                                  float *output,
                                                                  int num_heads,
                                                                  int num_kv_heads,
                                                                  int num_tokens,
                                                                  int head_dim,
                                                                  int aligned_head_dim,
                                                                  int kv_stride_tokens);
void attention_forward_causal_head_major_gqa_flash_strided_gemma4_token_output(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens);
void attention_forward_causal_head_major_shared_kv_gemma4(const float *q,
                                                          float *output,
                                                          int num_heads,
                                                          int num_tokens,
                                                          int head_dim,
                                                          int aligned_head_dim,
                                                          int kv_stride_tokens);

void attention_forward_full_head_major_gqa_flash_strided_gemma4(const float *q,
                                                                const float *k,
                                                                const float *v,
                                                                float *output,
                                                                int num_heads,
                                                                int num_kv_heads,
                                                                int num_tokens,
                                                                int head_dim,
                                                                int aligned_head_dim,
                                                                int kv_stride_tokens);

void attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4(const float *q,
                                                                              const float *k,
                                                                              const float *v,
                                                                              float *output,
                                                                              int num_heads,
                                                                              int num_kv_heads,
                                                                              int num_tokens,
                                                                              int head_dim,
                                                                              int aligned_head_dim,
                                                                              int kv_stride_tokens,
                                                                              int visual_start,
                                                                              int visual_tokens);
void attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int visual_start,
    int visual_tokens);

// Regular exact full / bidirectional attention for encoder-style prefill.
// This matches the non-flash CPU reference path more closely than the online
// flash reduction used by the causal kernels.
void attention_forward_full_head_major_gqa_exact_strided(const float *q,
                                                         const float *k,
                                                         const float *v,
                                                         float *output,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int num_tokens,
                                                         int head_dim,
                                                         int aligned_head_dim,
                                                         int kv_stride_tokens);

// GGML-compatible non-flash full / bidirectional attention for encoder-style
// prefill. Mirrors the CPU mul_mat -> softmax -> mul_mat path more closely than
// the fused exact variant, and is intended for parity-sensitive vision models.
void attention_forward_full_head_major_gqa_ggml_strided(const float *q,
                                                        const float *k,
                                                        const float *v,
                                                        float *output,
                                                        int num_heads,
                                                        int num_kv_heads,
                                                        int num_tokens,
                                                        int head_dim,
                                                        int aligned_head_dim,
                                                        int kv_stride_tokens);
void attention_forward_full_head_major_gqa_ggml_strided_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *score_rows, size_t score_rows_bytes,
    float *v_columns, size_t v_columns_bytes,
    float *probability_row, size_t probability_row_bytes);

// Llama-parity flash attention variant that rounds K/V through FP16 before use.
void attention_forward_causal_head_major_gqa_flash_strided_f16kv(const float *q,
                                                                 const float *k,
                                                                 const float *v,
                                                                 float *output,
                                                                 int num_heads,
                                                                 int num_kv_heads,
                                                                 int num_tokens,
                                                                 int head_dim,
                                                                 int aligned_head_dim,
                                                                 int kv_stride_tokens);
void attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes);

void attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_prescale_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes);
void attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes);

/* Append contiguous token-major FP32 Q/K/V to a head-major KV ring.
 * Caller owns both cache arrays [kv_heads, capacity, dim] and the output
 * [rows, heads, dim]. All arrays must be disjoint. pos is absolute. */
void attention_gqa_ring_append_f32(const float *q, const float *k, const float *v,
                                   float *keys, float *values, float *out,
                                   int rows, int heads, int kv_heads, int dim,
                                   int pos, int capacity);

// Decode attention for a single token using a KV cache (flash-style).
//   q_token: [num_heads, aligned_head_dim]
//   k_cache/v_cache: [num_kv_heads, cache_capacity, aligned_head_dim]
//   out_token: [num_heads, aligned_head_dim]
void attention_forward_decode_head_major_gqa_flash(const float *q_token,
                                                  const float *k_cache,
                                                  const float *v_cache,
                                                  float *out_token,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int kv_tokens,
                                                  int cache_capacity,
                                                   int head_dim,
                                                   int aligned_head_dim);
void attention_forward_decode_head_major_gqa_flash_prefill_phase(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim);
void attention_forward_decode_head_major_gqa_muse_eager_bf16_storage(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes);
void attention_forward_decode_head_major_gqa_muse_eager_bf16_storage_sliding(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes);
void attention_forward_decode_head_major_gqa_flash_gemma4(const float *q_token,
                                                          const float *k_cache,
                                                          const float *v_cache,
                                                          float *out_token,
                                                          int num_heads,
                                                          int num_kv_heads,
                                                          int kv_tokens,
                                                          int cache_capacity,
                                                          int head_dim,
                                                          int aligned_head_dim);
void attention_forward_decode_head_major_shared_kv_gemma4(const float *q_token,
                                                          const float *k_cache,
                                                          const float *v_cache,
                                                          float *out_token,
                                                          int num_heads,
                                                          int kv_tokens,
                                                          int cache_capacity,
                                                          int head_dim,
                                                          int aligned_head_dim);

// Chunk decode attention: q_chunk/out_chunk use compact head-major
// [num_heads, q_tokens, aligned_head_dim] layout while K/V are stored in the
// persistent cache [num_kv_heads, cache_capacity, aligned_head_dim].
void attention_forward_chunk_head_major_gqa_flash_gemma4(const float *q_chunk,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_chunk,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int q_tokens,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim);

// Llama-parity decode flash attention variant that rounds K/V through FP16 before use.
int ck_attention_decode_f16kv_fp32_partitioned(
    const float *query, const float *keys, const float *values, float *out,
    int heads, int kv_heads, int live, int stride, int dim, int total);

void attention_forward_decode_head_major_gqa_flash_f16kv_fp32(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim);

void attention_forward_decode_head_major_gqa_flash_f16kv_fp32_prescale(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim);
void attention_forward_decode_head_major_gqa_flash_f16kv(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim);

void attention_forward_decode_head_major_gqa_flash_f16cache(const float *q_token,
                                                            const uint16_t *k_cache,
                                                            const uint16_t *v_cache,
                                                            float *out_token,
                                                            int num_heads,
                                                            int num_kv_heads,
                                                            int kv_tokens,
                                                            int cache_capacity,
                                                            int head_dim,
                                                            int aligned_head_dim);

// Complete attention reduction contracts. These IDs describe numerical
// semantics, not an ISA or performance mode.
typedef enum {
    CK_ATTN_REDUCTION_FP32_ONLINE = 0,
    CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE = 1,
    CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE = 2,
    CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 = 3,
    CK_ATTN_REDUCTION_BF16_PYTORCH_SDPA = 4,
    CK_ATTN_REDUCTION_F16_REGULAR_NOSCALE = 5,
    CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_REGULAR_TAIL_NOSCALE = 6,
    CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED = 7,  // tiled short-Q append after a tiled prefix
    CK_ATTN_REDUCTION_F16_Q_PROB_ROUND_QTILE64_REGULAR_TAIL_NOSCALE = 8,
    CK_ATTN_REDUCTION_F16_REGULAR_FP32_INPUT_NOSCALE = 9,
    CK_ATTN_REDUCTION_F16_ONLINE_FP32_INPUT_NOSCALE = 10,
    CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH = 11,  // PyTorch 2.13 paired accumulators
    CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_212 = 12,  // PyTorch 2.12 single accumulator
    CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_28 = 13,  // PyTorch 2.8 exp_u20, single accumulator
} ck_attention_reduction_t;

// Research selectors for partitioning independent prefill attention outputs.
// They do not alter the numerical reduction performed for any output row.
typedef enum {
    CK_ATTN_PREFILL_SCHEDULE_KV_HEADS = 0,
    CK_ATTN_PREFILL_SCHEDULE_QUERY_HEADS = 1,
    CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES = 2,
    CK_ATTN_PREFILL_SCHEDULE_KV_GROUP_QUERY_TILES = 3,
    CK_ATTN_PREFILL_SCHEDULE_GQA_SHARED_KV_TILES = 4,
} ck_attention_prefill_schedule_t;

typedef enum {
    CK_ATTENTION_STATUS_OK = 0,
    CK_ATTENTION_STATUS_INVALID_ARGUMENT = -1,
    CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT = -2,
    CK_ATTENTION_STATUS_INSUFFICIENT_WORKSPACE = -3,
} ck_attention_status_t;

int ck_decision_slot_lm_bf16_f32(const float *features, const uint16_t *head, int width, int vocab, const int32_t *slots, int count, int capacity, float *logits, float *probabilities);

int ck_attention_decision_block(
    const float *q, const uint16_t *k, const uint16_t *v, float *output,
    int heads, int kv_heads, int rows, int past, int capacity, int dim, int stride);

// v8.5 explicit numerical-contract entry point. Unlike the legacy wrapper,
// this function never infers reduction semantics from strict/debug state.
ck_attention_status_t attention_forward_decode_head_major_gqa_flash_f16cache_contract(
    const float *q_token,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *out_token,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction);
ck_attention_status_t attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract(
    const float *q_token,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *out_token,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction);
void attention_forward_sparse_token_major_gqa_bf16cache_pytorch_cpu_flash_contract(
    const float *query,
    const uint16_t *key_cache,
    const uint16_t *value_cache,
    const float *selected_indices,
    float *output,
    float *score_scratch,
    int rows,
    int query_heads,
    int kv_heads,
    int head_dim,
    int selection_width,
    int context_length,
    int position);
// Returns whether the sparse QSA BF16 CPU-flash provider is present in this
// build. Unlike ordinary BF16 GQA, this provider requires AVX-512F.
int ck_attention_sparse_bf16_pytorch_gqa_available(void);
// Returns whether the exact native PyTorch BF16 GQA provider can execute in
// this build and process. This probes required MKL and SLEEF symbols.
int ck_attention_bf16_pytorch_gqa_available(void);
int ck_muse_attention_compiled(void);

// Causal prefill over a cache-preserving segment. Current-segment K/V rows
// must already be appended at [past_tokens, past_tokens + q_tokens).
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract_workspace(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction,
    float *token_workspace,
    size_t token_workspace_bytes);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction, float *token_workspace,
    size_t token_workspace_bytes);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_sliding_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    int sliding_window, ck_attention_reduction_t reduction,
    float *token_workspace, size_t token_workspace_bytes);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction,
    float *token_workspace, size_t token_workspace_bytes,
    const int *segment_lengths, int num_segments);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_sliding_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    int sliding_window, ck_attention_reduction_t reduction,
    float *token_workspace, size_t token_workspace_bytes,
    const int *segment_lengths, int num_segments);
ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_gemma4_contract(
    const float *q_token, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction);
ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_regular_noscale(
    const float *q_token, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window);
ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_sliding_gemma4_contract(
    const float *q_token, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    ck_attention_reduction_t reduction);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_auto_workspace(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction,
    float *token_workspace,
    size_t token_workspace_bytes,
    void *gqa_workspace,
    size_t gqa_workspace_bytes,
    int route_num_heads,
    int route_num_kv_heads,
    int route_head_dim,
    int route_query_tokens,
    int route_min_kv_tokens,
    int route_workers,
    int route_query_tile_size,
    int route_concurrent_query_tiles);

// Isolated scheduling research entry point for the qtile64 numerical contract.
// Production circuits continue to use the contract entry point above.
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_window(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    int window);

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_schedule(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_prefill_schedule_t schedule);

// Configurable GQA data-reuse entry point. A fixed 64-key block preserves the
// qtile64 numerical contract while the kernel map controls query-row tiling and
// concurrent query tiles without changing any output row's key reduction order.
size_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_workspace_bytes(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int workers,
    int query_tile_size,
    int concurrent_query_tiles);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_config(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    int query_tile_size,
    int concurrent_query_tiles,
    void *workspace,
    size_t workspace_bytes);

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_contract_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction, float *token_workspace,
    size_t token_workspace_bytes, const int *segment_lengths,
    int num_segments);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction);
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract_workspace(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction,
    float *token_workspace,
    size_t token_workspace_bytes);

// Full-matrix PyTorch math-SDPA prefill. Unlike the row-at-a-time segmented
// provider above, this entry point materializes [head, query, key] scores and
// applies the causal mask over the complete key width before FP32 softmax.
ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_full_bf16cache_pytorch_contract(
    const float *q,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *output,
    int num_heads,
    int num_kv_heads,
    int q_tokens,
    int past_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction);

// Deterministic llama.cpp-style FP16 split-KV oracle. The explicit chunk count
// makes diagnostics independent of the host's available core count. At and
// above a 512-row scheduling extent, worker boundaries use valid KV rounded
// to 256 rows while storage reads remain bounded by kv_tokens. This means the
// first split decode shape is valid KV=257 -> scheduling extent=512.
void attention_forward_decode_head_major_gqa_flash_f16cache_split(const float *q_token,
                                                                  const uint16_t *k_cache,
                                                                  const uint16_t *v_cache,
                                                                  float *out_token,
                                                                  int num_heads,
                                                                  int num_kv_heads,
                                                                  int kv_tokens,
                                                                  int cache_capacity,
                                                                  int head_dim,
                                                                  int aligned_head_dim,
                                                                  int split_chunks);

// Decode attention for a single token using a KV cache (REGULAR - NOT flash).
//   q_token: [num_heads, aligned_head_dim]
//   k_cache/v_cache: [num_kv_heads, cache_capacity, aligned_head_dim]
//   out_token: [num_heads, aligned_head_dim]
//   WARNING: This is O(n) complexity, not true flash attention!
void attention_forward_decode_head_major_gqa_regular(const float *q_token,
                                                    const float *k_cache,
                                                    const float *v_cache,
                                                    float *out_token,
                                                    int num_heads,
                                                    int num_kv_heads,
                                                    int kv_tokens,
                                                    int cache_capacity,
                                                    int head_dim,
                                                    int aligned_head_dim);

// Sliding-window attention forward (prefill, flash-style)
// Each token attends to the last `sliding_window` tokens.
//   sliding_window: window size (0 or negative = no limit, like regular causal)
void attention_forward_causal_head_major_gqa_flash_strided_sliding(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    int sliding_window);
void attention_forward_causal_head_major_gqa_llama_regular_strided_sliding_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes);
void attention_forward_decode_head_major_gqa_llama_regular_sliding_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int live_tokens, int kv_stride_tokens,
    int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes);
void attention_forward_decode_head_major_gqa_llama_regular_sliding_prefill_phase_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int live_tokens, int kv_stride_tokens,
    int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes);

void attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    int sliding_window);
void attention_forward_causal_head_major_gqa_flash_strided_sliding_gemma4_token_output(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    int sliding_window);
void attention_forward_causal_head_major_shared_kv_sliding_gemma4(
    const float *q,
    float *output,
    int num_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens,
    int sliding_window);

// Gated DeltaNet recurrent update used by qwen3next/Qwen3.5 linear attention.
// Layout:
//   q, k, v   : [num_heads, state_dim]
//   g, beta   : [num_heads]
//   state_*   : [num_heads, state_dim, state_dim] row-major per head
//   out       : [num_heads, state_dim]
//
// Qwen3.5/qwen3next also uses an SSM causal depthwise convolution before the
// recurrent DeltaNet update. That kernel consumes:
//   conv_x  : [seqs, channels, kernel_size - 1 + num_tokens]
//   kernel  : [channels, kernel_size]
//   out     : [seqs, num_tokens, channels]
// and matches ggml's GGML_OP_SSM_CONV layout/semantics.
void ssm_conv1d_forward(const float *conv_x,
                        const float *kernel,
                        float *out,
                        int kernel_size,
                        int num_channels,
                        int num_tokens,
                        int num_seqs);
void ssm_conv1d_forward_llama_production(const float *conv_x,
                                         const float *kernel,
                                         float *out,
                                         int kernel_size,
                                         int num_channels,
                                         int num_tokens,
                                         int num_seqs);
void ssm_conv1d_forward_llama_production_serial(const float *conv_x,
                                                const float *kernel,
                                                float *out,
                                                int kernel_size,
                                                int num_channels,
                                                int num_tokens,
                                                int num_seqs);
void ssm_conv1d_forward_llama_fma(const float *conv_x,
                                  const float *kernel,
                                  float *out,
                                  int kernel_size,
                                  int num_channels,
                                  int num_tokens,
                                  int num_seqs);
void ssm_conv1d_forward_pytorch_bf16_storage(const float *conv_x,
                                             const float *kernel,
                                             float *out,
                                             int kernel_size,
                                             int num_channels,
                                             int num_tokens,
                                             int num_seqs);

// Backward for the causal depthwise SSM convolution used in qwen3next/Qwen3.5.
// Layout:
//   d_out      : [seqs, num_tokens, channels]
//   conv_x     : [seqs, channels, kernel_size - 1 + num_tokens]
//   kernel     : [channels, kernel_size]
//   d_conv_x   : same as conv_x
//   d_kernel   : same as kernel
void ssm_conv1d_backward(const float *d_out,
                         const float *conv_x,
                         const float *kernel,
                         float *d_conv_x,
                         float *d_kernel,
                         int kernel_size,
                         int num_channels,
                         int num_tokens,
                         int num_seqs);

// Split a packed recurrent QKV projection into explicit Q, K, and V rows.
// Layout:
//   packed_qkv : [rows, q_dim + k_dim + v_dim] row-major
//   q          : [rows, q_dim]
//   k          : [rows, k_dim]
//   v          : [rows, v_dim]
//
// For qwen3.5 recurrent layers, rows usually means num_tokens * num_seqs after
// the packed projection has been flattened into a token-major matrix.
//
// Full-attention qwen3.5 layers also use a joint Q+gate projection before the
// standard attention block:
//   packed_qg : [rows, interleaved (q_group, gate_group) segments]
//   q         : [rows, q_dim]
//   gate      : [rows, gate_dim]
//   group_dim : per-group width; if q_dim == gate_dim == group_dim the layout
//               degenerates to a single [Q | G] split, otherwise it is treated
//               as [Q0 | G0 | Q1 | G1 | ...].
void split_q_gate_forward(const float *packed_qg,
                          float *q,
                          float *gate,
                          int rows,
                          int q_dim,
                          int gate_dim,
                          int group_dim);

void split_q_gate_backward(const float *d_q,
                           const float *d_gate,
                           float *d_packed_qg,
                           int rows,
                           int q_dim,
                           int gate_dim,
                           int group_dim);

void recurrent_split_qkv_forward(const float *packed_qkv,
                                 float *q,
                                 float *k,
                                 float *v,
                                 int rows,
                                 int q_dim,
                                 int k_dim,
                                 int v_dim);

// Split packed QKV rows into head-major Q/K/V buffers used by transformer
// attention kernels.
// Layout:
//   packed_qkv : [rows, q_dim + k_dim + v_dim] token-major
//   q          : [num_heads, rows, q_dim / num_heads] head-major
//   k          : [num_kv_heads, rows, k_dim / num_kv_heads] head-major
//   v          : [num_kv_heads, rows, v_dim / num_kv_heads] head-major
void split_qkv_packed_head_major_forward(const float *packed_qkv,
                                         float *q,
                                         float *k,
                                         float *v,
                                         int rows,
                                         int q_dim,
                                         int k_dim,
                                         int v_dim,
                                         int num_heads,
                                         int num_kv_heads);

// Backward for the packed recurrent QKV split.
// Layout:
//   d_q          : [rows, q_dim]
//   d_k          : [rows, k_dim]
//   d_v          : [rows, v_dim]
//   d_packed_qkv : [rows, q_dim + k_dim + v_dim]
void recurrent_split_qkv_backward(const float *d_q,
                                  const float *d_k,
                                  const float *d_v,
                                  float *d_packed_qkv,
                                  int rows,
                                  int q_dim,
                                  int k_dim,
                                  int v_dim);

// Transform recurrent alpha rows into the DeltaNet gate using per-dimension
// dt bias and scale weights.
// Layout:
//   alpha   : [rows, dim]
//   dt_bias : [dim]
//   a       : [dim]
//   gate    : [rows, dim]
// Formula:
//   gate[row, col] = softplus(alpha[row, col] + dt_bias[col]) * a[col]
void recurrent_dt_gate_forward(const float *alpha,
                               const float *dt_bias,
                               const float *a,
                               float *gate,
                               int rows,
                               int num_heads,
                               int state_dim);

// Bit-exact PyTorch FP32 softplus contract for Qwen4-Exp recurrent gates.
// The validated AVX-512 provider follows PyTorch's vector exp/log1p path.
int recurrent_dt_gate_decision_f32(const float *alpha, const float *dt_bias,
                                    const float *a, float *gate, int rows,
                                    int num_heads, int state_dim);
void recurrent_dt_gate_forward_pytorch_fp32(const float *alpha,
                                             const float *dt_bias,
                                             const float *a,
                                             float *gate,
                                             int rows,
                                             int num_heads,
                                             int state_dim);

// Backward for recurrent_dt_gate_forward.
// Layout:
//   d_gate    : [rows, dim]
//   alpha     : [rows, dim]
//   dt_bias   : [dim]
//   a         : [dim]
//   d_alpha   : [rows, dim]
//   d_dt_bias : [dim]
//   d_a       : [dim]
// Expanded Qwen3.5/KDA-style dt gate.
// Layout:
//   alpha   : [rows, num_heads]
//   dt_bias : [num_heads]
//   a       : [num_heads, state_dim] (already converted to -exp(A_log))
//   gate    : [rows, num_heads * state_dim]
void recurrent_dt_gate_expanded_forward(const float *alpha,
                                        const float *dt_bias,
                                        const float *a,
                                        float *gate,
                                        int rows,
                                        int num_heads,
                                        int state_dim);

void recurrent_dt_gate_backward(const float *d_gate,
                                const float *alpha,
                                const float *dt_bias,
                                const float *a,
                                float *d_alpha,
                                float *d_dt_bias,
                                float *d_a,
                                int rows,
                                int dim);

// Update the causal convolution history for a recurrent SSM block.
// Layout:
//   state_in  : [num_seqs, channels, history_len]
//   q         : [num_seqs * num_tokens, q_dim]
//   k         : [num_seqs * num_tokens, k_dim]
//   v         : [num_seqs * num_tokens, v_dim]
//   conv_x    : [num_seqs, channels, history_len + num_tokens]
//   state_out : [num_seqs, channels, history_len]
void recurrent_conv_state_update_forward(const float *state_in,
                                         const float *q,
                                         const float *k,
                                         const float *v,
                                         float *conv_x,
                                         float *state_out,
                                         int history_len,
                                         int num_seqs,
                                         int num_tokens,
                                         int q_dim,
                                         int k_dim,
                                         int v_dim);

// Backward for recurrent_conv_state_update_forward.
void recurrent_conv_state_update_backward(const float *d_conv_x,
                                          const float *d_state_out,
                                          float *d_state_in,
                                          float *d_q,
                                          float *d_k,
                                          float *d_v,
                                          int history_len,
                                          int num_seqs,
                                          int num_tokens,
                                          int q_dim,
                                          int k_dim,
                                          int v_dim);
void recurrent_conv_state_update_backward_workspace(const float *d_conv_x,
                                                     const float *d_state_out,
                                                     float *d_state_in,
                                                     float *d_q,
                                                     float *d_k,
                                                     float *d_v,
                                                     float *d_conv_total,
                                                     int history_len,
                                                     int num_seqs,
                                                     int num_tokens,
                                                     int q_dim,
                                                     int k_dim,
                                                     int v_dim);

// Apply SiLU elementwise to recurrent convolution output rows.
// Layout:
//   x   : [rows, dim]
//   out : [rows, dim]
void recurrent_silu_forward(const float *x,
                            float *out,
                            int rows,
                            int dim);
void recurrent_silu_forward_pytorch_bf16_storage(const float *x,
                                                  float *out,
                                                  int rows,
                                                  int dim);
void recurrent_silu_forward_pytorch_bf16_input_fp32_output(const float *x,
                                                            float *out,
                                                            int rows,
                                                            int dim);
void recurrent_sigmoid_forward_pytorch_bf16_input_fp32_output(const float *x,
                                                               float *out,
                                                               int rows,
                                                               int dim);
void recurrent_silu_forward_ggml(const float *x,
                                 float *out,
                                 int rows,
                                 int dim);
void recurrent_sigmoid_forward_ggml(const float *x,
                                    float *out,
                                    int rows,
                                    int dim);

// Backward for recurrent_silu_forward.
void recurrent_silu_backward(const float *d_out,
                             const float *x,
                             float *d_x,
                             int rows,
                             int dim);

// Split the post-convolution recurrent packed QKV rows into explicit Q, K, and V.
// Layout matches recurrent_split_qkv_forward.
void recurrent_split_conv_qkv_forward(const float *packed_qkv,
                                      float *q,
                                      float *k,
                                      float *v,
                                      int rows,
                                      int q_dim,
                                      int k_dim,
                                      int v_dim);

// Backward for recurrent_split_conv_qkv_forward.
void recurrent_split_conv_qkv_backward(const float *d_q,
                                       const float *d_k,
                                       const float *d_v,
                                       float *d_packed_qkv,
                                       int rows,
                                       int q_dim,
                                       int k_dim,
                                       int v_dim);

// Apply per-head L2 normalization to recurrent Q and K rows in-place.
// Layout:
//   q : [rows, q_dim]
//   k : [rows, k_dim]
// where q_dim and k_dim are multiples of head_dim.
void recurrent_qk_l2_norm_forward(float *q,
                                  float *k,
                                  int rows,
                                  int q_dim,
                                  int k_dim,
                                  int head_dim,
                                  float eps);
void recurrent_qk_l2_norm_pytorch_bf16_storage(float *q,
                                                float *k,
                                                int rows,
                                                int q_dim,
                                                int k_dim,
                                                int expanded_heads,
                                                int head_dim,
                                                float eps);
void recurrent_qk_l2_norm_pytorch_fp32_output(float *q,
                                               float *k,
                                               int rows,
                                               int q_dim,
                                               int k_dim,
                                               int head_dim,
                                               float eps);

// Backward for recurrent_qk_l2_norm_forward.
void recurrent_qk_l2_norm_backward(const float *d_q_out,
                                   const float *d_k_out,
                                   const float *q,
                                   const float *k,
                                   float *d_q,
                                   float *d_k,
                                   int rows,
                                   int q_dim,
                                   int k_dim,
                                   int head_dim,
                                   float eps);

// Per-head RMSNorm followed by SiLU(z) gating for recurrent outputs.
// Layout:
//   x       : [rows, num_heads * head_dim]
//   gate    : [rows, num_heads * head_dim]
//   weight  : [head_dim]
//   out     : [rows, num_heads * head_dim]
void recurrent_norm_gate_forward(const float *x,
                                 const float *gate,
                                 const float *weight,
                                 float *out,
                                 int rows,
                                 int num_heads,
                                 int head_dim,
                                 float eps);
void recurrent_norm_sigmoid_gate_llama_avx2_forward(const float *x,
                                                     const float *gate,
                                                     const float *weight,
                                                     float *out,
                                                     int rows,
                                                     int num_heads,
                                                     int head_dim,
                                                     float eps);

// Backward for recurrent_norm_gate_forward.
void recurrent_norm_gate_backward(const float *d_out,
                                  const float *x,
                                  const float *gate,
                                  const float *weight,
                                  float *d_x,
                                  float *d_gate,
                                  float *d_weight,
                                  int rows,
                                  int num_heads,
                                  int head_dim,
                                  float eps);

// Nemotron-H/Mamba2 scalar reference kernels.
// These cover the decode-state contract first; chunked prefill scan is a
// separate scheduling contract and should not be hidden inside this API.
void mamba2_in_proj_split_f32(const float *projected,
                              float *gate,
                              float *hidden_bc,
                              float *dt,
                              int rows,
                              int d_mlp,
                              int intermediate_dim,
                              int conv_dim,
                              int num_heads);

void mamba2_conv1d_decode_f32(const float *state_in,
                              const float *x,
                              const float *weight,
                              const float *bias,
                              float *conv_out,
                              float *state_out,
                              int rows,
                              int conv_dim,
                              int kernel_size);

void mamba2_conv1d_f32_channel_range(const float *state_in,
                                     const float *x,
                                     const float *weight,
                                     const float *bias,
                                     float *conv_out,
                                     float *state_out,
                                     int rows,
                                     int conv_dim,
                                     int kernel_size,
                                     int channel_begin,
                                     int channel_end);

void mamba2_conv1d_f32_parallel_dispatch(const float *state_in,
                                         const float *x,
                                         const float *weight,
                                         const float *bias,
                                         float *conv_out,
                                         float *state_out,
                                         int rows,
                                         int conv_dim,
                                         int kernel_size);

void mamba2_dt_softplus_f32(const float *dt,
                            const float *dt_bias,
                            float *dt_out,
                            int rows,
                            int num_heads,
                            float dt_min,
                            float dt_max);

void mamba2_selective_state_update_decode_f32(const float *state_in,
                                              const float *x,
                                              const float *dt,
                                              const float *a,
                                              const float *b,
                                              const float *c,
                                              const float *d,
                                              float *state_out,
                                              float *y,
                                              int rows,
                                              int num_heads,
                                              int head_dim,
                                              int state_dim,
                                              int num_groups);

void mamba2_selective_scan_f32(const float *state_init,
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
                               int num_groups);

void mamba2_selective_scan_f32_head_range(const float *state_init,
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
                                          int num_groups,
                                          int head_begin,
                                          int head_end);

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
                                                  int num_groups);

void mamba2_rmsnorm_gate_f32(const float *x,
                             const float *gate,
                             const float *weight,
                             float *out,
                             int rows,
                             int inner_dim,
                             int group_size,
                             float eps);

// Apply sigmoid(gate) to the full-attention qwen3.5 gate path and multiply it
// elementwise with the attention output before the output projection.
// Layout:
//   x      : [rows, num_heads * state_dim]
//   gate   : [rows, num_heads * state_dim]
//   out    : [rows, num_heads * state_dim]
void attn_gate_sigmoid_mul_forward(const float *x,
                                   const float *gate,
                                   float *out,
                                   int rows,
                                   int num_heads,
                                   int state_dim);
void attn_gate_sigmoid_mul_pytorch_bf16_storage(const float *x,
                                                const float *gate,
                                                float *out,
                                                int rows,
                                                int num_heads,
                                                int state_dim);

void attn_gate_softplus_mul_forward(const float *x,
                                    const float *gate,
                                    float *out,
                                    int rows,
                                    int num_heads,
                                    int state_dim);

void attn_gate_sigmoid_mul_backward(const float *d_out,
                                    const float *x,
                                    const float *gate,
                                    float *d_x,
                                    float *d_gate,
                                    int rows,
                                    int num_heads,
                                    int state_dim);

void gated_deltanet_autoregressive_forward(const float *q,
                                           const float *k,
                                           const float *v,
                                           const float *g,
                                           const float *beta,
                                           const float *state_in,
                                           float *state_out,
                                           float *out,
                                           int num_heads,
                                           int state_dim,
                                           float norm_eps);

void gated_deltanet_prefill_forward(const float *q,
                                    const float *k,
                                    const float *v,
                                    const float *g,
                                    const float *beta,
                                    const float *state_in,
                                    float *state_out,
                                    float *out,
                                    int rows,
                                    int num_heads,
                                    int state_dim,
                                    float norm_eps);

void gated_deltanet_llama_avx2_forward(const float *q,
                                       const float *k,
                                       const float *v,
                                       const float *g,
                                       const float *beta,
                                       const float *state_in,
                                       float *state_out,
                                       float *out,
                                       int num_heads,
                                       int group_count,
                                       int state_dim,
                                       float norm_eps);

void gated_deltanet_llama_avx2_prefill_forward(const float *q,
                                               const float *k,
                                               const float *v,
                                               const float *g,
                                               const float *beta,
                                               const float *state_in,
                                               float *state_out,
                                               float *out,
                                               int rows,
                                               int num_heads,
                                               int group_count,
                                               int state_dim,
                                               float norm_eps);

void gated_deltanet_llama_chunk64_prefill_forward(const float *q,
                                                  const float *k,
                                                  const float *v,
                                                  const float *g,
                                                  const float *beta,
                                                  const float *state_in,
                                                  float *state_out,
                                                  float *out,
                                                  int rows,
                                                  int num_heads,
                                                  int group_count,
                                                  int state_dim,
                                                  float norm_eps);

void gated_deltanet_llama_chunk64_head_forward(const float *q,
                                               const float *k,
                                               const float *v,
                                               const float *g,
                                               const float *beta,
                                               const float *state_in,
                                               float *state_out,
                                               float *out,
                                               int rows,
                                               int num_heads,
                                               int group_count,
                                               int head,
                                               int state_dim);

void gated_deltanet_pytorch_grouped_bf16_forward(const float *q,
                                                  const float *k,
                                                  const float *v,
                                                  const float *g,
                                                  const float *beta,
                                                  const float *state_in,
                                                  float *state_out,
                                                  float *out,
                                                  int num_heads,
                                                  int group_count,
                                                  int state_dim,
                                                  float norm_eps);

void gated_deltanet_chunked_bf16_prefill_forward(
    const float *q, const float *k, const float *v, const float *packed_qkv,
    const float *g, const float *beta, const float *state_in, float *state_out,
    float *out, void *workspace, int rows, int num_heads, int group_count,
    int state_dim, float norm_eps);

/* Q and K are normalized FP32 rows. Beta contains logits for FP32 sigmoid. */
void gated_deltanet_chunked_fp32_qk_beta_prefill_forward(
    const float *q, const float *k, const float *v, const float *g, const float *beta,
    const float *state_in, float *state_out, float *out, void *workspace,
    int rows, int heads, int groups, int width);

/* FP32 normalized Q/K, BF16 sigmoid store and unit-lower triangular solve. */
void gated_deltanet_chunked_fp32_qk_triangular_prefill_forward(
    const float *q, const float *k, const float *v, const float *g, const float *beta,
    const float *state_in, float *state_out, float *out, void *workspace,
    int rows, int heads, int groups, int width);

void gated_deltanet_pytorch_grouped_bf16_prefill_forward(
                                               const float *q,
                                               const float *k,
                                               const float *v,
                                               const float *g,
                                               const float *beta,
                                               const float *state_in,
                                               float *state_out,
                                               float *out,
                                               int rows,
                                               int num_heads,
                                               int group_count,
                                               int state_dim,
                                               float norm_eps);

void recurrent_norm_gate_llama_avx2_forward(const float *x,
                                             const float *gate,
                                             const float *weight,
                                             float *out,
                                             int rows,
                                             int num_heads,
                                             int head_dim,
                                             float eps);
void recurrent_norm_gate_pytorch_bf16_storage(const float *x,
                                               const float *gate,
                                               const float *weight,
                                               float *out,
                                               int rows,
                                               int num_heads,
                                               int head_dim,
                                               float eps);
void recurrent_norm_sigmoid_gate_pytorch_bf16_storage(const float *x,
                                                       const float *gate,
                                                       const float *weight,
                                                       float *out,
                                                       int rows,
                                                       int num_heads,
                                                       int head_dim,
                                                       float eps);

// Gated DeltaNet recurrent backward used by qwen3next/Qwen3.5 linear attention.
// Layout:
//   d_out         : [num_heads, state_dim]
//   d_state_out   : [num_heads, state_dim, state_dim] row-major per head
//   q, k, v       : [num_heads, state_dim]
//   g, beta       : [num_heads]
//   state_*       : [num_heads, state_dim, state_dim] row-major per head
//   d_q/d_k/d_v   : [num_heads, state_dim]
//   d_g/d_beta    : [num_heads]
void gated_deltanet_autoregressive_backward(const float *d_out,
                                            const float *d_state_out,
                                            const float *q,
                                            const float *k,
                                            const float *v,
                                            const float *g,
                                            const float *beta,
                                            const float *state_in,
                                            const float *state_out,
                                            float *d_q,
                                            float *d_k,
                                            float *d_v,
                                            float *d_g,
                                            float *d_beta,
                                            float *d_state_in,
                                            int num_heads,
                                            int state_dim,
                                            float norm_eps);

// Sliding-window attention forward (decode, flash-style)
// Single query token attends to the last `sliding_window` tokens in KV cache.
void attention_forward_decode_head_major_gqa_flash_sliding(
    const float *q_token,
    const float *k_cache,
    const float *v_cache,
    float *out_token,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    int sliding_window);

void attention_forward_decode_head_major_gqa_flash_sliding_gemma4(
    const float *q_token,
    const float *k_cache,
    const float *v_cache,
    float *out_token,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    int sliding_window);
void attention_forward_decode_head_major_shared_kv_sliding_gemma4(
    const float *q_token,
    const float *k_cache,
    const float *v_cache,
    float *out_token,
    int num_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    int sliding_window);

// TRUE Flash Attention (O(1) for decode) - Tri Dao's algorithm
//   out: [T_q, H, D_h]
//   q: [T_q, H, D_h]
//   k: [T_k, H, D_h]
//   v: [T_k, H, D_h]
//   T_q: Query tokens (1 for decode)
//   T_k: Context length
//   H: Number of heads
//   D_h: Head dimension
//   scale: 1/sqrt(D_h)
void attention_flash_decode(float *out,
                           const float *q,
                           const float *k,
                           const float *v,
                           int T_q,
                           int T_k,
                           int H,
                           int D_h,
                           float scale);

// Diagnostics for flash attention tuning (used by unit tests).
int ck_flash_attn_choose_tile_k(int D_h);
int ck_flash_attn_fast_exp_kind(void);

// Orchestration wrapper for TRUE flash attention
void ck_attention_flash_decode_wrapper(const float *q_token,
                                       const float *k_cache,
                                       const float *v_cache,
                                       float *out_token,
                                       int num_heads,
                                       int num_kv_heads,
                                       int kv_tokens,
                                       int cache_capacity,
                                       int head_dim,
                                       int aligned_head_dim);

// KV cache helper (write one token for all KV heads).
void kv_cache_write_head_major(const float *__restrict k_token,
                               const float *__restrict v_token,
                               float *__restrict k_cache,
                               float *__restrict v_cache,
                               int num_kv_heads,
                               int token_index,
                               int cache_capacity,
                               int head_dim,
                               int aligned_head_dim);

void kv_cache_store(float *__restrict kv_cache_k,
                    float *__restrict kv_cache_v,
                    const float *__restrict k,
                    const float *__restrict v,
                    int layer,
                    int pos,
                    int num_kv_heads,
                    int head_dim,
                    int max_seq_len);
void kv_cache_store_shared_q(float *__restrict kv_cache_k,
                             float *__restrict kv_cache_v,
                             const float *__restrict q,
                             int layer,
                             int pos,
                             int num_heads,
                             int head_dim,
                             int max_seq_len);

void kv_cache_store_f16(uint16_t *__restrict kv_cache_k,
                        uint16_t *__restrict kv_cache_v,
                        const float *__restrict k,
                        const float *__restrict v,
                        int layer,
                        int pos,
                        int num_kv_heads,
                        int head_dim,
                        int max_seq_len);
void kv_cache_store_bf16(uint16_t *__restrict kv_cache_k,
                         uint16_t *__restrict kv_cache_v,
                         const float *__restrict k,
                         const float *__restrict v,
                         int layer,
                         int pos,
                         int num_kv_heads,
                         int head_dim,
                         int max_seq_len);
void kv_cache_store_batch_f32(float *__restrict kv_cache_k,
                              float *__restrict kv_cache_v,
                              const float *__restrict k,
                              const float *__restrict v,
                              int start_pos,
                              int num_tokens,
                              int num_kv_heads,
                              int head_dim,
                              int max_seq_len);
void kv_cache_store_batch_bf16(uint16_t *__restrict kv_cache_k,
                               uint16_t *__restrict kv_cache_v,
                               const float *__restrict k,
                               const float *__restrict v,
                               int start_pos,
                               int num_tokens,
                               int num_kv_heads,
                               int head_dim,
                               int max_seq_len);

void kv_cache_store_batch_f16(uint16_t *__restrict kv_cache_k,
                              uint16_t *__restrict kv_cache_v,
                              const float *__restrict k,
                              const float *__restrict v,
                              int start_pos,
                              int num_tokens,
                              int num_kv_heads,
                              int head_dim,
                              int max_seq_len);

// Repack a head-major tensor from a packed `[head, tokens, aligned_head_dim]`
// layout into a KV-cache-compatible layout `[head, cache_capacity, aligned_head_dim]`
// in-place. This is used after prefill when forward kernels write head slices
// back-to-back using `tokens` as the head stride, but decode expects a fixed
// `cache_capacity` stride.
void kv_cache_repack_head_major_inplace(float *buf,
                                        int num_heads,
                                        int tokens,
                                        int cache_capacity,
                                        int aligned_head_dim);

// MLP forward kernel (FC1 -> GELU -> FC2), generic token-parallel version.
void mlp_token_parallel(const float *input,
                        const float *W_fc1,
                        const float *b_fc1,
                        const float *W_fc2,
                        const float *b_fc2,
                        float *fc1_output,
                        float *output,
                        int T,
                        int aligned_dim,
                        int num_threads);

// Exact version using scalar GELU with standard library tanhf.
// Slower but provides maximum accuracy. Used for correctness testing.
void mlp_token_parallel_exact(const float *input,
                               const float *W_fc1,
                               const float *b_fc1,
                               const float *W_fc2,
                               const float *b_fc2,
                               float *fc1_output,
                               float *output,
                               int T,
                               int aligned_dim,
                               int num_threads);

/* BF16 MLP forward - caller provides scratch buffers */
void mlp_token_parallel_bf16(const uint16_t *input,
                             const uint16_t *W_fc1,
                             const uint16_t *b_fc1,
                             const uint16_t *W_fc2,
                             const uint16_t *b_fc2,
                             float *fc1_output,
                             float *output,
                             int T,
                             int aligned_dim,
                             int num_threads,
                             float *scratch_bias1_f,     /* [4*D] */
                             float *scratch_bias2_f,     /* [D] */
                             uint16_t *scratch_fc1_bf16); /* [T * 4*D] */

/* BF16 MLP forward with FP32 activations - caller provides scratch buffers */
void mlp_token_parallel_bf16_fp32act(const uint16_t *input,
                                      const uint16_t *W_fc1,
                                      const uint16_t *b_fc1,
                                      const uint16_t *W_fc2,
                                      const uint16_t *b_fc2,
                                      float *fc1_output,
                                      float *output,
                                      int T,
                                      int aligned_dim,
                                      int num_threads,
                                      float *scratch_input_f,    /* [T * D] */
                                      float *scratch_bias1_f,    /* [4*D] */
                                      float *scratch_bias2_f,    /* [D] */
                                      uint16_t *scratch_fc1_bf16); /* [T * 4*D] */

/* BF16 MLP backward: BF16 storage, FP32 gradient accumulation. */
void mlp_token_parallel_bf16_backward_mixed(const uint16_t *input,
                                            const uint16_t *W_fc1,
                                            const uint16_t *b_fc1,
                                            const uint16_t *W_fc2,
                                            const uint16_t *d_output,
                                            float *d_input,
                                            float *d_W_fc1,
                                            float *d_b_fc1,
                                            float *d_W_fc2,
                                            float *d_b_fc2,
                                            int T,
                                            int aligned_dim,
                                            int num_threads,
                                            float *scratch_fc1_pre,
                                            uint16_t *scratch_fc1_act_bf16,
                                            float *scratch_d_fc1);

// MLP FC1/FC2 backward kernels (generic), adapted from C-Transformer.
void fc2_backward_kernel(const float *d_output,
                         const float *fc2_input,
                         const float *W_fc2,
                         float *d_input,
                         float *d_W_fc2,
                         float *d_b_fc2,
                         int T,
                         int aligned_in,
                         int aligned_out,
                         int num_threads);

void fc1_backward_kernel(const float *d_output,
                         const float *fc1_input,
                         const float *W_fc1,
                         float *d_input,
                         float *d_W_fc1,
                         float *d_b_fc1,
                         int T,
                         int aligned_in,
                         int aligned_out,
                         int num_threads);

// Sigmoid kernels (scalar + vector forms).
float sigmoid_scalar(float x);

void sigmoid_forward(const float *input,
                     float *output,
                     size_t n);

void sigmoid_backward(const float *input,
                      const float *d_output,
                      float *d_input,
                      size_t n);

/* BF16 sigmoid - caller provides scratch buffers [n] floats each */
void sigmoid_forward_bf16(const uint16_t *input,
                          uint16_t *output,
                          size_t n,
                          float *scratch_input,
                          float *scratch_output);

void sigmoid_backward_bf16(const uint16_t *input,
                           const uint16_t *d_output,
                           uint16_t *d_input,
                           size_t n,
                           float *scratch_input,
                           float *scratch_d_output,
                           float *scratch_d_input);

// SwiGLU activation kernels (forward + backward).
// Input layout per token: [gate[0..D-1], value[0..D-1]], size 2*D.
// Output: [D].
	void swiglu_forward(const float *input,
	                    float *output,
	                    int tokens,
	                    int dim);

	void swiglu_forward_q8_k(const float *input,
	                         void *output_q8,
	                         int tokens,
	                         int dim);

	void swiglu_backward(const float *input,
	                     const float *d_output,
	                     float *d_input,
	                     int tokens,
	                     int dim);

	// Exact versions using standard library expf (slower but accurate)
	void swiglu_forward_exact(const float *input,
	                          float *output,
	                          int tokens,
	                          int dim);

void swiglu_forward_ggml(const float *input,
                         float *output,
                         int tokens,
                         int dim);

void swiglu_forward_ggml_split(const float *gate,
                               const float *up,
                               float *output,
                               int tokens,
                               int dim);

	void swiglu_forward_pytorch_bf16_storage(const float *input,
	                                         float *output,
	                                         int tokens,
	                                         int dim);

	void swiglu_backward_exact(const float *input,
	                           const float *d_output,
	                           float *d_input,
	                           int tokens,
	                           int dim);

	void swiglu_forward_bf16(const uint16_t *input,
	                         uint16_t *output,
	                         int tokens,
	                         int dim);

	void swiglu_backward_bf16(const uint16_t *input,
	                          const uint16_t *d_output,
	                          uint16_t *d_input,
	                          int tokens,
	                          int dim);

// =============================================================================
// Element-wise addition kernels (for residual connections)
// =============================================================================

// Forward: y = a + b
void add_forward_bf16(const uint16_t *a,
                      const uint16_t *b,
                      uint16_t *y,
                      size_t n);

// Forward with scale: y = a + alpha * b
void add_scaled_forward_bf16(const uint16_t *a,
                             const uint16_t *b,
                             uint16_t *y,
                             float alpha,
                             size_t n);

// In-place: a += b
void add_inplace_bf16(uint16_t *a,
                      const uint16_t *b,
                      size_t n);

// In-place scaled: a += alpha * b
void add_scaled_inplace_bf16(uint16_t *a,
                             const uint16_t *b,
                             float alpha,
                             size_t n);

// Backward: d_a = d_y, d_b = d_y (gradient passthrough)
void add_backward_bf16(const uint16_t *d_y,
                       uint16_t *d_a,
                       uint16_t *d_b,
                       size_t n);

// 2D version for [tokens, dim] shaped tensors
void add_forward_2d_bf16(const uint16_t *a,
                         const uint16_t *b,
                         uint16_t *y,
                         int tokens,
                         int dim,
                         int aligned_dim);

// FP32 versions
void add_forward_f32(const float *a,
                     const float *b,
                     float *y,
                     size_t n);

void add_inplace_f32(float *a,
                     const float *b,
                     size_t n);

// =============================================================================
// AXPY kernels (for MoE expert accumulation)
// =============================================================================

// In-place AXPY: y += alpha * x
void axpy_f32(float *y,
              const float *x,
              float alpha,
              int n);

// Scaled copy: y = alpha * x
void scal_copy_f32(float *y,
                   const float *x,
                   float alpha,
                   int n);

// Weighted sum: y = sum_i(weights[i] * vectors[i])
void weighted_sum_f32(float *y,
                      const float **vectors,
                      const float *weights,
                      int k,
                      int n);

// Zero-then-accumulate: y = 0; y += alpha * x
void axpy_zero_f32(float *y,
                   const float *x,
                   float alpha,
                   int n);

// Batched 2D AXPY: Y[t,:] += alpha * X[t,:]
void axpy_2d_f32(float *Y,
                 const float *X,
                 float alpha,
                 int num_tokens,
                 int dim,
                 int y_stride,
                 int x_stride);

// MoE expert accumulation: output += routing_weight * expert_output
void moe_accumulate_expert_f32(float *output,
                               const float *expert_output,
                               float routing_weight,
                               int hidden_dim);

// Routed MoE expert MLP: output += weight * down(relu2(up(hidden))).
void moe_relu2_expert_forward_f32(const float *hidden,
                                  const int *indices,
                                  const float *routing_weights,
                                  const float *expert_up,
                                  const float *expert_down,
                                  float *output,
                                  int rows,
                                  int hidden_dim,
                                  int intermediate_dim,
                                  int n_experts,
                                  int top_k);

void moe_relu2_expert_forward_q5_0_q8_0(const float *hidden,
                                        const int *indices,
                                        const float *routing_weights,
                                        const void *expert_up,
                                        const void *expert_down,
                                        float *output,
                                        int rows,
                                        int hidden_dim,
                                        int intermediate_dim,
                                        int n_experts,
                                        int top_k);

void moe_relu2_expert_forward_q5_0_q5_0(const float *hidden,
                                        const int *indices,
                                        const float *routing_weights,
                                        const void *expert_up,
                                        const void *expert_down,
                                        float *output,
                                        int rows,
                                        int hidden_dim,
                                        int intermediate_dim,
                                        int n_experts,
                                        int top_k);

void moe_relu2_shared_forward_q5_1_q8_0(const float *hidden,
                                        const float *routed,
                                        const void *shared_up,
                                        const void *shared_down,
                                        float *output,
                                        int rows,
                                        int hidden_dim,
                                        int intermediate_dim);

// Routed MoE SwiGLU expert MLP: output += weight * down(silu(gate(hidden)) * up(hidden)).
void moe_swiglu_expert_forward_f32(const float *hidden,
                                   const int *indices,
                                   const float *routing_weights,
                                   const float *expert_gate,
                                   const float *expert_up,
                                   const float *expert_down,
                                   float *output,
                                   int rows,
                                   int hidden_dim,
                                   int intermediate_dim,
                                   int n_experts,
                                   int top_k);

void moe_swiglu_shared_forward_f32(const float *hidden,
                                   const float *routed,
                                   const float *shared_gate,
                                   const float *shared_up,
                                   const float *shared_down,
                                   float *output,
                                   int rows,
                                   int hidden_dim,
                                   int intermediate_dim);

void moe_swiglu_expert_forward_bf16(const float *hidden,
                                    const int *indices,
                                    const float *routing_weights,
                                    const uint16_t *expert_gate,
                                    const uint16_t *expert_up,
                                    const uint16_t *expert_down,
                                    float *output,
                                    int rows,
                                    int hidden_dim,
                                    int intermediate_dim,
                                    int n_experts,
                                    int top_k);

void moe_swiglu_expert_forward_pytorch_bf16_storage(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k);
void moe_swiglu_expert_forward_bf16_stages_f32_accum(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k);

int moe_swiglu_expert_forward_pytorch_onednn_3_12_bf16_storage_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k,
    void *workspace, size_t workspace_bytes);

void moe_swiglu_expert_forward_pytorch_onednn_3_12_bf16_storage_checked(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k,
    void *workspace, size_t workspace_bytes);

void moe_swiglu_expert_forward_bf16_row_range(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k,
    int row_begin, int row_end);

void moe_swiglu_expert_forward_bf16_parallel_dispatch(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate, const uint16_t *expert_up,
    const uint16_t *expert_down, float *output, int rows, int hidden_dim,
    int intermediate_dim, int n_experts, int top_k);

void moe_swiglu_packed_expert_forward_bf16(
    const float *hidden, const int *indices, const float *routing_weights,
    const uint16_t *expert_gate_up, const uint16_t *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k);

size_t moe_swiglu_expert_q4k_q5k_workspace_bytes(int hidden_dim,
                                                  int intermediate_dim);
size_t moe_swiglu_expert_q4k_q8_0_workspace_bytes(int hidden_dim,
                                                   int intermediate_dim);
size_t moe_swiglu_shared_q4k_q8_0_gated_workspace_bytes(
    int hidden_dim, int intermediate_dim);
size_t moe_swiglu_shared_q4k_q8_k_gated_workspace_bytes(
    int hidden_dim, int intermediate_dim);

int moe_swiglu_expert_forward_q4k_q5k_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q6k_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5_0_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q4k_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q6k_parallel_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q4k_parallel_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5_0_parallel_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q8_0_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q8_0_parallel_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);

/* Opt-in Q4_K gate/up packing reuse for Q5_0 or Q8_0 down projections. */
size_t moe_swiglu_expert_q4k_q8_0_reuse_workspace_bytes(
    int rows, int hidden_dim, int intermediate_dim, int n_experts, int top_k);
int moe_swiglu_expert_forward_q4k_q5_0_reuse_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);
int moe_swiglu_expert_forward_q4k_q8_0_reuse_workspace(
    const float *hidden, const int *indices, const float *routing_weights,
    const void *expert_gate, const void *expert_up, const void *expert_down,
    float *output, int rows, int hidden_dim, int intermediate_dim,
    int n_experts, int top_k, void *workspace, size_t workspace_bytes);
void ck_moe_q4k_reuse_stats_reset(void);
void ck_moe_q4k_reuse_stats(uint64_t *assignments, uint64_t *distinct,
                            uint64_t *pack_calls, uint64_t *packed_bytes,
                            uint64_t *reuse_calls, uint64_t *fallbacks);

int moe_swiglu_shared_forward_q4k_q6k_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q4k_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q6k_parallel_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q4k_parallel_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5k_parallel_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5k_bucketed_workspace(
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
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5k_bucketed_prepared_workspace(
    const float *hidden,
    const int *indices,
    const float *routing_weights,
    const void *expert_gate,
    const void *expert_up,
    const void *expert_down,
    const void *expert_gate_packed,
    const void *expert_up_packed,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    int n_experts,
    int top_k,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_expert_forward_q4k_q5k_auto_workspace(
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
    size_t workspace_bytes);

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
    size_t workspace_bytes);

size_t moe_swiglu_shared_q8_0_gated_workspace_bytes(int hidden_dim,
                                                    int intermediate_dim);

int moe_swiglu_shared_forward_q8_0_gated_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    const float *shared_gate_input,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_shared_forward_q8_0_gated_parallel_workspace(
    const float *hidden,
    const float *routed,
    const void *shared_gate,
    const void *shared_up,
    const void *shared_down,
    const float *shared_gate_input,
    float *output,
    int rows,
    int hidden_dim,
    int intermediate_dim,
    void *workspace,
    size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q8_0_gated_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q8_0_gated_parallel_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q5_0_gated_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q5_0_gated_parallel_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q6k_gated_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

int moe_swiglu_shared_forward_q4k_q4k_gated_workspace(
    const float *hidden, const float *routed, const void *shared_gate,
    const void *shared_up, const void *shared_down,
    const float *shared_gate_input, float *output, int rows, int hidden_dim,
    int intermediate_dim, void *workspace, size_t workspace_bytes);

void moe_swiglu_shared_forward_bf16(const float *hidden,
                                    const float *routed,
                                    const uint16_t *shared_gate,
                                    const uint16_t *shared_up,
                                    const uint16_t *shared_down,
                                    float *output,
                                    int rows,
                                    int hidden_dim,
                                    int intermediate_dim);
void moe_swiglu_shared_forward_bf16_row_range(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down, float *output,
    int rows, int hidden_dim, int intermediate_dim,
    int row_begin, int row_end);
void moe_swiglu_shared_forward_bf16_parallel_dispatch(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down, float *output,
    int rows, int hidden_dim, int intermediate_dim);
void moe_swiglu_shared_forward_bf16_gated(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    const uint16_t *shared_router, float *output, int rows,
    int hidden_dim, int intermediate_dim);
void moe_swiglu_shared_forward_bf16_gated_row_range(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    const uint16_t *shared_router, float *output, int rows,
    int hidden_dim, int intermediate_dim, int row_begin, int row_end);
void moe_swiglu_shared_forward_bf16_gated_parallel_dispatch(
    const float *hidden, const float *routed, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    const uint16_t *shared_router, float *output, int rows,
    int hidden_dim, int intermediate_dim);
void farskip_swiglu_shared_combine_bf16(const float *hidden,
                                        const float *routed,
                                        const float *post_attn_residual,
                                        const uint16_t *shared_gate,
                                        const uint16_t *shared_up,
                                        const uint16_t *shared_down,
                                        float *main_output,
                                        float *routed_free_output,
                                        int rows,
                                        int hidden_dim,
                                        int intermediate_dim);
void farskip_swiglu_shared_combine_bf16_row_range(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim, int row_begin, int row_end);
void farskip_swiglu_shared_combine_bf16_parallel_dispatch(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim);
void farskip_swiglu_shared_combine_pytorch_bf16_storage(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim);
int farskip_swiglu_shared_combine_pytorch_onednn_3_12_bf16_storage_workspace(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim, void *workspace,
    size_t workspace_bytes);
void farskip_swiglu_shared_combine_pytorch_onednn_3_12_bf16_storage_checked(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim, void *workspace,
    size_t workspace_bytes);
void farskip_swiglu_shared_combine_pytorch_bf16_storage_row_range(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim, int row_begin, int row_end);
void farskip_swiglu_shared_combine_pytorch_bf16_storage_parallel_dispatch(
    const float *hidden, const float *routed,
    const float *post_attn_residual, const uint16_t *shared_gate,
    const uint16_t *shared_up, const uint16_t *shared_down,
    float *main_output, float *routed_free_output, int rows,
    int hidden_dim, int intermediate_dim);

void group_limited_topk_router_sigmoid_f32(const float *logits,
                                           const float *correction_bias,
                                           int *indices,
                                           float *weights,
                                           int rows,
                                           int n_experts,
                                           int top_k,
                                           int n_group,
                                           int topk_group,
                                           int norm_topk_prob,
                                           float routed_scaling_factor);

void moe_relu2_expert_backward_f32(const float *d_output,
                                   const float *hidden,
                                   const int *indices,
                                   const float *routing_weights,
                                   const float *expert_up,
                                   const float *expert_down,
                                   float *d_hidden,
                                   float *d_routing_weights,
                                   float *d_expert_up,
                                   float *d_expert_down,
                                   int rows,
                                   int hidden_dim,
                                   int intermediate_dim,
                                   int n_experts,
                                   int top_k);

// =============================================================================
// Top-K selection kernels (for MoE router dispatch)
// =============================================================================

// Find top-K indices and values from scores
void topk_f32(const float *scores,
              int n,
              int k,
              int *indices,
              float *values);

// Top-K with softmax-normalized weights
void topk_softmax_f32(const float *scores,
                      int n,
                      int k,
                      int *indices,
                      float *weights);

size_t moe_softmax_topk_router_workspace_bytes(int n_experts);

int moe_softmax_topk_router_llama_f32_workspace(
    const float *logits,
    int *indices,
    float *weights,
    int rows,
    int n_experts,
    int top_k,
    float routed_scaling_factor,
    void *workspace,
    size_t workspace_bytes);
int moe_softmax_topk_router_pytorch_bf16_workspace(
    const float *logits,
    int *indices,
    float *weights,
    int rows,
    int n_experts,
    int top_k,
    float routed_scaling_factor,
    void *workspace,
    size_t workspace_bytes);

// Backward for hard top-k followed by softmax over selected values.
void topk_softmax_backward_f32(const int *indices,
                               const float *weights,
                               const float *d_weights,
                               float *d_scores,
                               int num_tokens,
                               int n_experts_or_keys,
                               int k);

// Batched top-K for multiple tokens
void topk_batched_f32(const float *scores,
                      int num_tokens,
                      int n_experts,
                      int k,
                      int *indices,
                      float *weights);

// Nemotron-H/DeepSeek-style group-limited MoE router over sigmoid scores.
void nemotron_group_limited_topk_router_f32(const float *scores,
                                            const float *correction_bias,
                                            int *indices,
                                            float *weights,
                                            int rows,
                                            int n_experts,
                                            int top_k,
                                            int n_group,
                                            int topk_group,
                                            int norm_topk_prob,
                                            float routed_scaling_factor);

// Argmax (top-1)
int argmax_f32(const float *scores, int n);

// Greedy speculative verification for one candidate token.
// accepted=1 when draft_token equals argmax(target_logits), otherwise 0.
void speculative_verify_greedy_f32(const float *target_logits,
                                   int vocab_size,
                                   int draft_token,
                                   int *accepted,
                                   int *verified_token);

// Greedy one-token speculative commit state update.
// Appends verified_token when capacity allows, advances target_position, and
// keeps draft_position synchronized for the one-token verifier milestone.
void speculative_commit_one_i32(int accepted,
                                int verified_token,
                                int *token_buffer,
                                int *token_count,
                                int max_tokens,
                                int *target_position,
                                int *draft_position,
                                int *accepted_count,
                                int *rejected_count);

// =============================================================================
// DeepSeek-style scalar reference kernels
// =============================================================================

void deepseek_mhc_mix_f32(const float *streams,
                          const float *mix,
                          float *out,
                          int tokens,
                          int n_streams,
                          int dim);

void deepseek_mhc_mix_backward_f32(const float *d_out,
                                   const float *streams,
                                   const float *mix,
                                   float *d_streams,
                                   float *d_mix,
                                   int tokens,
                                   int n_streams,
                                   int dim);

void deepseek_dsa_topk_softmax_f32(const float *scores,
                                   int *indices,
                                   float *weights,
                                   int tokens,
                                   int heads,
                                   int key_count,
                                   int top_k);

void deepseek_dsa_topk_softmax_backward_f32(const int *indices,
                                            const float *weights,
                                            const float *d_weights,
                                            float *d_scores,
                                            int tokens,
                                            int heads,
                                            int key_count,
                                            int top_k);

void deepseek_csa_attention_f32(const float *q,
                                const float *k,
                                const float *v,
                                const int *indices,
                                float *out,
                                float *attn,
                                int query_tokens,
                                int key_tokens,
                                int heads,
                                int dim,
                                int top_k,
                                float scale);

int attention_forward_query_key_head_major_f32(
    const float *query,
    const float *key,
    const float *value,
    float *output,
    float *score_scratch,
    int num_heads,
    int query_tokens,
    int key_tokens,
    int head_dim,
    float scale);

int attention_forward_query_key_head_major_f32_decode_heads(
    const float *query,
    const float *key,
    const float *value,
    float *output,
    float *score_scratch,
    int num_heads,
    int query_tokens,
    int key_tokens,
    int head_dim,
    float scale);

int attention_forward_query_key_head_major_f32_packed_k(
    const float *query,
    const float *key,
    const float *value,
    float *output,
    float *score_scratch,
    float *key_transpose_scratch,
    int num_heads,
    int query_tokens,
    int key_tokens,
    int head_dim,
    float scale);

/* Postprocess selected attention heads to token-first-frame indices.
 * The host remains responsible for tokenizer word grouping and time offsets. */
int alignment_attention_dtw_f32(
    const float *attention, size_t attention_elements,
    size_t heads, size_t tokens, size_t frames,
    size_t token_stride, size_t head_stride, size_t median_width,
    float *score_scratch, size_t score_elements,
    float *mean_scratch, size_t mean_elements,
    float *cost_scratch, size_t cost_elements,
    uint8_t *trace_scratch, size_t trace_elements,
    int32_t *token_frames, size_t token_capacity);

/* Optional last-query attention observation into a caller-owned
 * [layer,head,frame_capacity] trace. The selected layer is the only output
 * region changed on success. */
int attention_last_query_prob_trace_f32(
    const float *query, size_t query_elements,
    const float *key, size_t key_elements,
    float *trace, size_t trace_elements,
    float *score_scratch, size_t score_elements,
    size_t layers, size_t layer, size_t heads,
    size_t query_tokens, size_t key_tokens,
    size_t frame_capacity, size_t head_dim, float scale);

int attention_forward_query_key_head_major_tiled_f16kv_fp32(
    const float *query,
    const float *key,
    const float *value,
    float *output,
    int num_heads,
    int query_tokens,
    int key_tokens,
    int head_dim,
    float scale);

void deepseek_csa_attention_backward_f32(const float *d_out,
                                         const float *q,
                                         const float *k,
                                         const float *v,
                                         const int *indices,
                                         const float *attn,
                                         float *d_q,
                                         float *d_k,
                                         float *d_v,
                                         int query_tokens,
                                         int key_tokens,
                                         int heads,
                                         int dim,
                                         int top_k,
                                         float scale);

void deepseek_hybrid_attention_f32(const float *q,
                                   const float *k,
                                   const float *v,
                                   const int *indices,
                                   float *out,
                                   float *attn,
                                   int query_tokens,
                                   int key_tokens,
                                   int heads,
                                   int dim,
                                   int top_k,
                                   float scale,
                                   int mode);

void deepseek_mla_kv_decompress_f32(const float *compressed_kv,
                                    const float *kv_b_proj,
                                    float *k_nope,
                                    float *value,
                                    int tokens,
                                    int heads,
                                    int kv_lora_rank,
                                    int qk_nope_dim,
                                    int v_dim);

void deepseek_mla_kv_decompress_bf16(const float *compressed_kv,
                                     const uint16_t *kv_b_proj,
                                     float *k_nope,
                                     float *value,
                                     int tokens,
                                     int heads,
                                     int kv_lora_rank,
                                     int qk_nope_dim,
                                     int v_dim);
void deepseek_mla_kv_decompress_bf16_token_range(const float *compressed_kv,
                                                 const uint16_t *kv_b_proj,
                                                 float *k_nope,
                                                 float *value,
                                                 int tokens,
                                                 int heads,
                                                 int kv_lora_rank,
                                                 int qk_nope_dim,
                                                 int v_dim,
                                                 int token_begin,
                                                 int token_end);
void deepseek_mla_kv_decompress_bf16_parallel_dispatch(
    const float *compressed_kv,
    const uint16_t *kv_b_proj,
    float *k_nope,
    float *value,
    int tokens,
    int heads,
    int kv_lora_rank,
    int qk_nope_dim,
    int v_dim);

void deepseek_mla_partial_rope_concat_f32(const float *q_nope,
                                          const float *q_pe,
                                          const float *k_nope,
                                          const float *k_pe,
                                          const float *cos,
                                          const float *sin,
                                          float *query,
                                          float *key,
                                          int tokens,
                                          int heads,
                                          int qk_nope_dim,
                                          int qk_rope_dim);

void deepseek_mla_partial_rope_concat_packed_f32(const float *q_packed,
                                             const float *k_nope,
                                             const float *kv_a_packed,
                                             const float *cos,
                                             const float *sin,
                                             float *query,
                                             float *key,
                                             int tokens,
                                             int heads,
                                             int kv_lora_rank,
                                             int qk_nope_dim,
                                             int qk_rope_dim);

void deepseek_mla_partial_rope_concat_packed_bf16_storage(
    const float *q_packed,
    const float *k_nope,
    const float *kv_a_packed,
    const float *cos,
    const float *sin,
    float *query,
    float *key,
    int tokens,
    int heads,
    int kv_lora_rank,
    int qk_nope_dim,
    int qk_rope_dim);

// Attention backward (GQA-aware): computes d_q, d_k, d_v.
void attention_backward_causal_head_major_gqa(
    const float *d_output,
    const float *q,
    const float *k,
    const float *v,
    const float *attn_weights,
    float *d_q,
    float *d_k,
    float *d_v,
    float *d_scores,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int aligned_context_window);

// Attention backward (non-GQA): num_kv_heads == num_heads.
void attention_backward_causal_head_major(
    const float *d_output,
    const float *q,
    const float *k,
    const float *v,
    const float *attn_weights,
    float *d_q,
    float *d_k,
    float *d_v,
    float *d_scores,
    int num_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int aligned_context_window);

/* BF16 attention backward - caller provides scratch buffers (no internal malloc) */
void attention_backward_causal_head_major_gqa_bf16(
    const uint16_t *d_output,
    float *d_x,
    const uint16_t *q,
    const uint16_t *k,
    const uint16_t *v,
    const float *attn_weights,
    float *d_q,
    float *d_k,
    float *d_v,
    float *d_scores,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int aligned_context_window,
    float *scratch_d_output,  /* [num_heads * num_tokens * aligned_head_dim] */
    float *scratch_q,         /* [num_heads * num_tokens * aligned_head_dim] */
    float *scratch_k,         /* [num_kv_heads * num_tokens * aligned_head_dim] */
    float *scratch_v);        /* [num_kv_heads * num_tokens * aligned_head_dim] */

// RoPE (Rotary Position Embedding) kernels.
// Precompute cos/sin cache: [max_seq_len, rotary_dim/2].
void rope_precompute_cache_split(float *cos_cache,
                                float *sin_cache,
                                int max_seq_len,
                                int head_dim,
                                float base);

void rope_precompute_cache(float *cos_cache,
                           float *sin_cache,
                           int max_seq_len,
                           int head_dim,
                           float base,
                           int rotary_dim,
                           const char *scaling_type,
                           float scaling_factor);

void rope_precompute_cache_factored(float *cos_cache,
                           float *sin_cache,
                           int max_seq_len,
                           int head_dim,
                           float base,
                           int rotary_dim,
                           const char *scaling_type,
                           float scaling_factor,
                           const float *freq_factors);

/* Parameterized YaRN cache with explicit positions. The BF16 variant stores
 * the exact RNE BF16 cos/sin values consumed by PyTorch BF16 RoPE. */
void yarn_rope_cache_explicit_positions_f32(float *cos_cache,
                                  float *sin_cache,
                                  const int32_t *positions,
                                  int num_tokens,
                                  int rotary_dim,
                                  float freq_base,
                                  float factor,
                                  int original_context,
                                  float beta_fast,
                                  float beta_slow,
                                  float mscale,
                                  float mscale_all_dim);
void yarn_rope_cache_contiguous_positions_f32(float *cos_cache,
                                  float *sin_cache,
                                  int num_tokens,
                                  int rotary_dim,
                                  float freq_base,
                                  float factor,
                                  int original_context,
                                  float beta_fast,
                                  float beta_slow,
                                  float mscale,
                                  float mscale_all_dim);
void yarn_rope_cache_explicit_positions_bf16(uint16_t *cos_cache,
                                   uint16_t *sin_cache,
                                   const int32_t *positions,
                                   int num_tokens,
                                   int rotary_dim,
                                   float freq_base,
                                   float factor,
                                   int original_context,
                                   float beta_fast,
                                   float beta_slow,
                                   float mscale,
                                   float mscale_all_dim);

void rope_precompute_cache_factored_llama_cpu(float *cos_cache,
                                     float *sin_cache,
                                     int max_seq_len,
                                     int head_dim,
                                     float base,
                                     int rotary_dim,
                                     const char *scaling_type,
                                     float scaling_factor,
                                     const float *freq_factors);
void rope_precompute_cache_llama_cpu(float *cos_cache,
                                     float *sin_cache,
                                     int max_seq_len,
                                     int head_dim,
                                     float base,
                                     int rotary_dim,
                                     const char *scaling_type,
                                     float scaling_factor);

// Apply RoPE forward in-place: x[num_heads, num_tokens, aligned_head_dim].
void rope_forward(float *x,
                  const float *cos_cache,
                  const float *sin_cache,
                  int num_heads,
                  int num_tokens,
                  int head_dim,
                  int aligned_head_dim,
                  int pos_offset);

void rope_forward_with_rotary_dim(float *x,
                                  const float *cos_cache,
                                  const float *sin_cache,
                                  int num_heads,
                                  int num_tokens,
                                  int head_dim,
                                  int aligned_head_dim,
                                  int pos_offset,
                                  int rotary_dim);

// RoPE backward: inverse rotation.
void rope_backward(const float *d_out,
                   float *d_x,
                   const float *cos_cache,
                   const float *sin_cache,
                   int num_heads,
                   int num_tokens,
                   int head_dim,
                   int aligned_head_dim,
                   int pos_offset);

/* BF16 RoPE forward - caller provides scratch buffer */
void rope_forward_bf16(uint16_t *x,
                       const float *cos_cache,
                       const float *sin_cache,
                       int num_heads,
                       int num_tokens,
                       int head_dim,
                       int aligned_head_dim,
                       int pos_offset,
                       float *scratch); /* [num_heads * num_tokens * aligned_head_dim] */

/* BF16 RoPE backward - caller provides scratch buffers */
void rope_backward_bf16(const uint16_t *d_out,
                        uint16_t *d_x,
                        const float *cos_cache,
                        const float *sin_cache,
                        int num_heads,
                        int num_tokens,
                        int head_dim,
                        int aligned_head_dim,
                        int pos_offset,
                        float *scratch_d_out, /* [num_heads * num_tokens * aligned_head_dim] */
                        float *scratch_d_x);  /* [num_heads * num_tokens * aligned_head_dim] */

// RoPE backward in-place.
void rope_backward_inplace(float *d_x,
                           const float *cos_cache,
                           const float *sin_cache,
                           int num_heads,
                           int num_tokens,
                           int head_dim,
                           int aligned_head_dim,
                           int pos_offset);

void rope_forward_strided(float *x,
                          const float *cos_cache,
                          const float *sin_cache,
                          int num_heads,
                          int num_tokens,
                          int head_dim,
                          int aligned_head_dim,
                          int pos_offset,
                          int head_stride_tokens);

void rope_forward_strided_with_rotary_dim(float *x,
                                          const float *cos_cache,
                                          const float *sin_cache,
                                          int num_heads,
                                          int num_tokens,
                                          int head_dim,
                                          int aligned_head_dim,
                                          int pos_offset,
                                          int head_stride_tokens,
                                          int rotary_dim);

// Combined RoPE for Q and K.
void rope_forward_qk(float *q,
                     float *k,
                     const float *cos_cache,
                     const float *sin_cache,
                     int num_heads,
                     int num_kv_heads,
                     int num_tokens,
                     int head_dim,
                     int aligned_head_dim,
                     int pos_offset);

void rope_forward_qk_with_rotary_dim(float *q,
                                     float *k,
                                     const float *cos_cache,
                                     const float *sin_cache,
                                     int num_heads,
                                     int num_kv_heads,
                                     int num_tokens,
                                     int head_dim,
                                     int aligned_head_dim,
                                     int pos_offset,
                                     int rotary_dim);

void rope_forward_qk_split_llama_token_range_f32(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base,
    int token_begin, int token_end);

void rope_forward_qk_split_direct_f32(float *q,
                                      float *k,
                                      const float *freq_factors,
                                      int use_freq_factors,
                                      int num_heads,
                                      int num_kv_heads,
                                      int num_tokens,
                                      int head_dim,
                                      int aligned_head_dim,
                                      int pos_offset,
                                      int rotary_dim,
                                      float freq_base);
void rope_forward_qk_split_direct_muse_pytorch_bf16_storage(
    float *q, float *k, const float *freq_factors, int use_freq_factors,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int pos_offset, int rotary_dim, float freq_base);
void rope_forward_qk_split_direct_token_range_f32(
    float *q,
    float *k,
    const float *freq_factors,
    int use_freq_factors,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int pos_offset,
    int rotary_dim,
    float freq_base,
    int token_begin,
    int token_end);
void rope_forward_q_split_direct_f32(float *q,
                                     const float *freq_factors,
                                     int use_freq_factors,
                                     int num_heads,
                                     int num_tokens,
                                     int head_dim,
                                     int aligned_head_dim,
                                     int pos_offset,
                                     int rotary_dim,
                                     float freq_base);
void rope_forward_q_split_llama_f32(float *q,
                                    const float *freq_factors,
                                    int use_freq_factors,
                                    int num_heads,
                                    int num_tokens,
                                    int head_dim,
                                    int aligned_head_dim,
                                    int pos_offset,
                                    int rotary_dim,
                                    float freq_base);

void rope_forward_qk_gemma4_direct(float *q,
                                   float *k,
                                   const float *freq_factors,
                                   int use_freq_factors,
                                   int num_heads,
                                   int num_kv_heads,
                                   int num_tokens,
                                   int head_dim,
                                   int aligned_head_dim,
                                   int pos_offset,
                                   int rotary_dim,
                                   float freq_base);
void rope_forward_qk_with_rotary_dim_cache_stride(float *q,
                                                  float *k,
                                                  const float *cos_cache,
                                                  const float *sin_cache,
                                                  int num_heads,
                                                  int num_kv_heads,
                                                  int num_tokens,
                                                  int head_dim,
                                                  int aligned_head_dim,
                                                  int pos_offset,
                                                  int rotary_dim,
                                                  int cache_rotary_dim);

void rope_forward_qk_pairwise_with_rotary_dim(float *q,
                                              float *k,
                                              const float *cos_cache,
                                              const float *sin_cache,
                                              int num_heads,
                                              int num_kv_heads,
                                              int num_tokens,
                                              int head_dim,
                                              int aligned_head_dim,
                                              int pos_offset,
                                              int rotary_dim);

void rope_forward_qk_pairwise_llama_cpu(float *q,
                                        float *k,
                                        const float *cos_cache,
                                        const float *sin_cache,
                                        int num_heads,
                                        int num_kv_heads,
                                        int num_tokens,
                                        int head_dim,
                                        int aligned_head_dim,
                                        int pos_offset,
                                        int rotary_dim);

void mrope_qk_text(float *q,
                   float *k,
                   int num_heads,
                   int num_kv_heads,
                   int num_tokens,
                   int head_dim,
                   int aligned_head_dim,
                   int pos_offset,
                   int n_dims,
                   int section_0,
                   int section_1,
                   int section_2,
                   int section_3,
                   int n_ctx_orig,
                   float freq_base,
                   float freq_scale,
                   float ext_factor,
                   float attn_factor,
                   float beta_fast,
                   float beta_slow);

void mrope_qk_vision(float *q,
                     float *k,
                     const int32_t *positions,
                     int num_heads,
                     int num_kv_heads,
                     int num_tokens,
                     int head_dim,
                     int aligned_head_dim,
                     int n_dims,
                     int section_0,
                     int section_1,
                     int section_2,
                     int section_3,
                     int n_ctx_orig,
                     float freq_base,
                     float freq_scale,
                     float ext_factor,
                     float attn_factor,
                     float beta_fast,
                     float beta_slow);


void mrope_qk_vision_bf16_storage(float *q, float *k, const int32_t *positions,
                                  int num_heads, int num_kv_heads, int num_tokens,
                                  int head_dim, int aligned_head_dim, int n_dims,
                                  int section_0, int section_1, int section_2, int section_3,
                                  int n_ctx_orig, float freq_base, float freq_scale,
                                  float ext_factor, float attn_factor,
                                  float beta_fast, float beta_slow);
void mrope_qk_vision_bf16_pytorch_storage(float *q, float *k, const int32_t *positions,
                                          int num_heads, int num_kv_heads, int num_tokens,
                                          int head_dim, int aligned_head_dim, int n_dims,
                                          int section_0, int section_1, int section_2, int section_3,
                                          int n_ctx_orig, float freq_base, float freq_scale,
                                          float ext_factor, float attn_factor,
                                          float beta_fast, float beta_slow);

void mrope_qk_text_imrope_positions_bf16_pytorch_storage(
    float *q, float *k, const int32_t *positions,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int n_dims,
    int section_0, int section_1, int section_2, int section_3,
    int n_ctx_orig, float freq_base, float freq_scale,
    float ext_factor, float attn_factor, float beta_fast, float beta_slow);

void mrope_qk_vision_fp16_storage(float *q, float *k, const int32_t *positions,
                                  int num_heads, int num_kv_heads, int num_tokens,
                                  int head_dim, int aligned_head_dim, int n_dims,
                                  int section_0, int section_1, int section_2, int section_3,
                                  int n_ctx_orig, float freq_base, float freq_scale,
                                  float ext_factor, float attn_factor,
                                  float beta_fast, float beta_slow);

void rope_forward_qk_gemma4v_vision_xy(float *q,
                                       float *k,
                                       int num_heads,
                                       int num_kv_heads,
                                       int num_tokens,
                                       int head_dim,
                                       int aligned_head_dim,
                                       int grid_w,
                                       int rotary_dim,
                                       float freq_base);

void mrope_qk_imrope_positions(float *q,
                               float *k,
                               const int32_t *positions,
                               int num_heads,
                               int num_kv_heads,
                               int num_tokens,
                               int head_dim,
                               int aligned_head_dim,
                               int n_dims,
                               int section_0,
                               int section_1,
                               int section_2,
                               int section_3,
                               int n_ctx_orig,
                               float freq_base,
                               float freq_scale,
                               float ext_factor,
                               float attn_factor,
                               float beta_fast,
                               float beta_slow);

void mrope_qk_text_imrope(float *q,
                          float *k,
                          int num_heads,
                          int num_kv_heads,
                          int num_tokens,
                          int head_dim,
                          int aligned_head_dim,
                          int pos_offset,
                          int n_dims,
                          int section_0,
                          int section_1,
                          int section_2,
                          int section_3,
                          int n_ctx_orig,
                          float freq_base,
                          float freq_scale,
                          float ext_factor,
                          float attn_factor,
                          float beta_fast,
                          float beta_slow);

void mrope_qk_text_imrope_bf16_pytorch_storage(float *q,
                                                float *k,
                                                int num_heads,
                                                int num_kv_heads,
                                                int num_tokens,
                                                int head_dim,
                                                int aligned_head_dim,
                                                int pos_offset,
                                                int n_dims,
                                                int section_0,
                                                int section_1,
                                                int section_2,
                                                int section_3,
                                                int n_ctx_orig,
                                                float freq_base,
                                                float freq_scale,
                                                float ext_factor,
                                                float attn_factor,
                                                float beta_fast,
                                                float beta_slow);

void rope_forward_qk_strided(float *q,
                             float *k,
                             const float *cos_cache,
                             const float *sin_cache,
                             int num_heads,
                             int num_kv_heads,
                             int num_tokens,
                             int head_dim,
                             int aligned_head_dim,
                             int pos_offset,
                             int q_stride_tokens,
                             int k_stride_tokens);

void rope_forward_qk_strided_with_rotary_dim(float *q,
                                             float *k,
                                             const float *cos_cache,
                                             const float *sin_cache,
                                             int num_heads,
                                             int num_kv_heads,
                                             int num_tokens,
                                             int head_dim,
                                             int aligned_head_dim,
                                             int pos_offset,
                                             int q_stride_tokens,
                                             int k_stride_tokens,
                                             int rotary_dim);

void rope_backward_qk(const float *d_q_out,
                      const float *d_k_out,
                      float *d_q,
                      float *d_k,
                      const float *cos_cache,
                      const float *sin_cache,
                      int num_heads,
                      int num_kv_heads,
                      int num_tokens,
                      int head_dim,
                      int aligned_head_dim,
                      int pos_offset);

void rope_backward_qk_pairwise_with_rotary_dim(const float *d_q_out,
                                               const float *d_k_out,
                                               float *d_q,
                                               float *d_k,
                                               const float *cos_cache,
                                               const float *sin_cache,
                                               int num_heads,
                                               int num_kv_heads,
                                               int num_tokens,
                                               int head_dim,
                                               int aligned_head_dim,
                                               int pos_offset,
                                               int rotary_dim);

/* BF16 RoPE forward for Q and K - caller provides scratch buffers */
void rope_forward_qk_bf16(uint16_t *q,
                          uint16_t *k,
                          const float *cos_cache,
                          const float *sin_cache,
                          int num_heads,
                          int num_kv_heads,
                          int num_tokens,
                          int head_dim,
                          int aligned_head_dim,
                          int pos_offset,
                          float *scratch_q,  /* [num_heads * num_tokens * aligned_head_dim] */
                          float *scratch_k); /* [num_kv_heads * num_tokens * aligned_head_dim] */

void rope_forward_qk_bf16_with_rotary_dim(uint16_t *q,
                                          uint16_t *k,
                                          const float *cos_cache,
                                          const float *sin_cache,
                                          int num_heads,
                                          int num_kv_heads,
                                          int num_tokens,
                                          int head_dim,
                                          int aligned_head_dim,
                                          int pos_offset,
                                          int rotary_dim,
                                          float *scratch_q,
                                          float *scratch_k);

void rope_forward_bf16_with_rotary_dim(uint16_t *x,
                                       const float *cos_cache,
                                       const float *sin_cache,
                                       int num_heads,
                                       int num_tokens,
                                       int head_dim,
                                       int aligned_head_dim,
                                       int pos_offset,
                                       int rotary_dim,
                                       float *scratch);

/* BF16 RoPE backward for Q and K - caller provides scratch buffers */
void rope_backward_qk_bf16(const uint16_t *d_q_out,
                           const uint16_t *d_k_out,
                           uint16_t *d_q,
                           uint16_t *d_k,
                           const float *cos_cache,
                           const float *sin_cache,
                           int num_heads,
                           int num_kv_heads,
                           int num_tokens,
                           int head_dim,
                           int aligned_head_dim,
                           int pos_offset,
                           float *scratch_dq_out, /* [num_heads * num_tokens * aligned_head_dim] */
                           float *scratch_dq,     /* [num_heads * num_tokens * aligned_head_dim] */
                           float *scratch_dk_out, /* [num_kv_heads * num_tokens * aligned_head_dim] */
                           float *scratch_dk);    /* [num_kv_heads * num_tokens * aligned_head_dim] */

// Token embedding lookup (optionally adds positional embeddings).
// token_embeddings: [vocab_size x aligned_embed_dim]
// pos_embeddings: [context_window x aligned_embed_dim] or NULL if add_pos == 0.
// output: [context_window x aligned_embed_dim]
void embedding_forward(const int32_t *token_ids,
                       int token_count,
                       int vocab_size,
                       const float *token_embeddings,
                       const float *pos_embeddings,
                       float *output,
                       int embed_dim,
                       int aligned_embed_dim,
                       int context_window,
                       int add_pos);

void embedding_forward_q4_k(const int32_t *token_ids,
                            int token_count,
                            int vocab_size,
                            const void *token_embeddings,
                            const float *pos_embeddings,
                            float *output,
                            int embed_dim,
                            int aligned_embed_dim,
                            int context_window,
                            int add_pos);

void embedding_forward_q5_0(const int32_t *token_ids,
                            int token_count,
                            int vocab_size,
                            const void *token_embeddings,
                            const float *pos_embeddings,
                            float *output,
                            int embed_dim,
                            int aligned_embed_dim,
                            int context_window,
                            int add_pos);

void embedding_forward_q6_k(const int32_t *token_ids,
                            int token_count,
                            int vocab_size,
                            const void *token_embeddings,
                            const float *pos_embeddings,
                            float *output,
                            int embed_dim,
                            int aligned_embed_dim,
                            int context_window,
                            int add_pos);

void embedding_forward_q8_0(const int32_t *token_ids,
                            int token_count,
                            int vocab_size,
                            const void *token_embeddings,
                            const float *pos_embeddings,
                            float *output,
                            int embed_dim,
                            int aligned_embed_dim,
                            int context_window,
                            int add_pos);

	void embedding_forward_bf16(const int32_t *token_ids,
	                            int token_count,
	                            int vocab_size,
	                            const uint16_t *token_embeddings,
	                            const uint16_t *pos_embeddings,
	                            uint16_t *output,
	                            int embed_dim,
	                            int aligned_embed_dim,
	                            int context_window,
	                            int add_pos);

void embedding_forward_bf16_fp32(const int32_t *token_ids,
                                 int token_count,
                                 int vocab_size,
                                 const uint16_t *token_embeddings,
                                 const float *pos_embeddings,
                                 float *output,
                                 int embed_dim,
                                 int aligned_embed_dim,
                                 int context_window,
                                 int add_pos);

// Embedding backward: accumulates into d_token_embeddings and d_pos_embeddings.
// d_output: [context_window x aligned_embed_dim]
// d_token_embeddings: [vocab_size x aligned_embed_dim]
// d_pos_embeddings: [context_window x aligned_embed_dim] (optional)
	void embedding_backward(const int32_t *token_ids,
	                        int token_count,
	                        const float *d_output,
                        float *d_token_embeddings,
                        float *d_pos_embeddings,
                        int vocab_size,
                        int embed_dim,
	                        int aligned_embed_dim,
	                        int context_window,
	                        int add_pos);

	void embedding_backward_bf16(const int32_t *token_ids,
	                             int token_count,
	                             const uint16_t *d_output,
	                             uint16_t *d_token_embeddings,
	                             uint16_t *d_pos_embeddings,
	                             int vocab_size,
	                             int embed_dim,
	                             int aligned_embed_dim,
	                             int context_window,
	                             int add_pos);

	void embedding_backward_bf16_mixed(const int32_t *token_ids,
	                                   int token_count,
	                                   const uint16_t *d_output,
	                                   float *d_token_embeddings,
	                                   float *d_pos_embeddings,
	                                   int vocab_size,
	                                   int embed_dim,
	                                   int aligned_embed_dim,
	                                   int context_window,
	                                   int add_pos);

// Softmax cross-entropy loss + gradient w.r.t logits.
// logits: [tokens x vocab_size], targets: [tokens], d_logits: [tokens x vocab_size]
	void softmax_cross_entropy_loss(const float *logits,
	                                const int32_t *targets,
	                                int tokens,
	                                int vocab_size,
	                                float *d_logits,
	                                float *loss_out);
	void softmax_cross_entropy_loss_ptref(const float *logits,
	                                      const int32_t *targets,
	                                      int tokens,
	                                      int vocab_size,
	                                      float *d_logits,
	                                      float *loss_out);

	/* BF16 softmax cross-entropy loss - caller provides scratch buffers */
	void softmax_cross_entropy_loss_bf16(const uint16_t *logits,
	                                     const int32_t *targets,
	                                     int tokens,
	                                     int vocab_size,
	                                     uint16_t *d_logits,
	                                     float *loss_out,
	                                     float *scratch_logits,   /* [tokens * vocab_size] */
	                                     float *scratch_d_logits); /* [tokens * vocab_size] */

	// Vision helpers (patchify/unpatchify).
	void im2patch(const float *image,
	              float *patches,
	              int C, int H, int W, int P);
	void im2patch_fp16_round_f32(const float *image,
	                            float *patches,
	                            int C, int H, int W, int P);
	void patch2im(const float *d_patches,
	              float *d_image,
	              int C, int H, int W, int P);
	void position_embeddings_add(float *x,
	                            const float *position_embd,
	                            int num_tokens,
	                            int embed_dim,
	                            int num_positions);
	void position_embeddings_add_at_offset(float *x,
	                                      const float *position_embd,
	                                      int num_tokens,
	                                      int embed_dim,
	                                      int num_positions,
	                                      int start_position);
	void position_embeddings_add_tiled_2d(float *x,
	                                      const float *position_embd,
	                                      int grid_h,
	                                      int grid_w,
	                                      int embed_dim,
	                                      int merge_size,
	                                      int source_grid_size);
	void position_embeddings_add_tiled_2d_align_corners(float *x,
	                                                    const float *position_embd,
	                                                    int grid_h,
	                                                    int grid_w,
	                                                    int embed_dim,
	                                                    int merge_size,
	                                                    int source_grid_size);
	void position_embeddings_add_tiled_2d_align_corners_ggml(float *x,
	                                                    const float *position_embd,
	                                                    int grid_h,
	                                                    int grid_w,
	                                                    int embed_dim,
	                                                    int merge_size,
	                                                    int source_grid_size);
	void position_embeddings_add_tiled_2d_align_corners_bf16(float *x,
	                                                         const float *position_embd,
	                                                         int grid_h,
	                                                         int grid_w,
	                                                         int embed_dim,
	                                                         int merge_size,
	                                                         int source_grid_size);
	void position_embeddings_add_tiled_2d_align_corners_fp32_interp_bf16(
	    float *x,
	    const float *position_embd,
	    int grid_h,
	    int grid_w,
	    int embed_dim,
	    int merge_size,
	    int source_grid_size);
	void position_embeddings_add_gemma4v_xy(float *x,
	                                       const float *position_embd,
	                                       int grid_h,
	                                       int grid_w,
	                                       int embed_dim,
	                                       int source_grid_size);
	void vision_position_ids_2d_merge(int32_t *positions,
	                                 int grid_h,
	                                 int grid_w,
	                                 int merge_size);
	void rowwise_bias_add(float *x,
	                      const float *bias,
	                      int rows,
	                      int dim);
	void add_stream_inplace(float *a,
	                       const float *b,
	                       size_t n);
	void add_stream_reorder_2d(float *main_inout,
	                           float *aux_scratch,
	                           int grid_h,
	                           int grid_w,
	                           int embed_dim,
	                           int merge_size);
	void spatial_merge_2x2(const float *input,
	                      float *output,
	                      int grid_h,
	                      int grid_w,
	                       int embed_dim);
	void spatial_merge_contiguous_tiled(const float *input,
	                                    float *output,
	                                    int grid_h,
	                                    int grid_w,
	                                    int embed_dim,
	                                    int merge_size);
	void spatial_average_pool_contiguous(const float *input,
	                                     float *output,
	                                     int grid_h,
	                                     int grid_w,
	                                     int embed_dim,
	                                     int merge_size);
	void feature_concat_2way(const float *main_input,
	                         const float *branch_input,
	                         float *output,
	                         int rows,
	                         int main_dim,
	                         int branch_slice_dim,
	                         int num_branch_slices);
void gemma4_vision_projector_prep_forward(const float *input,
                                           float *output,
                                           int tokens,
                                           int dim,
                                           float scale,
                                           float eps);

int ck_multimodal_prefix_insert_f32(const float *source_rows,
                                    int32_t *token_ids,
                                    float *decoder_rows,
                                    int row_count,
                                    int source_row_stride,
                                    int decoder_row_stride,
                                    int copy_dim,
                                    int start_row,
                                    int decoder_capacity);
int ck_multimodal_mrope_positions_2d(int32_t *positions,
                                    int total_tokens,
                                    int prefix_start,
                                    int position_base,
                                    int prefix_tokens,
                                    int grid_x,
                                    int grid_y,
                                    int text_pos);


	void im2patch_bf16(const uint16_t *image,
	                   uint16_t *patches,
	                   int C, int H, int W, int P);
	void patch2im_bf16(const uint16_t *d_patches,
	                   uint16_t *d_image,
	                   int C, int H, int W, int P);

#ifdef __cplusplus
} // extern "C"
#endif

#endif // CKERNEL_ENGINE_H
