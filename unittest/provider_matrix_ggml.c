/* Standalone GGML oracle. No CKE symbols or provider selection in this module. */
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <math.h>
#include <string.h>

void matrix_quantize(const float *x, void *dst, int count, int is_k)
{
    if (is_k) quantize_row_q8_K_ref(x, dst, count);
    else quantize_row_q8_0_ref(x, dst, count);
}

/* One causal window per call. Input keys and values are [tokens, dim]. */
int matrix_attention(const float *query, const float *keys, const float *values,
                     float *out, int tokens, int dim, float scale)
{
    ggml_cpu_init();
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){4 * 1024 * 1024, NULL, false});
    if (!ctx) return -1;
    struct ggml_tensor *q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, 1);
    struct ggml_tensor *k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, tokens);
    struct ggml_tensor *v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, tokens);
    memcpy(q->data, query, ggml_nbytes(q));
    memcpy(k->data, keys, ggml_nbytes(k));
    memcpy(v->data, values, ggml_nbytes(v));
    struct ggml_tensor *scores = ggml_scale(ctx, ggml_mul_mat(ctx, k, q), scale);
    struct ggml_tensor *probs = ggml_soft_max(ctx, scores);
    struct ggml_tensor *result = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), probs);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    int status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    if (status == GGML_STATUS_SUCCESS) memcpy(out, result->data, ggml_nbytes(result));
    ggml_free(ctx);
    return status;
}

int matrix_q5(const void *packed, const void *q8, const float *bias, float *out,
              int m, int n, int k)
{
    ggml_cpu_init();
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){4 * 1024 * 1024, NULL, false});
    if (!ctx) return -1;
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, k, n);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(w->data, packed, ggml_nbytes(w));
    memcpy(b->data, bias, ggml_nbytes(b));
    dequantize_row_q8_0(q8, x->data, m * k);
    struct ggml_tensor *result = ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    int status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    if (status == GGML_STATUS_SUCCESS) memcpy(out, result->data, ggml_nbytes(result));
    ggml_free(ctx);
    return status;
}
