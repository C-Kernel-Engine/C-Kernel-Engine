/* Standalone GGML oracle. No CKE symbols or provider selection in this module. */
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include <math.h>
#include <string.h>

static int evaluate(struct ggml_context *ctx, struct ggml_tensor *result, float *dst)
{
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    int status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    if (status == GGML_STATUS_SUCCESS) memcpy(dst, result->data, ggml_nbytes(result));
    ggml_free(ctx);
    return status;
}

static struct ggml_context *oracle_context(void)
{
    ggml_cpu_init();
    return ggml_init((struct ggml_init_params){4 * 1024 * 1024, NULL, false});
}

void matrix_quantize(const float *x, void *dst, int count, int is_k)
{
    if (is_k) quantize_row_q8_K_ref(x, dst, count);
    else quantize_row_q8_0_ref(x, dst, count);
}

/* One causal window per call. Input keys and values are [tokens, dim]. */
int matrix_attention(const float *query, const float *keys, const float *values,
                     float *out, int tokens, int dim, float scale)
{
    struct ggml_context *ctx = oracle_context();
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
    return evaluate(ctx, result, out);
}

int matrix_q5(const void *packed, const void *q8, const float *bias, float *out,
              int m, int n, int k)
{
    struct ggml_context *ctx = oracle_context();
    if (!ctx) return -1;
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_0, k, n);
    struct ggml_tensor *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor *b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    memcpy(w->data, packed, ggml_nbytes(w));
    memcpy(b->data, bias, ggml_nbytes(b));
    dequantize_row_q8_0(q8, x->data, m * k);
    struct ggml_tensor *result = ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
    return evaluate(ctx, result, out);
}

int matrix_inject(const float *hyper, const float *block, const float *weight,
                  float *dst, int rows, int streams, int width)
{
    struct ggml_context *ctx = oracle_context();
    if (!ctx) return -1;
    struct ggml_tensor *h = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, streams, rows);
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, rows);
    struct ggml_tensor *w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, streams, rows);
    memcpy(h->data, hyper, ggml_nbytes(h));
    memcpy(x->data, block, ggml_nbytes(x));
    memcpy(w->data, weight, ggml_nbytes(w));
    return evaluate(ctx, ggml_add(ctx, h, ggml_mul(ctx, ggml_repeat(ctx, x, h), w)), dst);
}

int matrix_rope(const float *src, float *dst, int heads, int dim, int rotary, int pos)
{
    struct ggml_context *ctx = oracle_context();
    if (!ctx) return -1;
    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, 1);
    struct ggml_tensor *p = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    memcpy(x->data, src, ggml_nbytes(x));
    *(int32_t *)p->data = pos;
    return evaluate(ctx, ggml_rope(ctx, x, p, rotary, 0), dst);
}

int matrix_flash(const float *q, const float *k, const float *v, float *dst,
                 int tokens, int heads, int kv_heads, int dim)
{
    struct ggml_context *ctx = oracle_context();
    if (!ctx) return -1;
    struct ggml_tensor *qt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, tokens, heads, 1);
    struct ggml_tensor *kt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, tokens, kv_heads, 1);
    struct ggml_tensor *vt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, tokens, kv_heads, 1);
    struct ggml_tensor *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tokens, tokens, 1, 1);
    memcpy(qt->data, q, ggml_nbytes(qt));
    memcpy(kt->data, k, ggml_nbytes(kt));
    memcpy(vt->data, v, ggml_nbytes(vt));
    for (int i = 0; i < tokens; ++i) {
        for (int j = 0; j < tokens; ++j) {
            ((ggml_fp16_t *)mask->data)[i*tokens+j] = ggml_fp32_to_fp16(j > i ? -INFINITY : 0);
        }
    }
    struct ggml_tensor *result = ggml_flash_attn_ext(ctx, qt, kt, vt, mask, 1.0f/sqrtf(dim), 0, 0);
    return evaluate(ctx, result, dst);
}
