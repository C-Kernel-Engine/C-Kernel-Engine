/* Test-only access to private projection entry points. Keep production linkage unchanged. */
#include "../src/ckernel_orchestration.c"

__attribute__((visibility("default")))
void probe_attention(const float *x, const float *w, const float *bias,
                     float *out, float *scratch, int tokens, int width, int heads, int dim)
{
    ck_attention_project_head_major_quant(x, w, bias, out, scratch, tokens,
                                          width, heads, dim, CK_DT_FP32);
}

__attribute__((visibility("default")))
void probe_qkv(const float *x, const float *wq, const float *wk, const float *wv,
               float *q, float *k, float *v, int tokens, int width, int heads, int dim)
{
    ck_qkv_project_head_major_quant(x, wq, NULL, CK_DT_FP32, wk, NULL, CK_DT_FP32,
        wv, NULL, CK_DT_FP32, q, k, v, tokens, tokens, width, heads, heads, dim);
}
