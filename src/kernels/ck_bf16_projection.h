#ifndef CK_BF16_PROJECTION_H
#define CK_BF16_PROJECTION_H

/* A composite chooses one reduction contract for all its projections.
 * Do not change the standalone oneDNN entry point or its version checks. */
#include "ckernel_engine.h"
#include "bf16_utils.h"
#if defined(CK_PORTABLE_BF16)
static inline void ck_bf16_projection(
    const float *a, const void *b, const float *bias, float *out,
    int m, int n, int k, uint16_t *input, size_t input_bytes,
    uint16_t *output, size_t output_bytes, uint16_t *offset, size_t offset_bytes)
{
    /* The exact row provider rounds activations to BF16 and reduces in
     * ascending K order in FP32. Round only after adding the stored bias. */
    (void)input; (void)input_bytes; (void)output; (void)output_bytes;
    (void)offset; (void)offset_bytes;
    gemm_nt_bf16_parallel_dispatch(a, b, NULL, out, m, n, k);
    for (int row = 0; row < m; ++row) {
        float *dest = out + (size_t)row * n;
        for (int col = 0; col < n; ++col) {
            float x = dest[col];
            if (bias) x += bf16_to_float(float_to_bf16(bias[col]));
            dest[col] = bf16_to_float(float_to_bf16(x));
        }
    }
}
#else
#define ck_bf16_projection gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace
#endif
#endif
