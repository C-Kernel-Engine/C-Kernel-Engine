/**
 * @file gemm_kernels_q5_0_sse.c
 * @brief SSE4.1 GEMM for Q5_0 quantized weights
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
 * Compatible with Sandy Bridge/Ivy Bridge and later.
 */

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#include "ckernel_quant.h"

void gemm_nt_q5_0_sse(const float *A,
                      const void *B,
                      const float *bias,
                      float *C,
                      int M, int N, int K)
{
    const block_q5_0 *blocks = (const block_q5_0 *)B;
    const int blocks_per_row = K / QK5_0;

    for (int m = 0; m < M; m++) {
        const float *a_row = &A[m * K];

        for (int n = 0; n < N; n++) {
            __m128 sum_v = _mm_setzero_ps();
            
            for (int b = 0; b < blocks_per_row; b++) {
                const block_q5_0 *block = &blocks[n * blocks_per_row + b];
                float d_val = CK_FP16_TO_FP32(block->d);
                const float *ap = &a_row[b * QK5_0];

                uint32_t qh_val;
                memcpy(&qh_val, block->qh, sizeof(qh_val));

                // Each nibble has a fifth bit at its logical index in qh.
                uint8_t q_vals[32];
                for (int j = 0; j < 16; j++) {
                     uint8_t v = (block->qs[j] & 0x0F) | (((qh_val >> j) & 1) << 4);
                     q_vals[j] = v;
                }
                for (int j = 0; j < 16; j++) {
                     uint8_t v = (block->qs[j] >> 4) | (((qh_val >> (j+16)) & 1) << 4);
                     q_vals[j+16] = v;
                }

                // Now we have 32 uint8_t values 0..31.
                // Subtract 16, convert to float, mul by d, mul by x.
                
                // Process 32 elements in 8x __m128 ops
                for (int k=0; k<32; k+=4) {
                    // Load 4 bytes
                    // Convert to 4 floats
                    // (x - 16) * d * a
                    
                    float w0 = (float)((int)q_vals[k] - 16) * d_val;
                    float w1 = (float)((int)q_vals[k+1] - 16) * d_val;
                    float w2 = (float)((int)q_vals[k+2] - 16) * d_val;
                    float w3 = (float)((int)q_vals[k+3] - 16) * d_val;
                    
                    __m128 w = _mm_set_ps(w3, w2, w1, w0);
                    __m128 x = _mm_loadu_ps(&ap[k]);
                    sum_v = _mm_add_ps(sum_v, _mm_mul_ps(w, x));
                }
            }

            // Hsum
            float output;
            _mm_store_ss(&output, _mm_hadd_ps(_mm_hadd_ps(sum_v, sum_v), sum_v));
            C[m * N + n] = output + (bias ? bias[n] : 0.0f);
        }
    }
}
