#include "ckernel_engine.h"
#include "bf16_utils.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

void gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K);
#if defined(__AVX2__) && !defined(CK_TARGET_ARM)
void gemv_q4_k_q8_k_avx2(float *y,
                         const void *W,
                         const void *x_q8,
                         int M,
                         int K);
#endif
void gemm_nt_q5_0_q8_0_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K);
void gemm_nt_q6_k_q8_k_parallel_dispatch(
    const void *A, const void *B, const float *bias, float *C,
    int M, int N, int K);

static inline float ck_bf16_round(float value) {
    return bf16_to_float(float_to_bf16(value));
}

static inline float ck_sigmoid_bf16(float value) {
    return ck_bf16_round(1.0f / (1.0f + expf(-value)));
}

void hyper_stream_expand_f32(const float *input,
                             float *output,
                             int rows,
                             int streams,
                             int hidden_dim) {
    if (!input || !output || rows <= 0 || streams <= 0 || hidden_dim <= 0) {
        return;
    }
    for (int row = 0; row < rows; ++row) {
        const float *src = input + (size_t)row * (size_t)hidden_dim;
        float *dst = output + (size_t)row * (size_t)streams * (size_t)hidden_dim;
        for (int stream = 0; stream < streams; ++stream) {
            for (int col = 0; col < hidden_dim; ++col) {
                dst[(size_t)stream * (size_t)hidden_dim + (size_t)col] = src[col];
            }
        }
    }
}

void hyper_stream_expand_bf16(const float *input,
                              float *output,
                              int rows,
                              int streams,
                              int hidden_dim) {
    if (!input || !output || rows <= 0 || streams <= 0 || hidden_dim <= 0) {
        return;
    }
    for (int row = 0; row < rows; ++row) {
        const float *src = input + (size_t)row * (size_t)hidden_dim;
        float *dst = output + (size_t)row * (size_t)streams * (size_t)hidden_dim;
        for (int stream = 0; stream < streams; ++stream) {
            for (int col = 0; col < hidden_dim; ++col) {
                dst[(size_t)stream * (size_t)hidden_dim + (size_t)col] =
                    ck_bf16_round(src[col]);
            }
        }
    }
}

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
                               int emit_injection) {
    if (!hyper_input || !norm_weight || !mix_down_weight || !mix_up_weight ||
        !mixed_output || !normalized_scratch || !dynamic_scratch || !mix_scratch ||
        rows <= 0 || streams <= 0 || hidden_dim <= 0 || dynamic_dim <= 0) {
        return;
    }
    if (emit_injection && (!inject_weight || !injection_output)) {
        return;
    }

    const int hyper_dim = streams * hidden_dim;
    const float inv_streams = 1.0f / (float)streams;

    for (int row = 0; row < rows; ++row) {
        const float *input_row =
            hyper_input + (size_t)row * (size_t)hyper_dim;
        float *norm_row =
            normalized_scratch + (size_t)row * (size_t)hyper_dim;
        float *dynamic_row =
            dynamic_scratch + (size_t)row * (size_t)dynamic_dim;
        float *mix_row = mix_scratch + (size_t)row * (size_t)hyper_dim;

        for (int stream = 0; stream < streams; ++stream) {
            const int base = stream * hidden_dim;
            rmsnorm_forward_qwen3next_pytorch_bf16_storage(
                input_row + base,
                norm_weight + base,
                norm_row + base,
                NULL,
                1,
                hidden_dim,
                hidden_dim,
                eps
            );
        }

        for (int out = 0; out < dynamic_dim; ++out) {
            const uint16_t *weight_row =
                mix_down_weight + (size_t)out * (size_t)hyper_dim;
            float sum = 0.0f;
            for (int col = 0; col < hyper_dim; ++col) {
                sum += norm_row[col] * bf16_to_float(weight_row[col]);
            }
            const float projected = ck_bf16_round(sum * inv_streams);
            dynamic_row[out] = ck_bf16_round(
                projected / (1.0f + expf(-projected)));
        }

        for (int out = 0; out < hyper_dim; ++out) {
            const uint16_t *weight_row =
                mix_up_weight + (size_t)out * (size_t)dynamic_dim;
            float sum = 0.0f;
            for (int col = 0; col < dynamic_dim; ++col) {
                sum += dynamic_row[col] * bf16_to_float(weight_row[col]);
            }
            mix_row[out] = ck_sigmoid_bf16(ck_bf16_round(sum));
        }

        float *mixed_row =
            mixed_output + (size_t)row * (size_t)hidden_dim;
        for (int col = 0; col < hidden_dim; ++col) {
            float sum = 0.0f;
            for (int stream = 0; stream < streams; ++stream) {
                const int index = stream * hidden_dim + col;
                sum += ck_bf16_round(norm_row[index] * mix_row[index]);
            }
            mixed_row[col] = ck_bf16_round(sum * inv_streams);
        }

        if (emit_injection) {
            float *injection_row =
                injection_output + (size_t)row * (size_t)streams;
            for (int stream = 0; stream < streams; ++stream) {
                const uint16_t *weight_row =
                    inject_weight + (size_t)stream * (size_t)hyper_dim;
                float sum = 0.0f;
                for (int col = 0; col < hyper_dim; ++col) {
                    sum += norm_row[col] * bf16_to_float(weight_row[col]);
                }
                injection_row[stream] = ck_bf16_round(
                    2.0f * ck_sigmoid_bf16(ck_bf16_round(sum * inv_streams)));
            }
        }
    }
}

typedef void (*ck_hyper_q8k_gemm_fn)(
    const void *, const void *, const float *, float *, int, int, int);

static void hyper_injection_q4k_q8k_llama_dispatch(
    const void *input,
    const void *weight,
    const float *bias,
    float *output,
    int rows,
    int output_dim,
    int input_dim) {
    if (!input || !weight || !output || rows <= 0 || output_dim <= 0 ||
        input_dim <= 0 || input_dim % QK_K != 0) {
        return;
    }

    const size_t input_row_bytes =
        (size_t)(input_dim / QK_K) * sizeof(block_q8_K);
    for (int row = 0; row < rows; ++row) {
        float *output_row = output + (size_t)row * (size_t)output_dim;
        const void *input_row =
            (const uint8_t *)input + (size_t)row * input_row_bytes;
#if defined(CK_TARGET_ARM) || !defined(__AVX2__)
        gemv_q4_k_q8_k(
#else
        gemv_q4_k_q8_k_avx2(
#endif
            output_row, weight, input_row, output_dim, input_dim);
        if (bias) {
            for (int col = 0; col < output_dim; ++col) {
                output_row[col] += bias[col];
            }
        }
    }
}

static void hyper_connection_mix_quantized(const float *hyper_input,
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
                                           int emit_injection,
                                           ck_hyper_q8k_gemm_fn injection_gemm,
                                           ck_hyper_q8k_gemm_fn down_gemm) {
    if (!hyper_input || !norm_weight || !mix_down_weight || !mix_up_weight ||
        !mixed_output || !normalized_scratch || !dynamic_scratch || !mix_scratch ||
        !injection_gemm || !down_gemm || rows <= 0 || streams <= 0 || hidden_dim <= 0 ||
        dynamic_dim <= 0) {
        return;
    }
    if (emit_injection && (!inject_weight || !injection_output)) {
        return;
    }

    const int hyper_dim = streams * hidden_dim;
    const float inv_streams = 1.0f / (float)streams;
    if (hyper_dim % QK_K != 0 || dynamic_dim % QK8_0 != 0) {
        return;
    }

    const size_t normalized_q8_row_bytes =
        (size_t)(hyper_dim / QK_K) * sizeof(block_q8_K);
    const size_t dynamic_q8_row_bytes =
        (size_t)(dynamic_dim / QK8_0) * sizeof(block_q8_0);
    block_q8_K *normalized_q8 = (block_q8_K *)mix_scratch;
    block_q8_0 dynamic_q8[dynamic_dim / QK8_0];

    for (int row = 0; row < rows; ++row) {
        const float *input_row = hyper_input + (size_t)row * (size_t)hyper_dim;
        float *norm_row = normalized_scratch + (size_t)row * (size_t)hyper_dim;
        for (int stream = 0; stream < streams; ++stream) {
            const int base = stream * hidden_dim;
            double sum_sq = 0.0;
            for (int col = 0; col < hidden_dim; ++col) {
                const float value = input_row[base + col];
                sum_sq += (double)(value * value);
            }
            const float mean = (float)(sum_sq / (double)hidden_dim);
            const float rstd = 1.0f / sqrtf(mean + eps);
            for (int col = 0; col < hidden_dim; ++col) {
                const int index = base + col;
                norm_row[index] = input_row[index] * rstd * norm_weight[index];
            }
        }

        quantize_row_q8_k(
            norm_row,
            (uint8_t *)normalized_q8 + (size_t)row * normalized_q8_row_bytes,
            hyper_dim);
    }

    down_gemm(
        normalized_q8,
        mix_down_weight,
        NULL,
        dynamic_scratch,
        rows,
        dynamic_dim,
        hyper_dim);

    if (emit_injection) {
        injection_gemm(
            normalized_q8,
            inject_weight,
            NULL,
            injection_output,
            rows,
            streams,
            hyper_dim);
        for (int row = 0; row < rows; ++row) {
            float *injection_row = injection_output + (size_t)row * (size_t)streams;
            for (int stream = 0; stream < streams; ++stream) {
                injection_row[stream] *= inv_streams;
            }
            recurrent_sigmoid_forward_ggml(
                injection_row, injection_row, 1, streams);
            for (int stream = 0; stream < streams; ++stream) {
                injection_row[stream] *= 2.0f;
            }
        }
    }

    for (int row = 0; row < rows; ++row) {
        float *dynamic_row = dynamic_scratch + (size_t)row * (size_t)dynamic_dim;
        for (int col = 0; col < dynamic_dim; ++col) {
            dynamic_row[col] *= inv_streams;
        }
        recurrent_silu_forward_ggml(
            dynamic_row, dynamic_row, 1, dynamic_dim);

        quantize_row_q8_0(dynamic_row, dynamic_q8, dynamic_dim);
        memcpy(
            (uint8_t *)dynamic_scratch + (size_t)row * dynamic_q8_row_bytes,
            dynamic_q8,
            dynamic_q8_row_bytes);
    }

    gemm_nt_q5_0_q8_0_parallel_dispatch(
        dynamic_scratch,
        mix_up_weight,
        NULL,
        mix_scratch,
        rows,
        hyper_dim,
        dynamic_dim);

    for (int row = 0; row < rows; ++row) {
        const float *norm_row =
            normalized_scratch + (size_t)row * (size_t)hyper_dim;
        float *mix_row = mix_scratch + (size_t)row * (size_t)hyper_dim;
        recurrent_sigmoid_forward_ggml(
            mix_row, mix_row, 1, hyper_dim);

        float *mixed_row = mixed_output + (size_t)row * (size_t)hidden_dim;
        for (int col = 0; col < hidden_dim; ++col) {
            float sum = 0.0f;
            for (int stream = 0; stream < streams; ++stream) {
                const int index = stream * hidden_dim + col;
                sum += norm_row[index] * mix_row[index];
            }
            mixed_row[col] = sum * inv_streams;
        }

    }
}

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
                                       int emit_injection) {
    hyper_connection_mix_quantized(
        hyper_input, norm_weight, mix_down_weight, mix_up_weight, inject_weight,
        mixed_output, injection_output, normalized_scratch, dynamic_scratch,
        mix_scratch, rows, streams, hidden_dim, dynamic_dim, eps,
        emit_injection, hyper_injection_q4k_q8k_llama_dispatch,
        gemm_nt_q4_k_q8_k_pairwise_split_min_parallel_dispatch);
}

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
                                       int emit_injection) {
    hyper_connection_mix_quantized(
        hyper_input, norm_weight, mix_down_weight, mix_up_weight, inject_weight,
        mixed_output, injection_output, normalized_scratch, dynamic_scratch,
        mix_scratch, rows, streams, hidden_dim, dynamic_dim, eps,
        emit_injection, hyper_injection_q4k_q8k_llama_dispatch,
        gemm_nt_q6_k_q8_k_parallel_dispatch);
}

void hyper_stream_inject_bf16(const float *hyper_input,
                              const float *block_output,
                              const float *injection_weight,
                              float *output,
                              int rows,
                              int streams,
                              int hidden_dim) {
    if (!hyper_input || !block_output || !injection_weight || !output ||
        rows <= 0 || streams <= 0 || hidden_dim <= 0) {
        return;
    }
    const int hyper_dim = streams * hidden_dim;
    for (int row = 0; row < rows; ++row) {
        const float *hyper_row =
            hyper_input + (size_t)row * (size_t)hyper_dim;
        const float *block_row =
            block_output + (size_t)row * (size_t)hidden_dim;
        const float *inject_row =
            injection_weight + (size_t)row * (size_t)streams;
        float *output_row = output + (size_t)row * (size_t)hyper_dim;
        for (int stream = 0; stream < streams; ++stream) {
            for (int col = 0; col < hidden_dim; ++col) {
                const int index = stream * hidden_dim + col;
                output_row[index] = ck_bf16_round(
                    hyper_row[index] +
                    ck_bf16_round(block_row[col] * inject_row[stream]));
            }
        }
    }
}

void hyper_stream_inject_f32(const float *hyper_input,
                             const float *block_output,
                             const float *injection_weight,
                             float *output,
                             int rows,
                             int streams,
                             int hidden_dim) {
    if (!hyper_input || !block_output || !injection_weight || !output ||
        rows <= 0 || streams <= 0 || hidden_dim <= 0) {
        return;
    }
    const int hyper_dim = streams * hidden_dim;
    for (int row = 0; row < rows; ++row) {
        const float *hyper_row =
            hyper_input + (size_t)row * (size_t)hyper_dim;
        const float *block_row =
            block_output + (size_t)row * (size_t)hidden_dim;
        const float *inject_row =
            injection_weight + (size_t)row * (size_t)streams;
        float *output_row = output + (size_t)row * (size_t)hyper_dim;
        for (int stream = 0; stream < streams; ++stream) {
            for (int col = 0; col < hidden_dim; ++col) {
                const int index = stream * hidden_dim + col;
                volatile const float weighted =
                    block_row[col] * inject_row[stream];
                output_row[index] = hyper_row[index] + weighted;
            }
        }
    }
}

/* Training uses FP32 master parameters throughout. The caller owns the
 * normalized inputs, pre-SiLU projections and sigmoid gates saved for backward. */
int hyper_connection_mix_f32(const float *x, const float *gamma,
                              const float *down, const float *up, const float *inject,
                              float *mixed, float *routing, float *normalized,
                              float *pre, float *gates, int rows, int streams,
                              int hidden_dim, int rank, float eps) {
    if (rows <= 0 || streams <= 0 || hidden_dim <= 0 || rank <= 0 ||
        !isfinite(eps) || eps <= 0.0f) return -1;
    if (!x || !gamma || !down || !up || !inject || !mixed || !routing ||
        !normalized || !pre || !gates) return -1;
    const size_t width = (size_t)streams * hidden_dim;
    const float scale = 1.0f / streams;
    for (int r = 0; r < rows; ++r) {
        const float *src = x + r * width;
        float *n = normalized + r * width;
        float *z = pre + (size_t)r * rank;
        float *gate = gates + r * width;
        float *y = mixed + (size_t)r * hidden_dim;
        memset(y, 0, hidden_dim * sizeof(float));
        for (int s = 0; s < streams; ++s) {
            size_t base = (size_t)s * hidden_dim;
            float ss = 0;
            for (int i = 0; i < hidden_dim; ++i)
                ss += src[base+i] * src[base+i];
            float inv = 1.0f / sqrtf(ss / hidden_dim + eps);
            for (int i = 0; i < hidden_dim; ++i)
                n[base+i] = src[base+i] * inv * gamma[base+i];
        }
        for (int j = 0; j < rank; ++j) {
            float sum = 0;
            for (size_t i = 0; i < width; ++i)
                sum += down[j*width+i] * n[i];
            z[j] = sum * scale;
        }
        for (size_t i = 0; i < width; ++i) {
            float sum = 0;
            for (int j = 0; j < rank; ++j)
                sum += up[i*rank+j] * (z[j] / (1.0f + expf(-z[j])));
            gate[i] = 1.0f / (1.0f + expf(-sum));
            y[i % hidden_dim] += scale * n[i] * gate[i];
        }
        for (int s = 0; s < streams; ++s) {
            float sum = 0;
            for (size_t i = 0; i < width; ++i)
                sum += inject[s*width+i] * n[i];
            routing[(size_t)r*streams+s] = 2.0f / (1.0f + expf(-sum * scale));
        }
    }
    for (size_t i = 0; i < (size_t)rows * hidden_dim; ++i)
        if (!isfinite(mixed[i])) return -2;
    for (size_t i = 0; i < (size_t)rows * streams; ++i)
        if (!isfinite(routing[i])) return -2;
    return 0;
}

int hyper_connection_mix_backward_f32(const float *d_mixed, const float *d_routing,
        const float *x, const float *gamma, const float *down, const float *up,
        const float *inject, const float *normalized, const float *pre,
        const float *gates, const float *routing, float *d_x, float *d_gamma,
        float *d_down, float *d_up, float *d_inject, float *d_pre,
        int rows, int streams, int hidden_dim, int rank, float eps) {
    if (rows <= 0 || streams <= 0 || hidden_dim <= 0 || rank <= 0 ||
        !isfinite(eps) || eps <= 0.0f) return -1;
    if (!d_mixed || !d_routing || !x || !gamma || !down || !up || !inject ||
        !normalized || !pre || !gates || !routing || !d_x || !d_gamma ||
        !d_down || !d_up || !d_inject || !d_pre) return -1;
    const size_t width = (size_t)streams * hidden_dim;
    const float scale = 1.0f / streams;
    memset(d_gamma, 0, width * sizeof(float));
    memset(d_down, 0, width * rank * sizeof(float));
    memset(d_up, 0, width * rank * sizeof(float));
    memset(d_inject, 0, width * streams * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        const float *src = x + r * width;
        const float *n = normalized + r * width;
        const float *z = pre + (size_t)r * rank;
        const float *gate = gates + r * width;
        const float *dy = d_mixed + (size_t)r * hidden_dim;
        float *dz = d_pre + (size_t)r * rank;
        /* Reuse the input-gradient destination for d(normalized). */
        float *dx = d_x + r * width;
        memset(dz, 0, rank * sizeof(float));
        for (size_t i = 0; i < width; ++i) {
            float g = dy[i % hidden_dim] * scale * gate[i];
            dx[i] = g;
            float ds = g * n[i] * (1.0f - gate[i]);
            for (int j = 0; j < rank; ++j) {
                d_up[i*rank+j] += ds * (z[j] / (1.0f + expf(-z[j])));
                dz[j] += ds * up[i*rank+j];
            }
        }
        for (int j = 0; j < rank; ++j) {
            float sig = 1.0f / (1.0f + expf(-z[j]));
            dz[j] *= scale * sig * (1.0f + z[j] * (1.0f - sig));
            for (size_t i = 0; i < width; ++i) {
                d_down[j*width+i] += dz[j] * n[i];
                dx[i] += dz[j] * down[j*width+i];
            }
        }
        for (int s = 0; s < streams; ++s) {
            size_t pos = (size_t)r * streams + s;
            float a = routing[pos];
            float ds = d_routing[pos] * a * (1.0f - 0.5f*a) * scale;
            for (size_t i = 0; i < width; ++i) {
                d_inject[s*width+i] += ds * n[i];
                dx[i] += ds * inject[s*width+i];
            }
        }
        for (int s = 0; s < streams; ++s) {
            size_t base = (size_t)s * hidden_dim;
            float ss = 0, dot = 0;
            for (size_t i = base; i < base + hidden_dim; ++i) {
                ss += src[i] * src[i];
                dot += dx[i] * gamma[i] * src[i];
            }
            float inv = 1.0f / sqrtf(ss / hidden_dim + eps);
            for (size_t i = base; i < base + hidden_dim; ++i) {
                d_gamma[i] += dx[i] * src[i] * inv;
                dx[i] = inv * (dx[i] * gamma[i] - src[i] * dot * inv * inv / hidden_dim);
            }
        }
    }
    for (size_t i = 0; i < (size_t)rows * width; ++i)
        if (!isfinite(d_x[i])) return -2;
    return 0;
}

void hyper_stream_expand_backward_f32(const float *d_output, float *d_input,
                                      int rows, int streams, int hidden_dim) {
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < hidden_dim; ++i) {
            float sum = 0;
            for (int s = 0; s < streams; ++s)
                sum += d_output[((size_t)r*streams+s)*hidden_dim+i];
            d_input[(size_t)r*hidden_dim+i] = sum;
        }
    }
}

void hyper_stream_inject_backward_f32(const float *d_output, const float *block_output,
        const float *injection_weight, float *d_hyper_input, float *d_block_output,
        float *d_injection_weight, int rows, int streams, int hidden_dim) {
    memset(d_block_output, 0, (size_t)rows * hidden_dim * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        for (int s = 0; s < streams; ++s) {
            size_t pos = (size_t)r*streams+s;
            float sum = 0;
            for (int i = 0; i < hidden_dim; ++i) {
                size_t k = (size_t)r*hidden_dim+i;
                float dy = d_output[pos*hidden_dim+i];
                d_hyper_input[pos*hidden_dim+i] = dy;
                d_block_output[k] += dy * injection_weight[pos];
                sum += dy * block_output[k];
            }
            d_injection_weight[pos] = sum;
        }
    }
}
