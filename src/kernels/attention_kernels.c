/**
 * @file attention_kernels.c
 * @brief Attention score/softmax/output kernels with SIMD (SSE/AVX/AVX512)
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
 * Attention: softmax(Q @ K^T / sqrt(d)) @ V
 * Supports GQA (grouped-query attention) with head broadcasting.
 */

#ifndef CK_ENABLE_LLAMA_CPP_PARITY
#define CK_ENABLE_LLAMA_CPP_PARITY 0
#endif

#include "bf16_utils.h"
#include "attention_oracle_ggml.h"
#include "ckernel_engine.h"
#include "ck_threadpool.h"
#if CK_ENABLE_LLAMA_CPP_PARITY
#include <ggml.h>
#endif
#include <dlfcn.h>
#include <limits.h>
#ifndef RTLD_DEFAULT
#define RTLD_DEFAULT ((void *)0)
#endif
#include <math.h>
#include <float.h>
#include <fenv.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include "ck_speed_profiles.h"
#include <string.h>
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSE2__)
#include <immintrin.h>
#endif

typedef struct {
    const float *query;
    const float *key;
    const float *value;
    float *output;
    float *score_scratch;
    float *key_transpose_scratch;
    int num_heads;
    int query_tokens;
    int key_tokens;
    int head_dim;
    float scale;
} ck_attention_query_key_f32_args_t;

static void ck_attention_query_key_f32_transpose_work(int ith, int nth, void *opaque)
{
    ck_attention_query_key_f32_args_t *args =
        (ck_attention_query_key_f32_args_t *)opaque;
    const int rows = args->num_heads * args->head_dim;
    for (int row = ith; row < rows; row += nth) {
        const int head = row / args->head_dim;
        const int dim = row % args->head_dim;
        const float *key_head = args->key +
            (size_t)head * args->key_tokens * args->head_dim;
        float *packed = args->key_transpose_scratch +
            (size_t)row * args->key_tokens;
        for (int key_token = 0; key_token < args->key_tokens; ++key_token) {
            packed[key_token] =
                key_head[(size_t)key_token * args->head_dim + dim];
        }
    }
}

static void ck_attention_query_key_f32_work(int ith, int nth, void *opaque)
{
    ck_attention_query_key_f32_args_t *args =
        (ck_attention_query_key_f32_args_t *)opaque;
    /* Finish a head's independent query rows while its K/V remain cache-local.
     * Each worker still owns the same query-indexed scratch and output rows. */
    for (int head = 0; head < args->num_heads; ++head) {
        for (int q_token = ith; q_token < args->query_tokens; q_token += nth) {
            float *scores = args->score_scratch +
                (size_t)q_token * args->key_tokens;
            const float *q_head = args->query +
                (size_t)head * args->query_tokens * args->head_dim;
            const float *k_head = args->key +
                (size_t)head * args->key_tokens * args->head_dim;
            const float *v_head = args->value +
                (size_t)head * args->key_tokens * args->head_dim;
            float *out_head = args->output +
                (size_t)head * args->query_tokens * args->head_dim;
            const float *q_row = q_head + (size_t)q_token * args->head_dim;
            float maximum = -FLT_MAX;
            int k_token = 0;
#if defined(__AVX2__) && defined(__FMA__)
            for (; args->key_transpose_scratch != NULL &&
                   k_token + 7 < args->key_tokens; k_token += 8) {
                __m256 dots = _mm256_setzero_ps();
                for (int dim = 0; dim < args->head_dim; ++dim) {
                    const float *packed = args->key_transpose_scratch +
                        ((size_t)head * args->head_dim + dim) *
                            args->key_tokens + k_token;
                    dots = _mm256_fmadd_ps(
                        _mm256_set1_ps(q_row[dim]),
                        _mm256_loadu_ps(packed), dots);
                }
                float dot_values[8];
                _mm256_storeu_ps(dot_values, dots);
                for (int lane = 0; lane < 8; ++lane) {
                    const float score = dot_values[lane] * args->scale;
                    scores[k_token + lane] = score;
                    maximum = fmaxf(maximum, score);
                }
            }
#endif
            for (; k_token < args->key_tokens; ++k_token) {
                const float *k_row = k_head +
                    (size_t)k_token * args->head_dim;
                float dot = 0.0f;
                for (int dim = 0; dim < args->head_dim; ++dim) {
                    dot = fmaf(q_row[dim], k_row[dim], dot);
                }
                const float score = dot * args->scale;
                scores[k_token] = score;
                maximum = fmaxf(maximum, score);
            }
            double denominator = 0.0;
            for (int k_token = 0; k_token < args->key_tokens; ++k_token) {
                const float probability = expf(scores[k_token] - maximum);
                scores[k_token] = probability;
                denominator += (double)probability;
            }
            const float inverse = denominator > 0.0 ? (float)(1.0 / denominator) : 0.0f;
            float *out_row = out_head +
                (size_t)q_token * args->head_dim;
            for (int dim = 0; dim < args->head_dim; ++dim) {
                out_row[dim] = 0.0f;
            }
            for (int k_token = 0; k_token < args->key_tokens; ++k_token) {
                const float probability = scores[k_token] * inverse;
                const float *v_row = v_head +
                    (size_t)k_token * args->head_dim;
                for (int dim = 0; dim < args->head_dim; ++dim) {
                    out_row[dim] = fmaf(probability, v_row[dim], out_row[dim]);
                }
            }
        }
    }
}

static int ck_attention_forward_query_key_head_major_f32_run(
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
    float scale)
{
    if (query == NULL || key == NULL || value == NULL || output == NULL ||
        score_scratch == NULL) {
        return -1;
    }
    if (num_heads <= 0 || query_tokens <= 0 || key_tokens <= 0 ||
        head_dim <= 0 || !isfinite(scale)) {
        return -2;
    }
    ck_attention_query_key_f32_args_t args = {
        .query = query,
        .key = key,
        .value = value,
        .output = output,
        .score_scratch = score_scratch,
        .key_transpose_scratch = key_transpose_scratch,
        .num_heads = num_heads,
        .query_tokens = query_tokens,
        .key_tokens = key_tokens,
        .head_dim = head_dim,
        .scale = scale,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (key_transpose_scratch != NULL) {
        int transpose_active = active;
        const int transpose_rows = num_heads * head_dim;
        if (transpose_active > transpose_rows) transpose_active = transpose_rows;
        if (pool && transpose_active > 1) {
            ck_threadpool_dispatch_n(pool, transpose_active,
                ck_attention_query_key_f32_transpose_work, &args);
        } else {
            ck_attention_query_key_f32_transpose_work(0, 1, &args);
        }
    }
    if (active > query_tokens) active = query_tokens;
    if (pool && active > 1) {
        ck_threadpool_dispatch_n(
            pool, active, ck_attention_query_key_f32_work, &args);
    } else {
        ck_attention_query_key_f32_work(0, 1, &args);
    }
    return 0;
}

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
    float scale)
{
    return ck_attention_forward_query_key_head_major_f32_run(
        query, key, value, output, score_scratch, NULL, num_heads,
        query_tokens, key_tokens, head_dim, scale);
}

typedef struct {
    const float *query;
    const float *key;
    const float *value;
    float *output;
    float *score_scratch;
    int num_heads;
    int query_tokens;
    int key_tokens;
    int head_dim;
    float scale;
} ck_attention_query_key_f32_head_args_t;

static void ck_attention_query_key_f32_head_work(int ith, int nth, void *opaque)
{
    ck_attention_query_key_f32_head_args_t *args =
        (ck_attention_query_key_f32_head_args_t *)opaque;
    const size_t query_stride =
        (size_t)args->query_tokens * (size_t)args->head_dim;
    const size_t kv_stride =
        (size_t)args->key_tokens * (size_t)args->head_dim;
    for (int head = ith; head < args->num_heads; head += nth) {
        ck_attention_forward_query_key_head_major_f32_run(
            args->query + (size_t)head * query_stride,
            args->key + (size_t)head * kv_stride,
            args->value + (size_t)head * kv_stride,
            args->output + (size_t)head * query_stride,
            args->score_scratch + (size_t)head * args->key_tokens,
            NULL, 1, args->query_tokens, args->key_tokens,
            args->head_dim, args->scale);
    }
}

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
    float scale)
{
    if (query == NULL || key == NULL || value == NULL || output == NULL ||
        score_scratch == NULL) return -1;
    if (num_heads <= 0 || query_tokens <= 0 || key_tokens <= 0 ||
        head_dim <= 0 || !isfinite(scale)) return -2;

    ck_attention_query_key_f32_head_args_t args = {
        .query = query,
        .key = key,
        .value = value,
        .output = output,
        .score_scratch = score_scratch,
        .num_heads = num_heads,
        .query_tokens = query_tokens,
        .key_tokens = key_tokens,
        .head_dim = head_dim,
        .scale = scale,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active <= 1) {
        ck_attention_query_key_f32_head_work(0, 1, &args);
        return 0;
    }
    if (active > num_heads) active = num_heads;
    ck_threadpool_dispatch_n(pool, active,
        ck_attention_query_key_f32_head_work, &args);
    return 0;
}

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
    float scale)
{
    if (key_transpose_scratch == NULL) return -1;
    return ck_attention_forward_query_key_head_major_f32_run(
        query, key, value, output, score_scratch, key_transpose_scratch,
        num_heads, query_tokens, key_tokens, head_dim, scale);
}

/* Convert BF16 tensor to FP32 using caller-provided buffer (no malloc!) */
static void convert_bf16_tensor_to_buf(const uint16_t *src, float *dst, size_t count)
{
    if (!dst || !src) return;
    bf16_tensor_to_float(src, dst, count);
}

// Helpers for head-major layouts used in attention.
// Q/K/V layout: [head][token][head_dim] with stride aligned_head_dim.
static inline size_t qkv_index(int h,
                               int t,
                               int d,
                               int num_tokens,
                               int aligned_head_dim)
{
    return ((size_t)h * (size_t)num_tokens + (size_t)t) * (size_t)aligned_head_dim
         + (size_t)d;
}

static inline size_t attention_output_index(int h, int token,
                                            int num_heads, int num_tokens,
                                            int aligned_head_dim,
                                            int token_major)
{
    if (token_major) {
        return ((size_t)token * (size_t)num_heads + (size_t)h) *
               (size_t)aligned_head_dim;
    }
    return qkv_index(h, token, 0, num_tokens, aligned_head_dim);
}

// Match llama.cpp flash-attention input handling where F32 K/V are rounded through F16.
static inline float ck_round_fp16_scalar(float x) {
    return CK_FP16_TO_FP32(CK_FP32_TO_FP16(x));
}

static void ck_round_fp16_buffer(const float *src, float *dst, size_t count)
{
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= count; i += 8) {
        const __m256 value = _mm256_loadu_ps(src + i);
        const __m128i half = _mm256_cvtps_ph(
            value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(half));
    }
#endif
    for (; i < count; ++i) {
        dst[i] = ck_round_fp16_scalar(src[i]);
    }
}

static inline void ck_local_fp16_to_fp32_row(const uint16_t *src, float *dst, int n)
{
    if (!src || !dst || n <= 0) {
        return;
    }
    int i = 0;
#if defined(__AVX512F__)
    for (; i <= n - 16; i += 16) {
        const __m256i half = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(half));
    }
#elif defined(__F16C__) && defined(__AVX__)
    for (; i <= n - 8; i += 8) {
        const __m128i half = _mm_loadu_si128((const __m128i *)(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(half));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = CK_FP16_TO_FP32(src[i]);
    }
}

static inline void ck_local_fp16_to_fp32_2d(const uint16_t *src,
                                             float *dst,
                                             int rows,
                                             int cols,
                                             int src_stride,
                                             int dst_stride)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }
    for (int r = 0; r < rows; ++r) {
        ck_local_fp16_to_fp32_row(src + (size_t)r * (size_t)src_stride,
                                  dst + (size_t)r * (size_t)dst_stride,
                                  cols);
    }
}

#if defined(__GNUC__) || defined(__clang__)
#define CK_NOINLINE __attribute__((noinline))
#else
#define CK_NOINLINE
#endif

#if defined(__clang__)
#define CK_OPTNONE __attribute__((optnone))
#elif defined(__GNUC__)
#define CK_OPTNONE __attribute__((optimize("O0")))
#else
#define CK_OPTNONE
#endif

static CK_NOINLINE CK_OPTNONE float ck_vec_dot_f32_strict(const float *x,
                                                          const float *y,
                                                          int n)
{
    float sumf = 0.0f;
    for (int i = 0; i < n; ++i) {
        volatile float prod = x[i] * y[i];
        volatile float next = sumf + prod;
        sumf = next;
    }
    return sumf;
}

static CK_NOINLINE CK_OPTNONE float ck_vec_dot_f32x_f32_to_f32_via_f64(const float *x,
                                                                       const float *y,
                                                                       int n)
{
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        volatile double prod = (double) x[i] * (double) y[i];
        volatile double next = sum + prod;
        sum = next;
    }
    return (float) sum;
}

static CK_NOINLINE CK_OPTNONE float ck_vec_dot_f32_reverse_strict(const float *x,
                                                                  const float *y,
                                                                  int n)
{
    float sumf = 0.0f;
    for (int i = n - 1; i >= 0; --i) {
        volatile float prod = x[i] * y[i];
        volatile float next = sumf + prod;
        sumf = next;
    }
    return sumf;
}

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t layer_id;
    char op_name[32];
    uint32_t dtype;
    uint32_t rank;
    int64_t shape[4];
    uint32_t elem_count;
    int32_t token_id;
    uint8_t reserved[32];
} __attribute__((packed)) ck_attention_vec_dump_header_t;

static const char ck_attention_vec_dump_magic[8] = {'C', 'K', 'D', 'M', 'P', '\0', '\0', '\0'};
static const uint32_t ck_attention_vec_dump_version = 1u;
static int ck_attention_vec_dump_layer_seq = 0;

static void ck_attention_trace_query(const char *tag,
                                     int layer_id,
                                     int head_id,
                                     int query_id,
                                     int value);

static int ck_attention_vec_dump_enabled(void)
{
    const char *v = getenv("CK_STRICT_ATTN_VEC_DUMP");
    return v && v[0] && strcmp(v, "0") != 0;
}

static int ck_attention_vec_dump_vcols_enabled(void)
{
    const char *v = getenv("CK_STRICT_ATTN_DUMP_VCOLS");
    return v && v[0] && strcmp(v, "0") != 0;
}

static int ck_attention_reverse_out_dot_enabled(void)
{
    const char *v = getenv("CK_STRICT_ATTN_REVERSE_OUT_DOT");
    return v && v[0] && strcmp(v, "0") != 0;
}

#if CK_ENABLE_LLAMA_CPP_PARITY
static int ck_attention_ggml_out_graph_enabled(void)
{
    const char *v = getenv("CK_STRICT_ATTN_GGML_OUT_GRAPH");
    return v && v[0] && strcmp(v, "0") != 0;
}
#else
static int ck_attention_ggml_out_graph_enabled(void)
{
    return 0;
}
#endif

static int ck_attention_vec_dump_parse_env_int(const char *name, int *out)
{
    const char *v = getenv(name);
    if (!v || !v[0]) {
        return 0;
    }
    char *end = NULL;
    long parsed = strtol(v, &end, 10);
    if (end == v || (end && *end != '\0') || parsed < 0 || parsed > INT32_MAX) {
        return 0;
    }
    if (out) {
        *out = (int) parsed;
    }
    return 1;
}

static int ck_attention_vec_dump_should_emit(int layer_id, int head_id, int query_id)
{
    if (!ck_attention_vec_dump_enabled()) {
        return 0;
    }
    int want_layer = -1;
    int want_head = -1;
    int want_query = -1;
    if (!ck_attention_vec_dump_parse_env_int("CK_STRICT_ATTN_DUMP_LAYER", &want_layer)) {
        return 0;
    }
    const int have_head = ck_attention_vec_dump_parse_env_int("CK_STRICT_ATTN_DUMP_HEAD", &want_head);
    const int have_query = ck_attention_vec_dump_parse_env_int("CK_STRICT_ATTN_DUMP_QUERY", &want_query);
    const int trace_target = layer_id == want_layer &&
                             (!have_head || head_id == want_head) &&
                             (!have_query || query_id == want_query);
    if (layer_id != want_layer) {
        return 0;
    }
    if (have_head && head_id != want_head) {
        return 0;
    }
    if (have_query && query_id != want_query) {
        return 0;
    }
    if (trace_target) {
        ck_attention_trace_query("vec_dump_should_emit", layer_id, head_id, query_id, 1);
    }
    return 1;
}

static int ck_attention_vec_dump_next_layer_id(void)
{
    const int layer_id = ck_attention_vec_dump_layer_seq;
    ck_attention_vec_dump_layer_seq += 1;
    return layer_id;
}

static void ck_attention_vec_dump_tensor(const char *name,
                                         int layer_id,
                                         int query_id,
                                         const float *data,
                                         size_t elem_count)
{
    const char *dir = getenv("CK_PARITY_DIR");
    if (!dir || !dir[0] || !name || !name[0] || !data || elem_count == 0) {
        return;
    }

    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, "strict_internal.bin");
    FILE *f = fopen(path, "ab");
    if (!f) {
        return;
    }

    ck_attention_vec_dump_header_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, ck_attention_vec_dump_magic, sizeof(ck_attention_vec_dump_magic));
    h.version = ck_attention_vec_dump_version;
    h.layer_id = layer_id;
    strncpy(h.op_name, name, sizeof(h.op_name) - 1);
    h.dtype = 0u;
    h.rank = 1u;
    h.shape[0] = (int64_t) elem_count;
    h.elem_count = (uint32_t) elem_count;
    h.token_id = query_id;

    fwrite(&h, sizeof(h), 1, f);
    fwrite(data, sizeof(float), elem_count, f);
    fclose(f);
}

static void ck_attention_trace(const char *branch, int layer_id, int head_id)
{
    const char *enabled = getenv("CK_STRICT_ATTN_TRACE");
    const char *dir = getenv("CK_PARITY_DIR");
    if (!enabled || !enabled[0] || strcmp(enabled, "0") == 0 || !dir || !dir[0] || !branch || !branch[0]) {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, "strict_trace.txt");
    FILE *f = fopen(path, "a");
    if (!f) {
        return;
    }
    fprintf(f, "layer=%d head=%d branch=%s\n", layer_id, head_id, branch);
    fclose(f);
}

static void ck_attention_trace_query(const char *tag,
                                     int layer_id,
                                     int head_id,
                                     int query_id,
                                     int value)
{
    const char *enabled = getenv("CK_STRICT_ATTN_TRACE");
    const char *dir = getenv("CK_PARITY_DIR");
    if (!enabled || !enabled[0] || strcmp(enabled, "0") == 0 || !dir || !dir[0] || !tag || !tag[0]) {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, "strict_trace.txt");
    FILE *f = fopen(path, "a");
    if (!f) {
        return;
    }
    fprintf(f, "layer=%d head=%d query=%d tag=%s value=%d\n", layer_id, head_id, query_id, tag, value);
    fclose(f);
}

static void ck_attention_trace_float(const char *tag,
                                     int layer_id,
                                     int head_id,
                                     float value)
{
    const char *enabled = getenv("CK_STRICT_ATTN_TRACE");
    const char *dir = getenv("CK_PARITY_DIR");
    if (!enabled || !enabled[0] || strcmp(enabled, "0") == 0 || !dir || !dir[0] || !tag || !tag[0]) {
        return;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, "strict_trace.txt");
    FILE *f = fopen(path, "a");
    if (!f) {
        return;
    }
    fprintf(f, "layer=%d head=%d tag=%s float=%.17g\n", layer_id, head_id, tag, (double) value);
    fclose(f);
}

static void ck_attention_vec_dump_selected_query(const float *raw_scores,
                                                 const float *probs,
                                                 const float *out_vec,
                                                 const float *v_cols,
                                                 int kv_tokens,
                                                 int head_dim,
                                                 int layer_id,
                                                 int head_id,
                                                 int query_id)
{
    if (!ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        return;
    }
    ck_attention_trace_query("vec_dump_selected_query", layer_id, head_id, query_id, 1);
    char name[32];
    snprintf(name, sizeof(name), "kq_scores_h%d_q%d", head_id, query_id);
    ck_attention_vec_dump_tensor(name, layer_id, query_id, raw_scores, (size_t) kv_tokens);
    snprintf(name, sizeof(name), "kq_soft_h%d_q%d", head_id, query_id);
    ck_attention_vec_dump_tensor(name, layer_id, query_id, probs, (size_t) kv_tokens);
    snprintf(name, sizeof(name), "kqv_out_h%d_q%d", head_id, query_id);
    ck_attention_vec_dump_tensor(name, layer_id, query_id, out_vec, (size_t) head_dim);
    if (v_cols && ck_attention_vec_dump_vcols_enabled()) {
        snprintf(name, sizeof(name), "vcols_h%d_q%d", head_id, query_id);
        ck_attention_vec_dump_tensor(name, layer_id, query_id, v_cols, (size_t) kv_tokens * (size_t) head_dim);
    }
}

static inline void ck_vec_scale_f32_inplace(float *x, int n, float scale);
static inline float ck_vec_max_f32_contig(const float *x, int n);

#if CK_ENABLE_LLAMA_CPP_PARITY
struct ggml_compute_params;
typedef void (*ck_ggml_vec_dot_f32_fn)(int, float *, size_t, const float *, size_t, const float *, size_t, int);
typedef double (*ck_ggml_vec_soft_max_f32_fn)(int, float *, const float *, float);
typedef void (*ck_ggml_compute_forward_mul_mat_fn)(const struct ggml_compute_params *, struct ggml_tensor *);
typedef void (*ck_ggml_compute_forward_soft_max_fn)(const struct ggml_compute_params *, struct ggml_tensor *);
typedef void (*ck_ggml_cpu_init_fn)(void);
typedef struct ggml_context *(*ck_ggml_init_fn)(struct ggml_init_params);
typedef void (*ck_ggml_free_fn)(struct ggml_context *);
typedef struct ggml_tensor *(*ck_ggml_new_tensor_2d_fn)(struct ggml_context *, enum ggml_type, int64_t, int64_t);
typedef struct ggml_tensor *(*ck_ggml_mul_mat_graph_fn)(struct ggml_context *, struct ggml_tensor *, struct ggml_tensor *);
typedef struct ggml_cgraph *(*ck_ggml_new_graph_fn)(struct ggml_context *);
typedef void (*ck_ggml_build_forward_expand_fn)(struct ggml_cgraph *, struct ggml_tensor *);
typedef enum ggml_status (*ck_ggml_graph_compute_with_ctx_fn)(struct ggml_context *, struct ggml_cgraph *, int);
typedef void (*ck_ggml_set_input_fn)(struct ggml_tensor *);

struct ggml_threadpool;
struct ggml_compute_params {
    int ith, nth;
    size_t wsize;
    void * wdata;
    struct ggml_threadpool * threadpool;
    bool use_ref;
};

static void *ck_resolve_ggml_cpu_so_handle(void)
{
    static int tried = 0;
    static void *handle = NULL;
    if (!tried) {
        tried = 1;
        const char *env_path = getenv("CK_GGML_CPU_SO");
        const char *env_dir = getenv("CK_GGML_LIB_DIR");
        const char *dirs[] = {
            "/opt/app-root/src/Software/llama.cpp/build/bin",
            "./llama.cpp/build/bin",
            "llama.cpp/build/bin",
            NULL,
        };
        char path_buf[512];
        if (env_dir && env_dir[0]) {
            snprintf(path_buf, sizeof(path_buf), "%s/libggml-base.so", env_dir);
            dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
            snprintf(path_buf, sizeof(path_buf), "%s/libggml.so", env_dir);
            dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
            snprintf(path_buf, sizeof(path_buf), "%s/libggml-cpu.so", env_dir);
            handle = dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
        }
        for (int i = 0; !handle && dirs[i] != NULL; ++i) {
            snprintf(path_buf, sizeof(path_buf), "%s/libggml-base.so", dirs[i]);
            dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
            snprintf(path_buf, sizeof(path_buf), "%s/libggml.so", dirs[i]);
            dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
            snprintf(path_buf, sizeof(path_buf), "%s/libggml-cpu.so", dirs[i]);
            handle = dlopen(path_buf, RTLD_NOW | RTLD_GLOBAL);
            if (handle) {
                break;
            }
        }
        if (!handle && env_path && env_path[0]) {
            handle = dlopen(env_path, RTLD_NOW | RTLD_GLOBAL);
        }
        const char *candidates[] = {
            "libggml-cpu.so",
            "libggml-cpu.so.0",
            NULL,
        };
        for (int i = 0; !handle && candidates[i] != NULL; ++i) {
            handle = dlopen(candidates[i], RTLD_NOW | RTLD_GLOBAL);
        }
    }
    return handle;
}

static void *ck_resolve_ggml_symbol(const char *name)
{
    void *sym = dlsym(RTLD_DEFAULT, name);
    if (sym) {
        return sym;
    }
    void *handle = ck_resolve_ggml_cpu_so_handle();
    if (!handle) {
        return NULL;
    }
    return dlsym(handle, name);
}

static ck_ggml_vec_dot_f32_fn ck_resolve_ggml_vec_dot_f32(void)
{
    static int tried = 0;
    static ck_ggml_vec_dot_f32_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_vec_dot_f32_fn) ck_resolve_ggml_symbol("ggml_vec_dot_f32");
    }
    return fn;
}

static ck_ggml_vec_soft_max_f32_fn ck_resolve_ggml_vec_soft_max_f32(void)
{
    static int tried = 0;
    static ck_ggml_vec_soft_max_f32_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_vec_soft_max_f32_fn) ck_resolve_ggml_symbol("ggml_vec_soft_max_f32");
    }
    return fn;
}

static ck_ggml_compute_forward_mul_mat_fn ck_resolve_ggml_compute_forward_mul_mat(void)
{
    static int tried = 0;
    static ck_ggml_compute_forward_mul_mat_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_compute_forward_mul_mat_fn) ck_resolve_ggml_symbol("ggml_compute_forward_mul_mat");
    }
    return fn;
}

static ck_ggml_compute_forward_soft_max_fn ck_resolve_ggml_compute_forward_soft_max(void)
{
    static int tried = 0;
    static ck_ggml_compute_forward_soft_max_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_compute_forward_soft_max_fn) ck_resolve_ggml_symbol("ggml_compute_forward_soft_max");
    }
    return fn;
}

static ck_ggml_cpu_init_fn ck_resolve_ggml_cpu_init(void)
{
    static int tried = 0;
    static ck_ggml_cpu_init_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_cpu_init_fn) ck_resolve_ggml_symbol("ggml_cpu_init");
    }
    return fn;
}

static ck_ggml_init_fn ck_resolve_ggml_init(void)
{
    static int tried = 0;
    static ck_ggml_init_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_init_fn) ck_resolve_ggml_symbol("ggml_init");
    }
    return fn;
}

static ck_ggml_free_fn ck_resolve_ggml_free(void)
{
    static int tried = 0;
    static ck_ggml_free_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_free_fn) ck_resolve_ggml_symbol("ggml_free");
    }
    return fn;
}

static ck_ggml_new_tensor_2d_fn ck_resolve_ggml_new_tensor_2d(void)
{
    static int tried = 0;
    static ck_ggml_new_tensor_2d_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_new_tensor_2d_fn) ck_resolve_ggml_symbol("ggml_new_tensor_2d");
    }
    return fn;
}

static ck_ggml_mul_mat_graph_fn ck_resolve_ggml_mul_mat_graph(void)
{
    static int tried = 0;
    static ck_ggml_mul_mat_graph_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_mul_mat_graph_fn) ck_resolve_ggml_symbol("ggml_mul_mat");
    }
    return fn;
}

static ck_ggml_new_graph_fn ck_resolve_ggml_new_graph(void)
{
    static int tried = 0;
    static ck_ggml_new_graph_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_new_graph_fn) ck_resolve_ggml_symbol("ggml_new_graph");
    }
    return fn;
}

static ck_ggml_build_forward_expand_fn ck_resolve_ggml_build_forward_expand(void)
{
    static int tried = 0;
    static ck_ggml_build_forward_expand_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_build_forward_expand_fn) ck_resolve_ggml_symbol("ggml_build_forward_expand");
    }
    return fn;
}

static ck_ggml_graph_compute_with_ctx_fn ck_resolve_ggml_graph_compute_with_ctx(void)
{
    static int tried = 0;
    static ck_ggml_graph_compute_with_ctx_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_graph_compute_with_ctx_fn) ck_resolve_ggml_symbol("ggml_graph_compute_with_ctx");
    }
    return fn;
}

static ck_ggml_set_input_fn ck_resolve_ggml_set_input(void)
{
    static int tried = 0;
    static ck_ggml_set_input_fn fn = NULL;
    if (!tried) {
        tried = 1;
        fn = (ck_ggml_set_input_fn) ck_resolve_ggml_symbol("ggml_set_input");
    }
    return fn;
}

static inline void ck_ggml_init_tensor_f32(struct ggml_tensor *t,
                                           int64_t ne0,
                                           int64_t ne1,
                                           int64_t ne2,
                                           int64_t ne3,
                                           size_t nb0,
                                           size_t nb1,
                                           size_t nb2,
                                           size_t nb3,
                                           void *data)
{
    memset(t, 0, sizeof(*t));
    t->type = GGML_TYPE_F32;
    t->buffer = NULL;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = ne2;
    t->ne[3] = ne3;
    t->nb[0] = nb0;
    t->nb[1] = nb1;
    t->nb[2] = nb2;
    t->nb[3] = nb3;
    t->op = GGML_OP_NONE;
    t->data = data;
}
#endif

#if defined(__SSE2__)
#if defined(__FMA__)
#define CK_MADD128(x, y, z) _mm_fmadd_ps(x, y, z)
#define CK_NMADD128(x, y, z) _mm_fnmadd_ps(x, y, z)
#else
#define CK_MADD128(x, y, z) _mm_add_ps(_mm_mul_ps(x, y), z)
#define CK_NMADD128(x, y, z) _mm_sub_ps(z, _mm_mul_ps(x, y))
#endif

static inline float ck_hsum128_ps(__m128 v) {
    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    v = _mm_add_ss(v, _mm_movehdup_ps(v));
    return _mm_cvtss_f32(v);
}
#endif

#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
static inline float ck_hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    return ck_hsum128_ps(_mm_add_ps(lo, hi));
}
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline __m512 ck_ggml_v_expf512(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(
        n,
        _mm512_set1_ps(0x1.7f7d1cp-20f),
        _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(
        _mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(
            _mm512_fmadd_ps(
                _mm512_set1_ps(0x1.0e4020p-7f),
                b,
                _mm512_set1_ps(0x1.573e2ep-5f)),
            u,
            _mm512_fmadd_ps(
                _mm512_set1_ps(0x1.555e66p-3f),
                b,
                _mm512_set1_ps(0x1.fffdb6p-2f))),
        u,
        _mm512_fmadd_ps(
            _mm512_set1_ps(0x1.ffffecp-1f),
            b,
            _mm512_set1_ps(1.0f)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) {
        return res;
    }
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ),
        _mm512_set1_ps(INFINITY),
        zero);
    return _mm512_mask_blend_ps(d, res, alt);
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 ck_ggml_v_expf256(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f),
                                      _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(
        _mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n),
                      _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(
        _mm256_fmadd_ps(
            _mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)),
            u,
            _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
        u,
        _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) {
        return _mm256_fmadd_ps(j, k, k);
    }
    const __m256i g = _mm256_and_si256(
        _mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)),
        _mm256_set1_epi32(0x82000000u));
    const __m256 s1 =
        _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(
        _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n),
                      _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(
        _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
        _mm256_andnot_ps(
            _mm256_castsi256_ps(d),
            _mm256_or_ps(
                _mm256_and_ps(_mm256_castsi256_ps(c),
                              _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}
#endif

#if defined(__SSE2__)
static inline __m128 ck_ggml_v_expf128(__m128 x) {
    const __m128 r = _mm_set1_ps(0x1.8p23f);
    const __m128 z = CK_MADD128(x, _mm_set1_ps(0x1.715476p+0f), r);
    const __m128 n = _mm_sub_ps(z, r);
    const __m128 b = CK_NMADD128(n, _mm_set1_ps(0x1.7f7d1cp-20f),
                                 CK_NMADD128(n, _mm_set1_ps(0x1.62e4p-1f), x));
    const __m128i e = _mm_slli_epi32(_mm_castps_si128(z), 23);
    const __m128 k = _mm_castsi128_ps(
        _mm_add_epi32(e, _mm_castps_si128(_mm_set1_ps(1))));
    const __m128i c = _mm_castps_si128(
        _mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), n), _mm_set1_ps(126)));
    const __m128 u = _mm_mul_ps(b, b);
    const __m128 j = CK_MADD128(
        CK_MADD128(
            CK_MADD128(_mm_set1_ps(0x1.0e4020p-7f), b, _mm_set1_ps(0x1.573e2ep-5f)),
            u,
            CK_MADD128(_mm_set1_ps(0x1.555e66p-3f), b, _mm_set1_ps(0x1.fffdb6p-2f))),
        u,
        _mm_mul_ps(_mm_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm_movemask_ps(_mm_castsi128_ps(c))) {
        return CK_MADD128(j, k, k);
    }
    const __m128i g = _mm_and_si128(
        _mm_castps_si128(_mm_cmple_ps(n, _mm_setzero_ps())),
        _mm_set1_epi32(0x82000000u));
    const __m128 s1 = _mm_castsi128_ps(_mm_add_epi32(g, _mm_set1_epi32(0x7f000000u)));
    const __m128 s2 = _mm_castsi128_ps(_mm_sub_epi32(e, g));
    const __m128i d = _mm_castps_si128(
        _mm_cmpgt_ps(_mm_andnot_ps(_mm_set1_ps(-0.f), n), _mm_set1_ps(192)));
    return _mm_or_ps(
        _mm_and_ps(_mm_castsi128_ps(d), _mm_mul_ps(s1, s1)),
        _mm_andnot_ps(
            _mm_castsi128_ps(d),
            _mm_or_ps(
                _mm_and_ps(_mm_castsi128_ps(c), _mm_mul_ps(CK_MADD128(s2, j, s2), s1)),
                _mm_andnot_ps(_mm_castsi128_ps(c), CK_MADD128(k, j, k)))));
}
#endif

static CK_NOINLINE CK_OPTNONE float ck_ggml_vec_dot_f32_contig(const float *x,
                                                               const float *y,
                                                               int n)
{
    // Keep this a literal port of ggml_vec_dot_f32 so strict parity can match
    // llama.cpp's CPU attention path instead of merely approximating it.
#if defined(__AVX__)
    float sumf = 0.0f;
    const int np = (n & ~31);
    __m256 sum[4] = {
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    };

    for (int i = 0; i < np; i += 32) {
        for (int j = 0; j < 4; ++j) {
            const __m256 ax = _mm256_loadu_ps(x + i + j * 8);
            const __m256 ay = _mm256_loadu_ps(y + i + j * 8);
#if defined(__FMA__)
            sum[j] = _mm256_fmadd_ps(ax, ay, sum[j]);
#else
            sum[j] = _mm256_add_ps(_mm256_mul_ps(ax, ay), sum[j]);
#endif
        }
    }

    sum[0] = _mm256_add_ps(sum[0], sum[2]);
    sum[1] = _mm256_add_ps(sum[1], sum[3]);
    sum[0] = _mm256_add_ps(sum[0], sum[1]);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(sum[0]),
                                 _mm256_extractf128_ps(sum[0], 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    sumf = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));

    for (int i = np; i < n; ++i) {
        sumf += x[i] * y[i];
    }
    return sumf;
#elif defined(__SSE2__)
    float sumf = 0.0f;
    const int np = (n & ~15);
    __m128 sum[4] = {
        _mm_setzero_ps(),
        _mm_setzero_ps(),
        _mm_setzero_ps(),
        _mm_setzero_ps(),
    };

    for (int i = 0; i < np; i += 16) {
        for (int j = 0; j < 4; ++j) {
            const __m128 ax = _mm_loadu_ps(x + i + j * 4);
            const __m128 ay = _mm_loadu_ps(y + i + j * 4);
#if defined(__FMA__)
            sum[j] = _mm_fmadd_ps(ax, ay, sum[j]);
#else
            sum[j] = _mm_add_ps(_mm_mul_ps(ax, ay), sum[j]);
#endif
        }
    }

    sum[0] = _mm_add_ps(sum[0], sum[2]);
    sum[1] = _mm_add_ps(sum[1], sum[3]);
    sum[0] = _mm_add_ps(sum[0], sum[1]);
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
    sum[0] = _mm_add_ps(sum[0], _mm_movehl_ps(sum[0], sum[0]));
    sum[0] = _mm_add_ss(sum[0], _mm_movehdup_ps(sum[0]));
#else
    __m128 tmp = _mm_shuffle_ps(sum[0], sum[0], _MM_SHUFFLE(2, 3, 0, 1));
    sum[0] = _mm_add_ps(sum[0], tmp);
    tmp = _mm_movehl_ps(tmp, sum[0]);
    sum[0] = _mm_add_ss(sum[0], tmp);
#endif
    sumf = _mm_cvtss_f32(sum[0]);

    for (int i = np; i < n; ++i) {
        sumf += x[i] * y[i];
    }
    return sumf;
#else
    double sumf = 0.0;
    for (int i = 0; i < n; ++i) {
        sumf += (double) (x[i] * y[i]);
    }
    return (float) sumf;
#endif
}

static inline float ck_attention_dot_f16_unfused_llama(const uint16_t *x,
                                                        const uint16_t *y,
                                                        int n)
{
    int i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    const int n32 = n & ~31;
    for (; i < n32; i += 32) {
        const __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i)));
        const __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i)));
        const __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 8)));
        const __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 8)));
        const __m256 x2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 16)));
        const __m256 y2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 16)));
        const __m256 x3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 24)));
        const __m256 y3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 24)));
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(x0, y0, sum0);
        sum1 = _mm256_fmadd_ps(x1, y1, sum1);
        sum2 = _mm256_fmadd_ps(x2, y2, sum2);
        sum3 = _mm256_fmadd_ps(x3, y3, sum3);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(x0, y0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(x1, y1));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(x2, y2));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(x3, y3));
#endif
    }
    sum0 = _mm256_add_ps(sum0, sum2);
    sum1 = _mm256_add_ps(sum1, sum3);
    sum0 = _mm256_add_ps(sum0, sum1);
    const __m128 pair = _mm_add_ps(
        _mm256_castps256_ps128(sum0),
        _mm256_extractf128_ps(sum0, 1));
    const __m128 half = _mm_hadd_ps(pair, pair);
    float result = _mm_cvtss_f32(_mm_hadd_ps(half, half));
#else
    float result = 0.0f;
#endif
    for (; i < n; ++i) {
        result += CK_FP16_TO_FP32(x[i]) * CK_FP16_TO_FP32(y[i]);
    }
    return result;
}

static CK_NOINLINE CK_OPTNONE float ck_attention_strict_scale_f32(int head_dim)
{
    // Keep strict parity on the precise libm sqrtf path. icx -O3 on AVX2 was
    // lowering 1/sqrtf(d) to a slightly smaller effective scale, which is
    // enough to move layer-0 vision softmax by ~2e-7 and snowball later.
    volatile float hd = (float) head_dim;
    float (*sqrtf_fn)(float) = sqrtf;
    volatile float root = sqrtf_fn(hd);
    volatile float one = 1.0f;
    volatile float scale = one / root;
    return scale;
}

typedef float (*ck_attention_math_f32_fn)(float);

static float ck_attention_reference_expf(float value)
{
#if defined(__linux__)
    static void *libm_handle = NULL;
    static ck_attention_math_f32_fn fn = NULL;
    static int resolved = 0;
    if (!resolved) {
        libm_handle = dlopen("libm.so.6", RTLD_NOW | RTLD_LOCAL);
        if (libm_handle) {
            fn = (ck_attention_math_f32_fn) dlsym(libm_handle, "expf");
        }
        resolved = 1;
    }
    if (fn) {
        return fn(value);
    }
#endif
    return expf(value);
}

#if defined(__INTEL_LLVM_COMPILER)
static CK_NOINLINE CK_OPTNONE float
ck_attention_mul_add_rounded_f32(float lhs, float rhs, float addend)
{
    /*
     * The ICX llama.cpp graph observes the rounded product before the
     * addition. Keep this boundary explicit because ICX otherwise contracts
     * the expression at -O3. GCC's AVX2 graph uses FMA at this boundary.
     */
    volatile float product = lhs * rhs;
    volatile float result = product + addend;
    return result;
}
#endif

/* Keep the intrinsic reduction tree and sequential double sum, without O0 spills. */
#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__) && defined(__AVX512DQ__)
__attribute__((optimize("O3", "no-fast-math", "fp-contract=off")))
#else
CK_OPTNONE
#endif
static CK_NOINLINE double ck_ggml_vec_soft_max_row(int n,
                                                              float *y,
                                                              const float *x,
                                                              float max)
{
    int i = 0;
    double sum = 0.0;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    for (; i + 15 < n; i += 16) {
        const __m512 val = ck_ggml_v_expf512(
            _mm512_sub_ps(_mm512_loadu_ps(x + i), _mm512_set1_ps(max)));
        _mm512_storeu_ps(y + i, val);
        sum += (double) _mm512_reduce_add_ps(val);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 7 < n; i += 8) {
        const __m256 val = ck_ggml_v_expf256(
            _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(max)));
        _mm256_storeu_ps(y + i, val);
        __m128 val2 = _mm_add_ps(_mm256_extractf128_ps(val, 1),
                                 _mm256_castps256_ps128(val));
        val2 = _mm_add_ps(val2, _mm_movehl_ps(val2, val2));
        val2 = _mm_add_ss(val2, _mm_movehdup_ps(val2));
        sum += (double) _mm_cvtss_f32(val2);
    }
#elif defined(__SSE2__)
    for (; i + 3 < n; i += 4) {
        const __m128 val = ck_ggml_v_expf128(
            _mm_sub_ps(_mm_loadu_ps(x + i), _mm_set1_ps(max)));
        _mm_storeu_ps(y + i, val);
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
        __m128 acc = _mm_add_ps(val, _mm_movehl_ps(val, val));
        acc = _mm_add_ss(acc, _mm_movehdup_ps(acc));
#else
        __m128 tmp = _mm_shuffle_ps(val, val, _MM_SHUFFLE(2, 3, 0, 1));
        __m128 acc = _mm_add_ps(val, tmp);
        tmp = _mm_movehl_ps(tmp, acc);
        acc = _mm_add_ss(acc, tmp);
#endif
        sum += (double) _mm_cvtss_f32(acc);
    }
#endif

    for (; i < n; ++i) {
        const float val = expf(x[i] - max);
        y[i] = val;
        sum += (double) val;
    }

    return sum;
}

// Scores layout matches causal_softmax_head_major:
// [head][query_token][key_token] with stride aligned_context_window.
static inline size_t score_index(int h,
                                 int i,
                                 int j,
                                 int aligned_context_window)
{
    return ((size_t)h * (size_t)aligned_context_window * (size_t)aligned_context_window)
         + (size_t)i * (size_t)aligned_context_window
         + (size_t)j;
}

/**
 * Causal attention forward (score-matrix version)
 * @test test_attention.py::TestAttentionForward::test_causal_forward
 * @test test_attention.py::TestAttentionForward::test_gqa_broadcast
 * @test test_attention.py::TestAttentionForward::test_exact_vs_fast
 * @test test_parity.py::test_attention_parity
 *
 * Computes softmax(Q @ K^T / sqrt(d)) @ V with causal masking.
 * Uses O(N^2) memory for scores matrix.
 *
 * After changes: make test && make llamacpp-parity-full
 */
void attention_forward_causal_head_major(const float *q,
                                         const float *k,
                                         const float *v,
                                         float *scores,
                                         float *output,
                                         int num_heads,
                                         int num_tokens,
                                         int head_dim,
                                         int aligned_head_dim,
                                         int aligned_context_window)
{
    const float scale = 1.0f / sqrtf((float)head_dim);

    // Phase 1: compute scaled dot-product scores Q·K^T / sqrt(d_k),
    // lower triangle only (j <= i).
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < num_tokens; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                size_t base_q = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
                size_t base_k = qkv_index(h, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    dot += q[base_q + d] * k[base_k + d];
                }

                scores[score_index(h, i, j, aligned_context_window)] = dot * scale;
            }

            // Ensure upper triangle is zeroed so there are no stale values
            // before the softmax kernel runs.
            for (int j = i + 1; j < num_tokens; ++j) {
                scores[score_index(h, i, j, aligned_context_window)] = 0.0f;
            }
        }
    }

    // Phase 2: apply causal row-wise softmax in-place over j <= i.
    causal_softmax_head_major(scores,
                              num_heads,
                              num_tokens,
                              aligned_context_window);

    // Phase 3: attention weights · V.
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < num_tokens; ++i) {
            size_t out_base = qkv_index(h, i, 0, num_tokens, aligned_head_dim);

            // Zero the full aligned head slice so padded dims stay clean.
            for (int d = 0; d < aligned_head_dim; ++d) {
                output[out_base + d] = 0.0f;
            }

            // Weighted sum over causal positions.
            for (int j = 0; j <= i; ++j) {
                float w = scores[score_index(h, i, j, aligned_context_window)];
                size_t v_base = qkv_index(h, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    output[out_base + d] += w * v[v_base + d];
                }
            }
        }
    }
}

/**
 * Causal attention forward (exact version using stdlib expf)
 * @test test_attention.py::TestAttentionForward::test_exact_single
 * @test test_attention.py::TestAttentionForward::test_exact_vs_fast
 *
 * Uses standard library expf for numerical accuracy reference.
 * Slower but provides maximum accuracy.
 *
 * After changes: make test
 */
void attention_forward_causal_head_major_exact(const float *q,
                                                const float *k,
                                                const float *v,
                                                float *scores,
                                                float *output,
                                                int num_heads,
                                                int num_tokens,
                                                int head_dim,
                                                int aligned_head_dim,
                                                int aligned_context_window)
{
    const float scale = 1.0f / sqrtf((float)head_dim);

    // Phase 1: compute scaled dot-product scores Q·K^T / sqrt(d_k),
    // lower triangle only (j <= i).
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < num_tokens; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                size_t base_q = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
                size_t base_k = qkv_index(h, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    dot += q[base_q + d] * k[base_k + d];
                }

                scores[score_index(h, i, j, aligned_context_window)] = dot * scale;
            }

            // Ensure upper triangle is zeroed so there are no stale values
            // before the softmax kernel runs.
            for (int j = i + 1; j < num_tokens; ++j) {
                scores[score_index(h, i, j, aligned_context_window)] = 0.0f;
            }
        }
    }

    // Phase 2: apply causal row-wise softmax using exact expf.
    causal_softmax_head_major_exact(scores,
                                     num_heads,
                                     num_tokens,
                                     aligned_context_window);

    // Phase 3: attention weights · V.
    for (int h = 0; h < num_heads; ++h) {
        for (int i = 0; i < num_tokens; ++i) {
            size_t out_base = qkv_index(h, i, 0, num_tokens, aligned_head_dim);

            // Zero the full aligned head slice so padded dims stay clean.
            for (int d = 0; d < aligned_head_dim; ++d) {
                output[out_base + d] = 0.0f;
            }

            // Weighted sum over causal positions.
            for (int j = 0; j <= i; ++j) {
                float w = scores[score_index(h, i, j, aligned_context_window)];
                size_t v_base = qkv_index(h, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    output[out_base + d] += w * v[v_base + d];
                }
            }
        }
    }
}

/**
 * GQA causal attention forward (score-matrix version)
 * @test test_attention.py::TestAttentionForward::test_gqa_forward
 * @test test_attention.py::TestAttentionForward::test_gqa_broadcast
 * @test test_attention_backward.py::TestAttentionBackwardGQA::test_gqa_backward
 * @test test_parity.py::test_attention_gqa_parity
 *
 * Grouped-query attention: Q has num_heads, K/V have num_kv_heads.
 * Each query head maps to a KV head via ratio.
 *
 * After changes: make test && make llamacpp-parity-full
 */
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
                                             int aligned_context_window)
{
    const float scale = 1.0f / sqrtf((float)head_dim);

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        for (int i = 0; i < num_tokens; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                size_t base_q = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
                size_t base_k = qkv_index(kv_head, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    dot += q[base_q + d] * k[base_k + d];
                }

                scores[score_index(h, i, j, aligned_context_window)] = dot * scale;
            }

            for (int j = i + 1; j < num_tokens; ++j) {
                scores[score_index(h, i, j, aligned_context_window)] = 0.0f;
            }
        }
    }

    causal_softmax_head_major(scores,
                              num_heads,
                              num_tokens,
                              aligned_context_window);

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        for (int i = 0; i < num_tokens; ++i) {
            size_t out_base = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
            for (int d = 0; d < aligned_head_dim; ++d) {
                output[out_base + d] = 0.0f;
            }

            for (int j = 0; j <= i; ++j) {
                float w = scores[score_index(h, i, j, aligned_context_window)];
                size_t v_base = qkv_index(kv_head, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    output[out_base + d] += w * v[v_base + d];
                }
            }
        }
    }
}

/**
 * GQA causal attention forward (exact version using stdlib expf)
 * @test test_attention.py::TestAttentionForward::test_gqa_exact
 * @test bf16/test_attention_bf16.py::TestAttentionBF16::test_bf16_gqa
 *
 * Uses standard library expf for numerical accuracy reference.
 * Used by BF16 wrapper to avoid approximation error accumulation.
 *
 * After changes: make test
 */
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
                                                    int aligned_context_window)
{
    const float scale = 1.0f / sqrtf((float)head_dim);

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        for (int i = 0; i < num_tokens; ++i) {
            for (int j = 0; j <= i; ++j) {
                float dot = 0.0f;
                size_t base_q = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
                size_t base_k = qkv_index(kv_head, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    dot += q[base_q + d] * k[base_k + d];
                }

                scores[score_index(h, i, j, aligned_context_window)] = dot * scale;
            }

            for (int j = i + 1; j < num_tokens; ++j) {
                scores[score_index(h, i, j, aligned_context_window)] = 0.0f;
            }
        }
    }

    // Use exact softmax with standard library expf
    causal_softmax_head_major_exact(scores,
                                     num_heads,
                                     num_tokens,
                                     aligned_context_window);

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        for (int i = 0; i < num_tokens; ++i) {
            size_t out_base = qkv_index(h, i, 0, num_tokens, aligned_head_dim);
            for (int d = 0; d < aligned_head_dim; ++d) {
                output[out_base + d] = 0.0f;
            }

            for (int j = 0; j <= i; ++j) {
                float w = scores[score_index(h, i, j, aligned_context_window)];
                size_t v_base = qkv_index(kv_head, j, 0, num_tokens, aligned_head_dim);

                for (int d = 0; d < head_dim; ++d) {
                    output[out_base + d] += w * v[v_base + d];
                }
            }
        }
    }
}

/**
 * BF16 GQA causal attention forward
 * @test bf16/test_attention_bf16.py::TestAttentionBF16::test_bf16_forward
 * @test bf16/test_attention_bf16.py::TestAttentionBF16::test_bf16_gqa
 * @test bf16/test_attention_bf16.py::TestAttentionBF16::test_bf16_flash
 *
 * Accepts BF16 inputs, converts to FP32, uses exact softmax.
 * Caller provides scratch buffers (no per-call malloc).
 *
 * After changes: make test
 */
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
                                                  float *scratch_q,
                                                  float *scratch_k,
                                                  float *scratch_v)
{
    const size_t q_elems = (size_t)num_heads * (size_t)num_tokens * (size_t)aligned_head_dim;
    const size_t kv_elems = (size_t)num_kv_heads * (size_t)num_tokens * (size_t)aligned_head_dim;

    if (!scratch_q || !scratch_k || !scratch_v) return;

    convert_bf16_tensor_to_buf(q, scratch_q, q_elems);
    convert_bf16_tensor_to_buf(k, scratch_k, kv_elems);
    convert_bf16_tensor_to_buf(v, scratch_v, kv_elems);

    // Use exact version to avoid fast exp approximation error accumulating
    // with BF16 precision loss.
    attention_forward_causal_head_major_gqa_exact(scratch_q, scratch_k, scratch_v,
                                                   scores, output,
                                                   num_heads, num_kv_heads,
                                                   num_tokens, head_dim,
                                                   aligned_head_dim, aligned_context_window);
    /* No free - caller owns scratch buffers */
}

// ============================================================================
// ATTENTION FORWARD - Flash-style (no scores materialization)
// ============================================================================
//
// Computes the same causal attention output as `attention_forward_causal_head_major_gqa`,
// but does not materialize the [H, T, T] score/weight matrices. This is useful for:
//   - Prefill: avoids large scratch buffers and improves cache locality
//   - Decode: supports KV-cache attention for a single token
//
// SIMD-optimized implementations for AVX-512, AVX2, and AVX follow.

// ============================================================================
// AVX-512 SIMD Flash Attention (16 floats per vector)
// ============================================================================
#if defined(__AVX512F__)
/* Stage independent scores, then apply exactly the same online updates in
 * key order. Keep value accumulators live between exponential batches. */
static void flash_query_64_staged(const float *q, const float *k, const float *v,
                                  int count, float scale, float *out)
{
    float m = -INFINITY, sum = 0.0f;
    __m512 acc[4] = {0};
    for (int start = 0; start < count; ) {
        float scores[32], weights[32];
        unsigned maxima = 0;
        int n = count - start < 32 ? count - start : 32;
        for (int i = 0; i < n; ++i) {
            const float *key = k + (size_t)(start + i) * 64;
            __m512 dot = _mm512_setzero_ps();
            for (int d = 0; d < 64; d += 16)
                dot = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(key + d), dot);
            scores[i] = _mm512_reduce_add_ps(dot) * scale;
        }
        for (int i = 0; i < n; ++i) {
            float score = scores[i];
            if (score > m) {
                maxima |= 1u << i;
                weights[i] = m == -INFINITY ? 0.0f : expf(m - score);
                /* The generic loop rounds the product before adding one.
                 * Contraction here changes the normalized value and logits. */
                volatile float scaled = sum * weights[i];
                sum = scaled + 1.0f;
                m = score;
            } else {
                weights[i] = expf(score - m);
                sum += weights[i];
            }
        }
        for (int i = 0; i < n; ++i) {
            const float *value = v + (size_t)(start + i) * 64;
            const __m512 w = _mm512_set1_ps(weights[i]);
            for (int d = 0; d < 4; ++d) {
                __m512 x = _mm512_loadu_ps(value + 16 * d);
                acc[d] = (maxima & (1u << i)) ? _mm512_fmadd_ps(acc[d], w, x)
                                               : _mm512_fmadd_ps(w, x, acc[d]);
            }
        }
        start += n;
    }
    for (int d = 0; d < 4; ++d)
        _mm512_storeu_ps(out + 16 * d, _mm512_mul_ps(acc[d], _mm512_set1_ps(1.0f / sum)));
}

static void attention_flash_query_causal_avx512(const float *q_vec,
                                                 const float *k_head,
                                                 const float *v_head,
                                                 int kv_tokens,
                                                 int head_dim,
                                                 int aligned_head_dim,
                                                 float scale,
                                                 float *out_vec)
{
    if (head_dim == 64 && aligned_head_dim == 64 && kv_tokens >= 32) {
        flash_query_64_staged(q_vec, k_head, v_head, kv_tokens, scale, out_vec);
        return;
    }
    // Online softmax: m = running max, s = running sum(exp(score - m))
    float m = -INFINITY;
    float s = 0.0f;

    // Zero output using SIMD
    int d = 0;
    for (; d + 16 <= aligned_head_dim; d += 16) {
        _mm512_storeu_ps(&out_vec[d], _mm512_setzero_ps());
    }
    for (; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;

        // Vectorized dot product Q·K
        __m512 dot_acc = _mm512_setzero_ps();
        d = 0;
        for (; d + 16 <= head_dim; d += 16) {
            __m512 q_v = _mm512_loadu_ps(&q_vec[d]);
            __m512 k_v = _mm512_loadu_ps(&k_vec[d]);
            dot_acc = _mm512_fmadd_ps(q_v, k_v, dot_acc);
        }
        float dot = _mm512_reduce_add_ps(dot_acc);
        // Scalar tail
        for (; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;

        if (score > m) {
            float exp_m = (m == -INFINITY) ? 0.0f : expf(m - score);
            s *= exp_m;

            // Vectorized: out *= exp_m, then out += v
            __m512 exp_m_vec = _mm512_set1_ps(exp_m);
            d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m512 out_v = _mm512_loadu_ps(&out_vec[d]);
                __m512 v_v = _mm512_loadu_ps(&v_vec[d]);
                out_v = _mm512_fmadd_ps(out_v, exp_m_vec, v_v);
                _mm512_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] = out_vec[d] * exp_m + v_vec[d];
            }

            s += 1.0f;
            m = score;
        } else {
            float e = expf(score - m);
            s += e;

            // Vectorized: out += e * v
            __m512 e_vec = _mm512_set1_ps(e);
            d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m512 out_v = _mm512_loadu_ps(&out_vec[d]);
                __m512 v_v = _mm512_loadu_ps(&v_vec[d]);
                out_v = _mm512_fmadd_ps(e_vec, v_v, out_v);
                _mm512_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] += e * v_vec[d];
            }
        }
    }

    // Normalize: out /= s
    float inv_s = 1.0f / s;
    __m512 inv_s_vec = _mm512_set1_ps(inv_s);
    d = 0;
    for (; d + 16 <= head_dim; d += 16) {
        __m512 out_v = _mm512_loadu_ps(&out_vec[d]);
        _mm512_storeu_ps(&out_vec[d], _mm512_mul_ps(out_v, inv_s_vec));
    }
    for (; d < head_dim; ++d) {
        out_vec[d] *= inv_s;
    }

    // Zero padding
    for (d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}
#endif // __AVX512F__

// ============================================================================
// AVX2 SIMD Flash Attention (8 floats per vector)
// ============================================================================
#if defined(__AVX2__) && !defined(__AVX512F__)
static inline float hsum256_ps_flash(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    return _mm_cvtss_f32(sum128);
}

static void attention_flash_query_causal_avx2(const float *q_vec,
                                               const float *k_head,
                                               const float *v_head,
                                               int kv_tokens,
                                               int head_dim,
                                               int aligned_head_dim,
                                               float scale,
                                               float *out_vec)
{
    float m = -INFINITY;
    float s = 0.0f;

    // Zero output using SIMD
    int d = 0;
    for (; d + 8 <= aligned_head_dim; d += 8) {
        _mm256_storeu_ps(&out_vec[d], _mm256_setzero_ps());
    }
    for (; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;

        // Vectorized dot product Q·K
        __m256 dot_acc = _mm256_setzero_ps();
        d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            __m256 q_v = _mm256_loadu_ps(&q_vec[d]);
            __m256 k_v = _mm256_loadu_ps(&k_vec[d]);
            dot_acc = _mm256_fmadd_ps(q_v, k_v, dot_acc);
        }
        float dot = hsum256_ps_flash(dot_acc);
        for (; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;

        if (score > m) {
            float exp_m = (m == -INFINITY) ? 0.0f : expf(m - score);
            s *= exp_m;

            __m256 exp_m_vec = _mm256_set1_ps(exp_m);
            d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
                __m256 v_v = _mm256_loadu_ps(&v_vec[d]);
                out_v = _mm256_fmadd_ps(out_v, exp_m_vec, v_v);
                _mm256_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] = out_vec[d] * exp_m + v_vec[d];
            }

            s += 1.0f;
            m = score;
        } else {
            float e = expf(score - m);
            s += e;

            __m256 e_vec = _mm256_set1_ps(e);
            d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
                __m256 v_v = _mm256_loadu_ps(&v_vec[d]);
                out_v = _mm256_fmadd_ps(e_vec, v_v, out_v);
                _mm256_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] += e * v_vec[d];
            }
        }
    }

    // Normalize
    float inv_s = 1.0f / s;
    __m256 inv_s_vec = _mm256_set1_ps(inv_s);
    d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
        _mm256_storeu_ps(&out_vec[d], _mm256_mul_ps(out_v, inv_s_vec));
    }
    for (; d < head_dim; ++d) {
        out_vec[d] *= inv_s;
    }

    for (d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}
#endif // __AVX2__ && !__AVX512F__

// ============================================================================
// AVX SIMD Flash Attention (8 floats per vector, no FMA)
// ============================================================================
#if defined(__AVX__) && !defined(__AVX2__)
static inline float hsum256_ps_flash_avx(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    return _mm_cvtss_f32(sum128);
}

static void attention_flash_query_causal_avx(const float *q_vec,
                                              const float *k_head,
                                              const float *v_head,
                                              int kv_tokens,
                                              int head_dim,
                                              int aligned_head_dim,
                                              float scale,
                                              float *out_vec)
{
    float m = -INFINITY;
    float s = 0.0f;

    // Zero output using SIMD
    int d = 0;
    for (; d + 8 <= aligned_head_dim; d += 8) {
        _mm256_storeu_ps(&out_vec[d], _mm256_setzero_ps());
    }
    for (; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;

        // Vectorized dot product Q·K (no FMA, use mul + add)
        __m256 dot_acc = _mm256_setzero_ps();
        d = 0;
        for (; d + 8 <= head_dim; d += 8) {
            __m256 q_v = _mm256_loadu_ps(&q_vec[d]);
            __m256 k_v = _mm256_loadu_ps(&k_vec[d]);
            dot_acc = _mm256_add_ps(dot_acc, _mm256_mul_ps(q_v, k_v));
        }
        float dot = hsum256_ps_flash_avx(dot_acc);
        for (; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;

        if (score > m) {
            float exp_m = (m == -INFINITY) ? 0.0f : expf(m - score);
            s *= exp_m;

            __m256 exp_m_vec = _mm256_set1_ps(exp_m);
            d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
                __m256 v_v = _mm256_loadu_ps(&v_vec[d]);
                // out = out * exp_m + v (no FMA)
                out_v = _mm256_add_ps(_mm256_mul_ps(out_v, exp_m_vec), v_v);
                _mm256_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] = out_vec[d] * exp_m + v_vec[d];
            }

            s += 1.0f;
            m = score;
        } else {
            float e = expf(score - m);
            s += e;

            __m256 e_vec = _mm256_set1_ps(e);
            d = 0;
            for (; d + 8 <= head_dim; d += 8) {
                __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
                __m256 v_v = _mm256_loadu_ps(&v_vec[d]);
                // out = out + e * v (no FMA)
                out_v = _mm256_add_ps(out_v, _mm256_mul_ps(e_vec, v_v));
                _mm256_storeu_ps(&out_vec[d], out_v);
            }
            for (; d < head_dim; ++d) {
                out_vec[d] += e * v_vec[d];
            }
        }
    }

    // Normalize
    float inv_s = 1.0f / s;
    __m256 inv_s_vec = _mm256_set1_ps(inv_s);
    d = 0;
    for (; d + 8 <= head_dim; d += 8) {
        __m256 out_v = _mm256_loadu_ps(&out_vec[d]);
        _mm256_storeu_ps(&out_vec[d], _mm256_mul_ps(out_v, inv_s_vec));
    }
    for (; d < head_dim; ++d) {
        out_vec[d] *= inv_s;
    }

    for (d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}
#endif // __AVX__ && !__AVX2__

// ============================================================================
// Scalar fallback (original implementation)
// ============================================================================
#if !defined(__AVX__)
static void attention_flash_query_causal(const float *q_vec,
                                        const float *k_head,
                                        const float *v_head,
                                        int kv_tokens,
                                        int head_dim,
                                        int aligned_head_dim,
                                        float scale,
                                        float *out_vec)
{
    // Online softmax:
    //   m = running max, s = running sum(exp(score - m))
    //   out = sum(exp(score - m) * v)
    float m = -INFINITY;
    float s = 0.0f;

    for (int d = 0; d < head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;

        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;

        if (score > m) {
            float exp_m = (m == -INFINITY) ? 0.0f : expf(m - score);
            s *= exp_m;
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] *= exp_m;
            }
            s += 1.0f;
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] += v_vec[d];
            }
            m = score;
        } else {
            float e = expf(score - m);
            s += e;
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] += e * v_vec[d];
            }
        }
    }

    float inv_s = 1.0f / s;
    for (int d = 0; d < head_dim; ++d) {
        out_vec[d] *= inv_s;
    }
    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}

#endif // !__AVX__

// Strict parity reference for flash-style query path.
// Uses a two-pass exact softmax formulation per query:
// 1) max(score), 2) exp(score-max) accumulation for sum and weighted V.
// This avoids online-softmax re-normalization drift in long reductions.
static void attention_flash_query_causal_exact(const float *q_vec,
                                               const float *k_head,
                                               const float *v_head,
                                               int kv_tokens,
                                               int head_dim,
                                               int aligned_head_dim,
                                               float scale,
                                               float *out_vec)
{
    if (kv_tokens <= 0) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int d = 0; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    float max_score = -INFINITY;
    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;
        if (score > max_score) {
            max_score = score;
        }
    }

    float sum = 0.0f;
    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        float score = dot * scale;
        float w = expf(score - max_score);
        sum += w;
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] += w * v_vec[d];
        }
    }

    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] *= inv_sum;
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }
    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}

static void ck_attention_vec_dump_exact_query(const float *q_vec,
                                              const float *k_head,
                                              const float *out_vec,
                                              int kv_tokens,
                                              int head_dim,
                                              int aligned_head_dim,
                                              float scale,
                                              int layer_id,
                                              int head_id,
                                              int query_id)
{
    if (!ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        return;
    }

    float *raw_scores = (float *) alloca((size_t) kv_tokens * sizeof(float));
    float *probs = (float *) alloca((size_t) kv_tokens * sizeof(float));
    float max_score = -INFINITY;
    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += q_vec[d] * k_vec[d];
        }
        raw_scores[j] = dot;
        const float scaled = dot * scale;
        probs[j] = scaled;
        if (scaled > max_score) {
            max_score = scaled;
        }
    }

    float sum = 0.0f;
    for (int j = 0; j < kv_tokens; ++j) {
        probs[j] = expf(probs[j] - max_score);
        sum += probs[j];
    }
    if (sum > 0.0f) {
        const float inv_sum = 1.0f / sum;
        for (int j = 0; j < kv_tokens; ++j) {
            probs[j] *= inv_sum;
        }
    } else {
        memset(probs, 0, (size_t) kv_tokens * sizeof(float));
    }

    ck_attention_vec_dump_selected_query(raw_scores, probs, out_vec, NULL,
                                         kv_tokens, head_dim,
                                         layer_id, head_id, query_id);
}

// Llama-parity attention reference: K/V are rounded through F16 before use.
static void attention_flash_query_causal_exact_f16kv(const float *q_vec,
                                                     const float *k_head,
                                                     const float *v_head,
                                                     int kv_tokens,
                                                     int head_dim,
                                                     int aligned_head_dim,
                                                     float scale,
                                                     float *out_vec)
{
    if (kv_tokens <= 0) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int d = 0; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }

    // Mirror llama.cpp GGML flash-attention more closely:
    // - Q is converted through FP16 before the KQ dot
    // - V accumulation is rounded through FP16 at each update
    // - the softmax accumulator uses the online max/sum form
    float sum = 0.0f;
    float max_score = -INFINITY;
    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += ck_round_fp16_scalar(q_vec[d]) * ck_round_fp16_scalar(k_vec[d]);
        }
        float score = dot * scale;

        const float prev_max = max_score;
        float max_scale = 1.0f;
        float value_scale = 1.0f;

        if (score > max_score) {
            max_score = score;
            max_scale = isfinite(prev_max) ? expf(prev_max - max_score) : 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] = ck_round_fp16_scalar(out_vec[d] * max_scale);
            }
        } else {
            value_scale = expf(score - max_score);
        }

        for (int d = 0; d < head_dim; ++d) {
            const float v_rounded = ck_round_fp16_scalar(v_vec[d]);
            const float updated = out_vec[d] + value_scale * v_rounded;
            out_vec[d] = ck_round_fp16_scalar(updated);
        }

        sum = sum * max_scale + value_scale;
    }

    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] *= inv_sum;
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }
    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}

enum ck_causal_precision {
    CK_CAUSAL_F16 = 0,
    CK_CAUSAL_FP32_SCORE_SCALE = 1,
    CK_CAUSAL_FP32_QUERY_SCALE = 2
};

// Four vector accumulators, pairwise merge, then a horizontal reduction.
// Prefill supplies rounded keys. Decode reads the active cache row directly.
static inline float ck_attention_dot_fp32_query(const float *q, const float *k,
                                                  int n, int rounded, float q_scale)
{
    int offset = 0;
    float result = 0.0f;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
#if defined(__AVX512F__)
    __m512 lanes[4] = {0};
    for (; offset + 16 <= n; offset += 16) {
        const int bank = offset < n / 64 * 64 ? (offset / 16) % 4 : 0;
        __m512 key = _mm512_loadu_ps(k + offset);
        if (!rounded) key = _mm512_cvtph_ps(_mm512_cvtps_ph(key, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        lanes[bank] = _mm512_fmadd_ps(key, _mm512_mul_ps(_mm512_loadu_ps(q + offset),
                                             _mm512_set1_ps(q_scale)), lanes[bank]);
    }
    result = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(lanes[0], lanes[1]),
                                                _mm512_add_ps(lanes[2], lanes[3])));
#else
    __m256 lanes[4] = {0};
    for (; offset + 8 <= n; offset += 8) {
        const int bank = offset < n / 32 * 32 ? (offset / 8) % 4 : 0;
        __m256 key = _mm256_loadu_ps(k + offset);
        if (!rounded) key = _mm256_cvtph_ps(_mm256_cvtps_ph(key, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        lanes[bank] = _mm256_fmadd_ps(key, _mm256_mul_ps(_mm256_loadu_ps(q + offset),
                                             _mm256_set1_ps(q_scale)), lanes[bank]);
    }
    const __m256 pair = _mm256_add_ps(_mm256_add_ps(lanes[0], lanes[1]),
                                      _mm256_add_ps(lanes[2], lanes[3]));
    const __m128 half = _mm_add_ps(_mm256_extractf128_ps(pair, 1), _mm256_castps256_ps128(pair));
    const __m128 sums = _mm_add_ps(half, _mm_movehl_ps(half, half));
    result = _mm_cvtss_f32(_mm_add_ss(sums, _mm_shuffle_ps(sums, sums, 0x55)));
#endif
#endif
    for (; offset < n; ++offset) {
        result += (q[offset] * q_scale) * (rounded ? k[offset] : ck_round_fp16_scalar(k[offset]));
    }
    return result;
}

static void attention_flash_query_causal_exact_prerounded_f16kv(
    const float *q_vec, const float *k_head, const float *v_head,
    int kv_tokens, int head_dim, int aligned_head_dim, float scale,
    float *out_vec, enum ck_causal_precision precision, int rounded_kv, float *partial)
{
    if (kv_tokens <= 0) {
        memset(out_vec, 0, (size_t)aligned_head_dim * sizeof(float));
        return;
    }

    if (!precision) {
        float *q_rounded = (float *)alloca((size_t)head_dim * sizeof(float));
        ck_round_fp16_buffer(q_vec, q_rounded, (size_t)head_dim);
        q_vec = q_rounded;
    }
    memset(out_vec, 0, (size_t)aligned_head_dim * sizeof(float));

    float sum = 0.0f;
    float max_score = -INFINITY;
    /* Stage independent key dots. Keep the online max, exponential,
     * denominator and value updates in absolute key order. */
    if (precision && rounded_kv && head_dim == 128) {
        const int scaled = precision == CK_CAUSAL_FP32_QUERY_SCALE;
        for (int j = 0; j < kv_tokens; ) {
            float scores[8];
            const int count = kv_tokens - j < 8 ? kv_tokens - j : 8;
            for (int i = 0; i < count; ++i) {
                const float *key = k_head + (size_t)(j+i) * aligned_head_dim;
                const float dot = ck_attention_dot_fp32_query(q_vec, key, 128, 1,
                                                               scaled ? scale : 1.0f);
                scores[i] = scaled ? dot : dot * scale;
            }
            for (int i = 0; i < count; ++i) {
                const float *value = v_head + (size_t)(j+i) * aligned_head_dim;
                float a = 1.0f, b = 1.0f;
                if (scores[i] > max_score) {
                    a = isfinite(max_score) ? expf(max_score - scores[i]) : 0.0f;
                    max_score = scores[i];
                    for (int d = 0; d < 128; ++d) out_vec[d] *= a;
                } else {
                    b = expf(scores[i] - max_score);
                }
                for (int d = 0; d < 128; ++d) out_vec[d] = fmaf(b, value[d], out_vec[d]);
                sum = fmaf(sum, a, b);
            }
            j += count;
        }
    } else
    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
        float dot = 0.0f;
        if (precision) {
            dot = ck_attention_dot_fp32_query(q_vec, k_vec, head_dim, rounded_kv,
                precision == CK_CAUSAL_FP32_QUERY_SCALE ? scale : 1.0f);
        } else {
            for (int d = 0; d < head_dim; ++d) {
                dot += q_vec[d] * k_vec[d];
            }
        }
        const float score = precision == CK_CAUSAL_FP32_QUERY_SCALE ? dot : dot * scale;
        const float prev_max = max_score;
        float max_scale = 1.0f;
        float value_scale = 1.0f;
        if (score > max_score) {
            max_score = score;
            max_scale = isfinite(prev_max) ? expf(prev_max - max_score) : 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] = precision ? out_vec[d] * max_scale : ck_round_fp16_scalar(out_vec[d] * max_scale);
            }
        } else {
            value_scale = expf(score - max_score);
        }
        for (int d = 0; d < head_dim; ++d) {
            const float value = rounded_kv ? v_vec[d] : ck_round_fp16_scalar(v_vec[d]);
            out_vec[d] = precision ? fmaf(value_scale, value, out_vec[d])
                                   : ck_round_fp16_scalar(out_vec[d] + value_scale * value);
        }
        sum = precision ? fmaf(sum, max_scale, value_scale) : sum * max_scale + value_scale;
    }

    if (partial) {
        partial[0] = max_score;
        partial[1] = sum;
        return;
    }
    if (sum > 0.0f) {
        const float inv_sum = 1.0f / sum;
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] *= inv_sum;
        }
    } else {
        memset(out_vec, 0, (size_t)head_dim * sizeof(float));
    }
}

static CK_NOINLINE CK_OPTNONE void attention_query_full_exact_regular(const float *q_vec,
                                                                      const float *k_head,
                                                                      const float *v_cols,
                                                                      int kv_tokens,
                                                                      int head_dim,
                                                                      int aligned_head_dim,
                                                                      float scale,
                                                                      float *score_row,
                                                                      float *out_vec,
                                                                      int layer_id,
                                                                      int head_id,
                                                                      int query_id)
{
    if (kv_tokens <= 0) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
        score_row[j] = ck_vec_dot_f32_strict(q_vec, k_vec, head_dim);
    }
    float *raw_dump = NULL;
    if (ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
        memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
    }

    float max_score = -INFINITY;
    for (int j = 0; j < kv_tokens; ++j) {
        const float score = score_row[j] * scale;
        score_row[j] = score;
        if (score > max_score) {
            max_score = score;
        }
    }

    double sum = 0.0;
    for (int j = 0; j < kv_tokens; ++j) {
        const float w = expf(score_row[j] - max_score);
        score_row[j] = w;
        volatile double next = sum + (double) w;
        sum = next;
    }

    if (sum > 0.0) {
        const float inv_sum = (float) (1.0 / sum);
        for (int j = 0; j < kv_tokens; ++j) {
            score_row[j] *= inv_sum;
        }
        for (int d = 0; d < head_dim; ++d) {
            const float *v_col = v_cols + (size_t) d * (size_t) kv_tokens;
            const float dot = ck_vec_dot_f32x_f32_to_f32_via_f64(score_row, v_col, kv_tokens);
            out_vec[d] = dot;
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }

    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
    if (raw_dump) {
        ck_attention_vec_dump_selected_query(raw_dump, score_row, out_vec, v_cols, kv_tokens, head_dim,
                                             layer_id, head_id, query_id);
    }
}

static CK_NOINLINE CK_OPTNONE void attention_query_full_ggml_regular(const float *q_vec,
                                                                     const float *k_head,
                                                                     const float *v_cols,
                                                                     int kv_tokens,
                                                                     int head_dim,
                                                                     int aligned_head_dim,
                                                                     float scale,
                                                                     float *score_row,
                                                                     float *out_vec,
                                                                     int layer_id,
                                                                     int head_id,
                                                                     int query_id)
{
    if (kv_tokens <= 0) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
        score_row[j] = ck_ggml_vec_dot_f32_contig(q_vec, k_vec, head_dim);
    }
    float *raw_dump = NULL;
    if (ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
        memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
    }

    float *logit_row = (float *) alloca((size_t) kv_tokens * sizeof(float));
    memcpy(logit_row, score_row, (size_t) kv_tokens * sizeof(float));
    ck_vec_scale_f32_inplace(logit_row, kv_tokens, scale);
    const float max_score = ck_vec_max_f32_contig(logit_row, kv_tokens);
    const double sum = ck_ggml_vec_soft_max_row(kv_tokens, score_row, logit_row, max_score);
    if (sum > 0.0) {
        const float inv_sum = (float) (1.0 / sum);
        ck_vec_scale_f32_inplace(score_row, kv_tokens, inv_sum);
        for (int d = 0; d < head_dim; ++d) {
            const float *v_col = v_cols + (size_t) d * (size_t) kv_tokens;
            out_vec[d] = ck_ggml_vec_dot_f32_contig(score_row, v_col, kv_tokens);
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }

    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
    if (raw_dump) {
        ck_attention_vec_dump_selected_query(raw_dump, score_row, out_vec, v_cols, kv_tokens, head_dim,
                                             layer_id, head_id, query_id);
    }
}

#if CK_ENABLE_LLAMA_CPP_PARITY
static CK_NOINLINE CK_OPTNONE void attention_query_full_dyn_ggml_regular(const float *q_vec,
                                                                         const float *k_head,
                                                                         const float *v_cols,
                                                                         int kv_tokens,
                                                                         int head_dim,
                                                                         int aligned_head_dim,
                                                                         float scale,
                                                                         float *score_row,
                                                                         float *prob_row,
                                                                         float *out_vec,
                                                                         ck_ggml_vec_dot_f32_fn dot_fn,
                                                                         ck_ggml_vec_soft_max_f32_fn softmax_fn,
                                                                         int layer_id,
                                                                         int head_id,
                                                                         int query_id)
{
    if (kv_tokens <= 0 || !dot_fn || !softmax_fn || !score_row || !prob_row) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
        float dot = 0.0f;
        dot_fn(head_dim, &dot, 0, q_vec, 0, k_vec, 0, 1);
        score_row[j] = dot;
    }
    float *raw_dump = NULL;
    if (ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
        memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
    }

    // Mirror ggml_compute_forward_soft_max_f32:
    // copy raw scores to scratch, scale the scratch buffer, compute the max from
    // that scaled buffer, then emit exp/logits into a separate output buffer.
    memcpy(prob_row, score_row, (size_t) kv_tokens * sizeof(float));
    ck_vec_scale_f32_inplace(prob_row, kv_tokens, scale);
    const float max_score = ck_vec_max_f32_contig(prob_row, kv_tokens);
    const double sum = softmax_fn(kv_tokens, score_row, prob_row, max_score);
    if (sum > 0.0) {
        const float inv_sum = (float) (1.0 / sum);
        ck_vec_scale_f32_inplace(score_row, kv_tokens, inv_sum);
        const int reverse_out_dot = ck_attention_reverse_out_dot_enabled();
        for (int d = 0; d < head_dim; ++d) {
            const float *v_col = v_cols + (size_t) d * (size_t) kv_tokens;
            if (reverse_out_dot) {
                out_vec[d] = ck_vec_dot_f32_reverse_strict(score_row, v_col, kv_tokens);
            } else {
                float dot = 0.0f;
                dot_fn(kv_tokens, &dot, 0, score_row, 0, v_col, 0, 1);
                out_vec[d] = dot;
            }
        }
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }

    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
    if (raw_dump) {
        ck_attention_vec_dump_selected_query(raw_dump, score_row, out_vec, v_cols, kv_tokens, head_dim,
                                             layer_id, head_id, query_id);
    }
}

static int attention_out_mul_mat_graph_block(const float *v_cols,
                                             const float *prob_block,
                                             int kv_tokens,
                                             int head_dim,
                                             int query_block,
                                             float *out_block)
{
    ck_ggml_cpu_init_fn ggml_cpu_init_fn = ck_resolve_ggml_cpu_init();
    ck_ggml_init_fn ggml_init_fn = ck_resolve_ggml_init();
    ck_ggml_free_fn ggml_free_fn = ck_resolve_ggml_free();
    ck_ggml_new_tensor_2d_fn ggml_new_tensor_2d_fn = ck_resolve_ggml_new_tensor_2d();
    ck_ggml_mul_mat_graph_fn ggml_mul_mat_fn = ck_resolve_ggml_mul_mat_graph();
    ck_ggml_new_graph_fn ggml_new_graph_fn = ck_resolve_ggml_new_graph();
    ck_ggml_build_forward_expand_fn ggml_build_forward_expand_fn = ck_resolve_ggml_build_forward_expand();
    ck_ggml_graph_compute_with_ctx_fn ggml_graph_compute_with_ctx_fn = ck_resolve_ggml_graph_compute_with_ctx();
    ck_ggml_set_input_fn ggml_set_input_fn = ck_resolve_ggml_set_input();

    if (!ggml_cpu_init_fn || !ggml_init_fn || !ggml_free_fn ||
        !ggml_new_tensor_2d_fn || !ggml_mul_mat_fn || !ggml_new_graph_fn ||
        !ggml_build_forward_expand_fn || !ggml_graph_compute_with_ctx_fn ||
        !ggml_set_input_fn || !v_cols || !prob_block || !out_block ||
        kv_tokens <= 0 || head_dim <= 0 || query_block <= 0) {
        return 0;
    }

    ggml_cpu_init_fn();

    const size_t out_bytes = (size_t) head_dim * (size_t) query_block * sizeof(float);
    const size_t mem_size = (size_t) 8 * 1024 * 1024 + out_bytes + (size_t) 512 * 1024;
    struct ggml_init_params params = {
        .mem_size = mem_size,
        .mem_buffer = NULL,
        .no_alloc = false,
    };
    struct ggml_context *ctx = ggml_init_fn(params);
    if (!ctx) {
        return 0;
    }

    int ok = 0;
    struct ggml_tensor *v_tensor = ggml_new_tensor_2d_fn(ctx, GGML_TYPE_F32, kv_tokens, head_dim);
    struct ggml_tensor *prob_tensor = ggml_new_tensor_2d_fn(ctx, GGML_TYPE_F32, kv_tokens, query_block);
    if (!v_tensor || !prob_tensor) {
        ggml_free_fn(ctx);
        return 0;
    }

    v_tensor->data = (void *) v_cols;
    prob_tensor->data = (void *) prob_block;
    ggml_set_input_fn(v_tensor);
    ggml_set_input_fn(prob_tensor);

    struct ggml_tensor *out_tensor = ggml_mul_mat_fn(ctx, v_tensor, prob_tensor);
    struct ggml_cgraph *gf = out_tensor ? ggml_new_graph_fn(ctx) : NULL;
    if (!out_tensor || !gf) {
        ggml_free_fn(ctx);
        return 0;
    }

    ggml_build_forward_expand_fn(gf, out_tensor);
    if (ggml_graph_compute_with_ctx_fn(ctx, gf, 1) == GGML_STATUS_SUCCESS) {
        memcpy(out_block, out_tensor->data, out_bytes);
        ok = 1;
    }

    ggml_free_fn(ctx);
    return ok;
}

static CK_NOINLINE CK_OPTNONE int attention_head_full_dyn_ggml_regular_graph_out(const float *q_head,
                                                                                  const float *k_head,
                                                                                  const float *v_cols,
                                                                                  int kv_tokens,
                                                                                  int head_dim,
                                                                                  int aligned_head_dim,
                                                                                  float scale,
                                                                                  float *score_row,
                                                                                  float *prob_row,
                                                                                  float *out_head,
                                                                                  ck_ggml_vec_dot_f32_fn dot_fn,
                                                                                  ck_ggml_vec_soft_max_f32_fn softmax_fn,
                                                                                  int layer_id,
                                                                                  int head_id)
{
    if (!q_head || !k_head || !v_cols || !out_head || !dot_fn || !softmax_fn ||
        kv_tokens <= 0 || head_dim <= 0 || aligned_head_dim < head_dim) {
        return 0;
    }

    enum { CK_STRICT_OUT_BLOCK = 64 };
    float *prob_block = (float *) alloca((size_t) CK_STRICT_OUT_BLOCK * (size_t) kv_tokens * sizeof(float));
    float *out_block = (float *) alloca((size_t) CK_STRICT_OUT_BLOCK * (size_t) head_dim * sizeof(float));
    float *raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
    for (int q0 = 0; q0 < kv_tokens; q0 += CK_STRICT_OUT_BLOCK) {
        const int qn = (q0 + CK_STRICT_OUT_BLOCK <= kv_tokens) ? CK_STRICT_OUT_BLOCK : (kv_tokens - q0);
        float *block_probs = prob_block;
        float *block_out = out_block;
        int have_raw_dump = 0;
        int dump_query = -1;
        int dump_qi = -1;

        for (int qi = 0; qi < qn; ++qi) {
            const int query_id = q0 + qi;
            const float *q_vec = q_head + (size_t) query_id * (size_t) aligned_head_dim;
            float *prob_col = block_probs + (size_t) qi * (size_t) kv_tokens;

            for (int j = 0; j < kv_tokens; ++j) {
                const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
                float dot = 0.0f;
                dot_fn(head_dim, &dot, 0, q_vec, 0, k_vec, 0, 1);
                score_row[j] = dot;
            }

            if (ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
                memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
                have_raw_dump = 1;
                dump_query = query_id;
                dump_qi = qi;
            }

            memcpy(prob_row, score_row, (size_t) kv_tokens * sizeof(float));
            ck_vec_scale_f32_inplace(prob_row, kv_tokens, scale);
            const float max_score = ck_vec_max_f32_contig(prob_row, kv_tokens);
            const double sum = softmax_fn(kv_tokens, prob_col, prob_row, max_score);
            if (sum > 0.0) {
                const float inv_sum = (float) (1.0 / sum);
                ck_vec_scale_f32_inplace(prob_col, kv_tokens, inv_sum);
            } else {
                memset(prob_col, 0, (size_t) kv_tokens * sizeof(float));
            }
        }

        if (!attention_out_mul_mat_graph_block(v_cols, block_probs, kv_tokens, head_dim, qn, block_out)) {
            return 0;
        }

        for (int qi = 0; qi < qn; ++qi) {
            float *dst = out_head + (size_t) (q0 + qi) * (size_t) aligned_head_dim;
            const float *src = block_out + (size_t) qi * (size_t) head_dim;
            memcpy(dst, src, (size_t) head_dim * sizeof(float));
            for (int d = head_dim; d < aligned_head_dim; ++d) {
                dst[d] = 0.0f;
            }
        }

        if (have_raw_dump && dump_qi >= 0) {
            ck_attention_vec_dump_selected_query(raw_dump,
                                                 block_probs + (size_t) dump_qi * (size_t) kv_tokens,
                                                 block_out + (size_t) dump_qi * (size_t) head_dim,
                                                 v_cols,
                                                 kv_tokens,
                                                 head_dim,
                                                 layer_id,
                                                 head_id,
                                                 dump_query);
        }
    }

    return 1;
}

static CK_NOINLINE CK_OPTNONE void attention_query_full_dyn_ggml_regular_matmul_out(const float *q_vec,
                                                                                     const float *k_head,
                                                                                     const float *v_cols,
                                                                                     int kv_tokens,
                                                                                     int head_dim,
                                                                                     int aligned_head_dim,
                                                                                     float scale,
                                                                                     float *score_row,
                                                                                     float *prob_row,
                                                                                     float *out_vec,
                                                                                     ck_ggml_vec_dot_f32_fn dot_fn,
                                                                                     ck_ggml_vec_soft_max_f32_fn softmax_fn,
                                                                                     ck_ggml_compute_forward_mul_mat_fn mul_mat_fn,
                                                                                     int layer_id,
                                                                                     int head_id,
                                                                                     int query_id)
{
    if (kv_tokens <= 0 || !dot_fn || !softmax_fn || !mul_mat_fn || !score_row || !prob_row) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
        float dot = 0.0f;
        dot_fn(head_dim, &dot, 0, q_vec, 0, k_vec, 0, 1);
        score_row[j] = dot;
    }
    float *raw_dump = NULL;
    if (ck_attention_vec_dump_should_emit(layer_id, head_id, query_id)) {
        raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
        memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
    }

    memcpy(prob_row, score_row, (size_t) kv_tokens * sizeof(float));
    ck_vec_scale_f32_inplace(prob_row, kv_tokens, scale);
    const float max_score = ck_vec_max_f32_contig(prob_row, kv_tokens);
    const double sum = softmax_fn(kv_tokens, score_row, prob_row, max_score);
    if (sum > 0.0) {
        const float inv_sum = (float) (1.0 / sum);
        ck_vec_scale_f32_inplace(score_row, kv_tokens, inv_sum);

        const size_t prob_row_bytes = (size_t) kv_tokens * sizeof(float);
        const size_t out_row_bytes = (size_t) head_dim * sizeof(float);

        struct ggml_tensor v_tensor;
        struct ggml_tensor prob_tensor;
        struct ggml_tensor out_tensor;

        ck_ggml_init_tensor_f32(&v_tensor,
                                kv_tokens, head_dim, 1, 1,
                                sizeof(float),
                                prob_row_bytes,
                                prob_row_bytes * (size_t) head_dim,
                                prob_row_bytes * (size_t) head_dim,
                                (void *) v_cols);
        ck_ggml_init_tensor_f32(&prob_tensor,
                                kv_tokens, 1, 1, 1,
                                sizeof(float),
                                prob_row_bytes,
                                prob_row_bytes,
                                prob_row_bytes,
                                score_row);
        ck_ggml_init_tensor_f32(&out_tensor,
                                head_dim, 1, 1, 1,
                                sizeof(float),
                                out_row_bytes,
                                out_row_bytes,
                                out_row_bytes,
                                out_vec);
        out_tensor.src[0] = &v_tensor;
        out_tensor.src[1] = &prob_tensor;

        memset(out_vec, 0, (size_t) head_dim * sizeof(float));
        struct ggml_compute_params mul_params = {
            .ith = 0,
            .nth = 1,
            .wsize = 0,
            .wdata = NULL,
            .threadpool = NULL,
            .use_ref = false,
        };
        mul_mat_fn(&mul_params, &out_tensor);
    } else {
        for (int d = 0; d < head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
    }

    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
    if (raw_dump) {
        ck_attention_vec_dump_selected_query(raw_dump, score_row, out_vec, v_cols, kv_tokens, head_dim,
                                             layer_id, head_id, query_id);
    }
}

static CK_NOINLINE CK_OPTNONE void attention_query_full_ggml_compute_regular(const float *q_vec,
                                                                             const float *k_head,
                                                                             const float *v_cols,
                                                                             int kv_tokens,
                                                                             int head_dim,
                                                                             int aligned_head_dim,
                                                                             float scale,
                                                                             float *score_row,
                                                                             float *prob_row,
                                                                             float *out_vec,
                                                                             ck_ggml_vec_dot_f32_fn dot_fn,
                                                                             ck_ggml_compute_forward_mul_mat_fn mul_mat_fn,
                                                                             ck_ggml_compute_forward_soft_max_fn softmax_compute_fn)
{
    if (kv_tokens <= 0 || !dot_fn || !mul_mat_fn || !softmax_compute_fn) {
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_vec[d] = 0.0f;
        }
        return;
    }

    const size_t k_row_bytes = (size_t) aligned_head_dim * sizeof(float);
    const size_t q_row_bytes = (size_t) head_dim * sizeof(float);
    const size_t score_row_bytes = (size_t) kv_tokens * sizeof(float);
    const size_t softmax_work_elems = (size_t) kv_tokens + 16u;
    float *softmax_work = (float *) alloca(softmax_work_elems * sizeof(float));

    struct ggml_tensor k_tensor;
    struct ggml_tensor q_tensor;
    struct ggml_tensor score_tensor;
    struct ggml_tensor soft_tensor;

    ck_ggml_init_tensor_f32(&k_tensor,
                            head_dim, kv_tokens, 1, 1,
                            sizeof(float),
                            k_row_bytes,
                            k_row_bytes * (size_t) kv_tokens,
                            k_row_bytes * (size_t) kv_tokens,
                            (void *) k_head);
    ck_ggml_init_tensor_f32(&q_tensor,
                            head_dim, 1, 1, 1,
                            sizeof(float),
                            q_row_bytes,
                            q_row_bytes,
                            q_row_bytes,
                            (void *) q_vec);
    ck_ggml_init_tensor_f32(&score_tensor,
                            kv_tokens, 1, 1, 1,
                            sizeof(float),
                            score_row_bytes,
                            score_row_bytes,
                            score_row_bytes,
                            score_row);
    score_tensor.src[0] = &k_tensor;
    score_tensor.src[1] = &q_tensor;

    struct ggml_compute_params mul_params = {
        .ith = 0,
        .nth = 1,
        .wsize = 0,
        .wdata = NULL,
        .threadpool = NULL,
        .use_ref = false,
    };
    mul_mat_fn(&mul_params, &score_tensor);

    ck_ggml_init_tensor_f32(&soft_tensor,
                            kv_tokens, 1, 1, 1,
                            sizeof(float),
                            score_row_bytes,
                            score_row_bytes,
                            score_row_bytes,
                            prob_row);
    soft_tensor.src[0] = &score_tensor;
    {
        const float max_bias = 0.0f;
        memcpy((char *) soft_tensor.op_params + 0, &scale, sizeof(float));
        memcpy((char *) soft_tensor.op_params + sizeof(float), &max_bias, sizeof(float));
    }

    struct ggml_compute_params soft_params = {
        .ith = 0,
        .nth = 1,
        .wsize = softmax_work_elems * sizeof(float),
        .wdata = softmax_work,
        .threadpool = NULL,
        .use_ref = false,
    };
    softmax_compute_fn(&soft_params, &soft_tensor);

    for (int d = 0; d < head_dim; ++d) {
        const float *v_col = v_cols + (size_t) d * (size_t) kv_tokens;
        float dot = 0.0f;
        dot_fn(kv_tokens, &dot, 0, prob_row, 0, v_col, 0, 1);
        out_vec[d] = dot;
    }

    for (int d = head_dim; d < aligned_head_dim; ++d) {
        out_vec[d] = 0.0f;
    }
}
#endif

/* Strict ggml-backed full-attention oracles live in attention_oracle_ggml.c. */

#define CK_GGML_FA_TILE_Q 64
#define CK_GGML_FA_TILE_Q_LARGE 336
#define CK_GGML_FA_TILE_KV 64
#define CK_GGML_FA_TILE_Q_LARGE_MIN_TOKENS 1536

static inline void ck_vec_scale_f32_inplace(float *x, int n, float scale)
{
    for (int i = 0; i < n; ++i) {
        x[i] *= scale;
    }
}

static inline float ck_vec_max_f32_contig(const float *x, int n)
{
    float max_val = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    return max_val;
}

#if defined(__AVX512F__)
static inline void ck_attention_simd_gemm_ukernel_4x4(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m512 acc[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 4; ++r) {
            acc[i][r] = _mm512_loadu_ps(
                c + (size_t) i * (size_t) n + (size_t) r * 16u);
        }
    }

    for (int kk = 0; kk < k; ++kk) {
        __m512 bv[4];
        for (int r = 0; r < 4; ++r) {
            bv[r] = _mm512_loadu_ps(
                b + (size_t) kk * (size_t) n + (size_t) r * 16u);
        }
        for (int i = 0; i < 4; ++i) {
            const __m512 p = _mm512_set1_ps(
                a[(size_t) i * (size_t) k + (size_t) kk]);
            for (int r = 0; r < 4; ++r) {
                acc[i][r] = _mm512_fmadd_ps(bv[r], p, acc[i][r]);
            }
        }
    }

    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 4; ++r) {
            _mm512_storeu_ps(
                c + (size_t) i * (size_t) n + (size_t) r * 16u,
                acc[i][r]);
        }
    }
}

static inline void ck_attention_simd_gemm_ukernel_4x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m512 acc[4];
    for (int i = 0; i < 4; ++i) {
        acc[i] = _mm512_loadu_ps(c + (size_t) i * (size_t) n);
    }
    for (int kk = 0; kk < k; ++kk) {
        const __m512 bv = _mm512_loadu_ps(b + (size_t) kk * (size_t) n);
        for (int i = 0; i < 4; ++i) {
            const __m512 p = _mm512_set1_ps(
                a[(size_t) i * (size_t) k + (size_t) kk]);
            acc[i] = _mm512_fmadd_ps(bv, p, acc[i]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        _mm512_storeu_ps(c + (size_t) i * (size_t) n, acc[i]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_1x4(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m512 acc[4];
    for (int r = 0; r < 4; ++r) {
        acc[r] = _mm512_loadu_ps(c + (size_t) r * 16u);
    }
    for (int kk = 0; kk < k; ++kk) {
        const __m512 p = _mm512_set1_ps(a[kk]);
        for (int r = 0; r < 4; ++r) {
            const __m512 bv = _mm512_loadu_ps(
                b + (size_t) kk * (size_t) n + (size_t) r * 16u);
            acc[r] = _mm512_fmadd_ps(bv, p, acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) {
        _mm512_storeu_ps(c + (size_t) r * 16u, acc[r]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_1x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m512 acc = _mm512_loadu_ps(c);
    for (int kk = 0; kk < k; ++kk) {
        const __m512 bv = _mm512_loadu_ps(b + (size_t) kk * (size_t) n);
        const __m512 p = _mm512_set1_ps(a[kk]);
        acc = _mm512_fmadd_ps(bv, p, acc);
    }
    _mm512_storeu_ps(c, acc);
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("O3", "fp-contract=off")))
static CK_NOINLINE void ck_attention_matmul_f32_tail(float *c,
                                                    const float *a,
                                                    const float *b,
                                                    int rows, int k, int n,
                                                    int tail)
{
    /* Preserve the scalar tail's non-fused K-order, vectorizing only outputs. */
    const __mmask16 mask = (__mmask16)((1u << tail) - 1u);
    if (rows == 4) {
        /* Reuse each masked B load across independent row accumulators. */
        __m512 acc0 = _mm512_maskz_loadu_ps(mask, c);
        __m512 acc1 = _mm512_maskz_loadu_ps(mask, c + (size_t)n);
        __m512 acc2 = _mm512_maskz_loadu_ps(mask, c + (size_t)2 * n);
        __m512 acc3 = _mm512_maskz_loadu_ps(mask, c + (size_t)3 * n);
        for (int kk = 0; kk < k; ++kk) {
            const __m512 bv = _mm512_maskz_loadu_ps(mask, b + (size_t)kk * n);
            const __m512 p0 = _mm512_maskz_mul_ps(mask, _mm512_set1_ps(a[kk]), bv);
            const __m512 p1 = _mm512_maskz_mul_ps(mask, _mm512_set1_ps(a[(size_t)k + kk]), bv);
            const __m512 p2 = _mm512_maskz_mul_ps(mask, _mm512_set1_ps(a[(size_t)2 * k + kk]), bv);
            const __m512 p3 = _mm512_maskz_mul_ps(mask, _mm512_set1_ps(a[(size_t)3 * k + kk]), bv);
            acc0 = _mm512_mask_add_ps(acc0, mask, acc0, p0);
            acc1 = _mm512_mask_add_ps(acc1, mask, acc1, p1);
            acc2 = _mm512_mask_add_ps(acc2, mask, acc2, p2);
            acc3 = _mm512_mask_add_ps(acc3, mask, acc3, p3);
        }
        _mm512_mask_storeu_ps(c, mask, acc0);
        _mm512_mask_storeu_ps(c + (size_t)n, mask, acc1);
        _mm512_mask_storeu_ps(c + (size_t)2 * n, mask, acc2);
        _mm512_mask_storeu_ps(c + (size_t)3 * n, mask, acc3);
        return;
    }
    for (int i = 0; i < rows; ++i) {
        __m512 acc = _mm512_maskz_loadu_ps(mask, c + (size_t)i * n);
        for (int kk = 0; kk < k; ++kk) {
            const __m512 bv = _mm512_maskz_loadu_ps(mask, b + (size_t)kk * n);
            const __m512 av = _mm512_set1_ps(a[(size_t)i * k + kk]);
            const __m512 product = _mm512_maskz_mul_ps(mask, av, bv);
            acc = _mm512_mask_add_ps(acc, mask, acc, product);
        }
        _mm512_mask_storeu_ps(c + (size_t)i * n, mask, acc);
    }
}
#endif

static CK_NOINLINE CK_OPTNONE void ck_attention_matmul_f32_accum(float *c,
                                                                 const float *a,
                                                                 const float *b,
                                                                 int m,
                                                                 int k,
                                                                 int n)
{
    int ii = 0;
    for (; ii + 4 <= m; ii += 4) {
        int jj = 0;
        for (; jj + 64 <= n; jj += 64) {
            ck_attention_simd_gemm_ukernel_4x4(c + jj, a, b + jj, k, n);
        }
        for (; jj + 16 <= n; jj += 16) {
            ck_attention_simd_gemm_ukernel_4x1(c + jj, a, b + jj, k, n);
        }
#if defined(__GNUC__) && !defined(__clang__)
        if (jj < n) {
            ck_attention_matmul_f32_tail(c + jj, a, b + jj, 4, k, n, n - jj);
        }
#else
        for (; jj < n; ++jj) {
            for (int i = 0; i < 4; ++i) {
                float sum = c[(size_t) i * (size_t) n + (size_t) jj];
                for (int kk = 0; kk < k; ++kk) {
                    sum += a[(size_t) i * (size_t) k + (size_t) kk] *
                           b[(size_t) kk * (size_t) n + (size_t) jj];
                }
                c[(size_t) i * (size_t) n + (size_t) jj] = sum;
            }
        }
#endif
        a += (size_t) 4 * (size_t) k;
        c += (size_t) 4 * (size_t) n;
    }

    for (; ii < m; ++ii) {
        int jj = 0;
        for (; jj + 64 <= n; jj += 64) {
            ck_attention_simd_gemm_ukernel_1x4(c + jj, a, b + jj, k, n);
        }
        for (; jj + 16 <= n; jj += 16) {
            ck_attention_simd_gemm_ukernel_1x1(c + jj, a, b + jj, k, n);
        }
#if defined(__GNUC__) && !defined(__clang__)
        if (jj < n) {
            ck_attention_matmul_f32_tail(c + jj, a, b + jj, 1, k, n, n - jj);
        }
#else
        for (; jj < n; ++jj) {
            float sum = c[jj];
            for (int kk = 0; kk < k; ++kk) {
                sum += a[kk] * b[(size_t) kk * (size_t) n + (size_t) jj];
            }
            c[jj] = sum;
        }
#endif
        a += k;
        c += n;
    }
}
#elif defined(__AVX__) || defined(__AVX2__)
static inline void ck_attention_simd_gemm_ukernel_6x2(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m256 acc[6][2];
    for (int i = 0; i < 6; ++i) {
        acc[i][0] = _mm256_loadu_ps(c + (size_t) i * (size_t) n + 0);
        acc[i][1] = _mm256_loadu_ps(c + (size_t) i * (size_t) n + 8);
    }

    for (int kk = 0; kk < k; ++kk) {
        const __m256 bv0 = _mm256_loadu_ps(b + (size_t) kk * (size_t) n + 0);
        const __m256 bv1 = _mm256_loadu_ps(b + (size_t) kk * (size_t) n + 8);
        for (int i = 0; i < 6; ++i) {
            const __m256 p = _mm256_set1_ps(a[(size_t) i * (size_t) k + (size_t) kk]);
#if defined(__FMA__)
            acc[i][0] = _mm256_fmadd_ps(bv0, p, acc[i][0]);
            acc[i][1] = _mm256_fmadd_ps(bv1, p, acc[i][1]);
#else
            acc[i][0] = _mm256_add_ps(_mm256_mul_ps(bv0, p), acc[i][0]);
            acc[i][1] = _mm256_add_ps(_mm256_mul_ps(bv1, p), acc[i][1]);
#endif
        }
    }

    for (int i = 0; i < 6; ++i) {
        _mm256_storeu_ps(c + (size_t) i * (size_t) n + 0, acc[i][0]);
        _mm256_storeu_ps(c + (size_t) i * (size_t) n + 8, acc[i][1]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_6x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m256 acc[6];
    for (int i = 0; i < 6; ++i) {
        acc[i] = _mm256_loadu_ps(c + (size_t) i * (size_t) n);
    }

    for (int kk = 0; kk < k; ++kk) {
        const __m256 bv = _mm256_loadu_ps(b + (size_t) kk * (size_t) n);
        for (int i = 0; i < 6; ++i) {
            const __m256 p = _mm256_set1_ps(a[(size_t) i * (size_t) k + (size_t) kk]);
#if defined(__FMA__)
            acc[i] = _mm256_fmadd_ps(bv, p, acc[i]);
#else
            acc[i] = _mm256_add_ps(_mm256_mul_ps(bv, p), acc[i]);
#endif
        }
    }

    for (int i = 0; i < 6; ++i) {
        _mm256_storeu_ps(c + (size_t) i * (size_t) n, acc[i]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_1x2(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m256 acc0 = _mm256_loadu_ps(c + 0);
    __m256 acc1 = _mm256_loadu_ps(c + 8);
    for (int kk = 0; kk < k; ++kk) {
        const __m256 bv0 = _mm256_loadu_ps(b + (size_t) kk * (size_t) n + 0);
        const __m256 bv1 = _mm256_loadu_ps(b + (size_t) kk * (size_t) n + 8);
        const __m256 p = _mm256_set1_ps(a[kk]);
#if defined(__FMA__)
        acc0 = _mm256_fmadd_ps(bv0, p, acc0);
        acc1 = _mm256_fmadd_ps(bv1, p, acc1);
#else
        acc0 = _mm256_add_ps(_mm256_mul_ps(bv0, p), acc0);
        acc1 = _mm256_add_ps(_mm256_mul_ps(bv1, p), acc1);
#endif
    }
    _mm256_storeu_ps(c + 0, acc0);
    _mm256_storeu_ps(c + 8, acc1);
}

static inline void ck_attention_simd_gemm_ukernel_1x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m256 acc = _mm256_loadu_ps(c);
    for (int kk = 0; kk < k; ++kk) {
        const __m256 bv = _mm256_loadu_ps(b + (size_t) kk * (size_t) n);
        const __m256 p = _mm256_set1_ps(a[kk]);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(bv, p, acc);
#else
        acc = _mm256_add_ps(_mm256_mul_ps(bv, p), acc);
#endif
    }
    _mm256_storeu_ps(c, acc);
}

static CK_NOINLINE CK_OPTNONE void ck_attention_matmul_f32_accum(float *c,
                                                                 const float *a,
                                                                 const float *b,
                                                                 int m,
                                                                 int k,
                                                                 int n)
{
    int ii = 0;
    for (; ii + 6 <= m; ii += 6) {
        int jj = 0;
        for (; jj + 16 <= n; jj += 16) {
            ck_attention_simd_gemm_ukernel_6x2(c + jj, a, b + jj, k, n);
        }
        for (; jj + 8 <= n; jj += 8) {
            ck_attention_simd_gemm_ukernel_6x1(c + jj, a, b + jj, k, n);
        }
        for (; jj < n; ++jj) {
            for (int i = 0; i < 6; ++i) {
                float sum = c[(size_t) i * (size_t) n + (size_t) jj];
                for (int kk = 0; kk < k; ++kk) {
                    sum += a[(size_t) i * (size_t) k + (size_t) kk] * b[(size_t) kk * (size_t) n + (size_t) jj];
                }
                c[(size_t) i * (size_t) n + (size_t) jj] = sum;
            }
        }
        a += (size_t) 6 * (size_t) k;
        c += (size_t) 6 * (size_t) n;
    }

    for (; ii < m; ++ii) {
        int jj = 0;
        for (; jj + 16 <= n; jj += 16) {
            ck_attention_simd_gemm_ukernel_1x2(c + jj, a, b + jj, k, n);
        }
        for (; jj + 8 <= n; jj += 8) {
            ck_attention_simd_gemm_ukernel_1x1(c + jj, a, b + jj, k, n);
        }
        for (; jj < n; ++jj) {
            float sum = c[jj];
            for (int kk = 0; kk < k; ++kk) {
                sum += a[kk] * b[(size_t) kk * (size_t) n + (size_t) jj];
            }
            c[jj] = sum;
        }
        a += k;
        c += n;
    }
}
#elif defined(__SSE2__)
static inline void ck_attention_simd_gemm_ukernel_2x2(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m128 acc[2][2];
    for (int i = 0; i < 2; ++i) {
        acc[i][0] = _mm_loadu_ps(c + (size_t) i * (size_t) n + 0);
        acc[i][1] = _mm_loadu_ps(c + (size_t) i * (size_t) n + 4);
    }

    for (int kk = 0; kk < k; ++kk) {
        const __m128 bv0 = _mm_loadu_ps(b + (size_t) kk * (size_t) n + 0);
        const __m128 bv1 = _mm_loadu_ps(b + (size_t) kk * (size_t) n + 4);
        for (int i = 0; i < 2; ++i) {
            const __m128 p = _mm_set1_ps(a[(size_t) i * (size_t) k + (size_t) kk]);
#if defined(__FMA__)
            acc[i][0] = _mm_fmadd_ps(bv0, p, acc[i][0]);
            acc[i][1] = _mm_fmadd_ps(bv1, p, acc[i][1]);
#else
            acc[i][0] = _mm_add_ps(_mm_mul_ps(bv0, p), acc[i][0]);
            acc[i][1] = _mm_add_ps(_mm_mul_ps(bv1, p), acc[i][1]);
#endif
        }
    }

    for (int i = 0; i < 2; ++i) {
        _mm_storeu_ps(c + (size_t) i * (size_t) n + 0, acc[i][0]);
        _mm_storeu_ps(c + (size_t) i * (size_t) n + 4, acc[i][1]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_2x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m128 acc[2];
    for (int i = 0; i < 2; ++i) {
        acc[i] = _mm_loadu_ps(c + (size_t) i * (size_t) n);
    }

    for (int kk = 0; kk < k; ++kk) {
        const __m128 bv = _mm_loadu_ps(b + (size_t) kk * (size_t) n);
        for (int i = 0; i < 2; ++i) {
            const __m128 p = _mm_set1_ps(a[(size_t) i * (size_t) k + (size_t) kk]);
#if defined(__FMA__)
            acc[i] = _mm_fmadd_ps(bv, p, acc[i]);
#else
            acc[i] = _mm_add_ps(_mm_mul_ps(bv, p), acc[i]);
#endif
        }
    }

    for (int i = 0; i < 2; ++i) {
        _mm_storeu_ps(c + (size_t) i * (size_t) n, acc[i]);
    }
}

static inline void ck_attention_simd_gemm_ukernel_1x2(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m128 acc0 = _mm_loadu_ps(c + 0);
    __m128 acc1 = _mm_loadu_ps(c + 4);
    for (int kk = 0; kk < k; ++kk) {
        const __m128 bv0 = _mm_loadu_ps(b + (size_t) kk * (size_t) n + 0);
        const __m128 bv1 = _mm_loadu_ps(b + (size_t) kk * (size_t) n + 4);
        const __m128 p = _mm_set1_ps(a[kk]);
#if defined(__FMA__)
        acc0 = _mm_fmadd_ps(bv0, p, acc0);
        acc1 = _mm_fmadd_ps(bv1, p, acc1);
#else
        acc0 = _mm_add_ps(_mm_mul_ps(bv0, p), acc0);
        acc1 = _mm_add_ps(_mm_mul_ps(bv1, p), acc1);
#endif
    }
    _mm_storeu_ps(c + 0, acc0);
    _mm_storeu_ps(c + 4, acc1);
}

static inline void ck_attention_simd_gemm_ukernel_1x1(float *c,
                                                       const float *a,
                                                       const float *b,
                                                       int k,
                                                       int n)
{
    __m128 acc = _mm_loadu_ps(c);
    for (int kk = 0; kk < k; ++kk) {
        const __m128 bv = _mm_loadu_ps(b + (size_t) kk * (size_t) n);
        const __m128 p = _mm_set1_ps(a[kk]);
#if defined(__FMA__)
        acc = _mm_fmadd_ps(bv, p, acc);
#else
        acc = _mm_add_ps(_mm_mul_ps(bv, p), acc);
#endif
    }
    _mm_storeu_ps(c, acc);
}

static CK_NOINLINE CK_OPTNONE void ck_attention_matmul_f32_accum(float *c,
                                                                 const float *a,
                                                                 const float *b,
                                                                 int m,
                                                                 int k,
                                                                 int n)
{
    int ii = 0;
    for (; ii + 2 <= m; ii += 2) {
        int jj = 0;
        for (; jj + 8 <= n; jj += 8) {
            ck_attention_simd_gemm_ukernel_2x2(c + jj, a, b + jj, k, n);
        }
        for (; jj + 4 <= n; jj += 4) {
            ck_attention_simd_gemm_ukernel_2x1(c + jj, a, b + jj, k, n);
        }
        for (; jj < n; ++jj) {
            for (int i = 0; i < 2; ++i) {
                float sum = c[(size_t) i * (size_t) n + (size_t) jj];
                for (int kk = 0; kk < k; ++kk) {
                    sum += a[(size_t) i * (size_t) k + (size_t) kk] * b[(size_t) kk * (size_t) n + (size_t) jj];
                }
                c[(size_t) i * (size_t) n + (size_t) jj] = sum;
            }
        }
        a += (size_t) 2 * (size_t) k;
        c += (size_t) 2 * (size_t) n;
    }

    for (; ii < m; ++ii) {
        int jj = 0;
        for (; jj + 8 <= n; jj += 8) {
            ck_attention_simd_gemm_ukernel_1x2(c + jj, a, b + jj, k, n);
        }
        for (; jj + 4 <= n; jj += 4) {
            ck_attention_simd_gemm_ukernel_1x1(c + jj, a, b + jj, k, n);
        }
        for (; jj < n; ++jj) {
            float sum = c[jj];
            for (int kk = 0; kk < k; ++kk) {
                sum += a[kk] * b[(size_t) kk * (size_t) n + (size_t) jj];
            }
            c[jj] = sum;
        }
        a += k;
        c += n;
    }
}
#else
static CK_NOINLINE CK_OPTNONE void ck_attention_matmul_f32_accum(float *c,
                                                                 const float *a,
                                                                 const float *b,
                                                                 int m,
                                                                 int k,
                                                                 int n)
{
    for (int i = 0; i < m; ++i) {
        float *c_row = c + (size_t) i * (size_t) n;
        const float *a_row = a + (size_t) i * (size_t) k;
        for (int kk = 0; kk < k; ++kk) {
            const float a_ik = a_row[kk];
            const float *b_row = b + (size_t) kk * (size_t) n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}
#endif

static CK_NOINLINE CK_OPTNONE void ck_attention_full_tiled_f16kv_fp32_range(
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
    int query_tile_size,
    int ith,
    int nth)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        num_tokens <= 0 || head_dim <= 0 || aligned_head_dim < head_dim ||
        kv_stride_tokens < num_tokens || num_heads % num_kv_heads != 0 ||
        query_tile_size <= 0) {
        return;
    }

    const float scale = ck_attention_strict_scale_f32(head_dim);
    const int T = num_tokens;
    const size_t kv_head_stride = (size_t) kv_stride_tokens * (size_t) aligned_head_dim;

    float *q_tile = (float *) alloca((size_t) query_tile_size * (size_t) head_dim * sizeof(float));
    float *k_tile = (float *) alloca((size_t) head_dim * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
    float *v_tile = (float *) alloca((size_t) CK_GGML_FA_TILE_KV * (size_t) head_dim * sizeof(float));
    float *kq = (float *) alloca((size_t) query_tile_size * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
    float *vkq = (float *) alloca((size_t) query_tile_size * (size_t) head_dim * sizeof(float));
    float *sum_row = (float *) alloca((size_t) query_tile_size * sizeof(float));
    float *max_row = (float *) alloca((size_t) query_tile_size * sizeof(float));

    const int total_rows = num_heads * T;
    const int rows_per_worker = (total_rows + nth - 1) / nth;
    int ir = rows_per_worker * ith;
    const int ir1 = (ir + rows_per_worker) < total_rows
        ? (ir + rows_per_worker)
        : total_rows;

    while (ir < ir1) {
        const int h = ir / T;
        const int iq = ir - h * T;
        int tile_rows = ir1 - ir;
        if (tile_rows > query_tile_size) tile_rows = query_tile_size;
        if (tile_rows > T - iq) tile_rows = T - iq;
        const int kv_head = (int) ((long long) h * (long long) num_kv_heads / (long long) num_heads);
        const float *k_head = k + (size_t) kv_head * kv_head_stride;
        const float *v_head = v + (size_t) kv_head * kv_head_stride;

        for (int tq = 0; tq < query_tile_size; ++tq) {
            sum_row[tq] = 0.0f;
            max_row[tq] = -INFINITY;
        }

        memset(vkq, 0, (size_t) query_tile_size * (size_t) head_dim * sizeof(float));
        memset(q_tile, 0, (size_t) query_tile_size * (size_t) head_dim * sizeof(float));
        memset(k_tile, 0, (size_t) head_dim * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
        memset(v_tile, 0, (size_t) CK_GGML_FA_TILE_KV * (size_t) head_dim * sizeof(float));

        for (int tq = 0; tq < tile_rows; ++tq) {
            const float *q_vec = q + qkv_index(h, iq + tq, 0, T, aligned_head_dim);
            memcpy(q_tile + (size_t) tq * (size_t) head_dim, q_vec, (size_t) head_dim * sizeof(float));
        }

        for (int ik = 0; ik < T; ik += CK_GGML_FA_TILE_KV) {
                const int kv_tile = (T - ik) < CK_GGML_FA_TILE_KV ? (T - ik) : CK_GGML_FA_TILE_KV;
                memset(kq, 0, (size_t) query_tile_size * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));

                for (int tk = 0; tk < kv_tile; ++tk) {
                    const float *k_vec = k_head + (size_t) (ik + tk) * (size_t) aligned_head_dim;
                    const float *v_vec = v_head + (size_t) (ik + tk) * (size_t) aligned_head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        k_tile[(size_t) d * (size_t) CK_GGML_FA_TILE_KV + (size_t) tk] =
                            ck_round_fp16_scalar(k_vec[d]);
                        v_tile[(size_t) tk * (size_t) head_dim + (size_t) d] =
                            ck_round_fp16_scalar(v_vec[d]);
                    }
                }

                ck_attention_matmul_f32_accum(kq,
                                              q_tile,
                                              k_tile,
                                              query_tile_size,
                                              head_dim,
                                              CK_GGML_FA_TILE_KV);
                ck_vec_scale_f32_inplace(kq,
                                         query_tile_size * CK_GGML_FA_TILE_KV,
                                         scale);

                if (kv_tile < CK_GGML_FA_TILE_KV) {
                    for (int tq = 0; tq < query_tile_size; ++tq) {
                        float *kq_row = kq + (size_t) tq * (size_t) CK_GGML_FA_TILE_KV;
                        for (int tk = kv_tile; tk < CK_GGML_FA_TILE_KV; ++tk) {
                            kq_row[tk] = -INFINITY;
                        }
                    }
                }

                for (int tq = 0; tq < tile_rows; ++tq) {
                    float *kq_row = kq + (size_t) tq * (size_t) CK_GGML_FA_TILE_KV;
                    const float tile_max = ck_vec_max_f32_contig(kq_row, CK_GGML_FA_TILE_KV);
                    if (tile_max == -INFINITY) {
                        memset(kq_row, 0, (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
                        continue;
                    }

                    const float old_max = max_row[tq];
                    const float new_max = old_max > tile_max ? old_max : tile_max;
                    if (new_max > old_max) {
                        const float ms = ck_attention_reference_expf(old_max - new_max);
                        ck_vec_scale_f32_inplace(vkq + (size_t) tq * (size_t) head_dim,
                                                 head_dim,
                                                 ms);
                        sum_row[tq] *= ms;
                    }
                    max_row[tq] = new_max;
                    sum_row[tq] = (float) (
                        (double) sum_row[tq] +
                        ck_ggml_vec_soft_max_row(
                            CK_GGML_FA_TILE_KV, kq_row, kq_row, new_max));
                }

                ck_attention_matmul_f32_accum(vkq,
                                              kq,
                                              v_tile,
                                              query_tile_size,
                                              CK_GGML_FA_TILE_KV,
                                              head_dim);
            }

        for (int tq = 0; tq < tile_rows; ++tq) {
            float *out_vec = output + qkv_index(h, iq + tq, 0, T, aligned_head_dim);
            const float inv_sum = sum_row[tq] == 0.0f ? 0.0f : (1.0f / sum_row[tq]);
            for (int d = 0; d < head_dim; ++d) {
                out_vec[d] = vkq[(size_t) tq * (size_t) head_dim + (size_t) d] * inv_sum;
            }
            for (int d = head_dim; d < aligned_head_dim; ++d) {
                out_vec[d] = 0.0f;
            }
        }
        ir += tile_rows;
    }
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *output;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int kv_stride_tokens;
    int query_tile_size;
} ck_attention_full_tiled_f16kv_fp32_args_t;

static void ck_attention_full_tiled_f16kv_fp32_work(int ith, int nth, void *opaque)
{
    ck_attention_full_tiled_f16kv_fp32_args_t *args =
        (ck_attention_full_tiled_f16kv_fp32_args_t *) opaque;
    ck_attention_full_tiled_f16kv_fp32_range(
        args->q, args->k, args->v, args->output,
        args->num_heads, args->num_kv_heads, args->num_tokens,
        args->head_dim, args->aligned_head_dim, args->kv_stride_tokens,
        args->query_tile_size,
        ith, nth);
}

static void ck_attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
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
    int query_tile_size)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        num_tokens <= 0 || head_dim <= 0 || aligned_head_dim < head_dim ||
        kv_stride_tokens < num_tokens || num_heads % num_kv_heads != 0) {
        return;
    }

    ck_attention_full_tiled_f16kv_fp32_args_t args = {
        .q = q,
        .k = k,
        .v = v,
        .output = output,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
        .head_dim = head_dim,
        .aligned_head_dim = aligned_head_dim,
        .kv_stride_tokens = kv_stride_tokens,
        .query_tile_size = query_tile_size,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    const int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (pool && active > 1) {
        ck_threadpool_dispatch_n(pool, active, ck_attention_full_tiled_f16kv_fp32_work, &args);
    } else {
        ck_attention_full_tiled_f16kv_fp32_work(0, 1, &args);
    }
}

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
    int kv_stride_tokens)
{
    const int query_tile_size = num_tokens >= CK_GGML_FA_TILE_Q_LARGE_MIN_TOKENS
        ? CK_GGML_FA_TILE_Q_LARGE
        : CK_GGML_FA_TILE_Q;
    ck_attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
        q, k, v, output, num_heads, num_kv_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, query_tile_size);
}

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
    int kv_stride_tokens)
{
    ck_attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
        q, k, v, output, num_heads, num_kv_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, CK_GGML_FA_TILE_Q);
}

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
    int kv_stride_tokens)
{
    ck_attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
        q, k, v, output, num_heads, num_kv_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, CK_GGML_FA_TILE_Q_LARGE);
}

int attention_forward_query_key_head_major_tiled_f16kv_fp32(
    const float *query,
    const float *key,
    const float *value,
    float *output,
    int num_heads,
    int query_tokens,
    int key_tokens,
    int head_dim,
    float scale)
{
    if (!query || !key || !value || !output || num_heads <= 0 ||
        query_tokens <= 0 || key_tokens != query_tokens || head_dim <= 0) {
        return -1;
    }

    const float contract_scale = ck_attention_strict_scale_f32(head_dim);
    if (scale != contract_scale) {
        return -1;
    }

    const int query_tile_size = query_tokens >= CK_GGML_FA_TILE_Q_LARGE_MIN_TOKENS
        ? CK_GGML_FA_TILE_Q_LARGE
        : CK_GGML_FA_TILE_Q;
    ck_attention_forward_full_head_major_gqa_tiled_f16kv_fp32_strided(
        query, key, value, output,
        num_heads, num_heads, query_tokens,
        head_dim, head_dim, key_tokens, query_tile_size);
    return 0;
}

/**
 * Flash attention forward for GQA (prefill, no score materialization)
 * @test test_flash_attention.py::TestFlashAttention::test_flash_forward
 * @test test_flash_attention.py::TestFlashAttention::test_flash_vs_score_matrix
 * @test test_flash_attention.py::TestFlashAttention::test_flash_gqa
 * @test test_attention.py::TestAttentionForward::test_flash_forward
 *
 * Online softmax with streaming KV. O(N) memory instead of O(N^2).
 * For prefill: all tokens attend to previous tokens.
 *
 * After changes: make test && make llamacpp-parity-full
 */

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *output;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int kv_stride_tokens;
    int causal;
    int output_token_major;
    float scale;
} ck_attention_parallel_args_t;

static inline void ck_attention_flash_query_auto(const float *q_vec,
                                                 const float *k_head,
                                                 const float *v_head,
                                                 int kv_tokens,
                                                 int head_dim,
                                                 int aligned_head_dim,
                                                 float scale,
                                                 float *out_vec)
{
#if defined(__AVX512F__)
    attention_flash_query_causal_avx512(q_vec, k_head, v_head,
                                        kv_tokens, head_dim, aligned_head_dim,
                                        scale, out_vec);
#elif defined(__AVX2__)
    attention_flash_query_causal_avx2(q_vec, k_head, v_head,
                                      kv_tokens, head_dim, aligned_head_dim,
                                      scale, out_vec);
#elif defined(__AVX__)
    attention_flash_query_causal_avx(q_vec, k_head, v_head,
                                     kv_tokens, head_dim, aligned_head_dim,
                                     scale, out_vec);
#else
    attention_flash_query_causal(q_vec, k_head, v_head,
                                 kv_tokens, head_dim, aligned_head_dim,
                                 scale, out_vec);
#endif
}


#if defined(__AVX512F__)
static int ck_attention_qblock4_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = ck_env_truthy_or_qwen3vl_ocr_profile("CK_ATTENTION_QBLOCK4");
    }
    return cached;
}

static int ck_attention_qblock8_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = ck_env_truthy_or_qwen3vl_ocr_profile("CK_ATTENTION_QBLOCK8");
    }
    return cached;
}

static int ck_attention_qblock_fast_exp_enabled(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = ck_env_truthy_or_qwen3vl_ocr_profile("CK_ATTENTION_QBLOCK_FAST_EXP");
    }
    return cached;
}

static inline float ck_attention_qblock_fast_expf(float x)
{
    if (x > 88.0f) x = 88.0f;
    else if (x < -88.0f) x = -88.0f;

    const float log2e = 1.4426950408889634f;
    const float z = x * log2e;
    const float zf = nearbyintf(z);
    const float f = z - zf;

    const float c0 = 1.0f;
    const float c1 = 0.6931471805599453f;
    const float c2 = 0.2402265069591007f;
    const float c3 = 0.05550410866482158f;
    const float c4 = 0.009618129107628478f;

    float poly = ((c4 * f + c3) * f + c2) * f + c1;
    poly = poly * f + c0;

    union { uint32_t i; float f; } u;
    u.i = (uint32_t)((int32_t)zf + 127) << 23;
    return poly * u.f;
}

static inline float ck_attention_qblock_expf(float x)
{
    return ck_attention_qblock_fast_exp_enabled() ? ck_attention_qblock_fast_expf(x) : expf(x);
}

static inline float ck_attention_dot72_avx512(const float *q_vec, const float *k_vec)
{
    __m512 acc = _mm512_setzero_ps();
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(q_vec + 0),  _mm512_loadu_ps(k_vec + 0),  acc);
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(q_vec + 16), _mm512_loadu_ps(k_vec + 16), acc);
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(q_vec + 32), _mm512_loadu_ps(k_vec + 32), acc);
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(q_vec + 48), _mm512_loadu_ps(k_vec + 48), acc);
    float dot = _mm512_reduce_add_ps(acc);
    for (int d = 64; d < 72; ++d) {
        dot += q_vec[d] * k_vec[d];
    }
    return dot;
}

static void attention_flash_query4_full_avx512(const float *q_head,
                                                const float *k_head,
                                                const float *v_head,
                                                int q0,
                                                int q_count,
                                                int kv_tokens,
                                                int aligned_head_dim,
                                                float scale,
                                                float *out_head)
{
    float m[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float ssum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float out[4][72];
    for (int r = 0; r < q_count; ++r) {
        for (int d = 0; d < 72; ++d) out[r][d] = 0.0f;
    }

    const float *qv[4] = { NULL, NULL, NULL, NULL };
    for (int r = 0; r < q_count; ++r) {
        qv[r] = q_head + (size_t)(q0 + r) * (size_t)aligned_head_dim;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
        float score[4];
        float scale_old[4];
        float scale_v[4];

        for (int r = 0; r < q_count; ++r) {
            score[r] = ck_attention_dot72_avx512(qv[r], k_vec) * scale;
            if (score[r] > m[r]) {
                scale_old[r] = (m[r] == -INFINITY) ? 0.0f : ck_attention_qblock_expf(m[r] - score[r]);
                scale_v[r] = 1.0f;
                ssum[r] *= scale_old[r];
                ssum[r] += 1.0f;
                m[r] = score[r];
            } else {
                scale_old[r] = 1.0f;
                scale_v[r] = ck_attention_qblock_expf(score[r] - m[r]);
                ssum[r] += scale_v[r];
            }
        }

        for (int d = 0; d < 72; d += 16) {
            const int width = (d + 16 <= 72) ? 16 : (72 - d);
            if (width == 16) {
                const __m512 vv = _mm512_loadu_ps(v_vec + d);
                for (int r = 0; r < q_count; ++r) {
                    __m512 ov = _mm512_loadu_ps(out[r] + d);
                    ov = _mm512_fmadd_ps(ov, _mm512_set1_ps(scale_old[r]), _mm512_mul_ps(_mm512_set1_ps(scale_v[r]), vv));
                    _mm512_storeu_ps(out[r] + d, ov);
                }
            } else {
                for (int r = 0; r < q_count; ++r) {
                    for (int t = 0; t < width; ++t) {
                        out[r][d + t] = out[r][d + t] * scale_old[r] + scale_v[r] * v_vec[d + t];
                    }
                }
            }
        }
    }

    for (int r = 0; r < q_count; ++r) {
        float *dst = out_head + (size_t)(q0 + r) * (size_t)aligned_head_dim;
        const float inv = ssum[r] == 0.0f ? 0.0f : (1.0f / ssum[r]);
        const __m512 invv = _mm512_set1_ps(inv);
        for (int d = 0; d + 16 <= 72; d += 16) {
            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(out[r] + d), invv));
        }
        for (int d = 64; d < 72; ++d) dst[d] = out[r][d] * inv;
        for (int d = 72; d < aligned_head_dim; ++d) dst[d] = 0.0f;
    }
}
static void attention_flash_query8_full_avx512(const float *q_head,
                                                const float *k_head,
                                                const float *v_head,
                                                int q0,
                                                int q_count,
                                                int kv_tokens,
                                                int aligned_head_dim,
                                                float scale,
                                                float *out_head)
{
    float m[8] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float ssum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    float out[8][72];
    for (int r = 0; r < q_count; ++r) {
        for (int d = 0; d < 72; ++d) out[r][d] = 0.0f;
    }

    const float *qv[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    for (int r = 0; r < q_count; ++r) {
        qv[r] = q_head + (size_t)(q0 + r) * (size_t)aligned_head_dim;
    }

    for (int j = 0; j < kv_tokens; ++j) {
        const float *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
        const float *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
        float score[8];
        float scale_old[8];
        float scale_v[8];

        for (int r = 0; r < q_count; ++r) {
            score[r] = ck_attention_dot72_avx512(qv[r], k_vec) * scale;
            if (score[r] > m[r]) {
                scale_old[r] = (m[r] == -INFINITY) ? 0.0f : ck_attention_qblock_expf(m[r] - score[r]);
                scale_v[r] = 1.0f;
                ssum[r] *= scale_old[r];
                ssum[r] += 1.0f;
                m[r] = score[r];
            } else {
                scale_old[r] = 1.0f;
                scale_v[r] = ck_attention_qblock_expf(score[r] - m[r]);
                ssum[r] += scale_v[r];
            }
        }

        for (int d = 0; d < 72; d += 16) {
            const int width = (d + 16 <= 72) ? 16 : (72 - d);
            if (width == 16) {
                const __m512 vv = _mm512_loadu_ps(v_vec + d);
                for (int r = 0; r < q_count; ++r) {
                    __m512 ov = _mm512_loadu_ps(out[r] + d);
                    ov = _mm512_fmadd_ps(ov, _mm512_set1_ps(scale_old[r]), _mm512_mul_ps(_mm512_set1_ps(scale_v[r]), vv));
                    _mm512_storeu_ps(out[r] + d, ov);
                }
            } else {
                for (int r = 0; r < q_count; ++r) {
                    for (int t = 0; t < width; ++t) {
                        out[r][d + t] = out[r][d + t] * scale_old[r] + scale_v[r] * v_vec[d + t];
                    }
                }
            }
        }
    }

    for (int r = 0; r < q_count; ++r) {
        float *dst = out_head + (size_t)(q0 + r) * (size_t)aligned_head_dim;
        const float inv = ssum[r] == 0.0f ? 0.0f : (1.0f / ssum[r]);
        const __m512 invv = _mm512_set1_ps(inv);
        for (int d = 0; d + 16 <= 72; d += 16) {
            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(out[r] + d), invv));
        }
        for (int d = 64; d < 72; ++d) dst[d] = out[r][d] * inv;
        for (int d = 72; d < aligned_head_dim; ++d) dst[d] = 0.0f;
    }
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *output;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int aligned_head_dim;
    int kv_stride_tokens;
    float scale;
} ck_attention_qblock4_args_t;

static void ck_attention_full_qblock4_work(int ith, int nth, void *opaque)
{
    ck_attention_qblock4_args_t *args = (ck_attention_qblock4_args_t *) opaque;
    const int T = args->num_tokens;
    const int q_blocks = (T + 3) / 4;
    const int total = args->num_heads * q_blocks;
    const size_t head_stride = (size_t)T * (size_t)args->aligned_head_dim;
    const size_t kv_head_stride = (size_t)args->kv_stride_tokens * (size_t)args->aligned_head_dim;

    for (int idx = ith; idx < total; idx += nth) {
        const int h = idx / q_blocks;
        const int qb = idx - h * q_blocks;
        const int q0 = qb * 4;
        const int q_count = (q0 + 4 <= T) ? 4 : (T - q0);
        const int kv_head = (int)((long long)h * (long long)args->num_kv_heads / (long long)args->num_heads);
        const float *q_head = args->q + (size_t)h * head_stride;
        const float *k_head = args->k + (size_t)kv_head * kv_head_stride;
        const float *v_head = args->v + (size_t)kv_head * kv_head_stride;
        float *out_head = args->output + (size_t)h * head_stride;
        attention_flash_query4_full_avx512(q_head, k_head, v_head,
                                           q0, q_count, T,
                                           args->aligned_head_dim,
                                           args->scale,
                                           out_head);
    }
}

static void ck_attention_full_qblock8_work(int ith, int nth, void *opaque)
{
    ck_attention_qblock4_args_t *args = (ck_attention_qblock4_args_t *) opaque;
    const int T = args->num_tokens;
    const int q_blocks = (T + 7) / 8;
    const int total = args->num_heads * q_blocks;
    const size_t head_stride = (size_t)T * (size_t)args->aligned_head_dim;
    const size_t kv_head_stride = (size_t)args->kv_stride_tokens * (size_t)args->aligned_head_dim;

    for (int idx = ith; idx < total; idx += nth) {
        const int h = idx / q_blocks;
        const int qb = idx - h * q_blocks;
        const int q0 = qb * 8;
        const int q_count = (q0 + 8 <= T) ? 8 : (T - q0);
        const int kv_head = (int)((long long)h * (long long)args->num_kv_heads / (long long)args->num_heads);
        const float *q_head = args->q + (size_t)h * head_stride;
        const float *k_head = args->k + (size_t)kv_head * kv_head_stride;
        const float *v_head = args->v + (size_t)kv_head * kv_head_stride;
        float *out_head = args->output + (size_t)h * head_stride;
        attention_flash_query8_full_avx512(q_head, k_head, v_head,
                                           q0, q_count, T,
                                           args->aligned_head_dim,
                                           args->scale,
                                           out_head);
    }
}

#endif

static void ck_attention_full_grid_work(int ith, int nth, void *opaque)
{
    ck_attention_parallel_args_t *args = (ck_attention_parallel_args_t *) opaque;
    const int T = args->num_tokens;
    const int total = args->num_heads * T;
    const size_t kv_head_stride = (size_t) args->kv_stride_tokens * (size_t) args->aligned_head_dim;

    for (int idx = ith; idx < total; idx += nth) {
        const int h = idx / T;
        const int i = idx - h * T;
        const int kv_head = (int) ((long long) h * (long long) args->num_kv_heads / (long long) args->num_heads);
        const float *k_head = args->k + (size_t) kv_head * kv_head_stride;
        const float *v_head = args->v + (size_t) kv_head * kv_head_stride;
        const float *q_vec = args->q + qkv_index(h, i, 0, T, args->aligned_head_dim);
        float *out_vec = args->output + attention_output_index(
            h, i, args->num_heads, T, args->aligned_head_dim,
            args->output_token_major);
        const int kv_tokens = args->causal ? (i + 1) : T;
        ck_attention_flash_query_auto(q_vec, k_head, v_head,
                                      kv_tokens,
                                      args->head_dim,
                                      args->aligned_head_dim,
                                      args->scale,
                                      out_vec);
    }
}

static int ck_attention_threadpool_disabled(void)
{
    const char *disable = getenv("CK_DISABLE_ATTENTION_THREADPOOL");
    return disable && disable[0] && strcmp(disable, "0") != 0;
}

static int ck_attention_parallel_enabled(int total_queries, int num_tokens, int head_dim)
{
    if (ck_attention_threadpool_disabled()) return 0;
    /*
     * A 128-token GQA prefill can fall below the old 2048-query threshold
     * even though its causal dot products contain ample independent work.
     * Keep smaller prompts serial, but allow the shared pool once at least
     * eight 128-query worker grains are available.
     */
    if (total_queries < 1024 || num_tokens < 128 || head_dim <= 0) return 0;
    return 1;
}

static int ck_attention_thread_cap(const ck_threadpool_t *pool)
{
    const int nth = pool ? ck_threadpool_n_threads(pool) : 1;
    if (nth <= 1) return 1;
    const char *cap_env = getenv("CK_ATTENTION_THREAD_CAP");
    const int cap = cap_env && cap_env[0] ? atoi(cap_env) : 24;
    return cap < 1 ? 1 : (cap < nth ? cap : nth);
}

static int ck_attention_pick_active_threads(const ck_threadpool_t *pool, int total_queries, int num_tokens)
{
    const int cap = ck_attention_thread_cap(pool);
    if (cap <= 1) return 1;
    int active = (total_queries + 127) / 128;
    if (num_tokens >= 1024 && active < 8) active = 8;
    if (active > cap) active = cap;
    return active < 1 ? 1 : active;
}

static int ck_attention_strict_unfused_f16_enabled(void)
{
    const char *value = getenv("CK_STRICT_ATTN_F16_UNFUSED");
    return !value || !value[0] || strcmp(value, "0") != 0;
}

static int attention_forward_head_major_gqa_unfused_f16_strict(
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
    int causal,
    int output_token_major,
    float scale,
    int debug_layer_id)
{
    const int T = num_tokens;
    const size_t kv_head_stride = (size_t) kv_stride_tokens * (size_t) aligned_head_dim;
    const size_t kv_half_count = (size_t) T * (size_t) aligned_head_dim;
    uint16_t *k_half = (uint16_t *) malloc(kv_half_count * sizeof(uint16_t));
    uint16_t *v_half = (uint16_t *) malloc(kv_half_count * sizeof(uint16_t));
    if (!k_half || !v_half) {
        free(k_half);
        free(v_half);
        return 0;
    }
    uint16_t *q_half = (uint16_t *) alloca((size_t) aligned_head_dim * sizeof(uint16_t));
    uint16_t *prob_half = (uint16_t *) alloca((size_t) T * sizeof(uint16_t));
    uint16_t *v_col_half = (uint16_t *) alloca((size_t) T * sizeof(uint16_t));
    float *raw_scores = (float *) alloca((size_t) T * sizeof(float));
    float *logits = (float *) alloca((size_t) T * sizeof(float));
    int cached_kv_head = -1;

    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int) ((long long) h * (long long) num_kv_heads /
                                   (long long) num_heads);
        const float *k_head = k + (size_t) kv_head * kv_head_stride;
        const float *v_head = v + (size_t) kv_head * kv_head_stride;
        if (kv_head != cached_kv_head) {
            for (size_t idx = 0; idx < kv_half_count; ++idx) {
                k_half[idx] = CK_FP32_TO_FP16(k_head[idx]);
                v_half[idx] = CK_FP32_TO_FP16(v_head[idx]);
            }
            cached_kv_head = kv_head;
        }

        for (int i = 0; i < T; ++i) {
            const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
            float *out_vec = output + attention_output_index(
                h, i, num_heads, T, aligned_head_dim, output_token_major);
            const int kv_tokens = causal ? i + 1 : T;
            for (int d = 0; d < aligned_head_dim; ++d) {
                q_half[d] = CK_FP32_TO_FP16(q_vec[d]);
            }
            for (int j = 0; j < kv_tokens; ++j) {
                raw_scores[j] = ck_attention_dot_f16_unfused_llama(
                    q_half,
                    k_half + (size_t) j * (size_t) aligned_head_dim,
                    head_dim);
                logits[j] = raw_scores[j] * scale;
            }

            const float max_score = ck_vec_max_f32_contig(logits, kv_tokens);
            const double sum = ck_ggml_vec_soft_max_row(kv_tokens, logits, logits, max_score);
            const float inv_sum = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
            for (int j = 0; j < kv_tokens; ++j) {
                logits[j] *= inv_sum;
                prob_half[j] = CK_FP32_TO_FP16(logits[j]);
            }
            for (int d = 0; d < head_dim; ++d) {
                for (int j = 0; j < kv_tokens; ++j) {
                    v_col_half[j] = v_half[(size_t) j * (size_t) aligned_head_dim + (size_t) d];
                }
                out_vec[d] = ck_attention_dot_f16_unfused_llama(prob_half, v_col_half, kv_tokens);
            }
            for (int d = head_dim; d < aligned_head_dim; ++d) {
                out_vec[d] = 0.0f;
            }
            ck_attention_vec_dump_selected_query(raw_scores, logits, out_vec, NULL,
                                                 kv_tokens, head_dim,
                                                 debug_layer_id, h, i);
        }
    }
    free(k_half);
    free(v_half);
    return 1;
}

static void attention_forward_head_major_gqa_flash_impl(const float *q,
                                                        const float *k,
                                                        const float *v,
                                                        float *output,
                                                        int num_heads,
                                                        int num_kv_heads,
                                                        int num_tokens,
                                                        int head_dim,
                                                        int aligned_head_dim,
                                                        int kv_stride_tokens,
                                                        int causal,
                                                        int round_full_kv_fp16,
                                                        int output_token_major,
                                                        float scale)
{
    if (!q || !k || !v || !output) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0 ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }
    if (kv_stride_tokens < num_tokens) {
        return;
    }

    const int T = num_tokens;
    const size_t kv_head_stride = (size_t)kv_stride_tokens * (size_t)aligned_head_dim;

    /*
     * Full GGML-style attention consumes FP32 Q with K/V rounded through
     * FP16.  Materialize that semantic input once so serial, threaded, and
     * ISA-specific implementations all see the same values.  Causal callers
     * retain their existing FP32 K/V contract.
     */
    float *rounded_kv = NULL;
    const float *compute_k = k;
    const float *compute_v = v;
    if (!causal && round_full_kv_fp16) {
        if ((size_t) kv_stride_tokens > SIZE_MAX / (size_t) num_kv_heads) {
            return;
        }
        const size_t rows = (size_t) num_kv_heads * (size_t) kv_stride_tokens;
        if ((size_t) aligned_head_dim > SIZE_MAX / rows) {
            return;
        }
        const size_t elements = rows * (size_t) aligned_head_dim;
        if (elements > SIZE_MAX / (2 * sizeof(float))) {
            return;
        }
        rounded_kv = (float *) malloc(2 * elements * sizeof(float));
        if (!rounded_kv) {
            return;
        }
        compute_k = rounded_kv;
        compute_v = rounded_kv + elements;
        ck_round_fp16_buffer(k, rounded_kv, elements);
        ck_round_fp16_buffer(v, rounded_kv + elements, elements);
    }

    if (ck_strict_parity_enabled()) {
        /* Unit-scale callers must retain their explicit score semantics. */
        const float strict_scale = scale == 1.0f ? scale : ck_attention_strict_scale_f32(head_dim);
        const int debug_layer_id = ck_attention_vec_dump_enabled()
            ? ck_attention_vec_dump_next_layer_id()
            : -1;
        if (causal && ck_attention_strict_unfused_f16_enabled()) {
            if (attention_forward_head_major_gqa_unfused_f16_strict(
                    q, k, v, output,
                    num_heads, num_kv_heads, num_tokens,
                    head_dim, aligned_head_dim, kv_stride_tokens,
                    causal, output_token_major, strict_scale, debug_layer_id)) {
                return;
            }
        }
#if CK_ENABLE_LLAMA_CPP_PARITY
        if (!causal && !output_token_major &&
            ck_attention_full_ggml_graph_oracle_multihead(q,
                                                          compute_k,
                                                          compute_v,
                                                          output,
                                                          num_heads,
                                                          num_kv_heads,
                                                          num_tokens,
                                                          head_dim,
                                                          aligned_head_dim,
                                                          kv_stride_tokens,
                                                          strict_scale)) {
            goto release_rounded_kv;
        }
#endif
        float *score_row = (float *) alloca((size_t) T * sizeof(float));
        float *logit_row = (float *) alloca((size_t) T * sizeof(float));
        float *v_cols = (float *) alloca((size_t) head_dim * (size_t) T * sizeof(float));
        for (int h = 0; h < num_heads; ++h) {
            int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
            const float *k_head = compute_k + (size_t)kv_head * kv_head_stride;
            const float *v_head = compute_v + (size_t)kv_head * kv_head_stride;

            for (int d = 0; d < head_dim; ++d) {
                float *dst_col = v_cols + (size_t) d * (size_t) T;
                for (int j = 0; j < T; ++j) {
                    dst_col[j] = v_head[(size_t) j * (size_t) aligned_head_dim + (size_t) d];
                }
            }

            for (int i = 0; i < T; ++i) {
                const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
                float *out_vec = output + attention_output_index(
                    h, i, num_heads, T, aligned_head_dim, output_token_major);
                const int kv_tokens = causal ? (i + 1) : T;
                if (kv_tokens <= 0) {
                    for (int d = 0; d < aligned_head_dim; ++d) {
                        out_vec[d] = 0.0f;
                    }
                    continue;
                }
                for (int j = 0; j < kv_tokens; ++j) {
                    const float *k_vec = k_head + (size_t) j * (size_t) aligned_head_dim;
                    score_row[j] = ck_ggml_vec_dot_f32_contig(q_vec, k_vec, head_dim);
                }
                float *raw_dump = NULL;
                if (ck_attention_vec_dump_should_emit(debug_layer_id, h, i)) {
                    raw_dump = (float *) alloca((size_t) kv_tokens * sizeof(float));
                    memcpy(raw_dump, score_row, (size_t) kv_tokens * sizeof(float));
                }
                memcpy(logit_row, score_row, (size_t) kv_tokens * sizeof(float));
                ck_vec_scale_f32_inplace(logit_row, kv_tokens, strict_scale);
                const float max_score = ck_vec_max_f32_contig(logit_row, kv_tokens);
                const double sum = ck_ggml_vec_soft_max_row(kv_tokens, score_row, logit_row, max_score);
                if (sum > 0.0) {
                    const float inv_sum = (float) (1.0 / sum);
                    ck_vec_scale_f32_inplace(score_row, kv_tokens, inv_sum);
                    for (int d = 0; d < head_dim; ++d) {
                        const float *v_col = v_cols + (size_t) d * (size_t) T;
                        out_vec[d] = ck_ggml_vec_dot_f32_contig(score_row, v_col, kv_tokens);
                    }
                } else {
                    for (int d = 0; d < head_dim; ++d) {
                        out_vec[d] = 0.0f;
                    }
                }
                for (int d = head_dim; d < aligned_head_dim; ++d) {
                    out_vec[d] = 0.0f;
                }
                if (raw_dump) {
                    ck_attention_vec_dump_selected_query(raw_dump, score_row, out_vec, v_cols,
                                                         kv_tokens, head_dim,
                                                         debug_layer_id, h, i);
                }
            }
        }
        goto release_rounded_kv;
    }

    // Select SIMD implementation based on compile-time CPU features
#if defined(__AVX512F__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx512
#elif defined(__AVX2__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx2
#elif defined(__AVX__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx
#else
    #define FLASH_QUERY_IMPL attention_flash_query_causal
#endif

    const int total_queries = num_heads * T;
#if defined(__AVX512F__)
    if (!causal && !output_token_major && head_dim == 72 && aligned_head_dim >= 72 && ck_attention_qblock8_enabled()) {
        ck_threadpool_t *pool = ck_threadpool_global();
        const int q_blocks = (T + 7) / 8;
        const int total_blocks = num_heads * q_blocks;
        int active = ck_attention_pick_active_threads(pool, total_blocks, T);
        if (pool && active > 1) {
            ck_attention_qblock4_args_t args = {
                .q = q,
                .k = compute_k,
                .v = compute_v,
                .output = output,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .num_tokens = num_tokens,
                .aligned_head_dim = aligned_head_dim,
                .kv_stride_tokens = kv_stride_tokens,
                .scale = scale,
            };
            ck_threadpool_dispatch_n(pool, active, ck_attention_full_qblock8_work, &args);
            goto release_rounded_kv;
        }
    }

    if (!causal && !output_token_major && head_dim == 72 && aligned_head_dim >= 72 && ck_attention_qblock4_enabled()) {
        ck_threadpool_t *pool = ck_threadpool_global();
        const int q_blocks = (T + 3) / 4;
        const int total_blocks = num_heads * q_blocks;
        int active = ck_attention_pick_active_threads(pool, total_blocks, T);
        if (pool && active > 1) {
            ck_attention_qblock4_args_t args = {
                .q = q,
                .k = compute_k,
                .v = compute_v,
                .output = output,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .num_tokens = num_tokens,
                .aligned_head_dim = aligned_head_dim,
                .kv_stride_tokens = kv_stride_tokens,
                .scale = scale,
            };
            ck_threadpool_dispatch_n(pool, active, ck_attention_full_qblock4_work, &args);
            goto release_rounded_kv;
        }
    }
#endif
    if (ck_attention_parallel_enabled(total_queries, T, head_dim)) {
        ck_threadpool_t *pool = ck_threadpool_global();
        const int active = ck_attention_pick_active_threads(pool, total_queries, T);
        if (pool && active > 1) {
            ck_attention_parallel_args_t args = {
                .q = q,
                .k = compute_k,
                .v = compute_v,
                .output = output,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .num_tokens = num_tokens,
                .head_dim = head_dim,
                .aligned_head_dim = aligned_head_dim,
                .kv_stride_tokens = kv_stride_tokens,
                .causal = causal,
                .output_token_major = output_token_major,
                .scale = scale,
            };
            ck_threadpool_dispatch_n(pool, active, ck_attention_full_grid_work, &args);
            goto release_rounded_kv;
        }
    }

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *k_head = compute_k + (size_t)kv_head * kv_head_stride;
        const float *v_head = compute_v + (size_t)kv_head * kv_head_stride;

        for (int i = 0; i < T; ++i) {
            const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
            float *out_vec = output + attention_output_index(
                h, i, num_heads, T, aligned_head_dim, output_token_major);
            const int kv_tokens = causal ? (i + 1) : T;
            FLASH_QUERY_IMPL(q_vec, k_head, v_head,
                             kv_tokens,
                             head_dim, aligned_head_dim,
                             scale, out_vec);
        }
    }

release_rounded_kv:
    free(rounded_kv);

#undef FLASH_QUERY_IMPL
}

void attention_forward_causal_head_major_gqa_flash(const float *q,
                                                   const float *k,
                                                   const float *v,
                                                   float *output,
                                                   int num_heads,
                                                   int num_kv_heads,
                                                   int num_tokens,
                                                   int head_dim,
                                                   int aligned_head_dim)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                /*kv_stride_tokens=*/num_tokens,
                                                /*causal=*/1,
                                                /*round_full_kv_fp16=*/0,
                                                /*output_token_major=*/0,
                                                1.0f / sqrtf((float)head_dim));
}

void attention_forward_full_head_major_gqa_flash(const float *q,
                                                 const float *k,
                                                 const float *v,
                                                 float *output,
                                                 int num_heads,
                                                 int num_kv_heads,
                                                 int num_tokens,
                                                 int head_dim,
                                                 int aligned_head_dim)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                /*kv_stride_tokens=*/num_tokens,
                                                /*causal=*/0,
                                                /*round_full_kv_fp16=*/1,
                                                /*output_token_major=*/0,
                                                1.0f / sqrtf((float)head_dim));
}

/**
 * Flash attention forward with custom KV stride (for KV cache)
 * @test test_flash_attention.py::TestFlashAttention::test_flash_strided
 * @test test_kv_cache_attention.py::TestKVCacheAttention::test_flash_attention
 *
 * Variant with configurable kv_stride_tokens for KV cache layouts
 * where K/V may not be contiguous in memory.
 *
 * After changes: make test
 */
void attention_forward_causal_head_major_gqa_flash_strided(const float *q,
                                                           const float *k,
                                                           const float *v,
                                                           float *output,
                                                           int num_heads,
                                                           int num_kv_heads,
                                                           int num_tokens,
                                                           int head_dim,
                                                           int aligned_head_dim,
                                                           int kv_stride_tokens)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/1,
                                                /*round_full_kv_fp16=*/0,
                                                /*output_token_major=*/0,
                                                1.0f / sqrtf((float)head_dim));
}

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
    int kv_stride_tokens)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/1,
                                                /*round_full_kv_fp16=*/0,
                                                /*output_token_major=*/1,
                                                1.0f / sqrtf((float)head_dim));
}

void attention_forward_full_head_major_gqa_flash_strided(const float *q,
                                                         const float *k,
                                                         const float *v,
                                                         float *output,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int num_tokens,
                                                         int head_dim,
                                                         int aligned_head_dim,
                                                         int kv_stride_tokens)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/0,
                                                /*round_full_kv_fp16=*/1,
                                                /*output_token_major=*/0,
                                                1.0f / sqrtf((float)head_dim));
}


static float ck_bf16_dot_contract(const float *a, const float *b, int count)
{
#if defined(__AVX512BF16__)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= count; i += 32) {
        const __m512bh av = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(a + i));
        const __m512bh bv = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(b + i + 16), _mm512_loadu_ps(b + i));
        acc = _mm512_dpbf16_ps(acc, av, bv);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < count; ++i) {
        const float av = bf16_to_float(float_to_bf16(a[i]));
        const float bv = bf16_to_float(float_to_bf16(b[i]));
        sum += av * bv;
    }
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float av = bf16_to_float(float_to_bf16(a[i]));
        const float bv = bf16_to_float(float_to_bf16(b[i]));
        sum += av * bv;
    }
    return sum;
#endif
}

float ck_attention_pytorch_sdpa_scale_f32(int head_dim)
{
    /* PyTorch CPU flash calculate_scale evaluates in FP64, then narrows. */
    return head_dim > 0 ? (float)(1.0 / sqrt((double)head_dim)) : 0.0f;
}

#if defined(__AVX512F__)
static float ck_bf16_sdpa_reduce_add_avx512(__m512 value)
{
    __m512 other = _mm512_shuffle_f32x4(value, value, 0x4E);
    value = _mm512_add_ps(value, other);
    other = _mm512_shuffle_f32x4(value, value, 0xB1);
    value = _mm512_add_ps(value, other);
    other = _mm512_shuffle_ps(value, value, 0x4E);
    value = _mm512_add_ps(value, other);
    other = _mm512_shuffle_ps(value, value, 0xB1);
    value = _mm512_add_ps(value, other);
    return _mm512_cvtss_f32(value);
}

static float ck_bf16_sdpa_reduce_max_avx512(__m512 value)
{
    __m512 other = _mm512_shuffle_f32x4(value, value, 0x4E);
    value = _mm512_max_ps(value, other);
    other = _mm512_shuffle_f32x4(value, value, 0xB1);
    value = _mm512_max_ps(value, other);
    other = _mm512_shuffle_ps(value, value, 0x4E);
    value = _mm512_max_ps(value, other);
    other = _mm512_shuffle_ps(value, value, 0xB1);
    value = _mm512_max_ps(value, other);
    return _mm512_cvtss_f32(value);
}

static __m512 ck_bf16_sdpa_exp_u20_avx512(__m512 value)
{
    const __m512 c1 = _mm512_set1_ps(0.999999701f);
    const __m512 c2 = _mm512_set1_ps(0.499991506f);
    const __m512 c3 = _mm512_set1_ps(0.166676521f);
    const __m512 c4 = _mm512_set1_ps(0.0418978221f);
    const __m512 c5 = _mm512_set1_ps(0.00828929059f);
    const __m512 log2e = _mm512_castsi512_ps(_mm512_set1_epi32(0x3fb8aa3b));
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 ln2 = _mm512_castsi512_ps(_mm512_set1_epi32(0x3f317218));
    const __m512 min_log = _mm512_castsi512_ps(_mm512_set1_epi32(0xc2aeac50));
    const __m512 max_log = _mm512_castsi512_ps(_mm512_set1_epi32(0x42b17218));
    const __mmask16 underflow = _mm512_cmp_ps_mask(value, min_log, _CMP_LT_OS);
    __m512 source = _mm512_max_ps(_mm512_min_ps(value, max_log), min_log);
    __m512 exponent = _mm512_fmadd_ps(source, log2e, half);
    const __m512i exponent_i = _mm512_cvt_roundps_epi32(
        exponent, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    exponent = _mm512_cvtepi32_ps(exponent_i);
    const __m512 reduced = _mm512_fnmadd_ps(exponent, ln2, source);
    __m512 result = _mm512_fmadd_ps(reduced, c5, c4);
    result = _mm512_fmadd_ps(reduced, result, c3);
    result = _mm512_fmadd_ps(reduced, result, c2);
    result = _mm512_fmadd_ps(reduced, result, c1);
    result = _mm512_fmadd_ps(reduced, result, one);
    __m512i power = _mm512_cvtps_epi32(_mm512_sub_ps(exponent, one));
    power = _mm512_slli_epi32(_mm512_add_epi32(power, _mm512_set1_epi32(127)), 23);
    __m512 scale = _mm512_castsi512_ps(power);
    scale = _mm512_mask_blend_ps(underflow, scale, zero);
    return _mm512_mul_ps(_mm512_mul_ps(result, scale), two);
}

static float ck_bf16_sdpa_scale_max_avx512(float *row, int count, float scale)
{
    __m512 lane_max = _mm512_set1_ps(-INFINITY);
    const __m512 scale_v = _mm512_set1_ps(scale);
    for (int i = 0; i < count; i += 16) {
        const __m512 value = _mm512_mul_ps(_mm512_loadu_ps(row + i), scale_v);
        lane_max = _mm512_max_ps(lane_max, value);
        _mm512_storeu_ps(row + i, value);
    }
    return ck_bf16_sdpa_reduce_max_avx512(lane_max);
}

static float ck_bf16_sdpa_exp_sum_avx512(
    const float *scores, uint16_t *probabilities, int count, float maximum)
{
    __m512 lane_sum = _mm512_setzero_ps();
    const __m512 maximum_v = _mm512_set1_ps(maximum);
    for (int i = 0; i < count; i += 16) {
        const __m512 exponent = ck_bf16_sdpa_exp_u20_avx512(
            _mm512_sub_ps(_mm512_loadu_ps(scores + i), maximum_v));
        lane_sum = _mm512_add_ps(lane_sum, exponent);
        float values[16];
        _mm512_storeu_ps(values, exponent);
        for (int lane = 0; lane < 16; ++lane) {
            probabilities[i + lane] = float_to_bf16(values[lane]);
        }
    }
    return ck_bf16_sdpa_reduce_add_avx512(lane_sum);
}
#endif

static int ck_attention_full_bf16_sdpa_amx_range(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    int head_begin, int head_step, int output_token_major)
{
#if defined(__AVX512F__)
    /*
     * This is a schedule contract, not merely an AMX acceleration of the
     * portable kernel. PyTorch CPU flash attention composes FP64 scale
     * evaluation, oneDNN-style BF16 BRGEMMs, AVX-512 exp/reductions, BF16
     * probability storage, and a second BRGEMM. When parity drifts, compare
     * this complete sequence with the PyTorch and oneDNN sources before
     * changing an isolated primitive or tolerance.
     */
    enum { Q_BLOCK = 256, KV_BLOCK = 512, K_PAD = 72, D_PAD = 80 };
    if (!ck_gemm_bf16_amx_available() || head_dim != 72 || aligned_head_dim != 72 ||
        (num_tokens % 16) != 0 || (kv_stride_tokens < num_tokens) ||
        num_heads % num_kv_heads != 0) return 0;
    uint16_t *q_block = malloc((size_t)Q_BLOCK * K_PAD * sizeof(uint16_t));
    uint16_t *k_packed = malloc((size_t)num_tokens * K_PAD * sizeof(uint16_t));
    uint16_t *probabilities = malloc((size_t)Q_BLOCK * KV_BLOCK * sizeof(uint16_t));
    uint16_t *v_packed = malloc((size_t)num_tokens * D_PAD * sizeof(uint16_t));
    float *scores = malloc((size_t)Q_BLOCK * KV_BLOCK * sizeof(float));
    float *destination = malloc((size_t)Q_BLOCK * D_PAD * sizeof(float));
    float *row_max = malloc((size_t)Q_BLOCK * sizeof(float));
    float *row_sum = malloc((size_t)Q_BLOCK * sizeof(float));
    if (!q_block || !k_packed || !probabilities || !v_packed || !scores ||
        !destination || !row_max || !row_sum) {
        free(q_block); free(k_packed); free(probabilities); free(v_packed);
        free(scores); free(destination); free(row_max); free(row_sum);
        return 0;
    }
    const float scale = ck_attention_pytorch_sdpa_scale_f32(head_dim);
    const size_t q_stride = (size_t)num_tokens * (size_t)aligned_head_dim;
    const size_t kv_stride = (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    for (int h = head_begin; h < num_heads; h += head_step) {
        const int kv_head = (int)((long long)h * num_kv_heads / num_heads);
        const float *qh = q + (size_t)h * q_stride;
        const float *kh = k + (size_t)kv_head * kv_stride;
        const float *vh = v + (size_t)kv_head * kv_stride;
        /*
         * K and V are invariant across all query blocks for this head. Pack
         * each 512-key tile once, retaining the exact block-local layouts
         * consumed by the two certified BRGEMMs below.
         */
        for (int n = 0; n < num_tokens; n += KV_BLOCK) {
            const int key_count = num_tokens - n < KV_BLOCK ? num_tokens - n : KV_BLOCK;
            uint16_t *k_block = k_packed + (size_t)n * K_PAD;
            uint16_t *v_block = v_packed + (size_t)n * D_PAD;
            memset(k_block, 0, (size_t)key_count * K_PAD * sizeof(uint16_t));
            memset(v_block, 0, (size_t)D_PAD * key_count * sizeof(uint16_t));
            for (int key = 0; key < key_count; ++key) {
                for (int d = 0; d < head_dim; ++d) {
                    k_block[(size_t)key * K_PAD + d] =
                        float_to_bf16(kh[(size_t)(n + key) * aligned_head_dim + d]);
                    v_block[(size_t)d * key_count + key] =
                        float_to_bf16(vh[(size_t)(n + key) * aligned_head_dim + d]);
                }
            }
        }
        for (int m = 0; m < num_tokens; m += Q_BLOCK) {
            const int query_count = num_tokens - m < Q_BLOCK ? num_tokens - m : Q_BLOCK;
            memset(q_block, 0, (size_t)query_count * K_PAD * sizeof(uint16_t));
            memset(destination, 0, (size_t)query_count * D_PAD * sizeof(float));
            for (int row = 0; row < query_count; ++row) {
                for (int d = 0; d < head_dim; ++d) {
                    q_block[(size_t)row * K_PAD + d] =
                        float_to_bf16(qh[(size_t)(m + row) * aligned_head_dim + d]);
                }
                row_max[row] = -INFINITY;
                row_sum[row] = 0.0f;
            }
            for (int n = 0; n < num_tokens; n += KV_BLOCK) {
                const int key_count = num_tokens - n < KV_BLOCK ? num_tokens - n : KV_BLOCK;
                const uint16_t *k_block = k_packed + (size_t)n * K_PAD;
                const uint16_t *v_block = v_packed + (size_t)n * D_PAD;
                if (!ck_gemm_bf16_fp32out_amx_raw(
                        q_block, k_block, scores,
                        query_count, key_count, K_PAD, 0)) goto fail;
                for (int row = 0; row < query_count; ++row) {
                    float *score_row = scores + (size_t)row * key_count;
                    uint16_t *prob_row = probabilities + (size_t)row * key_count;
                    const float block_max = ck_bf16_sdpa_scale_max_avx512(
                        score_row, key_count, scale);
                    const float merged_max = row_max[row] > block_max
                        ? row_max[row] : block_max;
                    const float old_scale = isfinite(row_max[row])
                        ? expf(row_max[row] - merged_max) : 0.0f;
                    const float block_sum = ck_bf16_sdpa_exp_sum_avx512(
                        score_row, prob_row, key_count, merged_max);
                    row_sum[row] = block_sum + old_scale * row_sum[row];
                    row_max[row] = merged_max;
                    if (n > 0) {
                        __m512 scale_v = _mm512_set1_ps(old_scale);
                        int d = 0;
                        for (; d + 16 <= D_PAD; d += 16) {
                            float *dst = destination + (size_t)row * D_PAD + d;
                            _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_loadu_ps(dst), scale_v));
                        }
                    }
                }
                if (!ck_gemm_bf16_fp32out_amx_raw(
                        probabilities, v_block, destination,
                        query_count, D_PAD, key_count, n > 0)) goto fail;
            }
            for (int row = 0; row < query_count; ++row) {
                const float reciprocal = row_sum[row] == 0.0f ? 1.0f : 1.0f / row_sum[row];
                float *out_row = output + (
                    output_token_major
                        ? ((size_t)(m + row) * (size_t)num_heads + (size_t)h)
                            * (size_t)aligned_head_dim
                        : ((size_t)h * (size_t)num_tokens + (size_t)(m + row))
                            * (size_t)aligned_head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    out_row[d] = bf16_to_float(
                        float_to_bf16(destination[(size_t)row * D_PAD + d] * reciprocal));
                }
            }
        }
    }
    free(q_block); free(k_packed); free(probabilities); free(v_packed);
    free(scores); free(destination); free(row_max); free(row_sum);
    return 1;
fail:
    free(q_block); free(k_packed); free(probabilities); free(v_packed);
    free(scores); free(destination); free(row_max); free(row_sum);
    return 0;
#else
    (void)q; (void)k; (void)v; (void)output; (void)num_heads;
    (void)num_kv_heads; (void)num_tokens; (void)head_dim;
    (void)aligned_head_dim; (void)kv_stride_tokens; (void)head_begin; (void)head_step;
    (void)output_token_major;
    return 0;
#endif
}

static int ck_attention_full_bf16_sdpa_tiled_range(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    int head_begin, int head_step)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || num_tokens <= 0 || aligned_head_dim < head_dim ||
        kv_stride_tokens < num_tokens || num_heads % num_kv_heads != 0) return 0;
    if ((size_t)num_tokens > SIZE_MAX / (size_t)head_dim) return 0;
    const size_t v_col_count = (size_t)head_dim * (size_t)num_tokens;
    if (v_col_count > SIZE_MAX / sizeof(float)) return 0;
    if ((size_t)num_tokens > SIZE_MAX / (size_t)aligned_head_dim) return 0;
    if ((size_t)kv_stride_tokens > SIZE_MAX / (size_t)aligned_head_dim) return 0;
    const float scale = ck_attention_pytorch_sdpa_scale_f32(head_dim);
    const size_t q_head_stride = (size_t)num_tokens * (size_t)aligned_head_dim;
    const size_t kv_head_stride = (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    if ((size_t)num_heads > SIZE_MAX / q_head_stride) return 0;
    if ((size_t)num_kv_heads > SIZE_MAX / kv_head_stride) return 0;
    float scores[512];
    float probs[512];
    float *v_cols = (float *)malloc(v_col_count * sizeof(float));
    if (!v_cols) return 0;
    for (int h = head_begin; h < num_heads; h += head_step) {
        const int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *qh = q + (size_t)h * q_head_stride;
        const float *kh = k + (size_t)kv_head * kv_head_stride;
        const float *vh = v + (size_t)kv_head * kv_head_stride;
        float *oh = output + (size_t)h * q_head_stride;
        for (int d = 0; d < head_dim; ++d) {
            float *col = v_cols + (size_t)d * (size_t)num_tokens;
            for (int t = 0; t < num_tokens; ++t) {
                col[t] = vh[(size_t)t * (size_t)aligned_head_dim + (size_t)d];
            }
        }
        for (int row = 0; row < num_tokens; ++row) {
            const float *qrow = qh + (size_t)row * (size_t)aligned_head_dim;
            float *dst = oh + (size_t)row * (size_t)aligned_head_dim;
            for (int d = 0; d < head_dim; ++d) dst[d] = 0.0f;
            float running_max = -INFINITY;
            float running_sum = 0.0f;
            for (int n = 0; n < num_tokens; n += 512) {
                const int block = num_tokens - n < 512 ? num_tokens - n : 512;
                float block_max = -INFINITY;
                for (int j = 0; j < block; ++j) {
                    scores[j] = ck_bf16_dot_contract(
                        qrow,
                        kh + (size_t)(n + j) * (size_t)aligned_head_dim,
                        head_dim) * scale;
                    if (scores[j] > block_max) block_max = scores[j];
                }
                const float merged_max = running_max > block_max ? running_max : block_max;
                const float old_scale = isfinite(running_max) ? expf(running_max - merged_max) : 0.0f;
                float block_sum = 0.0f;
                for (int j = 0; j < block; ++j) {
                    const float p = expf(scores[j] - merged_max);
                    block_sum += p;
                    probs[j] = bf16_to_float(float_to_bf16(p));
                }
                for (int d = 0; d < head_dim; ++d) {
                    const float partial = ck_bf16_dot_contract(
                        probs,
                        v_cols + (size_t)d * (size_t)num_tokens + (size_t)n,
                        block);
                    dst[d] = dst[d] * old_scale + partial;
                }
                running_sum = running_sum * old_scale + block_sum;
                running_max = merged_max;
            }
            const float inv = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
            for (int d = 0; d < head_dim; ++d) dst[d] *= inv;
            for (int d = head_dim; d < aligned_head_dim; ++d) dst[d] = 0.0f;
        }
    }
    free(v_cols);
    return 1;
}

int attention_forward_cross_head_major_gqa_sdpa_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int q_tokens, int kv_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    float *v_transpose, size_t v_transpose_bytes,
    float *score_probability_tiles, size_t score_probability_tiles_bytes)
{
    enum { KV_TILE = 512 };
    if (!q || !k || !v || !output || !v_transpose ||
        !score_probability_tiles || num_heads <= 0 || num_kv_heads <= 0 ||
        q_tokens <= 0 || kv_tokens <= 0 || head_dim <= 0 ||
        aligned_head_dim < head_dim || kv_stride_tokens < kv_tokens ||
        num_heads % num_kv_heads != 0) return 0;
    if ((size_t)q_tokens > SIZE_MAX / (size_t)aligned_head_dim ||
        (size_t)kv_stride_tokens > SIZE_MAX / (size_t)aligned_head_dim ||
        (size_t)kv_tokens > SIZE_MAX / (size_t)head_dim) return 0;
    const size_t v_col_count = (size_t)head_dim * (size_t)kv_tokens;
    if (v_col_count > SIZE_MAX / sizeof(float) ||
        v_transpose_bytes < v_col_count * sizeof(float) ||
        score_probability_tiles_bytes <
            (size_t)(2 * KV_TILE) * sizeof(float)) return 0;
    const size_t q_head_stride = (size_t)q_tokens * (size_t)aligned_head_dim;
    const size_t kv_head_stride =
        (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    if ((size_t)num_heads > SIZE_MAX / q_head_stride ||
        (size_t)num_kv_heads > SIZE_MAX / kv_head_stride) return 0;

    float *scores = score_probability_tiles;
    float *probabilities = score_probability_tiles + KV_TILE;
    const float scale = ck_attention_pytorch_sdpa_scale_f32(head_dim);
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int)((long long)h * (long long)num_kv_heads /
                                  (long long)num_heads);
        const float *qh = q + (size_t)h * q_head_stride;
        const float *kh = k + (size_t)kv_head * kv_head_stride;
        const float *vh = v + (size_t)kv_head * kv_head_stride;
        float *oh = output + (size_t)h * q_head_stride;
        for (int d = 0; d < head_dim; ++d) {
            float *column = v_transpose + (size_t)d * (size_t)kv_tokens;
            for (int token = 0; token < kv_tokens; ++token) {
                column[token] =
                    vh[(size_t)token * (size_t)aligned_head_dim + (size_t)d];
            }
        }
        for (int row = 0; row < q_tokens; ++row) {
            const float *qrow = qh + (size_t)row * (size_t)aligned_head_dim;
            float *dst = oh + (size_t)row * (size_t)aligned_head_dim;
            for (int d = 0; d < aligned_head_dim; ++d) dst[d] = 0.0f;
            float running_max = -INFINITY;
            float running_sum = 0.0f;
            for (int start = 0; start < kv_tokens; start += KV_TILE) {
                const int block = kv_tokens - start < KV_TILE
                    ? kv_tokens - start : KV_TILE;
                float block_max = -INFINITY;
                for (int j = 0; j < block; ++j) {
                    scores[j] = ck_bf16_dot_contract(
                        qrow,
                        kh + (size_t)(start + j) * (size_t)aligned_head_dim,
                        head_dim) * scale;
                    if (scores[j] > block_max) block_max = scores[j];
                }
                const float merged_max = running_max > block_max
                    ? running_max : block_max;
                const float old_scale = isfinite(running_max)
                    ? expf(running_max - merged_max) : 0.0f;
                float block_sum = 0.0f;
                for (int j = 0; j < block; ++j) {
                    const float probability = expf(scores[j] - merged_max);
                    block_sum += probability;
                    probabilities[j] = bf16_to_float(float_to_bf16(probability));
                }
                for (int d = 0; d < head_dim; ++d) {
                    const float partial = ck_bf16_dot_contract(
                        probabilities,
                        v_transpose + (size_t)d * (size_t)kv_tokens +
                            (size_t)start,
                        block);
                    dst[d] = dst[d] * old_scale + partial;
                }
                running_sum = running_sum * old_scale + block_sum;
                running_max = merged_max;
            }
            const float reciprocal = running_sum > 0.0f
                ? 1.0f / running_sum : 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dst[d] = bf16_to_float(float_to_bf16(dst[d] * reciprocal));
            }
        }
    }
    return 1;
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *output;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int kv_stride_tokens;
    int output_token_major;
    int failed;
} ck_attention_bf16_sdpa_args_t;

static void ck_attention_bf16_sdpa_work(int ith, int nth, void *opaque)
{
    ck_attention_bf16_sdpa_args_t *args = (ck_attention_bf16_sdpa_args_t *)opaque;
    if (!ck_attention_full_bf16_sdpa_tiled_range(
            args->q, args->k, args->v, args->output,
            args->num_heads, args->num_kv_heads, args->num_tokens,
            args->head_dim, args->aligned_head_dim, args->kv_stride_tokens,
            ith, nth)) {
        __atomic_store_n(&args->failed, 1, __ATOMIC_RELAXED);
    }
}

static void ck_attention_bf16_pytorch_flash_work(int ith, int nth, void *opaque)
{
    ck_attention_bf16_sdpa_args_t *args = (ck_attention_bf16_sdpa_args_t *)opaque;
    if (!ck_attention_full_bf16_sdpa_amx_range(
            args->q, args->k, args->v, args->output,
            args->num_heads, args->num_kv_heads, args->num_tokens,
            args->head_dim, args->aligned_head_dim, args->kv_stride_tokens,
            ith, nth, args->output_token_major)) {
        __atomic_store_n(&args->failed, 1, __ATOMIC_RELAXED);
    }
}

static int ck_attention_full_bf16_pytorch_flash(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    int output_token_major)
{
    ck_attention_bf16_sdpa_args_t args = {
        .q=q, .k=k, .v=v, .output=output,
        .num_heads=num_heads, .num_kv_heads=num_kv_heads,
        .num_tokens=num_tokens, .head_dim=head_dim,
        .aligned_head_dim=aligned_head_dim, .kv_stride_tokens=kv_stride_tokens,
        .output_token_major=output_token_major,
        .failed=0
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > num_heads) active = num_heads;
    if (pool && active > 1) {
        ck_threadpool_dispatch_n(
            pool, active, ck_attention_bf16_pytorch_flash_work, &args);
    } else {
        ck_attention_bf16_pytorch_flash_work(0, 1, &args);
    }
    return __atomic_load_n(&args.failed, __ATOMIC_RELAXED) == 0;
}

static int ck_attention_full_bf16_sdpa_tiled(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens)
{
    ck_attention_bf16_sdpa_args_t args = {
        .q=q, .k=k, .v=v, .output=output,
        .num_heads=num_heads, .num_kv_heads=num_kv_heads,
        .num_tokens=num_tokens, .head_dim=head_dim,
        .aligned_head_dim=aligned_head_dim, .kv_stride_tokens=kv_stride_tokens,
        .output_token_major=0,
        .failed=0
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > num_heads) active = num_heads;
    if (pool && active > 1) {
        ck_threadpool_dispatch_n(pool, active, ck_attention_bf16_sdpa_work, &args);
    } else {
        ck_attention_bf16_sdpa_work(0, 1, &args);
    }
    return __atomic_load_n(&args.failed, __ATOMIC_RELAXED) == 0;
}

void attention_forward_full_head_major_gqa_flash_strided_bf16_storage(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens)
{
    attention_forward_head_major_gqa_flash_impl(
        q, k, v, output,
        num_heads, num_kv_heads, num_tokens, head_dim,
        aligned_head_dim, kv_stride_tokens,
        /*causal=*/0,
        /*round_full_kv_fp16=*/0,
        /*output_token_major=*/0,
        1.0f / sqrtf((float)head_dim)
    );
    const size_t count = (size_t)num_heads * (size_t)num_tokens
                       * (size_t)aligned_head_dim;
    for (size_t i = 0; i < count; ++i) {
        output[i] = bf16_to_float(float_to_bf16(output[i]));
    }
}

void attention_forward_full_head_major_gqa_sdpa_bf16_storage(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens)
{
    if (ck_attention_full_bf16_sdpa_tiled(
            q, k, v, output, num_heads, num_kv_heads, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens)) {
        const size_t count = (size_t)num_heads * (size_t)num_tokens
                           * (size_t)aligned_head_dim;
        for (size_t i = 0; i < count; ++i) {
            output[i] = bf16_to_float(float_to_bf16(output[i]));
        }
        return;
    }
    fprintf(stderr, "CK numerical contract failure: BF16 tiled SDPA received invalid dimensions or could not allocate scratch\n");
}

void attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens)
{
    if (ck_attention_full_bf16_pytorch_flash(
            q, k, v, output, num_heads, num_kv_heads, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens,
            /*output_token_major=*/0)) {
        return;
    }
    fprintf(stderr,
            "HARD KERNEL CONTRACT FAULT: PyTorch CPU-flash BF16 attention "
            "requires AMX-BF16, AVX-512, D=72/A=72 and a token multiple of 16; "
            "no numerically different fallback is permitted\n");
    abort();
}

void attention_forward_full_head_major_gqa_pytorch_cpu_flash_bf16_storage_token_output(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens)
{
    if (ck_attention_full_bf16_pytorch_flash(
            q, k, v, output, num_heads, num_kv_heads, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens,
            /*output_token_major=*/1)) {
        return;
    }
    fprintf(stderr,
            "HARD KERNEL CONTRACT FAULT: PyTorch CPU-flash BF16 token-output "
            "attention requires AMX-BF16, AVX-512, D=72/A=72 and a token "
            "multiple of 16; no numerically different fallback is permitted\n");
    abort();
}


void attention_forward_causal_head_major_gqa_flash_strided_gemma4(const float *q,
                                                                  const float *k,
                                                                  const float *v,
                                                                  float *output,
                                                                  int num_heads,
                                                                  int num_kv_heads,
                                                                  int num_tokens,
                                                                  int head_dim,
                                                                  int aligned_head_dim,
                                                                  int kv_stride_tokens)
{
    (void)head_dim;
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/1,
                                                /*round_full_kv_fp16=*/0,
                                                /*output_token_major=*/0,
                                                1.0f);
}

void attention_forward_causal_head_major_gqa_flash_strided_gemma4_token_output(
    const float *q,
    const float *k,
    const float *v,
    float *output,
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int kv_stride_tokens)
{
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/1,
                                                /*round_full_kv_fp16=*/0,
                                                /*output_token_major=*/1,
                                                1.0f);
}

void attention_forward_causal_head_major_shared_kv_gemma4(const float *q,
                                                          float *output,
                                                          int num_heads,
                                                          int num_tokens,
                                                          int head_dim,
                                                          int aligned_head_dim,
                                                          int kv_stride_tokens)
{
    attention_forward_causal_head_major_gqa_flash_strided_gemma4(
        q, q, q, output, num_heads, num_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens
    );
}

void attention_forward_full_head_major_gqa_flash_strided_gemma4(const float *q,
                                                                const float *k,
                                                                const float *v,
                                                                float *output,
                                                                int num_heads,
                                                                int num_kv_heads,
                                                                int num_tokens,
                                                                int head_dim,
                                                                int aligned_head_dim,
                                                                int kv_stride_tokens)
{
    (void)head_dim;
    attention_forward_head_major_gqa_flash_impl(q, k, v, output,
                                                num_heads, num_kv_heads,
                                                num_tokens, head_dim,
                                                aligned_head_dim,
                                                kv_stride_tokens,
                                                /*causal=*/0,
                                                /*round_full_kv_fp16=*/1,
                                                /*output_token_major=*/0,
                                                1.0f);
}


static void attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_impl(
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
    int visual_start,
    int visual_tokens,
    int output_token_major)
{
    if (!q || !k || !v || !output) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0) {
        return;
    }
    if (kv_stride_tokens < num_tokens || head_dim <= 0 || aligned_head_dim <= 0) {
        return;
    }
    if (visual_start < 0 || visual_tokens <= 0 || visual_start >= num_tokens) {
        attention_forward_head_major_gqa_flash_impl(
            q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
            aligned_head_dim, kv_stride_tokens, /*causal=*/1,
            /*round_full_kv_fp16=*/0, output_token_major, 1.0f);
        return;
    }

    int visual_end = visual_start + visual_tokens;
    if (visual_end > num_tokens) {
        visual_end = num_tokens;
    }
    if (visual_end <= visual_start) {
        attention_forward_head_major_gqa_flash_impl(
            q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
            aligned_head_dim, kv_stride_tokens, /*causal=*/1,
            /*round_full_kv_fp16=*/0, output_token_major, 1.0f);
        return;
    }

    const int T = num_tokens;
    const size_t kv_head_stride = (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    const float scale = 1.0f;

    if (ck_strict_parity_enabled()) {
        const int debug_layer_id = ck_attention_vec_dump_enabled()
            ? ck_attention_vec_dump_next_layer_id()
            : -1;
        for (int h = 0; h < num_heads; ++h) {
            int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
            const float *k_head = k + (size_t)kv_head * kv_head_stride;
            const float *v_head = v + (size_t)kv_head * kv_head_stride;

            for (int i = 0; i < T; ++i) {
                const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
                float *out_vec = output + attention_output_index(
                    h, i, num_heads, T, aligned_head_dim, output_token_major);
                const int in_visual = (i >= visual_start && i < visual_end);
                const int kv_tokens = in_visual ? visual_end : (i + 1);
                attention_flash_query_causal_exact(q_vec, k_head, v_head,
                                                   kv_tokens,
                                                   head_dim, aligned_head_dim,
                                                   scale, out_vec);
                ck_attention_vec_dump_exact_query(q_vec, k_head, out_vec,
                                                  kv_tokens,
                                                  head_dim, aligned_head_dim,
                                                  scale,
                                                  debug_layer_id, h, i);
            }
        }
        return;
    }

#if defined(__AVX512F__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx512
#elif defined(__AVX2__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx2
#elif defined(__AVX__)
    #define FLASH_QUERY_IMPL attention_flash_query_causal_avx
#else
    #define FLASH_QUERY_IMPL attention_flash_query_causal
#endif

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *k_head = k + (size_t)kv_head * kv_head_stride;
        const float *v_head = v + (size_t)kv_head * kv_head_stride;

        for (int i = 0; i < T; ++i) {
            const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
            float *out_vec = output + attention_output_index(
                h, i, num_heads, T, aligned_head_dim, output_token_major);
            const int in_visual = (i >= visual_start && i < visual_end);
            const int kv_tokens = in_visual ? visual_end : (i + 1);
            FLASH_QUERY_IMPL(q_vec, k_head, v_head,
                             kv_tokens,
                             head_dim, aligned_head_dim,
                             scale, out_vec);
        }
    }

#undef FLASH_QUERY_IMPL
}

void attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int visual_start,
    int visual_tokens)
{
    attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_impl(
        q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
        aligned_head_dim, kv_stride_tokens, visual_start, visual_tokens,
        /*output_token_major=*/0);
}

void attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_token_output(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int visual_start,
    int visual_tokens)
{
    attention_forward_mixed_visual_chunk_head_major_gqa_flash_strided_gemma4_impl(
        q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
        aligned_head_dim, kv_stride_tokens, visual_start, visual_tokens,
        /*output_token_major=*/1);
}

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float *output;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int kv_stride_tokens;
    int inputs_prerounded;
    enum ck_causal_precision precision;
} ck_attention_causal_f16kv_args_t;

static void ck_attention_causal_f16kv_work(int ith, int nth, void *opaque)
{
    const ck_attention_causal_f16kv_args_t *args =
        (const ck_attention_causal_f16kv_args_t *)opaque;
    const float scale = 1.0f / sqrtf((float)args->head_dim);
    const int T = args->num_tokens;
    const size_t kv_head_stride =
        (size_t)args->kv_stride_tokens * (size_t)args->aligned_head_dim;

    for (int h = ith; h < args->num_heads; h += nth) {
        const int kv_head = (int)((long long)h * (long long)args->num_kv_heads /
                                  (long long)args->num_heads);
        const float *k_head = args->k + (size_t)kv_head * kv_head_stride;
        const float *v_head = args->v + (size_t)kv_head * kv_head_stride;

        for (int i = 0; i < T; ++i) {
            const float *q_vec = args->q +
                qkv_index(h, i, 0, T, args->aligned_head_dim);
            float *out_vec = args->output +
                qkv_index(h, i, 0, T, args->aligned_head_dim);
            if (args->inputs_prerounded) {
                attention_flash_query_causal_exact_prerounded_f16kv(
                    q_vec, k_head, v_head, /*kv_tokens=*/i + 1,
                    args->head_dim, args->aligned_head_dim, scale, out_vec, args->precision, 1, NULL);
            } else {
                attention_flash_query_causal_exact_f16kv(
                    q_vec, k_head, v_head, /*kv_tokens=*/i + 1,
                    args->head_dim, args->aligned_head_dim, scale, out_vec);
            }
        }
    }
}

void attention_forward_causal_head_major_gqa_flash_strided_f16kv_serial(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        num_tokens <= 0 || kv_stride_tokens < num_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }
    ck_attention_causal_f16kv_args_t args = {
        q, k, v, output, num_heads, num_kv_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, 0, 0,
    };
    ck_attention_causal_f16kv_work(0, 1, &args);
}

static void attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace_impl(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes, enum ck_causal_precision precision)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        num_tokens <= 0 || kv_stride_tokens < num_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim || num_heads % num_kv_heads) {
        return;
    }
    size_t elements = 0;
    if ((size_t)num_kv_heads <= SIZE_MAX / (size_t)kv_stride_tokens) {
        const size_t rows = (size_t)num_kv_heads * (size_t)kv_stride_tokens;
        if (rows <= SIZE_MAX / (size_t)aligned_head_dim) {
            elements = rows * (size_t)aligned_head_dim;
        }
    }
    if (elements == 0 || elements > SIZE_MAX / (2 * sizeof(float)) ||
        !rounded_kv || rounded_kv_bytes < 2 * elements * sizeof(float)) {
        fprintf(stderr,
                "HARD KERNEL CONTRACT FAULT: FP16-KV attention workspace is too small\n");
        abort();
    }
    ck_round_fp16_buffer(k, rounded_kv, elements);
    ck_round_fp16_buffer(v, rounded_kv + elements, elements);
    ck_attention_causal_f16kv_args_t args = {
        q, rounded_kv, rounded_kv + elements, output,
        num_heads, num_kv_heads, num_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, 1, precision,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    const int workers = pool ? ck_threadpool_n_threads(pool) : 1;
    const int active = workers < num_heads ? workers : num_heads;
    if (active > 1) {
        ck_threadpool_dispatch_n(pool, active, ck_attention_causal_f16kv_work, &args);
    } else {
        ck_attention_causal_f16kv_work(0, 1, &args);
    }
}

void attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes)
{
    attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace_impl(q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim, aligned_head_dim, kv_stride_tokens, rounded_kv, rounded_kv_bytes, 0);
}

void attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes)
{
    attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace_impl(q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim, aligned_head_dim, kv_stride_tokens, rounded_kv, rounded_kv_bytes, CK_CAUSAL_FP32_SCORE_SCALE);
}

void attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_prescale_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *rounded_kv, size_t rounded_kv_bytes)
{
    attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace_impl(q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim, aligned_head_dim, kv_stride_tokens, rounded_kv, rounded_kv_bytes, CK_CAUSAL_FP32_QUERY_SCALE);
}

void attention_forward_causal_head_major_gqa_flash_strided_f16kv(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens)
{
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        num_tokens <= 0 || kv_stride_tokens < num_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }
    size_t elements = 0;
    if ((size_t)num_kv_heads <= SIZE_MAX / (size_t)kv_stride_tokens) {
        const size_t rows = (size_t)num_kv_heads * (size_t)kv_stride_tokens;
        if (rows <= SIZE_MAX / (size_t)aligned_head_dim) {
            elements = rows * (size_t)aligned_head_dim;
        }
    }
    float *workspace = elements > 0 && elements <= SIZE_MAX / (2 * sizeof(float))
        ? (float *)malloc(2 * elements * sizeof(float))
        : NULL;
    if (!workspace) {
        attention_forward_causal_head_major_gqa_flash_strided_f16kv_serial(
            q, k, v, output, num_heads, num_kv_heads, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens);
        return;
    }
    attention_forward_causal_head_major_gqa_flash_strided_f16kv_workspace(
        q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
        aligned_head_dim, kv_stride_tokens, workspace,
        2 * elements * sizeof(float));
    free(workspace);
}

void attention_forward_full_head_major_gqa_exact_strided(const float *q,
                                                         const float *k,
                                                         const float *v,
                                                         float *output,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int num_tokens,
                                                         int head_dim,
                                                         int aligned_head_dim,
                                                         int kv_stride_tokens)
{
    if (!q || !k || !v || !output) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0) {
        return;
    }
    if (kv_stride_tokens < num_tokens) {
        return;
    }

    const float scale = ck_strict_parity_enabled()
        ? ck_attention_strict_scale_f32(head_dim)
        : 1.0f / sqrtf((float) head_dim);
    const int T = num_tokens;
    const size_t kv_head_stride = (size_t) kv_stride_tokens * (size_t) aligned_head_dim;
    const int debug_layer_id = ck_strict_parity_enabled() ? ck_attention_vec_dump_next_layer_id() : -1;
    float *score_row = (float *) alloca((size_t) T * sizeof(float));
    float *v_cols = (float *) alloca((size_t) head_dim * (size_t) T * sizeof(float));
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int) ((long long) h * (long long) num_kv_heads / (long long) num_heads);
        const float *k_head = k + (size_t) kv_head * kv_head_stride;
        const float *v_head = v + (size_t) kv_head * kv_head_stride;

#if CK_ENABLE_LLAMA_CPP_PARITY
        float *out_head = output + (size_t) h * (size_t) T * (size_t) aligned_head_dim;
        if (ck_strict_parity_enabled() &&
            ck_attention_head_full_ggml_graph_oracle_regular(
                q + (size_t) h * (size_t) T * (size_t) aligned_head_dim,
                k_head,
                v_head,
                out_head,
                T,
                head_dim,
                aligned_head_dim,
                scale)) {
            ck_attention_trace("regular_graph_oracle", debug_layer_id, h);
            continue;
        }
#endif

        for (int d = 0; d < head_dim; ++d) {
            float *dst_col = v_cols + (size_t) d * (size_t) T;
            for (int j = 0; j < T; ++j) {
                dst_col[j] = v_head[(size_t) j * (size_t) aligned_head_dim + (size_t) d];
            }
        }

        for (int i = 0; i < T; ++i) {
            const float *q_vec = q + qkv_index(h, i, 0, T, aligned_head_dim);
            float *out_vec = output + qkv_index(h, i, 0, T, aligned_head_dim);
            attention_query_full_exact_regular(q_vec,
                                               k_head,
                                               v_cols,
                                               T,
                                               head_dim,
                                               aligned_head_dim,
                                               scale,
                                               score_row,
                                               out_vec,
                                               debug_layer_id,
                                               h,
                                               i);
        }
    }
}

void attention_forward_full_head_major_gqa_ggml_strided_workspace(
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
    float *score_rows,
    size_t score_rows_bytes,
    float *v_columns,
    size_t v_columns_bytes,
    float *probability_row,
    size_t probability_row_bytes)
{
    if (!q || !k || !v || !output) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0) {
        return;
    }
    if (kv_stride_tokens < num_tokens) {
        return;
    }

    const size_t T = (size_t) num_tokens;
    if ((size_t) num_heads > SIZE_MAX / T ||
        (size_t) head_dim > SIZE_MAX / T) {
        return;
    }
    const size_t score_elements = (size_t) num_heads * T;
    const size_t columns_per_head = (size_t) head_dim * T;
    if ((size_t) num_heads > SIZE_MAX / columns_per_head ||
        score_elements > SIZE_MAX / sizeof(float) ||
        columns_per_head * (size_t) num_heads > SIZE_MAX / sizeof(float) ||
        T > SIZE_MAX / sizeof(float)) {
        return;
    }
    const size_t column_elements = columns_per_head * (size_t) num_heads;
    if (!score_rows || score_rows_bytes < score_elements * sizeof(float) ||
        !v_columns || v_columns_bytes < column_elements * sizeof(float) ||
        !probability_row || probability_row_bytes < T * sizeof(float)) {
        return;
    }

    const int strict = ck_strict_parity_enabled();
    const float scale = strict
        ? ck_attention_strict_scale_f32(head_dim)
        : 1.0f / sqrtf((float) head_dim);
    const int token_count = num_tokens;
    const size_t kv_head_stride = (size_t) kv_stride_tokens * (size_t) aligned_head_dim;
    const int debug_layer_id = strict ? ck_attention_vec_dump_next_layer_id() : -1;
#if CK_ENABLE_LLAMA_CPP_PARITY
    ck_ggml_vec_dot_f32_fn dot_fn = NULL;
    ck_ggml_vec_soft_max_f32_fn softmax_fn = NULL;
    ck_ggml_compute_forward_mul_mat_fn mul_mat_fn = NULL;
    ck_ggml_compute_forward_soft_max_fn softmax_compute_fn = NULL;
    if (strict) {
        if (ck_attention_full_ggml_graph_oracle_multihead(q,
                                                          k,
                                                          v,
                                                          output,
                                                          num_heads,
                                                          num_kv_heads,
                                                          num_tokens,
                                                          head_dim,
                                                          aligned_head_dim,
                                                          kv_stride_tokens,
                                                          scale)) {
            return;
        }
        dot_fn = ck_resolve_ggml_vec_dot_f32();
        softmax_fn = ck_resolve_ggml_vec_soft_max_f32();
        mul_mat_fn = ck_resolve_ggml_compute_forward_mul_mat();
        softmax_compute_fn = ck_resolve_ggml_compute_forward_soft_max();
    }
#endif
    if (strict) {
        float *score_row = score_rows;
        float *v_cols = v_columns;
#if CK_ENABLE_LLAMA_CPP_PARITY
        float *prob_row = probability_row;
#endif

        for (int h = 0; h < num_heads; ++h) {
            const int kv_head = (int) ((long long) h * (long long) num_kv_heads / (long long) num_heads);
            const float *k_head = k + (size_t) kv_head * kv_head_stride;
            const float *v_head = v + (size_t) kv_head * kv_head_stride;

#if CK_ENABLE_LLAMA_CPP_PARITY
            float *out_head = output + (size_t) h * (size_t) T * (size_t) aligned_head_dim;
            if (ck_attention_head_full_ggml_graph_oracle_regular(
                    q + (size_t) h * (size_t) T * (size_t) aligned_head_dim,
                    k_head,
                    v_head,
                    out_head,
                    token_count,
                    head_dim,
                    aligned_head_dim,
                    scale)) {
                continue;
            }
#endif

            for (int d = 0; d < head_dim; ++d) {
                float *dst_col = v_cols + (size_t) d * (size_t) token_count;
                for (int j = 0; j < token_count; ++j) {
                    dst_col[j] = v_head[(size_t) j * (size_t) aligned_head_dim + (size_t) d];
                }
            }

#if CK_ENABLE_LLAMA_CPP_PARITY
            if (dot_fn && softmax_fn && ck_attention_ggml_out_graph_enabled()) {
                if (attention_head_full_dyn_ggml_regular_graph_out(
                        q + (size_t) h * (size_t) T * (size_t) aligned_head_dim,
                        k_head,
                        v_cols,
                        token_count,
                        head_dim,
                        aligned_head_dim,
                        scale,
                        score_row,
                        prob_row,
                        out_head,
                        dot_fn,
                        softmax_fn,
                        debug_layer_id,
                        h)) {
                    if (token_count > 0) {
                        ck_attention_trace("dyn_ggml_regular_graph_out", debug_layer_id, h);
                        ck_attention_trace_float("scale", debug_layer_id, h, scale);
                    }
                    continue;
                }
            }
#endif

            for (int i = 0; i < token_count; ++i) {
                const float *q_vec = q + qkv_index(h, i, 0, token_count, aligned_head_dim);
                float *out_vec = output + qkv_index(h, i, 0, token_count, aligned_head_dim);
#if CK_ENABLE_LLAMA_CPP_PARITY
                if (dot_fn && softmax_fn) {
                    if (i == 0) {
                        ck_attention_trace("dyn_ggml_regular", debug_layer_id, h);
                        ck_attention_trace_float("scale", debug_layer_id, h, scale);
                    }
                    attention_query_full_dyn_ggml_regular(q_vec,
                                                          k_head,
                                                          v_cols,
                                                          token_count,
                                                          head_dim,
                                                          aligned_head_dim,
                                                          scale,
                                                          score_row,
                                                          prob_row,
                                                          out_vec,
                                                          dot_fn,
                                                          softmax_fn,
                                                          debug_layer_id,
                                                          h,
                                                          i);
                } else if (dot_fn && mul_mat_fn && softmax_compute_fn) {
                    if (i == 0) {
                        ck_attention_trace("ggml_compute_regular", debug_layer_id, h);
                    }
                    attention_query_full_ggml_compute_regular(q_vec,
                                                              k_head,
                                                              v_cols,
                                                              token_count,
                                                              head_dim,
                                                              aligned_head_dim,
                                                              scale,
                                                              score_row,
                                                              prob_row,
                                                              out_vec,
                                                              dot_fn,
                                                              mul_mat_fn,
                                                              softmax_compute_fn);
                } else
#endif
                {
                    if (i == 0) {
                        ck_attention_trace("ggml_regular", debug_layer_id, h);
                    }
                    attention_query_full_ggml_regular(q_vec,
                                                      k_head,
                                                      v_cols,
                                                      token_count,
                                                      head_dim,
                                                      aligned_head_dim,
                                                      scale,
                                                      score_row,
                                                      out_vec,
                                                      debug_layer_id,
                                                      h,
                                                      i);
                }
            }
        }
        return;
    }

#ifndef CK_SERIAL_ATTENTION
#pragma omp parallel for schedule(static) if(num_heads > 1)
#endif
    for (int h = 0; h < num_heads; ++h) {
        float *score_row = score_rows + (size_t) h * (size_t) token_count;
        float *v_cols = v_columns + (size_t) h * (size_t) head_dim * (size_t) token_count;
        const int kv_head = (int) ((long long) h * (long long) num_kv_heads / (long long) num_heads);
        const float *k_head = k + (size_t) kv_head * kv_head_stride;
        const float *v_head = v + (size_t) kv_head * kv_head_stride;

        if (v_cols) {
            for (int d = 0; d < head_dim; ++d) {
                float *dst_col = v_cols + (size_t) d * (size_t) token_count;
                for (int j = 0; j < token_count; ++j) {
                    dst_col[j] = v_head[(size_t) j * (size_t) aligned_head_dim + (size_t) d];
                }
            }
        }

        for (int i = 0; i < token_count; ++i) {
            const float *q_vec = q + qkv_index(h, i, 0, token_count, aligned_head_dim);
            float *out_vec = output + qkv_index(h, i, 0, token_count, aligned_head_dim);
            attention_query_full_ggml_regular(q_vec,
                                              k_head,
                                              v_cols,
                                              token_count,
                                              head_dim,
                                              aligned_head_dim,
                                              scale,
                                              score_row,
                                              out_vec,
                                              -1,
                                              h,
                                              i);
        }
    }
}

void attention_forward_full_head_major_gqa_ggml_strided(const float *q,
                                                        const float *k,
                                                        const float *v,
                                                        float *output,
                                                        int num_heads,
                                                        int num_kv_heads,
                                                        int num_tokens,
                                                        int head_dim,
                                                        int aligned_head_dim,
                                                        int kv_stride_tokens)
{
    if (num_heads <= 0 || num_tokens <= 0 || head_dim <= 0 ||
        (size_t) num_heads > SIZE_MAX / (size_t) num_tokens ||
        (size_t) head_dim > SIZE_MAX / (size_t) num_tokens) {
        return;
    }
    const size_t score_elements = (size_t) num_heads * (size_t) num_tokens;
    const size_t columns_per_head = (size_t) head_dim * (size_t) num_tokens;
    if ((size_t) num_heads > SIZE_MAX / columns_per_head) return;
    const size_t column_elements = (size_t) num_heads * columns_per_head;
    if (score_elements > SIZE_MAX - column_elements ||
        score_elements + column_elements > SIZE_MAX - (size_t) num_tokens) return;
    const size_t total_elements = score_elements + column_elements + (size_t) num_tokens;
    if (total_elements > SIZE_MAX / sizeof(float)) return;
    float *workspace = (float *) malloc(total_elements * sizeof(float));
    if (!workspace) return;
    float *score_rows = workspace;
    float *v_columns = score_rows + score_elements;
    float *probability_row = v_columns + column_elements;
    attention_forward_full_head_major_gqa_ggml_strided_workspace(
        q, k, v, output, num_heads, num_kv_heads, num_tokens, head_dim,
        aligned_head_dim, kv_stride_tokens,
        score_rows, score_elements * sizeof(float),
        v_columns, column_elements * sizeof(float),
        probability_row, (size_t) num_tokens * sizeof(float));
    free(workspace);
}

static inline int ck_llama_kv_pad_256(int live_tokens, int capacity)
{
    if (live_tokens <= 0 || capacity < live_tokens) return 0;
    int padded = live_tokens < 256 ? 256 : ((live_tokens + 255) / 256) * 256;
    return padded < capacity ? padded : capacity;
}

#if defined(__AVX512F__)
static inline __m512 ck_llama_regular_round_f16x16(__m512 value)
{
    return _mm512_cvtph_ps(_mm512_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT));
}
#endif

static inline float ck_llama_regular_dot_f16(const float *a, const float *b, int count)
{
    int i = 0;
#if defined(__AVX512F__)
    __m512 acc[4] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps()
    };
    for (; i + 64 <= count; i += 64) {
        for (int lane = 0; lane < 4; ++lane) {
            acc[lane] = _mm512_fmadd_ps(
                ck_llama_regular_round_f16x16(_mm512_loadu_ps(a + i + lane * 16)),
                ck_llama_regular_round_f16x16(_mm512_loadu_ps(b + i + lane * 16)),
                acc[lane]);
        }
    }
    acc[0] = _mm512_add_ps(acc[0], acc[2]);
    acc[1] = _mm512_add_ps(acc[1], acc[3]);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc[0], acc[1]));
#elif defined(__AVX__)
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };
    for (; i + 32 <= count; i += 32) {
        for (int lane = 0; lane < 4; ++lane) {
#if defined(__FMA__)
            acc[lane] = _mm256_fmadd_ps(
                _mm256_cvtph_ps(_mm256_cvtps_ph(
                    _mm256_loadu_ps(a + i + lane * 8), _MM_FROUND_TO_NEAREST_INT)),
                _mm256_cvtph_ps(_mm256_cvtps_ph(
                    _mm256_loadu_ps(b + i + lane * 8), _MM_FROUND_TO_NEAREST_INT)),
                acc[lane]);
#else
            acc[lane] = _mm256_add_ps(acc[lane], _mm256_mul_ps(
                _mm256_cvtph_ps(_mm256_cvtps_ph(
                    _mm256_loadu_ps(a + i + lane * 8), _MM_FROUND_TO_NEAREST_INT)),
                _mm256_cvtph_ps(_mm256_cvtps_ph(
                    _mm256_loadu_ps(b + i + lane * 8), _MM_FROUND_TO_NEAREST_INT))));
#endif
        }
    }
    acc[0] = _mm256_add_ps(acc[0], acc[2]);
    acc[1] = _mm256_add_ps(acc[1], acc[3]);
    const __m256 merged = _mm256_add_ps(acc[0], acc[1]);
    __m128 halves = _mm_add_ps(
        _mm256_extractf128_ps(merged, 1), _mm256_castps256_ps128(merged));
    halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    halves = _mm_add_ss(halves, _mm_movehdup_ps(halves));
    float sum = _mm_cvtss_f32(halves);
#else
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (; i + 4 <= count; i += 4) {
        for (int lane = 0; lane < 4; ++lane) {
            const float av = CK_FP16_TO_FP32(CK_FP32_TO_FP16(a[i + lane]));
            const float bv = CK_FP16_TO_FP32(CK_FP32_TO_FP16(b[i + lane]));
            sums[lane] = fmaf(av, bv, sums[lane]);
        }
    }
    float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
#endif
    for (; i < count; ++i) {
        const float av = CK_FP16_TO_FP32(CK_FP32_TO_FP16(a[i]));
        const float bv = CK_FP16_TO_FP32(CK_FP32_TO_FP16(b[i]));
        sum = fmaf(av, bv, sum);
    }
    return sum;
}

static inline float ck_llama_regular_gemm_f16(
    const float *probability, const float *value_column, int count)
{
    int i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        acc = _mm512_fmadd_ps(
            ck_llama_regular_round_f16x16(_mm512_loadu_ps(value_column + i)),
            ck_llama_regular_round_f16x16(_mm512_loadu_ps(probability + i)), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= count; i += 8) {
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(
            _mm256_cvtph_ps(_mm256_cvtps_ph(
                _mm256_loadu_ps(value_column + i), _MM_FROUND_TO_NEAREST_INT)),
            _mm256_cvtph_ps(_mm256_cvtps_ph(
                _mm256_loadu_ps(probability + i), _MM_FROUND_TO_NEAREST_INT)), acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(
            _mm256_cvtph_ps(_mm256_cvtps_ph(
                _mm256_loadu_ps(value_column + i), _MM_FROUND_TO_NEAREST_INT)),
            _mm256_cvtph_ps(_mm256_cvtps_ph(
                _mm256_loadu_ps(probability + i), _MM_FROUND_TO_NEAREST_INT))));
#endif
    }
    __m128 halves = _mm_add_ps(
        _mm256_extractf128_ps(acc, 1), _mm256_castps256_ps128(acc));
    halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    halves = _mm_add_ss(halves, _mm_movehdup_ps(halves));
    float sum = _mm_cvtss_f32(halves);
#else
    float sum = 0.0f;
#endif
    for (; i < count; ++i) {
        const float value = CK_FP16_TO_FP32(CK_FP32_TO_FP16(value_column[i]));
        const float probability_value = CK_FP16_TO_FP32(CK_FP32_TO_FP16(probability[i]));
        sum = fmaf(value, probability_value, sum);
    }
    return sum;
}

static void ck_attention_llama_regular_query(
    const float *query, const float *key_head, const float *value_columns,
    float *output, float *scores, float *scaled_scores,
    int live_tokens, int padded_tokens, int query_position,
    int head_dim, int aligned_head_dim, int sliding_window,
    int batched_prefill, int skip_masked_value_vectors)
{
    const int first = sliding_window > 0 && query_position >= sliding_window
        ? query_position - sliding_window + 1 : 0;
    const int last = query_position < live_tokens ? query_position : live_tokens - 1;
    for (int token = 0; token < padded_tokens; ++token) scores[token] = -INFINITY;
    for (int token = first; token <= last; ++token) {
        const float *key = key_head + (size_t)token * (size_t)aligned_head_dim;
        scores[token] = batched_prefill
            ? ck_llama_regular_gemm_f16(query, key, head_dim)
            : ck_llama_regular_dot_f16(query, key, head_dim);
    }

    memcpy(scaled_scores, scores, (size_t)padded_tokens * sizeof(float));
    const float scale = 1.0f / sqrtf((float)head_dim);
    ck_vec_scale_f32_inplace(scaled_scores, padded_tokens, scale);
    const float maximum = ck_vec_max_f32_contig(scaled_scores, padded_tokens);
    const double total = ck_ggml_vec_soft_max_row(
        padded_tokens, scores, scaled_scores, maximum);
    if (total > 0.0) {
        ck_vec_scale_f32_inplace(scores, padded_tokens, (float)(1.0 / total));
        int value_begin = 0;
        int value_end = padded_tokens;
        if (skip_masked_value_vectors) {
            /* Keep full vector groups and the original accumulator lanes.
             * Products in omitted groups are exactly zero. */
            const int vector_group = batched_prefill ? 16 : 64;
            value_begin = first & ~(vector_group - 1);
            if (batched_prefill && padded_tokens % 16 == 0) {
                value_end = (last | 15) + 1;
            }
        }
        for (int dim = 0; dim < head_dim; ++dim) {
            const float *column = value_columns + (size_t)dim * (size_t)padded_tokens;
            output[dim] = batched_prefill
                ? ck_llama_regular_gemm_f16(
                    scores + value_begin, column + value_begin, value_end - value_begin)
                : ck_llama_regular_dot_f16(
                    scores + value_begin, column + value_begin, value_end - value_begin);
        }
    } else {
        memset(output, 0, (size_t)head_dim * sizeof(float));
    }
    for (int dim = head_dim; dim < aligned_head_dim; ++dim) output[dim] = 0.0f;
}

static void ck_attention_llama_regular_impl(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int query_tokens, int live_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes,
    int batched_prefill, int prefill_phase_arithmetic)
{
    if (!q || !k || !v || !output || !scores || !value_columns || !scaled_scores ||
        num_heads <= 0 || num_kv_heads <= 0 || query_tokens <= 0 || live_tokens <= 0 ||
        head_dim <= 0 || aligned_head_dim < head_dim || kv_stride_tokens < live_tokens) return;
    size_t scratch_capacity = scores_bytes / sizeof(float);
    const size_t scaled_capacity = scaled_scores_bytes / sizeof(float);
    const size_t value_capacity = value_columns_bytes /
        ((size_t)head_dim * sizeof(float));
    if (scaled_capacity < scratch_capacity) scratch_capacity = scaled_capacity;
    if (value_capacity < scratch_capacity) scratch_capacity = value_capacity;
    if (!batched_prefill && (size_t)kv_stride_tokens < scratch_capacity) {
        scratch_capacity = (size_t)kv_stride_tokens;
    }
    const int padded = scratch_capacity > (size_t)INT_MAX ? 0 :
        ck_llama_kv_pad_256(live_tokens, (int)scratch_capacity);
    if (padded <= 0 || scores_bytes < (size_t)padded * sizeof(float) ||
        scaled_scores_bytes < (size_t)padded * sizeof(float) ||
        value_columns_bytes < (size_t)head_dim * (size_t)padded * sizeof(float)) return;

    const size_t kv_head_stride = (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    const int debug_layer_id = ck_attention_vec_dump_enabled()
        ? ck_attention_vec_dump_next_layer_id() : -1;
    const int mask_start = sliding_window > 0 && live_tokens > sliding_window
        ? (live_tokens - sliding_window) & ~63 : 0;
    const int try_compact_decode =
        !batched_prefill && debug_layer_id < 0 && mask_start > 0 &&
        sliding_window <= live_tokens / 2 && fegetround() == FE_TONEAREST;
    int packed_kv_head = -1;
    int skip_masked_values = 0;
    for (int head = 0; head < num_heads; ++head) {
        const int kv_head = (int)((long long)head * num_kv_heads / num_heads);
        const float *key_head = k + (size_t)kv_head * kv_head_stride;
        const float *value_head = v + (size_t)kv_head * kv_head_stride;
        if (kv_head != packed_kv_head) {
            /* A contiguous scan is cheaper than transposing the masked
             * prefix on each decode step. Keep full packing when rounding
             * any omitted value to FP16 can produce a nonfinite operand. */
            skip_masked_values = try_compact_decode;
            if (skip_masked_values) {
                for (int token = 0; token < mask_start; ++token) {
                    const float *row = value_head + (size_t)token * (size_t)aligned_head_dim;
                    for (int dim = 0; dim < head_dim; ++dim) {
                        skip_masked_values &= fabsf(row[dim]) <= 65504.0f;
                    }
                }
            }
            for (int dim = 0; dim < head_dim; ++dim) {
                float *column = value_columns + (size_t)dim * (size_t)padded;
                int token = skip_masked_values ? mask_start : 0;
                for (; token < live_tokens; ++token) {
                    column[token] = value_head[(size_t)token * aligned_head_dim + dim];
                }
                for (; token < padded; ++token) column[token] = 0.0f;
            }
            packed_kv_head = kv_head;
        }
        for (int query = 0; query < query_tokens; ++query) {
            const int position = batched_prefill ? query : live_tokens - 1;
            ck_attention_llama_regular_query(
                q + ((size_t)head * query_tokens + query) * aligned_head_dim,
                key_head, value_columns,
                output + ((size_t)head * query_tokens + query) * aligned_head_dim,
                scores, scaled_scores, live_tokens, padded, position,
                head_dim, aligned_head_dim, sliding_window, prefill_phase_arithmetic, skip_masked_values);
            if (debug_layer_id >= 0 &&
                ck_attention_vec_dump_should_emit(debug_layer_id, head, query)) {
                ck_attention_vec_dump_selected_query(
                    scaled_scores, scores,
                    output + ((size_t)head * query_tokens + query) * aligned_head_dim,
                    value_columns, padded, head_dim,
                    debug_layer_id, head, query);
            }
        }
    }
}

typedef struct {
    const float *q;
    const float *k;
    const float *value_columns;
    float *output;
    float *scores;
    float *scaled_scores;
    int num_heads;
    int num_kv_heads;
    int num_tokens;
    int head_dim;
    int aligned_head_dim;
    int kv_stride_tokens;
    int sliding_window;
    int padded;
    int skip_masked_value_vectors;
    _Alignas(CK_CACHE_LINE) atomic_int next_job;
} ck_llama_regular_prefill_args_t;

static void ck_llama_regular_prefill_work(int ith, int nth, void *opaque)
{
    ck_llama_regular_prefill_args_t *a =
        (ck_llama_regular_prefill_args_t *)opaque;
    float *worker_scores = a->scores + (size_t)ith * (size_t)a->padded;
    float *worker_scaled =
        a->scaled_scores + (size_t)ith * (size_t)a->padded;
    const size_t worker_kv_stride =
        (size_t)a->kv_stride_tokens * (size_t)a->aligned_head_dim;
    const int jobs = a->num_heads * a->num_tokens;
    const int skip_masked_values = a->skip_masked_value_vectors && fegetround() == FE_TONEAREST;
    (void)nth;
    /* Query rows are independent, but their cost grows with the causal
     * prefix. Dynamic claims keep asymmetric workers balanced while each
     * worker retains exclusive ownership of its score scratch. */
    for (;;) {
        const int job = atomic_fetch_add_explicit(
            &a->next_job, 1, memory_order_relaxed);
        if (job >= jobs) break;
        const int head = job / a->num_tokens;
        const int query = job - head * a->num_tokens;
        const int kv_head =
            (int)((long long)head * a->num_kv_heads / a->num_heads);
        ck_attention_llama_regular_query(
            a->q + ((size_t)head * a->num_tokens + query) * a->aligned_head_dim,
            a->k + (size_t)kv_head * worker_kv_stride,
            a->value_columns +
                (size_t)kv_head * (size_t)a->head_dim * (size_t)a->padded,
            a->output +
                ((size_t)head * a->num_tokens + query) * a->aligned_head_dim,
            worker_scores, worker_scaled, a->num_tokens, a->padded, query,
            a->head_dim, a->aligned_head_dim, a->sliding_window, 1, skip_masked_values);
    }
}

void attention_forward_causal_head_major_gqa_llama_regular_strided_sliding_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes)
{
    if (!q || !k || !v || !output || !scores || !value_columns || !scaled_scores ||
        num_heads <= 0 || num_kv_heads <= 0 || num_tokens <= 0 || head_dim <= 0 ||
        aligned_head_dim < head_dim || kv_stride_tokens < num_tokens ||
        num_heads > INT_MAX / num_tokens) return;

    const size_t score_elements = scores_bytes / sizeof(float);
    const size_t scaled_elements = scaled_scores_bytes / sizeof(float);
    const size_t value_elements = value_columns_bytes / sizeof(float);
    if ((size_t)num_kv_heads > SIZE_MAX / (size_t)head_dim) return;
    const size_t value_rows = (size_t)num_kv_heads * (size_t)head_dim;
    const size_t value_capacity = value_rows > 0 ? value_elements / value_rows : 0;
    const size_t padded_size = num_tokens < 256
        ? 256 : (((size_t)num_tokens + 255) / 256) * 256;
    const int padded = padded_size > (size_t)INT_MAX ? 0 : (int)padded_size;

    /* Older direct callers provide one score row and one value bank. Keep that
     * ABI usable while generated v8 runtimes provide the parallel workspace. */
    if (padded <= 0 || value_capacity < (size_t)padded ||
        score_elements < (size_t)padded * 2 ||
        scaled_elements < (size_t)padded * 2 ||
        value_elements < value_rows * (size_t)padded) {
        ck_attention_llama_regular_impl(
            q, k, v, output, num_heads, num_kv_heads, num_tokens, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens, sliding_window,
            scores, scores_bytes, value_columns, value_columns_bytes,
            scaled_scores, scaled_scores_bytes, 1, 1);
        return;
    }

    if (ck_attention_vec_dump_enabled()) {
        ck_attention_llama_regular_impl(
            q, k, v, output, num_heads, num_kv_heads, num_tokens, num_tokens,
            head_dim, aligned_head_dim, kv_stride_tokens, sliding_window,
            scores, (size_t)padded * sizeof(float),
            value_columns, (size_t)head_dim * (size_t)padded * sizeof(float),
            scaled_scores, (size_t)padded * sizeof(float), 1, 1);
        return;
    }

    const size_t kv_head_stride =
        (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    const int check_values = sliding_window > 0 && sliding_window <= padded / 2;
    int values_fit_f16 = 1;
    for (int kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
        const float *value_head = v + (size_t)kv_head * kv_head_stride;
        float *packed_head = value_columns +
            (size_t)kv_head * (size_t)head_dim * (size_t)padded;
        for (int dim = 0; dim < head_dim; ++dim) {
            float *column = packed_head + (size_t)dim * (size_t)padded;
            int token = 0;
            for (; token < num_tokens; ++token) {
                const float value =
                    value_head[(size_t)token * (size_t)aligned_head_dim + (size_t)dim];
                column[token] = value;
                if (check_values) values_fit_f16 &= fabsf(value) <= 65504.0f;
            }
            for (; token < padded; ++token) column[token] = 0.0f;
        }
    }

    ck_llama_regular_prefill_args_t args = {
        .q = q,
        .k = k,
        .value_columns = value_columns,
        .output = output,
        .scores = scores,
        .scaled_scores = scaled_scores,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .num_tokens = num_tokens,
        .head_dim = head_dim,
        .aligned_head_dim = aligned_head_dim,
        .kv_stride_tokens = kv_stride_tokens,
        .sliding_window = sliding_window,
        .padded = padded,
        /* Masked zeros still multiply the stored values in the full path.
         * Preserve that behavior if any value can become nonfinite in FP16. */
        .skip_masked_value_vectors = check_values && values_fit_f16,
    };
    atomic_init(&args.next_job, 0);

    size_t scratch_lanes = score_elements / (size_t)padded;
    const size_t scaled_lanes = scaled_elements / (size_t)padded;
    if (scaled_lanes < scratch_lanes) scratch_lanes = scaled_lanes;
    int active = scratch_lanes > (size_t)INT_MAX ? INT_MAX : (int)scratch_lanes;
    const int jobs = num_heads * num_tokens;
    if (active > jobs) active = jobs;
    ck_threadpool_t *pool = ck_threadpool_global();
    const int pool_threads = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > pool_threads) active = pool_threads;
    if (active < 1) active = 1;
    if (pool && active > 1) {
        ck_threadpool_dispatch_n(pool, active, ck_llama_regular_prefill_work, &args);
    } else {
        ck_llama_regular_prefill_work(0, 1, &args);
    }
}

void attention_forward_decode_head_major_gqa_llama_regular_sliding_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int live_tokens, int kv_stride_tokens,
    int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes)
{
    ck_attention_llama_regular_impl(
        q, k, v, output, num_heads, num_kv_heads, 1, live_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, sliding_window,
        scores, scores_bytes, value_columns, value_columns_bytes,
        scaled_scores, scaled_scores_bytes, 0, 0);
}

/* Decode-shaped continuation of a prefill chunk. Positions and cache reads
 * remain decode-local, while score and probability/value reductions retain
 * the selected batched-prefill arithmetic contract. Ordinary decode retains
 * its own matvec reduction order. */
void attention_forward_decode_head_major_gqa_llama_regular_sliding_prefill_phase_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int live_tokens, int kv_stride_tokens,
    int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    float *value_columns, size_t value_columns_bytes,
    float *scaled_scores, size_t scaled_scores_bytes)
{
    ck_attention_llama_regular_impl(
        q, k, v, output, num_heads, num_kv_heads, 1, live_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens, sliding_window,
        scores, scores_bytes, value_columns, value_columns_bytes,
        scaled_scores, scaled_scores_bytes, 0, 1);
}

/**
 * Flash attention decode (single token attends to KV cache)
 * @test test_flash_attention.py::TestFlashAttention::test_flash_decode
 * @test test_kv_cache_attention.py::TestKVCacheAttention::test_flash_decode
 * @test test_fused_attention_decode.py::TestFusedAttentionDecode::test_flash_decode
 * @test test_attention.py::TestAttentionForward::test_flash_decode
 *
 * Single query token attends to kv_tokens in KV cache.
 * Uses true flash attention from attention_flash_true.c.
 *
 * After changes: make test && make llamacpp-parity-full
 */
void attention_forward_decode_head_major_gqa_flash(const float *q_token,
                                                   const float *k_cache,
                                                   const float *v_cache,
                                                   float *out_token,
                                                   int num_heads,
                                                   int num_kv_heads,
                                                   int kv_tokens,
                                                   int cache_capacity,
                                                   int head_dim,
                                                   int aligned_head_dim)
{
    if (!q_token || !k_cache || !v_cache || !out_token) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        const float *k_head = k_cache + (size_t)kv_head * head_stride;
        const float *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

        attention_flash_decode(out_head,
                               q_head,
                               k_head,
                               v_head,
                               1,
                               kv_tokens,
                               1,
                               aligned_head_dim,
                               scale);
    }
}

/* A history-aware single query with the same online reduction used by the
 * selected causal prefill kernel. This is only used while continuing a
 * current-chunk-only prefill; ordinary decode keeps its existing contract. */
void attention_forward_decode_head_major_gqa_flash_prefill_phase(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 ||
        cache_capacity <= 0 || kv_tokens > cache_capacity ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }
    if ((size_t)cache_capacity > SIZE_MAX / (size_t)aligned_head_dim ||
        (size_t)num_kv_heads > SIZE_MAX /
            ((size_t)cache_capacity * (size_t)aligned_head_dim)) {
        return;
    }
    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int)((long long)h * num_kv_heads / num_heads);
        ck_attention_flash_query_auto(
            q_token + (size_t)h * aligned_head_dim,
            k_cache + (size_t)kv_head * head_stride,
            v_cache + (size_t)kv_head * head_stride,
            kv_tokens, head_dim, aligned_head_dim, scale,
            out_token + (size_t)h * aligned_head_dim);
    }
}


void attention_forward_decode_head_major_gqa_flash_gemma4(const float *q_token,
                                                          const float *k_cache,
                                                          const float *v_cache,
                                                          float *out_token,
                                                          int num_heads,
                                                          int num_kv_heads,
                                                          int kv_tokens,
                                                          int cache_capacity,
                                                          int head_dim,
                                                          int aligned_head_dim)
{
    if (!q_token || !k_cache || !v_cache || !out_token) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }

    const float scale = 1.0f;
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        const float *k_head = k_cache + (size_t)kv_head * head_stride;
        const float *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

        attention_flash_decode(out_head,
                               q_head,
                               k_head,
                               v_head,
                               1,
                               kv_tokens,
                               1,
                               aligned_head_dim,
                               scale);
    }
}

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
                                                         int aligned_head_dim)
{
    if (!q_chunk || !k_cache || !v_cache || !out_chunk) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || q_tokens <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }

    const float scale = 1.0f;
    const size_t cache_head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;
    const size_t q_head_stride = (size_t)q_tokens * (size_t)aligned_head_dim;

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *k_head = k_cache + (size_t)kv_head * cache_head_stride;
        const float *v_head = v_cache + (size_t)kv_head * cache_head_stride;
        for (int t = 0; t < q_tokens; ++t) {
            const float *q_head = q_chunk + (size_t)h * q_head_stride + (size_t)t * (size_t)aligned_head_dim;
            float *out_head = out_chunk + (size_t)h * q_head_stride + (size_t)t * (size_t)aligned_head_dim;
            attention_flash_decode(out_head,
                                   q_head,
                                   k_head,
                                   v_head,
                                   1,
                                   kv_tokens,
                                   1,
                                   aligned_head_dim,
                                   scale);
        }
    }
}

void attention_forward_decode_head_major_shared_kv_gemma4(const float *q_token,
                                                          const float *k_cache,
                                                          const float *v_cache,
                                                          float *out_token,
                                                          int num_heads,
                                                          int kv_tokens,
                                                          int cache_capacity,
                                                          int head_dim,
                                                          int aligned_head_dim)
{
    attention_forward_decode_head_major_gqa_flash_gemma4(
        q_token, k_cache, v_cache, out_token, num_heads, num_heads,
        kv_tokens, cache_capacity, head_dim, aligned_head_dim
    );
}

static void attention_forward_decode_head_major_gqa_flash_f16kv_impl(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim, enum ck_causal_precision precision)
{
    if (!q_token || !k_cache || !v_cache || !out_token) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim || num_heads % num_kv_heads) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;

    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        const float *k_head = k_cache + (size_t)kv_head * head_stride;
        const float *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

        if (precision) {
            attention_flash_query_causal_exact_prerounded_f16kv(
                q_head, k_head, v_head, kv_tokens, head_dim, aligned_head_dim, scale, out_head, precision, 0, NULL);
            continue;
        }
        attention_flash_query_causal_exact_f16kv(q_head,
                                                 k_head,
                                                 v_head,
                                                 kv_tokens,
                                                 head_dim,
                                                 aligned_head_dim,
                                                 scale,
                                                 out_head);
    }
}

void attention_forward_decode_head_major_gqa_flash_f16kv(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim)
{
    attention_forward_decode_head_major_gqa_flash_f16kv_impl(q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads, kv_tokens, cache_capacity, head_dim, aligned_head_dim, 0);
}

/* Split on absolute padded positions even when the caller retains only the
 * live suffix. Each head folds its nonempty partitions in ascending order. */
typedef struct {
    const float *query, *keys, *values;
    float *out;
    int heads, group, live, stride, dim, total, span;
} ck_fp32_partition_job;

static void ck_fp32_partition_work(int ith, int nth, void *data)
{
    const ck_fp32_partition_job *j = data;
    const int first = j->total - j->live;
    const float scale = 1.0f / sqrtf((float)j->dim);
    for (int h = ith; h < j->heads; h += nth) {
        const size_t base = (size_t)(h / j->group) * j->stride;
        float *dst = j->out + (size_t)h * j->dim;
        float peak = -INFINITY, weight = 0.0f;
        memset(dst, 0, j->dim * sizeof(float));
        for (int begin = first; begin < j->total; ) {
            int end = (begin / j->span + 1) * j->span;
            if (end > j->total) end = j->total;
            const size_t offset = (base + begin - first) * j->dim;
            float block[256], stats[2];
            attention_flash_query_causal_exact_prerounded_f16kv(
                j->query + (size_t)h * j->dim, j->keys + offset, j->values + offset,
                end - begin, j->dim, j->dim, scale, block, CK_CAUSAL_FP32_SCORE_SCALE, 0, stats);
            const float next = fmaxf(peak, stats[0]);
            const float a = expf(peak - next), b = expf(stats[0] - next);
            for (int i = 0; i < j->dim; ++i) dst[i] = dst[i] * a + block[i] * b;
            weight = weight * a + stats[1] * b;
            peak = next;
            begin = end;
        }
        const float inverse = 1.0f / weight;
        for (int i = 0; i < j->dim; ++i) dst[i] *= inverse;
    }
}

int ck_attention_decode_f16kv_fp32_partitioned(
    const float *query, const float *keys, const float *values, float *out,
    int heads, int kv_heads, int live, int stride, int dim, int total)
{
    if (!query || !keys || !values || !out || heads <= 0 || kv_heads <= 0 ||
        heads % kv_heads || live <= 0 || live > stride || live > total ||
        total > (1 << 24) || dim <= 0 || dim > 256)
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    ck_threadpool_t *pool = ck_threadpool_global();
    const int workers = pool ? ck_threadpool_n_threads(pool) : 1;
    const int padded = (total + 255) / 256 * 256;
    const int span = padded < 512 ? padded : (padded + workers - 1) / workers;
    ck_fp32_partition_job job = {query, keys, values, out, heads, heads / kv_heads,
                                 live, stride, dim, total, span};
    if (pool && workers > 1 && !ck_threadpool_in_dispatch(pool))
        ck_threadpool_dispatch(pool, ck_fp32_partition_work, &job);
    else
        ck_fp32_partition_work(0, 1, &job);
    return CK_ATTENTION_STATUS_OK;
}

void attention_forward_decode_head_major_gqa_flash_f16kv_fp32(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim)
{
    attention_forward_decode_head_major_gqa_flash_f16kv_impl(q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads, kv_tokens, cache_capacity, head_dim, aligned_head_dim, CK_CAUSAL_FP32_SCORE_SCALE);
}

void attention_forward_decode_head_major_gqa_flash_f16kv_fp32_prescale(const float *q_token,
                                                         const float *k_cache,
                                                         const float *v_cache,
                                                         float *out_token,
                                                         int num_heads,
                                                         int num_kv_heads,
                                                         int kv_tokens,
                                                         int cache_capacity,
                                                         int head_dim,
                                                         int aligned_head_dim)
{
    attention_forward_decode_head_major_gqa_flash_f16kv_impl(q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads, kv_tokens, cache_capacity, head_dim, aligned_head_dim, CK_CAUSAL_FP32_QUERY_SCALE);
}

typedef struct {
    const float *q_token;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    float *partials;
    int num_heads;
    int num_kv_heads;
    int kv_start;
    int kv_tokens;
    int cache_capacity;
    int head_dim;
    int aligned_head_dim;
    int split_chunks;
    int scheduled_chunks;
    int partition_tokens;
    float attention_scale;
} ck_attention_f16_split_args_t;

static inline float ck_attention_f16_reduce_expf(float value)
{
    return ck_attention_reference_expf(value);
}

static inline float ck_attention_dot_f16_llama(const uint16_t *x,
                                                const uint16_t *y,
                                                int n)
{
    int i = 0;
#if defined(__AVX512F__)
    // Match ggml's AVX-512 FP16-to-FP32 path: four 16-lane
    // accumulators per 64 values, then its fixed pairwise tree.
    __m512 sum0 = _mm512_setzero_ps();
    __m512 sum1 = _mm512_setzero_ps();
    __m512 sum2 = _mm512_setzero_ps();
    __m512 sum3 = _mm512_setzero_ps();
    const int n64 = n & ~63;
    for (; i < n64; i += 64) {
        const __m512 x0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i)));
        const __m512 y0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (y + i)));
        const __m512 x1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i + 16)));
        const __m512 y1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (y + i + 16)));
        const __m512 x2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i + 32)));
        const __m512 y2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (y + i + 32)));
        const __m512 x3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (x + i + 48)));
        const __m512 y3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (y + i + 48)));
        sum0 = _mm512_fmadd_ps(x0, y0, sum0);
        sum1 = _mm512_fmadd_ps(x1, y1, sum1);
        sum2 = _mm512_fmadd_ps(x2, y2, sum2);
        sum3 = _mm512_fmadd_ps(x3, y3, sum3);
    }
    sum0 = _mm512_add_ps(sum0, sum2);
    sum1 = _mm512_add_ps(sum1, sum3);
    sum0 = _mm512_add_ps(sum0, sum1);
    const float vector_result = _mm512_reduce_add_ps(sum0);
#elif defined(__AVX2__) && defined(__F16C__)
    // Match ggml_vec_dot_f16's AVX reduction contract: four independent
    // accumulators per 32 values, followed by its fixed pairwise tree.
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    const int n32 = n & ~31;
    for (; i < n32; i += 32) {
        const __m256 x0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i)));
        const __m256 y0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i)));
        const __m256 x1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 8)));
        const __m256 y1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 8)));
        const __m256 x2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 16)));
        const __m256 y2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 16)));
        const __m256 x3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i + 24)));
        const __m256 y3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i + 24)));
#if defined(__FMA__)
        sum0 = _mm256_fmadd_ps(x0, y0, sum0);
        sum1 = _mm256_fmadd_ps(x1, y1, sum1);
        sum2 = _mm256_fmadd_ps(x2, y2, sum2);
        sum3 = _mm256_fmadd_ps(x3, y3, sum3);
#else
        sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(x0, y0));
        sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(x1, y1));
        sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(x2, y2));
        sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(x3, y3));
#endif
    }
    sum0 = _mm256_add_ps(sum0, sum2);
    sum1 = _mm256_add_ps(sum1, sum3);
    sum0 = _mm256_add_ps(sum0, sum1);
    const __m128 pair = _mm_add_ps(
        _mm256_castps256_ps128(sum0),
        _mm256_extractf128_ps(sum0, 1));
    const __m128 half = _mm_hadd_ps(pair, pair);
    const float vector_result = _mm_cvtss_f32(_mm_hadd_ps(half, half));
#else
    const float vector_result = 0.0f;
#endif
    /* ggml_vec_dot_f16 stores the SIMD reduction in ggml_float (double) and
     * accumulates any scalar tail there. This matters for head dimensions
     * below or not divisible by the active ISA step (for example D=32 on
     * AVX-512 and padded D=80). */
    double result = (double) vector_result;
    for (; i < n; ++i) {
        const float product = CK_FP16_TO_FP32(x[i]) * CK_FP16_TO_FP32(y[i]);
        result += (double) product;
    }
    return (float) result;
}

static inline void ck_attention_scale_f16_llama(uint16_t *y, float scale, int n)
{
    int i = 0;
#if defined(__AVX512F__)
    const __m512 factor = _mm512_set1_ps(scale);
    for (; i + 63 < n; i += 64) {
        for (int lane = 0; lane < 4; ++lane) {
            const int offset = i + lane * 16;
            __m512 value = _mm512_cvtph_ps(
                _mm256_loadu_si256((const __m256i *) (y + offset)));
            value = _mm512_mul_ps(value, factor);
            _mm256_storeu_si256(
                (__m256i *) (y + offset), _mm512_cvtps_ph(value, 0));
        }
    }
#elif defined(__AVX2__) && defined(__F16C__)
    const __m256 factor = _mm256_set1_ps(scale);
    for (; i + 31 < n; i += 32) {
        for (int lane = 0; lane < 4; ++lane) {
            const int offset = i + lane * 8;
            __m256 value = _mm256_cvtph_ps(
                _mm_loadu_si128((const __m128i *) (y + offset)));
            value = _mm256_mul_ps(value, factor);
            _mm_storeu_si128(
                (__m128i *) (y + offset), _mm256_cvtps_ph(value, 0));
        }
    }
#endif
    for (; i < n; ++i) {
        const float value = CK_FP16_TO_FP32(y[i]);
        y[i] = CK_FP32_TO_FP16(value * scale);
    }
}

static inline void ck_attention_mad_f16_llama(uint16_t *y,
                                               const uint16_t *x,
                                               float scale,
                                               int n)
{
    int i = 0;
#if defined(__AVX512F__)
    const __m512 factor = _mm512_set1_ps(scale);
    for (; i + 63 < n; i += 64) {
        for (int lane = 0; lane < 4; ++lane) {
            const int offset = i + lane * 16;
            const __m512 xv = _mm512_cvtph_ps(
                _mm256_loadu_si256((const __m256i *) (x + offset)));
            __m512 yv = _mm512_cvtph_ps(
                _mm256_loadu_si256((const __m256i *) (y + offset)));
            yv = _mm512_fmadd_ps(xv, factor, yv);
            _mm256_storeu_si256(
                (__m256i *) (y + offset), _mm512_cvtps_ph(yv, 0));
        }
    }
#elif defined(__AVX2__) && defined(__F16C__)
    const __m256 factor = _mm256_set1_ps(scale);
    for (; i + 31 < n; i += 32) {
        for (int lane = 0; lane < 4; ++lane) {
            const int offset = i + lane * 8;
            const __m256 xv = _mm256_cvtph_ps(
                _mm_loadu_si128((const __m128i *) (x + offset)));
            __m256 yv = _mm256_cvtph_ps(
                _mm_loadu_si128((const __m128i *) (y + offset)));
#if defined(__FMA__)
            yv = _mm256_fmadd_ps(xv, factor, yv);
#else
            yv = _mm256_add_ps(yv, _mm256_mul_ps(xv, factor));
#endif
            _mm_storeu_si128(
                (__m128i *) (y + offset), _mm256_cvtps_ph(yv, 0));
        }
    }
#endif
    for (; i < n; ++i) {
        const float product = CK_FP16_TO_FP32(x[i]) * scale;
        const float updated = CK_FP16_TO_FP32(y[i]) + product;
        y[i] = CK_FP32_TO_FP16(updated);
    }
}

#ifdef CK_F16_FP32_INPUT
/* FP16 keys with FP32 queries. The four streams and horizontal tree are
 * part of the numerical contract, including the remainder vector. */
static inline float ck_attention_dot_f16_f32(const uint16_t *k, const float *q, int n)
{
    int i = 0;
    double total = 0;
#if defined(__AVX512F__)
    __m512 a[4] = {0};
    for (; i + 64 <= n; i += 64) {
        for (int j = 0; j < 4; ++j) {
            const int t = i + j * 16;
            const __m512 key = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + t)));
            a[j] = _mm512_fmadd_ps(key, _mm512_loadu_ps(q + t), a[j]);
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 key = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + i)));
        a[0] = _mm512_fmadd_ps(key, _mm512_loadu_ps(q + i), a[0]);
    }
    total = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
#elif defined(__AVX__) && defined(__F16C__) && defined(__FMA__)
    __m256 a[4] = {0};
    for (; i + 8 <= n; i += 8) {
        const int j = i < (n & ~31) ? (i / 8) % 4 : 0;
        const __m256 key = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i)));
        a[j] = _mm256_fmadd_ps(key, _mm256_loadu_ps(q + i), a[j]);
    }
    const __m256 v = _mm256_add_ps(_mm256_add_ps(a[0], a[1]), _mm256_add_ps(a[2], a[3]));
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    total = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
#endif
    for (; i < n; ++i) total += (double)(CK_FP16_TO_FP32(k[i]) * q[i]);
    return (float)total;
}
#endif

static void ck_attention_f16_split_work(int ith, int nth, void *opaque)
{
    ck_attention_f16_split_args_t *args = (ck_attention_f16_split_args_t *) opaque;
    const int partial_stride = args->aligned_head_dim + 2;
    const int total_jobs = args->num_heads * args->scheduled_chunks;
    const int chunk_size =
        (args->partition_tokens + args->split_chunks - 1) / args->split_chunks;
    const size_t head_stride = (size_t) args->cache_capacity * (size_t) args->aligned_head_dim;
    const float scale = args->attention_scale;
#ifndef CK_F16_FP32_INPUT
    uint16_t *q_half = (uint16_t *) alloca((size_t) args->aligned_head_dim * sizeof(uint16_t));
    uint16_t *acc_half = (uint16_t *) alloca((size_t) args->aligned_head_dim * sizeof(uint16_t));

#endif
    for (int job = ith; job < total_jobs; job += nth) {
        const int h = job / args->scheduled_chunks;
        const int chunk = job % args->scheduled_chunks;
        const int kv_head = (int) ((long long) h * (long long) args->num_kv_heads /
                                   (long long) args->num_heads);
        const int begin = args->kv_start + chunk * chunk_size;
        const int end = begin < args->kv_tokens
            ? (begin + chunk_size < args->kv_tokens ? begin + chunk_size : args->kv_tokens)
            : begin;
        const float *q_head = args->q_token + (size_t) h * (size_t) args->aligned_head_dim;
        const uint16_t *k_head = args->k_cache + (size_t) kv_head * head_stride;
        const uint16_t *v_head = args->v_cache + (size_t) kv_head * head_stride;
        float *partial = args->partials + (size_t) job * (size_t) partial_stride;

#ifdef CK_F16_FP32_INPUT
        float *acc = partial + 2;
        memset(acc, 0, (size_t)args->head_dim * sizeof(float));
#else
        for (int d = 0; d < args->aligned_head_dim; ++d) {
            q_half[d] = CK_FP32_TO_FP16(q_head[d]);
            acc_half[d] = CK_FP32_TO_FP16(0.0f);
        }

#endif
        float sum = 0.0f;
        float max_score = -INFINITY;
        for (int j = begin; j < end; ++j) {
            const uint16_t *k_vec = k_head + (size_t) j * (size_t) args->aligned_head_dim;
            const uint16_t *v_vec = v_head + (size_t) j * (size_t) args->aligned_head_dim;
#ifdef CK_F16_FP32_INPUT
            const float dot = ck_attention_dot_f16_f32(k_vec, q_head, args->head_dim);
#else
            const float dot = ck_attention_dot_f16_llama(q_half, k_vec, args->head_dim);
#endif
            const float score = dot * scale;
            const float old_max = max_score;
            float max_scale = 1.0f;
            float value_scale = 1.0f;

            if (score > max_score) {
                max_score = score;
                max_scale = isfinite(old_max)
                    ? ck_attention_reference_expf(old_max - max_score)
                    : 0.0f;
#ifdef CK_F16_FP32_INPUT
                for (int d = 0; d < args->head_dim; ++d) acc[d] *= max_scale;
#else
                ck_attention_scale_f16_llama(acc_half, max_scale, args->head_dim);
#endif
            } else {
                value_scale = ck_attention_reference_expf(score - max_score);
            }

#ifdef CK_F16_FP32_INPUT
            for (int d = 0; d < args->head_dim; ++d)
                acc[d] = fmaf(CK_FP16_TO_FP32(v_vec[d]), value_scale, acc[d]);
#else
            ck_attention_mad_f16_llama(
                acc_half, v_vec, value_scale, args->head_dim);
#endif
#if defined(__INTEL_LLVM_COMPILER)
            sum = ck_attention_mul_add_rounded_f32(
                sum, max_scale, value_scale);
#else
            sum = fmaf(sum, max_scale, value_scale);
#endif
        }

        partial[0] = max_score;
        partial[1] = sum;
#ifndef CK_F16_FP32_INPUT
        for (int d = 0; d < args->head_dim; ++d) {
            partial[2 + d] = CK_FP16_TO_FP32(acc_half[d]);
        }
#endif
        for (int d = args->head_dim; d < args->aligned_head_dim; ++d) {
            partial[2 + d] = 0.0f;
        }
    }
}

static void attention_forward_decode_head_major_gqa_flash_f16cache_split_partitioned(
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
    int split_chunks,
    int partition_tokens,
    int kv_start,
    float attention_scale)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 ||
        cache_capacity <= 0 || kv_tokens > cache_capacity ||
        kv_start < 0 || kv_start >= kv_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim ||
        partition_tokens < kv_tokens - kv_start || !isfinite(attention_scale)) {
        return;
    }

    const int live_tokens = kv_tokens - kv_start;

    if (split_chunks < 1) {
        split_chunks = 1;
    }
    if (split_chunks > live_tokens) {
        split_chunks = live_tokens;
    }

    const int partial_stride = aligned_head_dim + 2;
    const size_t max_partial_bytes = 1024u * 1024u;
    while (split_chunks > 1 &&
           (size_t) num_heads * (size_t) split_chunks * (size_t) partial_stride * sizeof(float) >
               max_partial_bytes) {
        split_chunks = (split_chunks + 1) / 2;
    }

    const int chunk_size = (partition_tokens + split_chunks - 1) / split_chunks;
    const int scheduled_chunks = (live_tokens + chunk_size - 1) / chunk_size;
    const size_t resolved_count =
        (size_t) num_heads * (size_t) scheduled_chunks * (size_t) partial_stride;
    float *partials = (float *) alloca(resolved_count * sizeof(float));
    ck_attention_f16_split_args_t args = {
        .q_token = q_token,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .partials = partials,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .kv_start = kv_start,
        .kv_tokens = kv_tokens,
        .cache_capacity = cache_capacity,
        .head_dim = head_dim,
        .aligned_head_dim = aligned_head_dim,
        .split_chunks = split_chunks,
        .scheduled_chunks = scheduled_chunks,
        .partition_tokens = partition_tokens,
        .attention_scale = attention_scale,
    };

    ck_threadpool_t *pool = ck_threadpool_global();
    int active_threads = pool ? ck_threadpool_n_threads(pool) : 1;
    const int total_jobs = num_heads * scheduled_chunks;
    if (active_threads > total_jobs) {
        active_threads = total_jobs;
    }
    if (pool && active_threads > 1) {
        ck_threadpool_dispatch_n(pool, active_threads, ck_attention_f16_split_work, &args);
    } else {
        ck_attention_f16_split_work(0, 1, &args);
    }

    for (int h = 0; h < num_heads; ++h) {
        float *out_head = out_token + (size_t) h * (size_t) aligned_head_dim;
        float final_max = -INFINITY;
        float final_sum = 0.0f;
        for (int d = 0; d < aligned_head_dim; ++d) {
            out_head[d] = 0.0f;
        }

        for (int chunk = 0; chunk < scheduled_chunks; ++chunk) {
            const float *partial = partials +
                ((size_t) h * (size_t) scheduled_chunks + (size_t) chunk) * (size_t) partial_stride;
            const float chunk_max = partial[0];
            const float chunk_sum = partial[1];
            if (chunk_sum == 0.0f) {
                continue;
            }
            const float new_max = fmaxf(final_max, chunk_max);
            const float old_scale = isfinite(final_max)
                ? ck_attention_f16_reduce_expf(final_max - new_max)
                : 0.0f;
            const float chunk_scale =
                ck_attention_f16_reduce_expf(chunk_max - new_max);
            for (int d = 0; d < head_dim; ++d) {
                const float chunk_term = partial[2 + d] * chunk_scale;
                out_head[d] = fmaf(out_head[d], old_scale, chunk_term);
            }
#if defined(__INTEL_LLVM_COMPILER)
            const float scaled_chunk_sum = chunk_sum * chunk_scale;
            final_sum = fmaf(final_sum, old_scale, scaled_chunk_sum);
#else
            final_sum = fmaf(
                final_sum, old_scale, chunk_sum * chunk_scale);
#endif
            final_max = new_max;
        }

        if (final_sum > 0.0f) {
            const float inv_sum = 1.0f / final_sum;
            for (int d = 0; d < head_dim; ++d) {
                out_head[d] *= inv_sum;
            }
        }
    }
}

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
                                                                  int split_chunks)
{
    const int partition_alignment = 256;
    const int partition_tokens =
        ((kv_tokens + partition_alignment - 1) / partition_alignment) * partition_alignment;
    attention_forward_decode_head_major_gqa_flash_f16cache_split_partitioned(
        q_token, k_cache, v_cache, out_token,
        num_heads, num_kv_heads, kv_tokens, cache_capacity,
        head_dim, aligned_head_dim, split_chunks, partition_tokens, 0,
        ck_attention_strict_scale_f32(head_dim));
}

static ck_attention_status_t ck_attention_forward_decode_f16cache_gemma4(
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
    int sliding_window,
    ck_attention_reduction_t reduction)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 ||
        cache_capacity <= 0 || kv_tokens > cache_capacity ||
        head_dim <= 0 || aligned_head_dim < head_dim || sliding_window < 0) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
#ifdef CK_F16_FP32_INPUT
    const ck_attention_reduction_t regular = CK_ATTN_REDUCTION_F16_REGULAR_FP32_INPUT_NOSCALE;
    const ck_attention_reduction_t online = CK_ATTN_REDUCTION_F16_ONLINE_FP32_INPUT_NOSCALE;
#else
    const ck_attention_reduction_t regular = CK_ATTN_REDUCTION_F16_REGULAR_NOSCALE;
    const ck_attention_reduction_t online = CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE;
#endif
    if (reduction == regular) {
        return attention_forward_decode_head_major_gqa_f16cache_regular_noscale(
            q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads,
            kv_tokens, cache_capacity, head_dim, aligned_head_dim, sliding_window);
    }
    if (reduction != online) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }
    const int kv_start = sliding_window > 0 && kv_tokens > sliding_window
        ? kv_tokens - sliding_window : 0;
    const int live_tokens = kv_tokens - kv_start;
    attention_forward_decode_head_major_gqa_flash_f16cache_split_partitioned(
        q_token, k_cache, v_cache, out_token,
        num_heads, num_kv_heads, kv_tokens, cache_capacity,
        head_dim, aligned_head_dim, 1, live_tokens, kv_start, 1.0f);
    return CK_ATTENTION_STATUS_OK;
}

enum {
    CK_REGULAR_DECODE_MAX_HEADS = 64,
    CK_REGULAR_DECODE_STAGE_FLOATS = 8192,
    CK_REGULAR_DECODE_MIN_WINDOW = 64,
    CK_REGULAR_DECODE_MIN_HEAD_DIM = 128,
    CK_REGULAR_DECODE_MIN_WORK = 131072,
    CK_REGULAR_DECODE_MAX_CACHED_SCORES = 16384,
};

typedef struct {
    const float *q;
    const uint16_t *k;
    const uint16_t *v;
    size_t kv_stride;
    size_t q_head_stride;
    int group_size;
    int first_token;
    int tokens;
    int head_dim;
    int stride;
    int reuse_scores;
} ck_regular_decode_args_t;

static ck_attention_status_t ck_attention_regular_decode_head(
    const ck_regular_decode_args_t *args, int head, float *out_head)
{
    const int head_dim = args->head_dim;
    const int aligned_head_dim = args->stride;
    const int first_token = args->first_token;
    const int kv_tokens = args->tokens;
    const size_t kv_offset = (size_t)(head / args->group_size) * args->kv_stride;
    const float *q_head = args->q + (size_t)head * args->q_head_stride;
    const uint16_t *k_head = args->k + kv_offset;
    const uint16_t *v_head = args->v + kv_offset;
#ifdef CK_F16_FP32_INPUT
    // Pinned GGML materializes masked scores and multiplies the transposed
    // FP16 values by FP32 probabilities with the same SIMD tree as QK.
    const int visible = kv_tokens - first_token;
    if (visible > CK_REGULAR_DECODE_MAX_CACHED_SCORES)
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    const int padded = (visible + 63) & ~63;
    float *scores = (float *)alloca((size_t)padded * sizeof(float));
    uint16_t *values = (uint16_t *)alloca((size_t)padded * sizeof(uint16_t));
    memset(values + visible, 0, (size_t)(padded - visible) * sizeof(uint16_t));
    float maximum = -INFINITY;
    for (int i = 0; i < visible; ++i) {
        scores[i] = ck_attention_dot_f16_f32(
            k_head + (size_t)(first_token + i) * aligned_head_dim, q_head, head_dim);
        if (scores[i] > maximum) maximum = scores[i];
    }
    for (int i = visible; i < padded; ++i) scores[i] = -INFINITY;
    double total = ck_ggml_vec_soft_max_row(padded, scores, scores, maximum);
    if (!(total > 0.0) || !isfinite(total) || !isfinite(maximum)) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const float scale = (float)(1.0 / total);
    for (int i = 0; i < visible; ++i) scores[i] *= scale;
    for (int d = 0; d < head_dim; ++d) {
        for (int i = 0; i < visible; ++i)
            values[i] = v_head[(size_t)(first_token + i) * aligned_head_dim + d];
        out_head[d] = ck_attention_dot_f16_f32(values, scores, padded);
    }
#else
    uint16_t *q_half = (uint16_t *)alloca((size_t)head_dim * sizeof(uint16_t));
    for (int d = 0; d < head_dim; ++d) q_half[d] = CK_FP32_TO_FP16(q_head[d]);

    const int visible = kv_tokens - first_token;
    /* Reuse the FP32 scores without changing either softmax reduction pass. */
    float *scores = args->reuse_scores && visible <= CK_REGULAR_DECODE_MAX_CACHED_SCORES
        ? (float *)alloca((size_t)visible * sizeof(float)) : NULL;
    float maximum = -INFINITY;
    for (int token = first_token; token < kv_tokens; ++token) {
        const float score = ck_attention_dot_f16_llama(
            q_half, k_head + (size_t) token * (size_t) aligned_head_dim, head_dim);
        if (scores) scores[token - first_token] = score;
        if (score > maximum) maximum = score;
    }
    if (!isfinite(maximum)) return CK_ATTENTION_STATUS_INVALID_ARGUMENT;

    double total = 0.0;
    for (int token = first_token; token < kv_tokens; ++token) {
        const float score = scores ? scores[token - first_token] : ck_attention_dot_f16_llama(
            q_half, k_head + (size_t) token * (size_t) aligned_head_dim, head_dim);
        total += (double) ck_attention_reference_expf(score - maximum);
    }
    if (!(total > 0.0) || !isfinite(total)) return CK_ATTENTION_STATUS_INVALID_ARGUMENT;

    for (int d = 0; d < head_dim; ++d) out_head[d] = 0.0f;
    for (int token = first_token; token < kv_tokens; ++token) {
        const float score = scores ? scores[token - first_token] : ck_attention_dot_f16_llama(
            q_half, k_head + (size_t) token * (size_t) aligned_head_dim, head_dim);
        const float probability = ck_attention_reference_expf(score - maximum) / (float) total;
        const float rounded_probability = CK_FP16_TO_FP32(CK_FP32_TO_FP16(probability));
        const uint16_t *v_row = v_head + (size_t) token * (size_t) aligned_head_dim;
        // Each channel keeps its original token-ordered FMA chain.
        int d = 0;
#if defined(__AVX512F__)
        const __m512 probability_lanes = _mm512_set1_ps(rounded_probability);
        for (; d + 16 <= head_dim; d += 16) {
            const __m512 values = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v_row + d)));
            const __m512 accum = _mm512_loadu_ps(out_head + d);
            _mm512_storeu_ps(out_head + d, _mm512_fmadd_ps(probability_lanes, values, accum));
        }
#elif defined(__F16C__) && defined(__FMA__)
        const __m256 probability_lanes = _mm256_set1_ps(rounded_probability);
        for (; d + 8 <= head_dim; d += 8) {
            const __m256 values = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v_row + d)));
            const __m256 accum = _mm256_loadu_ps(out_head + d);
            _mm256_storeu_ps(out_head + d, _mm256_fmadd_ps(probability_lanes, values, accum));
        }
#endif
        for (; d < head_dim; ++d) {
            out_head[d] = fmaf(rounded_probability, CK_FP16_TO_FP32(v_row[d]), out_head[d]);
        }
    }
#endif
    for (int d = head_dim; d < aligned_head_dim; ++d) out_head[d] = 0.0f;
    return CK_ATTENTION_STATUS_OK;
}

typedef struct {
    const ck_regular_decode_args_t *args;
    float *staged;
    ck_attention_status_t status[CK_REGULAR_DECODE_MAX_HEADS];
} ck_regular_decode_work_t;

static void ck_attention_regular_decode_work(int begin, int end, void *opaque)
{
    ck_regular_decode_work_t *work = opaque;
    for (int head = begin; head < end; ++head) {
        work->status[head] = ck_attention_regular_decode_head(
            work->args, head, work->staged + (size_t)head * (size_t)work->args->stride);
    }
}

static ck_attention_status_t ck_attention_regular_decode_parallel(
    const ck_regular_decode_args_t *args, float *out, int heads,
    ck_threadpool_t *pool, int active)
{
    float staged[CK_REGULAR_DECODE_STAGE_FLOATS];
    ck_regular_decode_work_t work = {.args = args, .staged = staged};
    ck_threadpool_parallel_for_n(pool, active, 0, heads, 1,
                                 ck_attention_regular_decode_work, &work);
    /* The serial provider publishes complete heads up to the first failure. */
    int published = 0;
    while (published < heads && work.status[published] == CK_ATTENTION_STATUS_OK) {
        ++published;
    }
    memcpy(out, staged, (size_t)published * (size_t)args->stride * sizeof(float));
    return published == heads ? CK_ATTENTION_STATUS_OK : work.status[published];
}

static int ck_attention_regular_decode_overlap(
    const void *a, size_t a_bytes, const void *b, size_t b_bytes)
{
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? y - x < a_bytes : x - y < b_bytes;
}

ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_regular_noscale(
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
    int sliding_window)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || num_heads % num_kv_heads != 0 ||
        kv_tokens <= 0 || cache_capacity <= 0 || kv_tokens > cache_capacity ||
        head_dim <= 0 || head_dim > 4096 || aligned_head_dim < head_dim ||
        sliding_window < 0 ||
        (size_t) cache_capacity > SIZE_MAX / (size_t) aligned_head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    const int first_token = sliding_window > 0 && kv_tokens > sliding_window
        ? kv_tokens - sliding_window : 0;
    const char *score_policy = getenv("CK_EXPERIMENT_REGULAR_FP16_CACHE_SCORES");
    const ck_regular_decode_args_t args = {
        .q = q_token, .k = k_cache, .v = v_cache,
        .kv_stride = (size_t)cache_capacity * (size_t)aligned_head_dim,
        .q_head_stride = (size_t)aligned_head_dim,
        .group_size = num_heads / num_kv_heads,
        .first_token = first_token, .tokens = kv_tokens,
        .head_dim = head_dim, .stride = aligned_head_dim,
        .reuse_scores = score_policy && strcmp(score_policy, "1") == 0,
    };
    if (num_heads > 1 && num_heads <= CK_REGULAR_DECODE_MAX_HEADS &&
        aligned_head_dim <= CK_REGULAR_DECODE_STAGE_FLOATS / num_heads &&
        kv_tokens - first_token >= CK_REGULAR_DECODE_MIN_WINDOW &&
        head_dim >= CK_REGULAR_DECODE_MIN_HEAD_DIM &&
        (uint64_t)num_heads * (uint64_t)(kv_tokens - first_token) * (uint64_t)head_dim >=
            CK_REGULAR_DECODE_MIN_WORK &&
        args.kv_stride <= SIZE_MAX / sizeof(uint16_t) / (size_t)num_kv_heads &&
        !ck_attention_threadpool_disabled()) {
        const size_t out_bytes = (size_t)num_heads * (size_t)aligned_head_dim * sizeof(float);
        const size_t cache_bytes = args.kv_stride * (size_t)num_kv_heads * sizeof(uint16_t);
        if (!ck_attention_regular_decode_overlap(out_token, out_bytes, q_token, out_bytes) &&
            !ck_attention_regular_decode_overlap(out_token, out_bytes, k_cache, cache_bytes) &&
            !ck_attention_regular_decode_overlap(out_token, out_bytes, v_cache, cache_bytes)) {
            ck_threadpool_t *pool = ck_threadpool_global();
            int active = ck_attention_thread_cap(pool);
            if (active > num_heads) active = num_heads;
            if (active > 1 && !ck_threadpool_in_dispatch(pool)) {
                return ck_attention_regular_decode_parallel(&args, out_token, num_heads, pool, active);
            }
        }
    }
    for (int head = 0; head < num_heads; ++head) {
        const ck_attention_status_t status = ck_attention_regular_decode_head(
            &args, head, out_token + (size_t)head * (size_t)aligned_head_dim);
        if (status != CK_ATTENTION_STATUS_OK) return status;
    }
    return CK_ATTENTION_STATUS_OK;
}

ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_gemma4_contract(
    const float *q_token, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction)
{
    return ck_attention_forward_decode_f16cache_gemma4(
        q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads,
        kv_tokens, cache_capacity, head_dim, aligned_head_dim, 0, reduction);
}

ck_attention_status_t attention_forward_decode_head_major_gqa_f16cache_sliding_gemma4_contract(
    const float *q_token, const uint16_t *k_cache, const uint16_t *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    ck_attention_reduction_t reduction)
{
    return ck_attention_forward_decode_f16cache_gemma4(
        q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads,
        kv_tokens, cache_capacity, head_dim, aligned_head_dim,
        sliding_window, reduction);
}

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
    ck_attention_reduction_t reduction)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 ||
        cache_capacity <= 0 || kv_tokens > cache_capacity ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    switch (reduction) {
    case CK_ATTN_REDUCTION_FP32_ONLINE:
        attention_forward_decode_head_major_gqa_flash_f16cache(
            q_token, k_cache, v_cache, out_token,
            num_heads, num_kv_heads, kv_tokens, cache_capacity,
            head_dim, aligned_head_dim);
        return CK_ATTENTION_STATUS_OK;

    case CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE: {
        const int partition_alignment = 256;
        const int partition_tokens =
            ((kv_tokens + partition_alignment - 1) / partition_alignment) * partition_alignment;
        const int split_chunks = partition_tokens >= 512 ? ck_get_num_threads() : 1;
        attention_forward_decode_head_major_gqa_flash_f16cache_split(
            q_token, k_cache, v_cache, out_token,
            num_heads, num_kv_heads, kv_tokens, cache_capacity,
            head_dim, aligned_head_dim, split_chunks);
        return CK_ATTENTION_STATUS_OK;
    }

    case CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE:
        attention_forward_decode_head_major_gqa_flash_f16cache_split(
            q_token, k_cache, v_cache, out_token,
            num_heads, num_kv_heads, kv_tokens, cache_capacity,
            head_dim, aligned_head_dim, 1);
        return CK_ATTENTION_STATUS_OK;

    default:
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }
}

typedef struct {
    const float *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    float *output;
    int num_heads;
    int num_kv_heads;
    int q_tokens;
    int past_tokens;
    int cache_capacity;
    int head_dim;
    int aligned_head_dim;
    int cache_is_bf16;
    int round_q_and_prob_f16;
    float attention_scale;
    ck_attention_prefill_schedule_t schedule;
    size_t q_head_stride;
    size_t output_head_stride;
    int block_bidirectional;
    int window;
} ck_attention_f16_prefill_qtile64_args_t;

typedef struct {
    _Alignas(64) int arrived;
    _Alignas(64) int phase;
    int lanes;
} ck_attention_gqa_team_barrier_t;

typedef struct {
    ck_attention_f16_prefill_qtile64_args_t base;
    float *shared_k_tiles;
    float *shared_v_tiles;
    ck_attention_gqa_team_barrier_t *barriers;
    unsigned char *worker_workspace;
    size_t worker_workspace_stride;
    int query_tile_size;
    int concurrent_query_tiles;
} ck_attention_f16_prefill_gqa_reuse_args_t;

static inline size_t ck_attention_align64_size(size_t value)
{
    return (value + 63u) & ~(size_t) 63u;
}

static size_t ck_attention_f16_prefill_gqa_reuse_worker_bytes(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int workers,
    int query_tile_size,
    int concurrent_query_tiles)
{
    if (num_heads <= 0 || num_kv_heads <= 0 ||
        num_heads % num_kv_heads != 0 || workers < num_kv_heads ||
        workers % num_kv_heads != 0 || head_dim <= 0 ||
        query_tile_size <= 0 || concurrent_query_tiles <= 0) {
        return 0;
    }
    const int lanes = workers / num_kv_heads;
    const int group_jobs =
        (num_heads / num_kv_heads) * concurrent_query_tiles;
    const size_t local_capacity =
        (size_t) (group_jobs + lanes - 1) / (size_t) lanes;
    size_t bytes = 0;
    bytes = ck_attention_align64_size(bytes) +
        3u * local_capacity * sizeof(int);
    bytes = ck_attention_align64_size(bytes) +
        local_capacity * (size_t) query_tile_size * (size_t) head_dim *
        sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        local_capacity * (size_t) query_tile_size * CK_GGML_FA_TILE_KV *
        sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        local_capacity * (size_t) query_tile_size * (size_t) head_dim *
        sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        local_capacity * (size_t) query_tile_size * sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        local_capacity * (size_t) query_tile_size * sizeof(float);
    return ck_attention_align64_size(bytes);
}

size_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_workspace_bytes(
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int workers,
    int query_tile_size,
    int concurrent_query_tiles)
{
    const size_t worker_bytes =
        ck_attention_f16_prefill_gqa_reuse_worker_bytes(
            num_heads, num_kv_heads, head_dim, workers,
            query_tile_size, concurrent_query_tiles);
    if (worker_bytes == 0) return 0;
    size_t bytes = 63u;
    bytes = ck_attention_align64_size(bytes) +
        (size_t) num_kv_heads * (size_t) head_dim * CK_GGML_FA_TILE_KV *
        sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        (size_t) num_kv_heads * CK_GGML_FA_TILE_KV * (size_t) head_dim *
        sizeof(float);
    bytes = ck_attention_align64_size(bytes) +
        (size_t) num_kv_heads * sizeof(ck_attention_gqa_team_barrier_t);
    bytes = ck_attention_align64_size(bytes) +
        (size_t) workers * worker_bytes;
    return bytes;
}

static inline void ck_attention_gqa_team_barrier_wait(
    ck_attention_gqa_team_barrier_t *barrier)
{
    const int phase = __atomic_load_n(&barrier->phase, __ATOMIC_RELAXED);
    if (__atomic_fetch_add(&barrier->arrived, 1, __ATOMIC_ACQ_REL) ==
        barrier->lanes - 1) {
        __atomic_store_n(&barrier->arrived, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&barrier->phase, phase + 1, __ATOMIC_RELEASE);
        return;
    }
    while (__atomic_load_n(&barrier->phase, __ATOMIC_ACQUIRE) == phase) {
#if defined(__i386__) || defined(__x86_64__)
        _mm_pause();
#endif
    }
}

static inline float ck_attention_u16_cache_to_f32(uint16_t value, int cache_is_bf16)
{
    return cache_is_bf16 ? bf16_to_float(value) : CK_FP16_TO_FP32(value);
}

#if defined(__AVX2__) && defined(__F16C__)
/* Widen eight adjacent half keys per load and transpose in registers.
 * No dot products or reduction steps are reordered. */
static inline void ck_attention_pack_f16_keys(float *dst, const uint16_t *src,
                                             int stride, int width)
{
    for (int t = 0; t < CK_GGML_FA_TILE_KV; t += 8) {
        for (int d = 0; d < width; d += 8) {
            __m256 rows[8], pairs[8], quad[8];
            for (int r = 0; r < 8; ++r) {
                const uint16_t *p = src + (size_t)(t + r) * stride + d;
                rows[r] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
            }
            for (int r = 0; r < 8; r += 2) {
                pairs[r] = _mm256_unpacklo_ps(rows[r], rows[r+1]);
                pairs[r+1] = _mm256_unpackhi_ps(rows[r], rows[r+1]);
            }
            for (int r = 0; r < 8; r += 4) {
                quad[r] = _mm256_shuffle_ps(pairs[r], pairs[r+2], 0x44);
                quad[r+1] = _mm256_shuffle_ps(pairs[r], pairs[r+2], 0xee);
                quad[r+2] = _mm256_shuffle_ps(pairs[r+1], pairs[r+3], 0x44);
                quad[r+3] = _mm256_shuffle_ps(pairs[r+1], pairs[r+3], 0xee);
            }
            for (int r = 0; r < 4; ++r) {
                float *row = dst + (size_t)(d+r) * CK_GGML_FA_TILE_KV + t;
                _mm256_storeu_ps(row, _mm256_permute2f128_ps(quad[r], quad[r+4], 0x20));
                _mm256_storeu_ps(row + 4 * CK_GGML_FA_TILE_KV,
                                 _mm256_permute2f128_ps(quad[r], quad[r+4], 0x31));
            }
        }
    }
}
#endif

/* For finite nonzero maxima the winning value is independent of lane
 * order. Keep the original first-zero tie rule and scalar exceptional path. */
static inline float ck_attention_tile_max(const float *row)
{
#if defined(__AVX2__)
    __m256 best = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < CK_GGML_FA_TILE_KV; i += 8) {
        /* An unordered lane retains the old maximum, like the scalar > test. */
        best = _mm256_max_ps(_mm256_loadu_ps(row + i), best);
    }
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(best), _mm256_extractf128_ps(best, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    const float value = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 0x55)));
    if (value != 0.0f) return value;
#endif
    return ck_vec_max_f32_contig(row, CK_GGML_FA_TILE_KV);
}

static void ck_attention_f16_prefill_qtile64_work(int ith, int nth, void *opaque)
{
    const ck_attention_f16_prefill_qtile64_args_t *args =
        (const ck_attention_f16_prefill_qtile64_args_t *) opaque;
    const int query_tiles =
        (args->q_tokens + CK_GGML_FA_TILE_Q - 1) / CK_GGML_FA_TILE_Q;
    const int total_jobs = args->num_heads * query_tiles;
    int job_begin = 0;
    int job_end = 0;

    if (args->schedule == CK_ATTN_PREFILL_SCHEDULE_KV_GROUP_QUERY_TILES &&
        nth >= args->num_kv_heads) {
        const int kv_group = (ith * args->num_kv_heads) / nth;
        const int worker_begin =
            (kv_group * nth + args->num_kv_heads - 1) / args->num_kv_heads;
        const int worker_end =
            ((kv_group + 1) * nth + args->num_kv_heads - 1) /
            args->num_kv_heads;
        const int lane = ith - worker_begin;
        const int lanes = worker_end - worker_begin;
        const int head_begin =
            (kv_group * args->num_heads + args->num_kv_heads - 1) /
            args->num_kv_heads;
        const int head_end =
            ((kv_group + 1) * args->num_heads + args->num_kv_heads - 1) /
            args->num_kv_heads;
        const int group_jobs = (head_end - head_begin) * query_tiles;
        job_begin = head_begin * query_tiles + (group_jobs * lane) / lanes;
        job_end = head_begin * query_tiles + (group_jobs * (lane + 1)) / lanes;
    } else if (args->schedule == CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES) {
        job_begin = (total_jobs * ith) / nth;
        job_end = (total_jobs * (ith + 1)) / nth;
    } else {
        const int head_begin = (args->num_heads * ith) / nth;
        const int head_end = (args->num_heads * (ith + 1)) / nth;
        job_begin = head_begin * query_tiles;
        job_end = head_end * query_tiles;
    }
    if (job_begin >= job_end) return;

    const int kv_tokens = args->past_tokens + args->q_tokens;
    const float scale = args->attention_scale != 0.0f
        ? args->attention_scale : ck_attention_strict_scale_f32(args->head_dim);
    const size_t kv_head_stride =
        (size_t) args->cache_capacity * (size_t) args->aligned_head_dim;

    float *q_tile = (float *) alloca(
        (size_t) CK_GGML_FA_TILE_Q * (size_t) args->head_dim * sizeof(float));
    float *k_tile = (float *) alloca(
        (size_t) args->head_dim * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
    float *v_tile = (float *) alloca(
        (size_t) CK_GGML_FA_TILE_KV * (size_t) args->head_dim * sizeof(float));
    float *kq = (float *) alloca(
        (size_t) CK_GGML_FA_TILE_Q * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
    float *vkq = (float *) alloca(
        (size_t) CK_GGML_FA_TILE_Q * (size_t) args->head_dim * sizeof(float));

    for (int job = job_begin; job < job_end; ++job) {
        const int h = job / query_tiles;
        const int iq = (job % query_tiles) * CK_GGML_FA_TILE_Q;
        const int kv_head =
            (int) ((long long) h * (long long) args->num_kv_heads /
                   (long long) args->num_heads);
        const uint16_t *k_head = args->k_cache + (size_t) kv_head * kv_head_stride;
        const uint16_t *v_head = args->v_cache + (size_t) kv_head * kv_head_stride;

        const int tile_rows =
            (args->q_tokens - iq) < CK_GGML_FA_TILE_Q
                ? (args->q_tokens - iq)
                : CK_GGML_FA_TILE_Q;
            float sum_row[CK_GGML_FA_TILE_Q];
            float max_row[CK_GGML_FA_TILE_Q];

            for (int tq = 0; tq < CK_GGML_FA_TILE_Q; ++tq) {
                sum_row[tq] = 0.0f;
                max_row[tq] = -INFINITY;
            }
            memset(q_tile, 0,
                   (size_t) CK_GGML_FA_TILE_Q * (size_t) args->head_dim * sizeof(float));
            memset(vkq, 0,
                   (size_t) CK_GGML_FA_TILE_Q * (size_t) args->head_dim * sizeof(float));

            for (int tq = 0; tq < tile_rows; ++tq) {
                const float *q_vec = args->q +
                    (size_t) h * args->q_head_stride +
                    (size_t) (iq + tq) * (size_t) args->aligned_head_dim;
                memcpy(q_tile + (size_t) tq * (size_t) args->head_dim,
                       q_vec,
                       (size_t) args->head_dim * sizeof(float));
                if (args->round_q_and_prob_f16) {
                    float *q_row = q_tile + (size_t) tq * (size_t) args->head_dim;
                    for (int d = 0; d < args->head_dim; ++d) {
                        q_row[d] = CK_FP16_TO_FP32(CK_FP32_TO_FP16(q_row[d]));
                    }
                }
            }

            /* Skip wholly masked future tiles in both passes. Keep the boundary
               tile intact so the row mask and reduction order stay unchanged. */
            const int key_limit = args->block_bidirectional
                ? kv_tokens : args->past_tokens + iq + tile_rows;
            for (int ik = 0; ik < key_limit; ik += CK_GGML_FA_TILE_KV) {
                const int kv_tile =
                    (kv_tokens - ik) < CK_GGML_FA_TILE_KV
                        ? (kv_tokens - ik)
                        : CK_GGML_FA_TILE_KV;
                memset(kq, 0,
                       (size_t) CK_GGML_FA_TILE_Q * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));

#if defined(__AVX2__) && defined(__F16C__)
                if (!args->cache_is_bf16 && kv_tile == CK_GGML_FA_TILE_KV &&
                    args->head_dim % 8 == 0) {
                    const size_t offset = (size_t)ik * args->aligned_head_dim;
                    ck_attention_pack_f16_keys(k_tile, k_head + offset,
                                               args->aligned_head_dim, args->head_dim);
                    ck_local_fp16_to_fp32_2d(v_head + offset, v_tile, kv_tile,
                                             args->head_dim, args->aligned_head_dim,
                                             args->head_dim);
                } else
#endif
                {
                    memset(k_tile, 0,
                           (size_t) args->head_dim * (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
                    memset(v_tile, 0,
                           (size_t) CK_GGML_FA_TILE_KV * (size_t) args->head_dim * sizeof(float));
                    for (int tk = 0; tk < kv_tile; ++tk) {
                        const uint16_t *k_vec = k_head +
                            (size_t) (ik + tk) * (size_t) args->aligned_head_dim;
                        const uint16_t *v_vec = v_head +
                            (size_t) (ik + tk) * (size_t) args->aligned_head_dim;
                        for (int d = 0; d < args->head_dim; ++d) {
                            k_tile[(size_t) d * (size_t) CK_GGML_FA_TILE_KV + (size_t) tk] =
                                ck_attention_u16_cache_to_f32(k_vec[d], args->cache_is_bf16);
                            v_tile[(size_t) tk * (size_t) args->head_dim + (size_t) d] =
                                ck_attention_u16_cache_to_f32(v_vec[d], args->cache_is_bf16);
                        }
                    }
                }

                ck_attention_matmul_f32_accum(
                    kq, q_tile, k_tile,
                    CK_GGML_FA_TILE_Q, args->head_dim, CK_GGML_FA_TILE_KV);
                ck_vec_scale_f32_inplace(
                    kq, CK_GGML_FA_TILE_Q * CK_GGML_FA_TILE_KV, scale);

                for (int tq = 0; tq < CK_GGML_FA_TILE_Q; ++tq) {
                    float *kq_row = kq +
                        (size_t) tq * (size_t) CK_GGML_FA_TILE_KV;
                    int visible = kv_tile;
                    if (tq >= tile_rows) {
                        visible = 0;
                    } else if (!args->block_bidirectional) {
                        const int causal = args->past_tokens + iq + tq + 1 - ik;
                        if (causal < visible) visible = causal > 0 ? causal : 0;
                    }
                    /* Preserve absolute KV tile boundaries during window rollover. */
                    if (args->window && visible) {
                        const int first = args->past_tokens + iq + tq + 1 - args->window - ik;
                        for (int tk = 0; tk < first && tk < visible; ++tk)
                            kq_row[tk] = -INFINITY;
                    }
                    for (int tk = visible; tk < CK_GGML_FA_TILE_KV; ++tk)
                        kq_row[tk] = -INFINITY;

                    const float tile_max = ck_attention_tile_max(kq_row);
                    if (tile_max == -INFINITY) {
                        memset(kq_row, 0,
                               (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
                        continue;
                    }

                    const float old_max = max_row[tq];
                    const float new_max = old_max > tile_max ? old_max : tile_max;
                    if (new_max > old_max) {
                        const float ms = ck_attention_reference_expf(old_max - new_max);
                        ck_vec_scale_f32_inplace(
                            vkq + (size_t) tq * (size_t) args->head_dim,
                            args->head_dim, ms);
                        sum_row[tq] *= ms;
                    }
                    max_row[tq] = new_max;
                    sum_row[tq] = (float) (
                        (double) sum_row[tq] +
                        ck_ggml_vec_soft_max_row(
                            CK_GGML_FA_TILE_KV, kq_row, kq_row, new_max));
                }

                if (!args->round_q_and_prob_f16) {
                    ck_attention_matmul_f32_accum(
                        vkq, kq, v_tile,
                        CK_GGML_FA_TILE_Q, CK_GGML_FA_TILE_KV, args->head_dim);
                }
            }

            if (args->round_q_and_prob_f16) {
                /* Global normalization is known only after every score tile; replay QK
                   into the existing tile scratch before FP16 probability conversion. */
                for (int ik = 0; ik < key_limit; ik += CK_GGML_FA_TILE_KV) {
                    const int kv_tile = kv_tokens - ik < CK_GGML_FA_TILE_KV
                        ? kv_tokens - ik : CK_GGML_FA_TILE_KV;
                    memset(k_tile, 0, (size_t) args->head_dim *
                           (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
                    memset(v_tile, 0, (size_t) CK_GGML_FA_TILE_KV *
                           (size_t) args->head_dim * sizeof(float));
                    memset(kq, 0, (size_t) CK_GGML_FA_TILE_Q *
                           (size_t) CK_GGML_FA_TILE_KV * sizeof(float));
                    for (int tk = 0; tk < kv_tile; ++tk) {
                        const uint16_t *k_vec = k_head +
                            (size_t) (ik + tk) * (size_t) args->aligned_head_dim;
                        const uint16_t *v_vec = v_head +
                            (size_t) (ik + tk) * (size_t) args->aligned_head_dim;
                        for (int d = 0; d < args->head_dim; ++d) {
                            k_tile[(size_t) d * (size_t) CK_GGML_FA_TILE_KV + (size_t) tk] =
                                ck_attention_u16_cache_to_f32(k_vec[d], args->cache_is_bf16);
                            v_tile[(size_t) tk * (size_t) args->head_dim + (size_t) d] =
                                ck_attention_u16_cache_to_f32(v_vec[d], args->cache_is_bf16);
                        }
                    }
                    ck_attention_matmul_f32_accum(
                        kq, q_tile, k_tile,
                        CK_GGML_FA_TILE_Q, args->head_dim, CK_GGML_FA_TILE_KV);
                    ck_vec_scale_f32_inplace(
                        kq, CK_GGML_FA_TILE_Q * CK_GGML_FA_TILE_KV, scale);
                    for (int tq = 0; tq < tile_rows; ++tq) {
                        const int last_valid_key = args->past_tokens + iq + tq;
                        for (int tk = 0; tk < kv_tile; ++tk) {
                            const int key = ik + tk;
                            float probability = 0.0f;
                            if (key <= last_valid_key && sum_row[tq] > 0.0f) {
                                probability = ck_attention_reference_expf(
                                    kq[(size_t) tq * (size_t) CK_GGML_FA_TILE_KV + (size_t) tk] -
                                    max_row[tq]) / sum_row[tq];
                            }
                            kq[(size_t) tq * (size_t) CK_GGML_FA_TILE_KV + (size_t) tk] =
                                CK_FP16_TO_FP32(CK_FP32_TO_FP16(probability));
                        }
                    }
                    ck_attention_matmul_f32_accum(
                        vkq, kq, v_tile,
                        CK_GGML_FA_TILE_Q, CK_GGML_FA_TILE_KV, args->head_dim);
                }
            }

            for (int tq = 0; tq < tile_rows; ++tq) {
                float *out_vec = args->output +
                    (size_t) h * args->output_head_stride +
                    (size_t) (iq + tq) * (size_t) args->aligned_head_dim;
                const float inv_sum = args->round_q_and_prob_f16 ? 1.0f :
                    (sum_row[tq] == 0.0f ? 0.0f : 1.0f / sum_row[tq]);
                for (int d = 0; d < args->head_dim; ++d) {
                    out_vec[d] =
                        vkq[(size_t) tq * (size_t) args->head_dim + (size_t) d] * inv_sum;
                }
                for (int d = args->head_dim; d < args->aligned_head_dim; ++d) {
                    out_vec[d] = 0.0f;
                }
        }
    }
}

static void ck_attention_f16_prefill_gqa_reuse_work(int ith, int nth, void *opaque)
{
    const ck_attention_f16_prefill_gqa_reuse_args_t *args =
        (const ck_attention_f16_prefill_gqa_reuse_args_t *) opaque;
    const ck_attention_f16_prefill_qtile64_args_t *base = &args->base;
    const int lanes = nth / base->num_kv_heads;
    const int kv_group = ith / lanes;
    const int lane = ith % lanes;
    const int heads_per_group = base->num_heads / base->num_kv_heads;
    const int head_begin = kv_group * heads_per_group;
    const int query_tiles =
        (base->q_tokens + args->query_tile_size - 1) / args->query_tile_size;
    const int kv_tokens = base->past_tokens + base->q_tokens;
    const float scale = ck_attention_strict_scale_f32(base->head_dim);
    const size_t kv_head_stride =
        (size_t) base->cache_capacity * (size_t) base->aligned_head_dim;
    const uint16_t *k_head =
        base->k_cache + (size_t) kv_group * kv_head_stride;
    const uint16_t *v_head =
        base->v_cache + (size_t) kv_group * kv_head_stride;
    float *shared_k = args->shared_k_tiles +
        (size_t) kv_group * (size_t) base->head_dim * CK_GGML_FA_TILE_KV;
    float *shared_v = args->shared_v_tiles +
        (size_t) kv_group * CK_GGML_FA_TILE_KV * (size_t) base->head_dim;
    ck_attention_gqa_team_barrier_t *barrier = &args->barriers[kv_group];
    const int max_group_jobs =
        heads_per_group * args->concurrent_query_tiles;
    const int local_capacity = (max_group_jobs + lanes - 1) / lanes;
    unsigned char *worker = args->worker_workspace +
        (size_t) ith * args->worker_workspace_stride;
    size_t cursor = 0;
    cursor = ck_attention_align64_size(cursor);
    int *local_heads = (int *) (worker + cursor);
    cursor += (size_t) local_capacity * sizeof(int);
    int *local_iq = (int *) (worker + cursor);
    cursor += (size_t) local_capacity * sizeof(int);
    int *local_rows = (int *) (worker + cursor);
    cursor += (size_t) local_capacity * sizeof(int);
    cursor = ck_attention_align64_size(cursor);
    float *q_tiles = (float *) (worker + cursor);
    cursor += (size_t) local_capacity * (size_t) args->query_tile_size *
        (size_t) base->head_dim * sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    float *kq_tiles = (float *) (worker + cursor);
    cursor += (size_t) local_capacity * (size_t) args->query_tile_size *
        CK_GGML_FA_TILE_KV * sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    float *vkq_tiles = (float *) (worker + cursor);
    cursor += (size_t) local_capacity * (size_t) args->query_tile_size *
        (size_t) base->head_dim * sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    float *sum_rows = (float *) (worker + cursor);
    cursor += (size_t) local_capacity * (size_t) args->query_tile_size *
        sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    float *max_rows = (float *) (worker + cursor);

    for (int query_tile_begin = 0; query_tile_begin < query_tiles;
         query_tile_begin += args->concurrent_query_tiles) {
        int batch_tiles = query_tiles - query_tile_begin;
        if (batch_tiles > args->concurrent_query_tiles) {
            batch_tiles = args->concurrent_query_tiles;
        }
        const int group_jobs = heads_per_group * batch_tiles;
        int local_jobs = 0;

        for (int group_job = lane; group_job < group_jobs; group_job += lanes) {
            const int local = local_jobs++;
            const int group_head = group_job / batch_tiles;
            const int batch_tile = group_job % batch_tiles;
            const int h = head_begin + group_head;
            const int iq =
                (query_tile_begin + batch_tile) * args->query_tile_size;
            int tile_rows = base->q_tokens - iq;
            if (tile_rows > args->query_tile_size) {
                tile_rows = args->query_tile_size;
            }
            local_heads[local] = h;
            local_iq[local] = iq;
            local_rows[local] = tile_rows;

            float *q_tile = q_tiles +
                (size_t) local * (size_t) args->query_tile_size *
                (size_t) base->head_dim;
            float *vkq = vkq_tiles +
                (size_t) local * (size_t) args->query_tile_size *
                (size_t) base->head_dim;
            float *sum_row = sum_rows +
                (size_t) local * (size_t) args->query_tile_size;
            float *max_row = max_rows +
                (size_t) local * (size_t) args->query_tile_size;
            memset(q_tile, 0,
                   (size_t) args->query_tile_size * (size_t) base->head_dim *
                       sizeof(float));
            memset(vkq, 0,
                   (size_t) args->query_tile_size * (size_t) base->head_dim *
                       sizeof(float));
            for (int tq = 0; tq < args->query_tile_size; ++tq) {
                sum_row[tq] = 0.0f;
                max_row[tq] = -INFINITY;
            }
            for (int tq = 0; tq < tile_rows; ++tq) {
                const float *q_vec = base->q +
                    (size_t) h * base->q_head_stride +
                    (size_t) (iq + tq) * (size_t) base->aligned_head_dim;
                memcpy(q_tile + (size_t) tq * (size_t) base->head_dim,
                       q_vec, (size_t) base->head_dim * sizeof(float));
            }
        }

        int kv_limit = base->past_tokens +
            (query_tile_begin + batch_tiles) * args->query_tile_size;
        if (kv_limit > kv_tokens) kv_limit = kv_tokens;

        for (int ik = 0; ik < kv_limit; ik += CK_GGML_FA_TILE_KV) {
            int kv_tile = kv_limit - ik;
            if (kv_tile > CK_GGML_FA_TILE_KV) kv_tile = CK_GGML_FA_TILE_KV;
            const int packed_elems = CK_GGML_FA_TILE_KV * base->head_dim;
            for (int flat = lane; flat < packed_elems; flat += lanes) {
                const int tk = flat / base->head_dim;
                const int d = flat % base->head_dim;
                float k_value = 0.0f;
                float v_value = 0.0f;
                if (tk < kv_tile) {
                    const uint16_t *k_vec = k_head +
                        (size_t) (ik + tk) * (size_t) base->aligned_head_dim;
                    const uint16_t *v_vec = v_head +
                        (size_t) (ik + tk) * (size_t) base->aligned_head_dim;
                    k_value = ck_attention_u16_cache_to_f32(
                        k_vec[d], base->cache_is_bf16);
                    v_value = ck_attention_u16_cache_to_f32(
                        v_vec[d], base->cache_is_bf16);
                }
                shared_k[(size_t) d * CK_GGML_FA_TILE_KV + (size_t) tk] =
                    k_value;
                shared_v[(size_t) tk * (size_t) base->head_dim + (size_t) d] =
                    v_value;
            }
            ck_attention_gqa_team_barrier_wait(barrier);

            for (int local = 0; local < local_jobs; ++local) {
                const int iq = local_iq[local];
                const int tile_rows = local_rows[local];
                /* Team members must still reach both shared-tile barriers. */
                if (ik >= base->past_tokens + iq + tile_rows) continue;
                float *q_tile = q_tiles +
                    (size_t) local * (size_t) args->query_tile_size *
                    (size_t) base->head_dim;
                float *kq = kq_tiles +
                    (size_t) local * (size_t) args->query_tile_size *
                    CK_GGML_FA_TILE_KV;
                float *vkq = vkq_tiles +
                    (size_t) local * (size_t) args->query_tile_size *
                    (size_t) base->head_dim;
                float *sum_row = sum_rows +
                    (size_t) local * (size_t) args->query_tile_size;
                float *max_row = max_rows +
                    (size_t) local * (size_t) args->query_tile_size;
                memset(kq, 0,
                       (size_t) args->query_tile_size * CK_GGML_FA_TILE_KV *
                           sizeof(float));
                ck_attention_matmul_f32_accum(
                    kq, q_tile, shared_k, args->query_tile_size,
                    base->head_dim, CK_GGML_FA_TILE_KV);
                ck_vec_scale_f32_inplace(
                    kq, args->query_tile_size * CK_GGML_FA_TILE_KV, scale);

                for (int tq = 0; tq < args->query_tile_size; ++tq) {
                    float *kq_row = kq + (size_t) tq * CK_GGML_FA_TILE_KV;
                    const int last_valid_key = base->past_tokens + iq + tq;
                    for (int tk = 0; tk < CK_GGML_FA_TILE_KV; ++tk) {
                        const int key = ik + tk;
                        if (tk >= kv_tile || tq >= tile_rows || key > last_valid_key) {
                            kq_row[tk] = -INFINITY;
                        }
                    }
                    const float tile_max =
                        ck_vec_max_f32_contig(kq_row, CK_GGML_FA_TILE_KV);
                    if (tile_max == -INFINITY) {
                        memset(kq_row, 0,
                               CK_GGML_FA_TILE_KV * sizeof(float));
                        continue;
                    }
                    const float old_max = max_row[tq];
                    const float new_max = old_max > tile_max ? old_max : tile_max;
                    if (new_max > old_max) {
                        const float ms =
                            ck_attention_reference_expf(old_max - new_max);
                        ck_vec_scale_f32_inplace(
                            vkq + (size_t) tq * (size_t) base->head_dim,
                            base->head_dim, ms);
                        sum_row[tq] *= ms;
                    }
                    max_row[tq] = new_max;
                    sum_row[tq] = (float) (
                        (double) sum_row[tq] +
                        ck_ggml_vec_soft_max_row(
                            CK_GGML_FA_TILE_KV, kq_row, kq_row, new_max));
                }
                ck_attention_matmul_f32_accum(
                    vkq, kq, shared_v, args->query_tile_size,
                    CK_GGML_FA_TILE_KV, base->head_dim);
            }
            ck_attention_gqa_team_barrier_wait(barrier);
        }

        for (int local = 0; local < local_jobs; ++local) {
            const int h = local_heads[local];
            const int iq = local_iq[local];
            const int tile_rows = local_rows[local];
            float *vkq = vkq_tiles +
                (size_t) local * (size_t) args->query_tile_size *
                (size_t) base->head_dim;
            float *sum_row = sum_rows +
                (size_t) local * (size_t) args->query_tile_size;
            for (int tq = 0; tq < tile_rows; ++tq) {
                float *out_vec = base->output +
                    (size_t) h * base->output_head_stride +
                    (size_t) (iq + tq) * (size_t) base->aligned_head_dim;
                const float inv_sum =
                    sum_row[tq] == 0.0f ? 0.0f : 1.0f / sum_row[tq];
                for (int d = 0; d < base->head_dim; ++d) {
                    out_vec[d] = vkq[
                        (size_t) tq * (size_t) base->head_dim + (size_t) d] *
                        inv_sum;
                }
                for (int d = base->head_dim; d < base->aligned_head_dim; ++d) {
                    out_vec[d] = 0.0f;
                }
            }
        }
    }
}

/* A complete decision block attends to cached earlier blocks and all of itself. */
int ck_attention_decision_block(
    const float *q, const uint16_t *k, const uint16_t *v, float *output,
    int heads, int kv_heads, int rows, int past, int capacity, int dim,
    int stride)
{
    if (!q || !k || !v || !output || heads <= 0 || kv_heads <= 0 ||
        heads % kv_heads || past < 0 || rows <= 0 || capacity < rows ||
        past > capacity - rows || dim <= 0 || dim > 256 || stride < dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t head_stride = (size_t)rows * stride;
    ck_attention_f16_prefill_qtile64_args_t args = {
        .q = q, .k_cache = k, .v_cache = v, .output = output,
        .num_heads = heads, .num_kv_heads = kv_heads, .q_tokens = rows,
        .past_tokens = past, .cache_capacity = capacity, .head_dim = dim,
        .aligned_head_dim = stride, .cache_is_bf16 = 1,
        .q_head_stride = head_stride, .output_head_stride = head_stride,
        .block_bidirectional = 1, .schedule = CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int workers = pool ? ck_threadpool_n_threads(pool) : 1;
    if (workers > heads) workers = heads;
    if (pool && workers > 1 && ck_threadpool_thread_id(pool) <= 0) {
        ck_threadpool_dispatch_n(pool, workers, ck_attention_f16_prefill_qtile64_work, &args);
    } else {
        ck_attention_f16_prefill_qtile64_work(0, 1, &args);
    }
    for (size_t i = 0; i < (size_t)heads * head_stride; ++i)
        output[i] = bf16_to_float(float_to_bf16(output[i]));
    return CK_ATTENTION_STATUS_OK;
}

static ck_attention_status_t ck_attention_f16_prefill_qtile64_dispatch(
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
    int cache_is_bf16,
    float attention_scale,
    size_t q_head_stride,
    size_t output_head_stride,
    ck_attention_prefill_schedule_t schedule,
    int round_q_and_prob_f16, int window)
{
    if (schedule < CK_ATTN_PREFILL_SCHEDULE_KV_HEADS ||
        schedule > CK_ATTN_PREFILL_SCHEDULE_KV_GROUP_QUERY_TILES) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    ck_attention_f16_prefill_qtile64_args_t args = {
        .q = q, .window = window,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .output = output,
        .num_heads = num_heads,
        .num_kv_heads = num_kv_heads,
        .q_tokens = q_tokens,
        .past_tokens = past_tokens,
        .cache_capacity = cache_capacity,
        .head_dim = head_dim,
        .aligned_head_dim = aligned_head_dim,
        .cache_is_bf16 = cache_is_bf16,
        .round_q_and_prob_f16 = round_q_and_prob_f16,
        .attention_scale = attention_scale,
        .schedule = schedule,
        .q_head_stride = q_head_stride,
        .output_head_stride = output_head_stride,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    const int query_tiles =
        (q_tokens + CK_GGML_FA_TILE_Q - 1) / CK_GGML_FA_TILE_Q;
    int available_jobs = num_heads;
    if (schedule == CK_ATTN_PREFILL_SCHEDULE_KV_HEADS) {
        available_jobs = num_kv_heads;
    } else if (schedule == CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES ||
               schedule == CK_ATTN_PREFILL_SCHEDULE_KV_GROUP_QUERY_TILES) {
        available_jobs = num_heads * query_tiles;
    }
    if (active > available_jobs) active = available_jobs;
    if (pool && active > 1 && ck_threadpool_thread_id(pool) <= 0) {
        ck_threadpool_dispatch_n(
            pool, active, ck_attention_f16_prefill_qtile64_work, &args);
    } else {
        ck_attention_f16_prefill_qtile64_work(0, 1, &args);
    }
    return CK_ATTENTION_STATUS_OK;
}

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
    size_t workspace_bytes)
{
    if (!q || !k_cache || !v_cache || !output || !workspace || num_heads <= 0 ||
        num_kv_heads <= 0 || num_heads % num_kv_heads != 0 ||
        query_tile_size <= 0 || q_tokens < query_tile_size || past_tokens < 0 ||
        past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens || head_dim <= 0 ||
        aligned_head_dim < head_dim || query_tile_size < 16 ||
        query_tile_size > 128 || query_tile_size % 16 != 0 ||
        concurrent_query_tiles <= 0 || concurrent_query_tiles > 4) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    ck_threadpool_t *pool = ck_threadpool_global();
    const int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (!pool || active < num_kv_heads || active % num_kv_heads != 0 ||
        ck_threadpool_thread_id(pool) > 0) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }
    const size_t required_workspace =
        attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_workspace_bytes(
            num_heads, num_kv_heads, head_dim, active,
            query_tile_size, concurrent_query_tiles);
    if (required_workspace == 0 || workspace_bytes < required_workspace) {
        return CK_ATTENTION_STATUS_INSUFFICIENT_WORKSPACE;
    }
    const int lanes = active / num_kv_heads;
    const size_t tile_elems =
        (size_t) num_kv_heads * (size_t) head_dim * CK_GGML_FA_TILE_KV;
    uintptr_t workspace_address = (uintptr_t) workspace;
    workspace_address = (workspace_address + 63u) & ~(uintptr_t) 63u;
    unsigned char *workspace_base = (unsigned char *) workspace_address;
    size_t cursor = 0;
    float *shared_k_tiles = (float *) (workspace_base + cursor);
    cursor += tile_elems * sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    float *shared_v_tiles = (float *) (workspace_base + cursor);
    cursor += tile_elems * sizeof(float);
    cursor = ck_attention_align64_size(cursor);
    ck_attention_gqa_team_barrier_t *barriers =
        (ck_attention_gqa_team_barrier_t *) (workspace_base + cursor);
    cursor += (size_t) num_kv_heads * sizeof(*barriers);
    cursor = ck_attention_align64_size(cursor);
    unsigned char *worker_workspace = workspace_base + cursor;
    const size_t worker_workspace_stride =
        ck_attention_f16_prefill_gqa_reuse_worker_bytes(
            num_heads, num_kv_heads, head_dim, active,
            query_tile_size, concurrent_query_tiles);
    for (int group = 0; group < num_kv_heads; ++group) {
        __atomic_store_n(&barriers[group].arrived, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&barriers[group].phase, 0, __ATOMIC_RELAXED);
        barriers[group].lanes = lanes;
    }

    ck_attention_f16_prefill_gqa_reuse_args_t args = {
        .base = {
            .q = q,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .output = output,
            .num_heads = num_heads,
            .num_kv_heads = num_kv_heads,
            .q_tokens = q_tokens,
            .past_tokens = past_tokens,
            .cache_capacity = cache_capacity,
            .head_dim = head_dim,
            .aligned_head_dim = aligned_head_dim,
            .cache_is_bf16 = 0,
            .schedule = CK_ATTN_PREFILL_SCHEDULE_GQA_SHARED_KV_TILES,
            .q_head_stride =
                (size_t) q_tokens * (size_t) aligned_head_dim,
            .output_head_stride =
                (size_t) q_tokens * (size_t) aligned_head_dim,
        },
        .shared_k_tiles = shared_k_tiles,
        .shared_v_tiles = shared_v_tiles,
        .barriers = barriers,
        .worker_workspace = worker_workspace,
        .worker_workspace_stride = worker_workspace_stride,
        .query_tile_size = query_tile_size,
        .concurrent_query_tiles = concurrent_query_tiles,
    };
    ck_threadpool_dispatch_n(
        pool, active, ck_attention_f16_prefill_gqa_reuse_work, &args);
    return CK_ATTENTION_STATUS_OK;
}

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
    int route_concurrent_query_tiles)
{
    if (q_tokens <= 0 || past_tokens < 0 || past_tokens > cache_capacity ||
        q_tokens > cache_capacity - past_tokens) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    if (route_num_heads <= 0 || route_num_kv_heads <= 0 ||
        route_num_heads % route_num_kv_heads != 0 || route_head_dim <= 0 ||
        route_query_tokens <= 0 || route_min_kv_tokens < route_query_tokens ||
        route_workers < route_num_kv_heads ||
        route_workers % route_num_kv_heads != 0 ||
        route_query_tile_size < 16 || route_query_tile_size > 128 ||
        route_query_tile_size % 16 != 0 ||
        route_concurrent_query_tiles <= 0 ||
        route_concurrent_query_tiles > 4) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    ck_threadpool_t *pool = ck_threadpool_global();
    const int active = pool ? ck_threadpool_n_threads(pool) : 1;
    const int kv_tokens = past_tokens + q_tokens;
    if ((reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 ||
         reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED) &&
        num_heads == route_num_heads && num_kv_heads == route_num_kv_heads &&
        head_dim == route_head_dim && aligned_head_dim == route_head_dim &&
        q_tokens == route_query_tokens && kv_tokens >= route_min_kv_tokens &&
        active == route_workers) {
        return attention_forward_causal_head_major_gqa_prefill_append_f16cache_gqa_reuse_config(
            q, k_cache, v_cache, output, num_heads, num_kv_heads,
            q_tokens, past_tokens, cache_capacity, head_dim, aligned_head_dim,
            route_query_tile_size, route_concurrent_query_tiles,
            gqa_workspace, gqa_workspace_bytes);
    }
    return attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads,
        q_tokens, past_tokens, cache_capacity, head_dim, aligned_head_dim,
        reduction, token_workspace, token_workspace_bytes);
}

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
    int window)
{
    if (!q || !k_cache || !v_cache || !output || num_heads <= 0 ||
        num_kv_heads <= 0 || num_heads % num_kv_heads || window < 0 || head_dim > 256 ||
        q_tokens < CK_GGML_FA_TILE_Q || past_tokens < 0 ||
        past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens || head_dim <= 0 ||
        aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    return ck_attention_f16_prefill_qtile64_dispatch(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, 0, 0.0f,
        (size_t) q_tokens * (size_t) aligned_head_dim,
        (size_t) q_tokens * (size_t) aligned_head_dim, CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES, 0, window);
}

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
    ck_attention_prefill_schedule_t schedule)
{
    if (!q || !k_cache || !v_cache || !output || num_heads <= 0 ||
        num_kv_heads <= 0 || q_tokens < CK_GGML_FA_TILE_Q || past_tokens < 0 ||
        past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens || head_dim <= 0 ||
        aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    return ck_attention_f16_prefill_qtile64_dispatch(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, 0, 0.0f,
        (size_t) q_tokens * (size_t) aligned_head_dim,
        (size_t) q_tokens * (size_t) aligned_head_dim, schedule, 0, 0);
}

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
    size_t token_workspace_bytes)
{
    if (!q || !k_cache || !v_cache || !output ||
        num_heads <= 0 || num_kv_heads <= 0 || q_tokens <= 0 ||
        past_tokens < 0 || past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    /* The staged-append selector preserves tiled arithmetic after a complete
     * prefix tile. The legacy auto selector keeps its original short-query
     * online contract for callers that did not opt into staged append. */
    if (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED) {
        reduction = q_tokens >= CK_GGML_FA_TILE_Q ||
                    past_tokens >= CK_GGML_FA_TILE_Q
            ? CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64
            : CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE;
    } else if (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 &&
               q_tokens < CK_GGML_FA_TILE_Q) {
        reduction = CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE;
    }

    if (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64) {
        return ck_attention_f16_prefill_qtile64_dispatch(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, 0, 0.0f,
            (size_t) q_tokens * (size_t) aligned_head_dim,
            (size_t) q_tokens * (size_t) aligned_head_dim,
            CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES, 0, 0);
    }

    if (reduction != CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE &&
        reduction != CK_ATTN_REDUCTION_F16_ONLINE_FP32_MERGE &&
        reduction != CK_ATTN_REDUCTION_FP32_ONLINE) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

    const size_t token_elems = (size_t) num_heads * (size_t) aligned_head_dim;
    if (token_elems > SIZE_MAX / (2 * sizeof(float))) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t required_bytes = 2 * token_elems * sizeof(float);
    if (!token_workspace || token_workspace_bytes < required_bytes) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    float *q_token = token_workspace;
    float *out_token = token_workspace + token_elems;

    ck_attention_status_t status = CK_ATTENTION_STATUS_OK;
    for (int t = 0; t < q_tokens; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const float *src = q +
                ((size_t) h * (size_t) q_tokens + (size_t) t) * (size_t) aligned_head_dim;
            memcpy(q_token + (size_t) h * (size_t) aligned_head_dim,
                   src,
                   (size_t) aligned_head_dim * sizeof(float));
        }

        status = attention_forward_decode_head_major_gqa_flash_f16cache_contract(
            q_token, k_cache, v_cache, out_token,
            num_heads, num_kv_heads, past_tokens + t + 1, cache_capacity,
            head_dim, aligned_head_dim, reduction);
        if (status != CK_ATTENTION_STATUS_OK) {
            break;
        }

        for (int h = 0; h < num_heads; ++h) {
            float *dst = output +
                ((size_t) h * (size_t) q_tokens + (size_t) t) * (size_t) aligned_head_dim;
            memcpy(dst,
                   out_token + (size_t) h * (size_t) aligned_head_dim,
                   (size_t) aligned_head_dim * sizeof(float));
        }
    }

    return status;
}

enum {
    CK_REGULAR_PREFILL_MAX_ROWS = 32,
    CK_REGULAR_PREFILL_STAGE_FLOATS = 65536,
};

typedef struct {
    ck_regular_decode_args_t head;
    float *staged;
    int num_heads;
    int past_tokens;
    int first_row;
    int sliding_window;
    ck_attention_status_t status[CK_REGULAR_PREFILL_MAX_ROWS];
} ck_regular_prefill_work_t;

static void ck_attention_regular_prefill_rows(int begin, int end, void *opaque)
{
    ck_regular_prefill_work_t *work = opaque;
    for (int row = begin; row < end; ++row) {
        ck_regular_decode_args_t args = work->head;
        const int query_row = work->first_row + row;
        args.q += (size_t)query_row * (size_t)args.stride;
        args.tokens = work->past_tokens + query_row + 1;
        args.first_token = args.tokens > work->sliding_window
            ? args.tokens - work->sliding_window : 0;
        work->status[row] = CK_ATTENTION_STATUS_OK;
        for (int head = 0; head < work->num_heads; ++head) {
            float *dst = work->staged + ((size_t)row * (size_t)work->num_heads + (size_t)head) *
                (size_t)args.stride;
            const ck_attention_status_t status = ck_attention_regular_decode_head(&args, head, dst);
            if (status != CK_ATTENTION_STATUS_OK) {
                work->status[row] = status;
                break;
            }
        }
    }
}

/* The caller publishes only complete rows, in the same order as the
 * token-at-a-time route. The model's scratch and persistent KV are unchanged. */
static int ck_attention_try_regular_sliding_prefill(
    const float *q, const uint16_t *k, const uint16_t *v, float *out,
    int num_heads, int num_kv_heads, int q_tokens, int past_tokens,
    int cache_capacity, int head_dim, int stride, int sliding_window,
    int first_row, int rows, size_t row_elems, const float *token_workspace,
    ck_attention_status_t *status)
{
    const char *policy = getenv("CK_EXPERIMENT_REGULAR_FP16_PREFILL_ROWS");
    if (!policy || strcmp(policy, "1") != 0 || sliding_window <= 0 ||
        rows < 8 || head_dim > 4096 || num_heads % num_kv_heads != 0 ||
        row_elems > CK_REGULAR_PREFILL_STAGE_FLOATS / 8 ||
        row_elems > SIZE_MAX / sizeof(float) / (size_t)q_tokens ||
        (size_t)cache_capacity > SIZE_MAX / sizeof(uint16_t) / (size_t)stride /
            (size_t)num_kv_heads || ck_attention_threadpool_disabled()) {
        return 0;
    }
    const size_t tensor_bytes = row_elems * (size_t)q_tokens * sizeof(float);
    const size_t kv_stride = (size_t)cache_capacity * (size_t)stride;
    const size_t kv_bytes = kv_stride * (size_t)num_kv_heads * sizeof(uint16_t);
    const size_t token_bytes = 2 * row_elems * sizeof(float);
    if (ck_attention_regular_decode_overlap(q, tensor_bytes, out, tensor_bytes) ||
        ck_attention_regular_decode_overlap(k, kv_bytes, out, tensor_bytes) ||
        ck_attention_regular_decode_overlap(v, kv_bytes, out, tensor_bytes) ||
        ck_attention_regular_decode_overlap(token_workspace, token_bytes, q, tensor_bytes) ||
        ck_attention_regular_decode_overlap(token_workspace, token_bytes, out, tensor_bytes) ||
        ck_attention_regular_decode_overlap(token_workspace, token_bytes, k, kv_bytes) ||
        ck_attention_regular_decode_overlap(token_workspace, token_bytes, v, kv_bytes)) {
        return 0;
    }
    ck_threadpool_t *pool = ck_threadpool_global();
    const int active = ck_attention_thread_cap(pool);
    if (active <= 1 || ck_threadpool_in_dispatch(pool)) return 0;

    int row_limit = (int)(CK_REGULAR_PREFILL_STAGE_FLOATS / row_elems);
    if (row_limit > CK_REGULAR_PREFILL_MAX_ROWS) row_limit = CK_REGULAR_PREFILL_MAX_ROWS;
    if (row_limit > rows) row_limit = rows;
    float *staged = (float *)alloca((size_t)row_limit * row_elems * sizeof(float));
    const char *score_policy = getenv("CK_EXPERIMENT_REGULAR_FP16_CACHE_SCORES");
    ck_regular_prefill_work_t work = {
        .head = {
            .q = q, .k = k, .v = v, .kv_stride = kv_stride,
            .q_head_stride = (size_t)q_tokens * (size_t)stride,
            .group_size = num_heads / num_kv_heads, .head_dim = head_dim, .stride = stride,
            .reuse_scores = score_policy && strcmp(score_policy, "1") == 0,
        },
        .staged = staged, .num_heads = num_heads, .past_tokens = past_tokens,
        .sliding_window = sliding_window,
    };
    for (int offset = 0; offset < rows; ) {
        const int batch = rows - offset < row_limit ? rows - offset : row_limit;
        const int workers = active < batch ? active : batch;
        work.first_row = first_row + offset;
        ck_threadpool_parallel_for_n(pool, workers, 0, batch, 1,
                                     ck_attention_regular_prefill_rows, &work);
        for (int row = 0; row < batch; ++row) {
            if (work.status[row] != CK_ATTENTION_STATUS_OK) {
                *status = work.status[row];
                return 1;
            }
            for (int head = 0; head < num_heads; ++head) {
                float *dst = out + ((size_t)head * (size_t)q_tokens + (size_t)(work.first_row + row)) *
                    (size_t)stride;
                const float *src = staged + ((size_t)row * (size_t)num_heads + (size_t)head) *
                    (size_t)stride;
                memcpy(dst, src, (size_t)stride * sizeof(float));
            }
        }
        offset += batch;
    }
    *status = CK_ATTENTION_STATUS_OK;
    return 1;
}

static ck_attention_status_t ck_attention_prefill_append_f16cache_gemma4_workspace(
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
    int sliding_window,
    ck_attention_reduction_t reduction,
    float *token_workspace,
    size_t token_workspace_bytes,
    const int *segment_lengths,
    int num_segments)
{
    if (!q || !k_cache || !v_cache || !output || num_heads <= 0 ||
        num_kv_heads <= 0 || q_tokens <= 0 || past_tokens < 0 ||
        cache_capacity <= 0 || past_tokens > cache_capacity ||
        q_tokens > cache_capacity - past_tokens || head_dim <= 0 ||
        aligned_head_dim < head_dim || sliding_window < 0) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    int one_segment = q_tokens;
    if (!segment_lengths && num_segments == 0) {
        segment_lengths = &one_segment;
        num_segments = 1;
    }
    if (!segment_lengths || num_segments <= 0 ||
        (num_segments > q_tokens && num_segments > 3)) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    int planned_rows = 0;
    for (int s = 0; s < num_segments; ++s) {
        if (segment_lengths[s] < 0 || segment_lengths[s] > q_tokens - planned_rows) {
            return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
        }
        planned_rows += segment_lengths[s];
    }
    if (planned_rows != q_tokens) return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    if ((size_t) num_heads > SIZE_MAX / (size_t) aligned_head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t token_elems = (size_t) num_heads * (size_t) aligned_head_dim;
    if (token_elems > SIZE_MAX / (2 * sizeof(float)) || !token_workspace ||
        token_workspace_bytes < 2 * token_elems * sizeof(float)) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    float *q_token = token_workspace;
    float *out_token = token_workspace + token_elems;
    int row_offset = 0;
    for (int s = 0; s < num_segments; ++s) {
        const int rows = segment_lengths[s];
        if (rows == 0) continue;
        if ((reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 ||
             reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED ||
             reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_REGULAR_TAIL_NOSCALE ||
             reduction == CK_ATTN_REDUCTION_F16_Q_PROB_ROUND_QTILE64_REGULAR_TAIL_NOSCALE) &&
            (rows >= CK_GGML_FA_TILE_Q ||
             (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED &&
              past_tokens + row_offset >= CK_GGML_FA_TILE_Q)) &&
            (sliding_window == 0 || past_tokens + row_offset + rows <= sliding_window)) {
            const ck_attention_status_t status = ck_attention_f16_prefill_qtile64_dispatch(
                q + (size_t) row_offset * (size_t) aligned_head_dim,
                k_cache, v_cache,
                output + (size_t) row_offset * (size_t) aligned_head_dim,
                num_heads, num_kv_heads, rows, past_tokens + row_offset,
                cache_capacity, head_dim, aligned_head_dim, 0, 1.0f,
                (size_t) q_tokens * (size_t) aligned_head_dim,
                (size_t) q_tokens * (size_t) aligned_head_dim,
                CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES,
                reduction == CK_ATTN_REDUCTION_F16_Q_PROB_ROUND_QTILE64_REGULAR_TAIL_NOSCALE, 0);
            if (status != CK_ATTENTION_STATUS_OK) return status;
            row_offset += rows;
            continue;
        }
        const ck_attention_reduction_t selected =
            (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 ||
             reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED)
                ? CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE :
            (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_REGULAR_TAIL_NOSCALE ||
             reduction == CK_ATTN_REDUCTION_F16_Q_PROB_ROUND_QTILE64_REGULAR_TAIL_NOSCALE)
                ? CK_ATTN_REDUCTION_F16_REGULAR_NOSCALE : reduction;
        ck_attention_status_t rows_status;
        if (selected == CK_ATTN_REDUCTION_F16_REGULAR_NOSCALE &&
            ck_attention_try_regular_sliding_prefill(
                q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
                past_tokens, cache_capacity, head_dim, aligned_head_dim, sliding_window,
                row_offset, rows, token_elems, token_workspace, &rows_status)) {
            if (rows_status != CK_ATTENTION_STATUS_OK) return rows_status;
            row_offset += rows;
            continue;
        }
        for (int local_row = 0; local_row < rows; ++local_row) {
            const int t = row_offset + local_row;
            for (int h = 0; h < num_heads; ++h) {
                const float *src = q +
                    ((size_t) h * (size_t) q_tokens + (size_t) t) *
                    (size_t) aligned_head_dim;
                memcpy(q_token + (size_t) h * (size_t) aligned_head_dim, src,
                       (size_t) aligned_head_dim * sizeof(float));
            }
            const ck_attention_status_t status = ck_attention_forward_decode_f16cache_gemma4(
                q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads,
                past_tokens + t + 1, cache_capacity, head_dim, aligned_head_dim,
                sliding_window, selected);
            if (status != CK_ATTENTION_STATUS_OK) {
                return status;
            }
            for (int h = 0; h < num_heads; ++h) {
                float *dst = output +
                    ((size_t) h * (size_t) q_tokens + (size_t) t) *
                    (size_t) aligned_head_dim;
                memcpy(dst, out_token + (size_t) h * (size_t) aligned_head_dim,
                       (size_t) aligned_head_dim * sizeof(float));
            }
        }
        row_offset += rows;
    }
    return CK_ATTENTION_STATUS_OK;
}

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction, float *token_workspace,
    size_t token_workspace_bytes)
{
    return ck_attention_prefill_append_f16cache_gemma4_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, 0, reduction,
        token_workspace, token_workspace_bytes, NULL, 0);
}

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_append_f16cache_sliding_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    int sliding_window, ck_attention_reduction_t reduction,
    float *token_workspace, size_t token_workspace_bytes)
{
    return ck_attention_prefill_append_f16cache_gemma4_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, sliding_window,
        reduction, token_workspace, token_workspace_bytes, NULL, 0);
}

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_sliding_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    int sliding_window, ck_attention_reduction_t reduction,
    float *token_workspace, size_t token_workspace_bytes,
    const int *segment_lengths, int num_segments)
{
    return ck_attention_prefill_append_f16cache_gemma4_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, sliding_window,
        reduction, token_workspace, token_workspace_bytes,
        segment_lengths, num_segments);
}

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_gemma4_workspace(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int num_heads, int num_kv_heads, int q_tokens,
    int past_tokens, int cache_capacity, int head_dim, int aligned_head_dim,
    ck_attention_reduction_t reduction, float *token_workspace,
    size_t token_workspace_bytes, const int *segment_lengths, int num_segments)
{
    return ck_attention_prefill_append_f16cache_gemma4_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, 0,
        reduction, token_workspace, token_workspace_bytes,
        segment_lengths, num_segments);
}

static ck_attention_status_t ck_attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_schedule_workspace(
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
    const int *segment_lengths,
    int num_segments,
    ck_attention_prefill_schedule_t schedule)
{
    if (!q || !k_cache || !v_cache || !output || !segment_lengths ||
        num_segments <= 0 || num_heads <= 0 || num_kv_heads <= 0 ||
        q_tokens <= 0 || past_tokens < 0 || past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    int planned_rows = 0;
    for (int s = 0; s < num_segments; ++s) {
        if (segment_lengths[s] < 0 || segment_lengths[s] > q_tokens - planned_rows) {
            return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
        }
        planned_rows += segment_lengths[s];
    }
    if (planned_rows != q_tokens) return CK_ATTENTION_STATUS_INVALID_ARGUMENT;

    const size_t head_stride = (size_t) q_tokens * (size_t) aligned_head_dim;
    const size_t token_elems = (size_t) num_heads * (size_t) aligned_head_dim;
    if (!token_workspace || token_workspace_bytes < 2 * token_elems * sizeof(float)) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    int row_offset = 0;
    for (int s = 0; s < num_segments; ++s) {
        const int rows = segment_lengths[s];
        if (rows == 0) continue;
        if ((reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 &&
             rows >= CK_GGML_FA_TILE_Q) ||
            (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED &&
             (rows >= CK_GGML_FA_TILE_Q ||
              past_tokens + row_offset >= CK_GGML_FA_TILE_Q))) {
            ck_attention_f16_prefill_qtile64_args_t args = {
                .q = q + (size_t) row_offset * (size_t) aligned_head_dim,
                .k_cache = k_cache,
                .v_cache = v_cache,
                .output = output + (size_t) row_offset * (size_t) aligned_head_dim,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .q_tokens = rows,
                .past_tokens = past_tokens + row_offset,
                .cache_capacity = cache_capacity,
                .head_dim = head_dim,
                .aligned_head_dim = aligned_head_dim,
                .cache_is_bf16 = 0,
                .schedule = schedule,
                .q_head_stride = head_stride,
                .output_head_stride = head_stride,
            };
            ck_threadpool_t *pool = ck_threadpool_global();
            int active = pool ? ck_threadpool_n_threads(pool) : 1;
            const int query_tiles =
                (rows + CK_GGML_FA_TILE_Q - 1) / CK_GGML_FA_TILE_Q;
            const int available_jobs =
                schedule == CK_ATTN_PREFILL_SCHEDULE_KV_HEADS
                    ? num_kv_heads
                    : num_heads * query_tiles;
            if (active > available_jobs) active = available_jobs;
            if (pool && active > 1 && ck_threadpool_thread_id(pool) <= 0) {
                ck_threadpool_dispatch_n(
                    pool, active, ck_attention_f16_prefill_qtile64_work, &args);
            } else {
                ck_attention_f16_prefill_qtile64_work(0, 1, &args);
            }
        } else {
            float *q_token = token_workspace;
            float *out_token = token_workspace + token_elems;
            ck_attention_reduction_t selected = reduction;
            if (selected == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 ||
                selected == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED) {
                selected = CK_ATTN_REDUCTION_F16_ONLINE_SINGLE_RANGE;
            }
            for (int t = 0; t < rows; ++t) {
                for (int h = 0; h < num_heads; ++h) {
                    memcpy(
                        q_token + (size_t) h * (size_t) aligned_head_dim,
                        q + (size_t) h * head_stride +
                            (size_t) (row_offset + t) * (size_t) aligned_head_dim,
                        (size_t) aligned_head_dim * sizeof(float));
                }
                ck_attention_status_t status =
                    attention_forward_decode_head_major_gqa_flash_f16cache_contract(
                        q_token, k_cache, v_cache, out_token,
                        num_heads, num_kv_heads, past_tokens + row_offset + t + 1,
                        cache_capacity, head_dim, aligned_head_dim, selected);
                if (status != CK_ATTENTION_STATUS_OK) return status;
                for (int h = 0; h < num_heads; ++h) {
                    memcpy(
                        output + (size_t) h * head_stride +
                            (size_t) (row_offset + t) * (size_t) aligned_head_dim,
                        out_token + (size_t) h * (size_t) aligned_head_dim,
                        (size_t) aligned_head_dim * sizeof(float));
                }
            }
        }
        row_offset += rows;
    }
    return CK_ATTENTION_STATUS_OK;
}

ck_attention_status_t attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_contract_workspace(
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
    const int *segment_lengths,
    int num_segments)
{
    return ck_attention_forward_causal_head_major_gqa_prefill_segmented_f16cache_schedule_workspace(
        q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
        past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction,
        token_workspace, token_workspace_bytes, segment_lengths, num_segments,
        CK_ATTN_PREFILL_SCHEDULE_QUERY_TILES);
}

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
    ck_attention_reduction_t reduction)
{
    if ((reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64 &&
         q_tokens >= CK_GGML_FA_TILE_Q) ||
        (reduction == CK_ATTN_REDUCTION_F16_FLASH_AUTO_QTILE64_APPEND_TILED &&
         (q_tokens >= CK_GGML_FA_TILE_Q || past_tokens >= CK_GGML_FA_TILE_Q))) {
        return attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract_workspace(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction,
            NULL, 0);
    }

    if (num_heads <= 0 || aligned_head_dim <= 0 ||
        (size_t) num_heads > SIZE_MAX / (size_t) aligned_head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t token_elements = (size_t) num_heads * (size_t) aligned_head_dim;
    if (token_elements > SIZE_MAX / (2 * sizeof(float))) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t workspace_bytes = 2 * token_elements * sizeof(float);
    float *workspace = (float *) malloc(workspace_bytes);
    if (!workspace) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const ck_attention_status_t status =
        attention_forward_causal_head_major_gqa_prefill_append_f16cache_contract_workspace(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction,
            workspace, workspace_bytes);
    free(workspace);
    return status;
}

#if defined(__AVX512F__)
typedef void (*ck_mkl_gemm_bf16_fn)(
    const char *, const char *, const int *, const int *, const int *,
    const float *, const uint16_t *, const int *, const uint16_t *, const int *,
    const float *, float *, const int *);
typedef void (*ck_mkl_cblas_sgemm_fn)(
    int, int, int, int, int, int, float,
    const float *, int, const float *, int, float, float *, int);
typedef void (*ck_mkl_cblas_sgemm_batch_fn)(
    int, const int *, const int *, const int *, const int *, const int *,
    const float *, const float **, const int *, const float **, const int *,
    const float *, float **, const int *, int, const int *);
typedef __m512 (*ck_sleef_expf16_fn)(__m512);

static ck_mkl_gemm_bf16_fn ck_pytorch_bf16_gemm = NULL;
static ck_mkl_cblas_sgemm_fn ck_pytorch_sgemm = NULL;
static ck_mkl_cblas_sgemm_batch_fn ck_pytorch_sgemm_batch = NULL;
static ck_sleef_expf16_fn ck_pytorch_attention_expf16 = NULL;
static void *ck_pytorch_mkl_handle = NULL;
static void *ck_pytorch_attention_sleef_handle = NULL;
static pthread_once_t ck_pytorch_attention_once = PTHREAD_ONCE_INIT;

static void ck_bind_pytorch_attention_primitives(void)
{
    const char *mkl_library = getenv("CK_MKL_LIBRARY");
    if (mkl_library && *mkl_library) {
        ck_pytorch_mkl_handle = dlopen(mkl_library, RTLD_NOW | RTLD_LOCAL);
        if (ck_pytorch_mkl_handle) {
            ck_pytorch_bf16_gemm = (ck_mkl_gemm_bf16_fn)dlsym(
                ck_pytorch_mkl_handle, "gemm_bf16bf16f32");
            ck_pytorch_sgemm = (ck_mkl_cblas_sgemm_fn)dlsym(
                ck_pytorch_mkl_handle, "cblas_sgemm");
            ck_pytorch_sgemm_batch = (ck_mkl_cblas_sgemm_batch_fn)dlsym(
                ck_pytorch_mkl_handle, "cblas_sgemm_batch");
        }
    } else {
        ck_pytorch_bf16_gemm =
            (ck_mkl_gemm_bf16_fn)dlsym(RTLD_DEFAULT, "gemm_bf16bf16f32");
        ck_pytorch_sgemm =
            (ck_mkl_cblas_sgemm_fn)dlsym(RTLD_DEFAULT, "cblas_sgemm");
        ck_pytorch_sgemm_batch =
            (ck_mkl_cblas_sgemm_batch_fn)dlsym(RTLD_DEFAULT, "cblas_sgemm_batch");
        if (!ck_pytorch_bf16_gemm || !ck_pytorch_sgemm ||
            !ck_pytorch_sgemm_batch) {
            mkl_library = "libmkl_rt.so.2";
            ck_pytorch_mkl_handle = dlopen(mkl_library, RTLD_NOW | RTLD_LOCAL);
            if (ck_pytorch_mkl_handle) {
                ck_pytorch_bf16_gemm = (ck_mkl_gemm_bf16_fn)dlsym(
                    ck_pytorch_mkl_handle, "gemm_bf16bf16f32");
                ck_pytorch_sgemm = (ck_mkl_cblas_sgemm_fn)dlsym(
                    ck_pytorch_mkl_handle, "cblas_sgemm");
                ck_pytorch_sgemm_batch = (ck_mkl_cblas_sgemm_batch_fn)dlsym(
                    ck_pytorch_mkl_handle, "cblas_sgemm_batch");
            }
        }
    }

    const char *sleef_library = getenv("CK_SLEEF_LIBRARY");
    if (sleef_library && *sleef_library) {
        ck_pytorch_attention_sleef_handle =
            dlopen(sleef_library, RTLD_NOW | RTLD_LOCAL);
        if (ck_pytorch_attention_sleef_handle) {
            ck_pytorch_attention_expf16 = (ck_sleef_expf16_fn)dlsym(
                ck_pytorch_attention_sleef_handle, "Sleef_expf16_u10");
        }
    } else {
        ck_pytorch_attention_expf16 =
            (ck_sleef_expf16_fn)dlsym(RTLD_DEFAULT, "Sleef_expf16_u10");
    }
}

static float ck_pytorch_scale_max_f32(float *scores, int count, float scale)
{
    const __m512 scale_v = _mm512_set1_ps(scale);
    __m512 maximum_v = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 values = _mm512_mul_ps(_mm512_loadu_ps(scores + i), scale_v);
        maximum_v = _mm512_max_ps(maximum_v, values);
        _mm512_storeu_ps(scores + i, values);
    }
    float maximum = _mm512_reduce_max_ps(maximum_v);
    for (; i < count; ++i) {
        scores[i] *= scale;
        maximum = fmaxf(maximum, scores[i]);
    }
    return maximum;
}

static float ck_pytorch_reduce_add_f32x16(__m512 values)
{
    __m512 shuffled = _mm512_shuffle_f32x4(values, values, 0x4e);
    values = _mm512_add_ps(values, shuffled);
    shuffled = _mm512_shuffle_f32x4(values, values, 0xb1);
    values = _mm512_add_ps(values, shuffled);
    shuffled = _mm512_shuffle_ps(values, values, 0x4e);
    values = _mm512_add_ps(values, shuffled);
    shuffled = _mm512_shuffle_ps(values, values, 0xb1);
    values = _mm512_add_ps(values, shuffled);
    return _mm512_cvtss_f32(values);
}

static inline __m512 ck_pytorch_flash_fexp_u20_f32x16(__m512 values)
{
    const __m512 c0 = _mm512_set1_ps(0.00010703434948458272f);
    const __m512 c1 = _mm512_set1_ps(0.30354260500649682f);
    const __m512 c2 = _mm512_set1_ps(-0.22433836478672356f);
    const __m512 c3 = _mm512_set1_ps(-0.079204240219773236f);
    const __m512 log2e = _mm512_castsi512_ps(_mm512_set1_epi32(0x3fb8aa3b));
    const __m512 exponent_scale = _mm512_set1_ps(8388608.0f);
    const __m512 exponent_bias = _mm512_set1_ps(8388608.0f * 127.0f);
    const __m512 min_input =
        _mm512_castsi512_ps(_mm512_set1_epi32(0xc2aeac50));
    const __m512 max_input =
        _mm512_castsi512_ps(_mm512_set1_epi32(0x42b17218));

    const __mmask16 below_min =
        _mm512_cmp_ps_mask(values, min_input, _CMP_LT_OS);
    const __mmask16 above_max =
        _mm512_cmp_ps_mask(values, max_input, _CMP_GT_OS);
    __m512 base2 = _mm512_mul_ps(values, log2e);
    const __m512 fractional = _mm512_sub_ps(base2, _mm512_floor_ps(base2));
    __m512 correction = _mm512_fmadd_ps(fractional, c3, c2);
    correction = _mm512_fmadd_ps(fractional, correction, c1);
    correction = _mm512_fmadd_ps(fractional, correction, c0);
    base2 = _mm512_sub_ps(base2, correction);
    const __m512 encoded =
        _mm512_fmadd_ps(exponent_scale, base2, exponent_bias);
    __m512i result = _mm512_cvttps_epi32(encoded);
    result = _mm512_mask_mov_epi32(result, below_min, _mm512_setzero_epi32());
    result = _mm512_mask_mov_epi32(
        result, above_max, _mm512_set1_epi32(0x7f800000));
    return _mm512_castsi512_ps(result);
}

static float ck_pytorch_exp_sum_bf16(
    float *scores, uint16_t *probabilities, int count, float maximum,
    ck_attention_reduction_t reduction)
{
    const __m512 maximum_v = _mm512_set1_ps(maximum);
    __m512 sum_lo_v = _mm512_setzero_ps();
    __m512 sum_hi_v = _mm512_setzero_ps();
    __m512 sum_tail_v = _mm512_setzero_ps();
    int i = 0;
    /* 2.8 and 2.12 use one accumulator, but only 2.8 uses exp_u20.
     * 2.13 pairs vectors, changing rounding even for identical probabilities. */
    const int paired = reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH;
    for (; paired && i + 32 <= count; i += 32) {
        __m512 values_lo = _mm512_sub_ps(
            _mm512_loadu_ps(scores + i), maximum_v);
        __m512 values_hi = _mm512_sub_ps(
            _mm512_loadu_ps(scores + i + 16), maximum_v);
        values_lo = ck_pytorch_flash_fexp_u20_f32x16(values_lo);
        values_hi = ck_pytorch_flash_fexp_u20_f32x16(values_hi);
        sum_lo_v = _mm512_add_ps(sum_lo_v, values_lo);
        sum_hi_v = _mm512_add_ps(sum_hi_v, values_hi);
        float lanes[16] __attribute__((aligned(64)));
        _mm512_store_ps(lanes, values_lo);
        for (int lane = 0; lane < 16; ++lane) {
            probabilities[i + lane] = float_to_bf16(lanes[lane]);
        }
        _mm512_store_ps(lanes, values_hi);
        for (int lane = 0; lane < 16; ++lane) {
            probabilities[i + 16 + lane] = float_to_bf16(lanes[lane]);
        }
    }
    for (; i + 16 <= count; i += 16) {
        __m512 values = _mm512_sub_ps(_mm512_loadu_ps(scores + i), maximum_v);
        values = reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_28
            ? ck_bf16_sdpa_exp_u20_avx512(values)
            : ck_pytorch_flash_fexp_u20_f32x16(values);
        sum_tail_v = _mm512_add_ps(sum_tail_v, values);
        float lanes[16] __attribute__((aligned(64)));
        _mm512_store_ps(lanes, values);
        for (int lane = 0; lane < 16; ++lane) {
            probabilities[i + lane] = float_to_bf16(lanes[lane]);
        }
    }
    sum_lo_v = _mm512_add_ps(sum_lo_v, sum_tail_v);
    float sum = ck_pytorch_reduce_add_f32x16(
        _mm512_add_ps(sum_lo_v, sum_hi_v));
    for (; i < count; ++i) {
        const float value = expf(scores[i] - maximum);
        sum += value;
        probabilities[i] = float_to_bf16(value);
    }
    return sum;
}

static inline float ck_pytorch_reduce_max_f32x16(__m512 value)
{
    __m512 shuffled = _mm512_shuffle_f32x4(value, value, 0x4e);
    value = _mm512_max_ps(value, shuffled);
    shuffled = _mm512_shuffle_f32x4(value, value, 0xb1);
    value = _mm512_max_ps(value, shuffled);
    shuffled = _mm512_shuffle_ps(value, value, 0x4e);
    value = _mm512_max_ps(value, shuffled);
    shuffled = _mm512_shuffle_ps(value, value, 0xb1);
    value = _mm512_max_ps(value, shuffled);
    return _mm512_cvtss_f32(value);
}

static inline float ck_pytorch_reduce_sum_f32x16(__m512 value)
{
    __m512 shuffled = _mm512_shuffle_f32x4(value, value, 0x4e);
    value = _mm512_add_ps(value, shuffled);
    shuffled = _mm512_shuffle_f32x4(value, value, 0xb1);
    value = _mm512_add_ps(value, shuffled);
    shuffled = _mm512_shuffle_ps(value, value, 0x4e);
    value = _mm512_add_ps(value, shuffled);
    shuffled = _mm512_shuffle_ps(value, value, 0xb1);
    value = _mm512_add_ps(value, shuffled);
    return _mm512_cvtss_f32(value);
}

static float ck_pytorch_softmax_f32(float *scores, int count)
{
    /* Match the observed ATen CPU dispatch: sub-vector rows use scalar
     * exp/reduction, while larger rows use the AVX-512 accumulator and fold
     * a masked tail into its reduction tree. */
    if (count < 16) {
        float maximum = scores[0];
        for (int i = 1; i < count; ++i) {
            maximum = fmaxf(maximum, scores[i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < count; ++i) {
            scores[i] = expf(scores[i] - maximum);
            sum += scores[i];
        }
        const float reciprocal = 1.0f / sum;
        for (int i = 0; i < count; ++i) {
            scores[i] *= reciprocal;
        }
        return sum;
    }

    __m512 maximum_v = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= count; i += 16) {
        maximum_v = _mm512_max_ps(maximum_v, _mm512_loadu_ps(scores + i));
    }
    if (i < count) {
        const __mmask16 tail_mask = (__mmask16)((1u << (count - i)) - 1u);
        maximum_v = _mm512_max_ps(
            maximum_v,
            _mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY), tail_mask, scores + i));
    }
    const float maximum = ck_pytorch_reduce_max_f32x16(maximum_v);

    const __m512 maximum_broadcast = _mm512_set1_ps(maximum);
    __m512 sum_v = _mm512_setzero_ps();
    i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512 values = _mm512_sub_ps(_mm512_loadu_ps(scores + i), maximum_broadcast);
        values = ck_pytorch_attention_expf16(values);
        _mm512_storeu_ps(scores + i, values);
        sum_v = _mm512_add_ps(sum_v, values);
    }
    if (i < count) {
        const __mmask16 tail_mask = (__mmask16)((1u << (count - i)) - 1u);
        __m512 values = _mm512_mask_loadu_ps(
            _mm512_set1_ps(-INFINITY), tail_mask, scores + i);
        values = ck_pytorch_attention_expf16(
            _mm512_sub_ps(values, maximum_broadcast));
        values = _mm512_maskz_mov_ps(tail_mask, values);
        _mm512_mask_storeu_ps(scores + i, tail_mask, values);
        sum_v = _mm512_add_ps(sum_v, values);
    }
    const float sum = ck_pytorch_reduce_sum_f32x16(sum_v);

    const float reciprocal = 1.0f / sum;
    const __m512 reciprocal_broadcast = _mm512_set1_ps(reciprocal);
    i = 0;
    for (; i + 16 <= count; i += 16) {
        _mm512_storeu_ps(
            scores + i,
            _mm512_mul_ps(
                _mm512_loadu_ps(scores + i), reciprocal_broadcast));
    }
    if (i < count) {
        const __mmask16 tail_mask = (__mmask16)((1u << (count - i)) - 1u);
        const __m512 values = _mm512_maskz_loadu_ps(tail_mask, scores + i);
        _mm512_mask_storeu_ps(
            scores + i, tail_mask,
            _mm512_mul_ps(values, reciprocal_broadcast));
    }
    return sum;
}

#endif
#include "ck_bf16_projection.h"
#if defined(__AVX512F__) || defined(CK_PORTABLE_BF16)
static int ck_attention_size_product(size_t a, size_t b, size_t *out)
{
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int ck_attention_workspace_add(
    size_t *cursor, size_t count, size_t element_size)
{
    size_t bytes = 0;
    if (!ck_attention_size_product(count, element_size, &bytes)) return 0;
    if (*cursor > SIZE_MAX - 63u) return 0;
    *cursor = (*cursor + 63u) & ~(size_t)63u;
    if (*cursor > SIZE_MAX - bytes) return 0;
    *cursor += bytes;
    return 1;
}

size_t attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
    int q_tokens, int kv_tokens, int head_dim)
{
    if (q_tokens <= 0 || kv_tokens <= 0 || head_dim <= 0) return 0;
    size_t qd = 0, qs = 0, sd = 0;
    if (!ck_attention_size_product((size_t)q_tokens, (size_t)head_dim, &qd) ||
        !ck_attention_size_product((size_t)q_tokens, (size_t)kv_tokens, &qs) ||
        !ck_attention_size_product((size_t)kv_tokens, (size_t)head_dim, &sd)) {
        return 0;
    }
    const size_t max_input = qd > qs ? qd : qs;
    const size_t max_output = qs > qd ? qs : qd;
    size_t cursor = 63u;
    if (!ck_attention_workspace_add(&cursor, sd, sizeof(uint16_t)) ||
        !ck_attention_workspace_add(&cursor, sd, sizeof(uint16_t)) ||
        !ck_attention_workspace_add(&cursor, max_input, sizeof(uint16_t)) ||
        !ck_attention_workspace_add(&cursor, max_output, sizeof(uint16_t)) ||
        !ck_attention_workspace_add(&cursor, qs, sizeof(float))) {
        return 0;
    }
    return cursor;
}

static int ck_attention_forward_head_major_gqa_pytorch_eager_bf16_storage_workspace_impl(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int q_tokens, int kv_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    void *workspace, size_t workspace_bytes, int causal)
{
    if (!q || !k || !v || !output || !workspace || num_heads <= 0 ||
        num_kv_heads <= 0 || num_heads % num_kv_heads != 0 ||
        q_tokens <= 0 || kv_tokens <= 0 || head_dim <= 0 ||
        aligned_head_dim < head_dim || kv_stride_tokens < kv_tokens) {
        return 0;
    }
    const size_t required =
        attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
            q_tokens, kv_tokens, head_dim);
    if (required == 0 || workspace_bytes < required) return 0;
#if !defined(CK_PORTABLE_BF16)
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    if (!ck_pytorch_attention_expf16) return 0;
#endif

    size_t qd = 0, qs = 0, sd = 0;
    if (!ck_attention_size_product((size_t)q_tokens, (size_t)head_dim, &qd) ||
        !ck_attention_size_product((size_t)q_tokens, (size_t)kv_tokens, &qs) ||
        !ck_attention_size_product((size_t)kv_tokens, (size_t)head_dim, &sd)) {
        return 0;
    }
    const size_t max_input = qd > qs ? qd : qs;
    const size_t max_output = qs > qd ? qs : qd;
    uintptr_t base = ((uintptr_t)workspace + 63u) & ~(uintptr_t)63u;
    size_t cursor = 0;
#define CK_ATTN_TAKE(type, name, count) \
    cursor = (cursor + 63u) & ~(size_t)63u; \
    type *name = (type *)((unsigned char *)base + cursor); \
    cursor += (count) * sizeof(type)
    CK_ATTN_TAKE(uint16_t, k_bf16, sd);
    CK_ATTN_TAKE(uint16_t, v_transposed_bf16, sd);
    CK_ATTN_TAKE(uint16_t, gemm_input_bf16, max_input);
    CK_ATTN_TAKE(uint16_t, gemm_output_bf16, max_output);
    CK_ATTN_TAKE(float, scores, qs);
#undef CK_ATTN_TAKE

    const size_t q_head_stride =
        (size_t)q_tokens * (size_t)aligned_head_dim;
    const size_t kv_head_stride =
        (size_t)kv_stride_tokens * (size_t)aligned_head_dim;
    const int heads_per_kv = num_heads / num_kv_heads;
    const float scale = ck_attention_pytorch_sdpa_scale_f32(head_dim);
    for (int head = 0; head < num_heads; ++head) {
        const int kv_head = head / heads_per_kv;
        const float *q_head = q + (size_t)head * q_head_stride;
        const float *k_head = k + (size_t)kv_head * kv_head_stride;
        const float *v_head = v + (size_t)kv_head * kv_head_stride;
        float *out_head = output + (size_t)head * q_head_stride;
        for (int token = 0; token < kv_tokens; ++token) {
            for (int d = 0; d < head_dim; ++d) {
                const size_t source =
                    (size_t)token * (size_t)aligned_head_dim + (size_t)d;
                k_bf16[(size_t)token * (size_t)head_dim + (size_t)d] =
                    float_to_bf16(k_head[source]);
                v_transposed_bf16[(size_t)d * (size_t)kv_tokens +
                                      (size_t)token] =
                    float_to_bf16(v_head[source]);
            }
        }
        /* GEMM consumes dense rows. Reuse the output slice until QK finishes. */
        if (aligned_head_dim != head_dim) {
            for (int token = 0; token < q_tokens; ++token) {
                memmove(out_head + (size_t)token * head_dim,
                        q_head + (size_t)token * aligned_head_dim,
                        (size_t)head_dim * sizeof(float));
            }
            q_head = out_head;
        }
        ck_bf16_projection(
            q_head, k_bf16, NULL, scores,
            q_tokens, kv_tokens, head_dim,
            gemm_input_bf16, max_input * sizeof(uint16_t),
            gemm_output_bf16, max_output * sizeof(uint16_t), NULL, 0);
        for (int token = 0; token < q_tokens; ++token) {
            float *row = scores + (size_t)token * (size_t)kv_tokens;
            for (int key_token = 0; key_token < kv_tokens; ++key_token) {
                row[key_token] = bf16_to_float(
                    float_to_bf16(row[key_token] * scale));
                if (causal && key_token > token) row[key_token] = -INFINITY;
            }
#if defined(CK_PORTABLE_BF16)
            float maximum = row[0], sum = 0.0f;
            for (int i = 1; i < kv_tokens; ++i)
                if (row[i] > maximum) maximum = row[i];
            for (int i = 0; i < kv_tokens; ++i) {
                row[i] = expf(row[i] - maximum);
                sum += row[i];
            }
            const float inverse = 1.0f / sum;
            for (int i = 0; i < kv_tokens; ++i) row[i] *= inverse;
#else
            (void)ck_pytorch_softmax_f32(row, kv_tokens);
#endif
            for (int key_token = 0; key_token < kv_tokens; ++key_token) {
                row[key_token] = bf16_to_float(float_to_bf16(row[key_token]));
            }
        }
        ck_bf16_projection(
            scores, v_transposed_bf16, NULL, out_head,
            q_tokens, head_dim, kv_tokens,
            gemm_input_bf16, max_input * sizeof(uint16_t),
            gemm_output_bf16, max_output * sizeof(uint16_t), NULL, 0);
        if (aligned_head_dim > head_dim) {
            for (int token = q_tokens - 1; token >= 0; --token) {
                float *destination = out_head +
                    (size_t)token * (size_t)aligned_head_dim;
                const float *source = out_head +
                    (size_t)token * (size_t)head_dim;
                memmove(destination, source, (size_t)head_dim * sizeof(float));
                for (int d = head_dim; d < aligned_head_dim; ++d) {
                    destination[d] = 0.0f;
                }
            }
        }
    }
    return 1;
}

int attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int q_tokens, int kv_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    void *workspace, size_t workspace_bytes)
{
    return ck_attention_forward_head_major_gqa_pytorch_eager_bf16_storage_workspace_impl(
        q, k, v, output, num_heads, num_kv_heads, q_tokens, kv_tokens,
        head_dim, aligned_head_dim, kv_stride_tokens,
        workspace, workspace_bytes, 0);
}

int attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int tokens,
    int head_dim, int aligned_head_dim,
    void *workspace, size_t workspace_bytes)
{
    return ck_attention_forward_head_major_gqa_pytorch_eager_bf16_storage_workspace_impl(
        q, k, v, output, num_heads, num_kv_heads, tokens, tokens,
        head_dim, aligned_head_dim, tokens, workspace, workspace_bytes, 1);
}

#endif

#if defined(__AVX512F__)
static ck_attention_status_t ck_attention_decode_bf16_pytorch_math_gqa(
    const float *q_token,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *out_token,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim)
{
    enum { CBLAS_ROW_MAJOR = 101, CBLAS_NO_TRANS = 111, CBLAS_TRANS = 112 };
    if (!ck_pytorch_sgemm_batch || !ck_pytorch_attention_expf16) {
        fprintf(stderr,
                "CK BF16 PyTorch GQA math provider requires MKL cblas_sgemm_batch "
                "and SLEEF Sleef_expf16_u10\n");
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

    const size_t matrix_count =
        (size_t)num_heads * (size_t)kv_tokens * (size_t)head_dim;
    float *k_scaled = (float *)malloc(matrix_count * sizeof(float));
    float *v_f32 = (float *)malloc(matrix_count * sizeof(float));
    float *scores = (float *)malloc(
        (size_t)num_heads * (size_t)kv_tokens * sizeof(float));
    float *q_scaled = (float *)malloc(
        (size_t)num_heads * (size_t)head_dim * sizeof(float));
    float *destination = (float *)malloc(
        (size_t)num_heads * (size_t)head_dim * sizeof(float));
    const float **q_batch = (const float **)malloc(
        (size_t)num_heads * sizeof(*q_batch));
    const float **k_batch = (const float **)malloc(
        (size_t)num_heads * sizeof(*k_batch));
    float **score_batch = (float **)malloc(
        (size_t)num_heads * sizeof(*score_batch));
    const float **probability_batch = (const float **)malloc(
        (size_t)num_heads * sizeof(*probability_batch));
    const float **v_batch = (const float **)malloc(
        (size_t)num_heads * sizeof(*v_batch));
    float **destination_batch = (float **)malloc(
        (size_t)num_heads * sizeof(*destination_batch));
    if (!k_scaled || !v_f32 || !scores || !q_scaled || !destination ||
        !q_batch || !k_batch || !score_batch || !probability_batch ||
        !v_batch || !destination_batch) {
        free(destination_batch);
        free(v_batch);
        free(probability_batch);
        free(score_batch);
        free(k_batch);
        free(q_batch);
        free(destination);
        free(q_scaled);
        free(scores);
        free(v_f32);
        free(k_scaled);
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    /* aten::_scaled_dot_product_attention_math promotes BF16 Q/K/V to FP32,
     * applies sqrt(scale) independently to Q and K, then performs FP32 BMM,
     * FP32 softmax and FP32 P*V before the single BF16 output store. */
    const float split_scale = (float)sqrt(sqrt(1.0 / (double)head_dim));
    const size_t cache_head_stride =
        (size_t)cache_capacity * (size_t)aligned_head_dim;
    const int heads_per_kv = num_heads / num_kv_heads;

    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = h / heads_per_kv;
        const uint16_t *k_head = k_cache + (size_t)kv_head * cache_head_stride;
        const uint16_t *v_head = v_cache + (size_t)kv_head * cache_head_stride;
        float *k_repeated = k_scaled +
            (size_t)h * (size_t)kv_tokens * (size_t)head_dim;
        float *v_repeated = v_f32 +
            (size_t)h * (size_t)kv_tokens * (size_t)head_dim;
        for (int token = 0; token < kv_tokens; ++token) {
            for (int d = 0; d < head_dim; ++d) {
                const size_t compact = (size_t)token * (size_t)head_dim + (size_t)d;
                const size_t cached =
                    (size_t)token * (size_t)aligned_head_dim + (size_t)d;
                k_repeated[compact] = bf16_to_float(k_head[cached]) * split_scale;
                v_repeated[compact] = bf16_to_float(v_head[cached]);
            }
        }

        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        float *q_row = q_scaled + (size_t)h * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) {
            q_row[d] = bf16_to_float(float_to_bf16(q_head[d])) * split_scale;
        }
        q_batch[h] = q_row;
        k_batch[h] = k_repeated;
        score_batch[h] = scores + (size_t)h * (size_t)kv_tokens;
        probability_batch[h] = score_batch[h];
        v_batch[h] = v_repeated;
        destination_batch[h] = destination + (size_t)h * (size_t)head_dim;
    }

    const int group_count = 1;
    const int group_size = num_heads;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    int transpose_a = CBLAS_NO_TRANS;
    int transpose_b = CBLAS_TRANS;
    int m = 1;
    int n = kv_tokens;
    int k = head_dim;
    int lda = head_dim;
    int ldb = head_dim;
    int ldc = kv_tokens;
    ck_pytorch_sgemm_batch(
        CBLAS_ROW_MAJOR, &transpose_a, &transpose_b, &m, &n, &k,
        &alpha, q_batch, &lda, k_batch, &ldb, &beta, score_batch, &ldc,
        group_count, &group_size);

    for (int h = 0; h < num_heads; ++h) {
        (void)ck_pytorch_softmax_f32(score_batch[h], kv_tokens);
    }

    transpose_b = CBLAS_NO_TRANS;
    n = head_dim;
    k = kv_tokens;
    lda = kv_tokens;
    ldb = head_dim;
    ldc = head_dim;
    ck_pytorch_sgemm_batch(
        CBLAS_ROW_MAJOR, &transpose_a, &transpose_b, &m, &n, &k,
        &alpha, probability_batch, &lda, v_batch, &ldb,
        &beta, destination_batch, &ldc, group_count, &group_size);

    for (int h = 0; h < num_heads; ++h) {
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;
        const float *source = destination + (size_t)h * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) {
            out_head[d] = bf16_to_float(float_to_bf16(source[d]));
        }
        for (int d = head_dim; d < aligned_head_dim; ++d) out_head[d] = 0.0f;
    }

    free(destination_batch);
    free(v_batch);
    free(probability_batch);
    free(score_batch);
    free(k_batch);
    free(q_batch);
    free(destination);
    free(q_scaled);
    free(scores);
    free(v_f32);
    free(k_scaled);
    return CK_ATTENTION_STATUS_OK;
}

/* CPU flash SDPA rounds unnormalized probabilities to BF16 before P*V.
 * Keep the running denominator in FP32, including across cache tiles. */
static ck_attention_status_t ck_attention_prefill_bf16_pytorch_cpu_flash(
    const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
    float *output, int heads, int kv_heads, int tokens, int past,
    int capacity, int dim, int stride, ck_attention_reduction_t reduction)
{
    enum { Q_TILE = 64, KV_TILE = 512, MAX_DIM = 512 };
    if (!ck_pytorch_bf16_gemm || !ck_pytorch_attention_expf16 || dim > MAX_DIM)
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    /* Fixed 384 KiB per call, independent of sequence and cache capacity. */
    float scores[Q_TILE * KV_TILE], dst[Q_TILE * MAX_DIM];
    uint16_t probs[Q_TILE * KV_TILE], query[Q_TILE * MAX_DIM];
    const float scale = 1.0f / sqrtf((float)dim);
    const char trans = 'T', normal = 'N';
    const float one = 1.0f, zero = 0.0f;
    for (int h = 0; h < heads; ++h) {
        size_t base = (size_t)(h / (heads / kv_heads)) * capacity * stride;
        for (int offset = 0; offset < tokens; offset += Q_TILE) {
            int rows = tokens - offset < Q_TILE ? tokens - offset : Q_TILE;
            size_t pos = ((size_t)h * tokens + offset) * stride;
            float maxima[Q_TILE], sums[Q_TILE];
            for (int i = 0; i < rows; ++i) {
                maxima[i] = -INFINITY;
                sums[i] = 0;
                for (int d = 0; d < dim; ++d)
                    query[i * dim + d] = float_to_bf16(q[pos + (size_t)i * stride + d]);
            }
            int end = past + offset + rows;
            for (int start = 0; start < end; start += KV_TILE) {
                /* Keep the full key tile, including masked columns. Truncating at
                 * the last visible key changes GEMM and softmax reduction order. */
                int remaining = past + tokens - start;
                int cols = remaining < KV_TILE ? remaining : KV_TILE;
                size_t kv = base + (size_t)start * stride;
                ck_pytorch_bf16_gemm(&trans, &normal, &cols, &rows, &dim, &one,
                    k_cache + kv, &stride, query, &dim, &zero, scores, &cols);
                for (int i = 0; i < rows; ++i) {
                    float *row = scores + i * cols;
                    int valid = past + offset + i + 1 - start;
                    if (valid <= 0) {
                        memset(probs + i * cols, 0, cols * sizeof(uint16_t));
                        continue;
                    }
                    for (int j = valid; j < cols; ++j) row[j] = -INFINITY;
                    float maximum = fmaxf(maxima[i], ck_pytorch_scale_max_f32(row, cols, scale));
                    float prev = expf(maxima[i] - maximum);
                    sums[i] = prev * sums[i] + ck_pytorch_exp_sum_bf16(
                        row, probs + i * cols, cols, maximum, reduction);
                    maxima[i] = maximum;
                    if (start)
                        for (int d = 0; d < dim; ++d) dst[i * dim + d] *= prev;
                }
                ck_pytorch_bf16_gemm(&normal, &normal, &dim, &rows, &cols, &one,
                    v_cache + kv, &stride, probs, &cols, start ? &one : &zero, dst, &dim);
            }
            for (int i = 0; i < rows; ++i) {
                float *out = output + pos + (size_t)i * stride;
                float inv = 1.0f / sums[i];
                for (int d = 0; d < dim; ++d)
                    out[d] = bf16_to_float(float_to_bf16(dst[i * dim + d] * inv));
                for (int d = dim; d < stride; ++d) out[d] = 0;
            }
        }
    }
    return CK_ATTENTION_STATUS_OK;
}

static ck_attention_status_t ck_attention_prefill_bf16_pytorch_math_gqa_full(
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
    int aligned_head_dim)
{
    enum { CBLAS_ROW_MAJOR = 101, CBLAS_NO_TRANS = 111, CBLAS_TRANS = 112 };
    if (!ck_pytorch_sgemm_batch || !ck_pytorch_attention_expf16) {
        fprintf(stderr,
                "CK BF16 PyTorch full-matrix provider requires MKL "
                "cblas_sgemm_batch and SLEEF Sleef_expf16_u10\n");
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

    const int kv_tokens = past_tokens + q_tokens;
    const size_t q_matrix_count =
        (size_t)num_heads * (size_t)q_tokens * (size_t)head_dim;
    const size_t kv_matrix_count =
        (size_t)num_heads * (size_t)kv_tokens * (size_t)head_dim;
    const size_t score_count =
        (size_t)num_heads * (size_t)q_tokens * (size_t)kv_tokens;
    float *q_scaled = (float *)malloc(q_matrix_count * sizeof(float));
    float *k_scaled = (float *)malloc(kv_matrix_count * sizeof(float));
    float *v_f32 = (float *)malloc(kv_matrix_count * sizeof(float));
    float *scores = (float *)malloc(score_count * sizeof(float));
    float *destination = (float *)malloc(q_matrix_count * sizeof(float));
    const float **q_batch =
        (const float **)malloc((size_t)num_heads * sizeof(*q_batch));
    const float **k_batch =
        (const float **)malloc((size_t)num_heads * sizeof(*k_batch));
    float **score_batch =
        (float **)malloc((size_t)num_heads * sizeof(*score_batch));
    const float **probability_batch =
        (const float **)malloc((size_t)num_heads * sizeof(*probability_batch));
    const float **v_batch =
        (const float **)malloc((size_t)num_heads * sizeof(*v_batch));
    float **destination_batch =
        (float **)malloc((size_t)num_heads * sizeof(*destination_batch));
    if (!q_scaled || !k_scaled || !v_f32 || !scores || !destination ||
        !q_batch || !k_batch || !score_batch || !probability_batch ||
        !v_batch || !destination_batch) {
        free(destination_batch);
        free(v_batch);
        free(probability_batch);
        free(score_batch);
        free(k_batch);
        free(q_batch);
        free(destination);
        free(scores);
        free(v_f32);
        free(k_scaled);
        free(q_scaled);
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }

    const float split_scale = (float)sqrt(sqrt(1.0 / (double)head_dim));
    const size_t cache_head_stride =
        (size_t)cache_capacity * (size_t)aligned_head_dim;
    const int heads_per_kv = num_heads / num_kv_heads;
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = h / heads_per_kv;
        const uint16_t *k_head =
            k_cache + (size_t)kv_head * cache_head_stride;
        const uint16_t *v_head =
            v_cache + (size_t)kv_head * cache_head_stride;
        float *q_head =
            q_scaled + (size_t)h * (size_t)q_tokens * (size_t)head_dim;
        float *k_head_f32 =
            k_scaled + (size_t)h * (size_t)kv_tokens * (size_t)head_dim;
        float *v_head_f32 =
            v_f32 + (size_t)h * (size_t)kv_tokens * (size_t)head_dim;
        for (int token = 0; token < q_tokens; ++token) {
            const float *q_row = q +
                ((size_t)h * (size_t)q_tokens + (size_t)token) *
                    (size_t)aligned_head_dim;
            float *q_row_f32 =
                q_head + (size_t)token * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                q_row_f32[d] =
                    bf16_to_float(float_to_bf16(q_row[d])) * split_scale;
            }
        }
        for (int token = 0; token < kv_tokens; ++token) {
            const uint16_t *k_row =
                k_head + (size_t)token * (size_t)aligned_head_dim;
            const uint16_t *v_row =
                v_head + (size_t)token * (size_t)aligned_head_dim;
            float *k_row_f32 =
                k_head_f32 + (size_t)token * (size_t)head_dim;
            float *v_row_f32 =
                v_head_f32 + (size_t)token * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                k_row_f32[d] = bf16_to_float(k_row[d]) * split_scale;
                v_row_f32[d] = bf16_to_float(v_row[d]);
            }
        }
        q_batch[h] = q_head;
        k_batch[h] = k_head_f32;
        score_batch[h] =
            scores + (size_t)h * (size_t)q_tokens * (size_t)kv_tokens;
        probability_batch[h] = score_batch[h];
        v_batch[h] = v_head_f32;
        destination_batch[h] =
            destination + (size_t)h * (size_t)q_tokens * (size_t)head_dim;
    }

    const int group_count = 1;
    const int group_size = num_heads;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    int transpose_a = CBLAS_NO_TRANS;
    int transpose_b = CBLAS_TRANS;
    int m = q_tokens;
    int n = kv_tokens;
    int k = head_dim;
    int lda = head_dim;
    int ldb = head_dim;
    int ldc = kv_tokens;
    ck_pytorch_sgemm_batch(
        CBLAS_ROW_MAJOR, &transpose_a, &transpose_b, &m, &n, &k,
        &alpha, q_batch, &lda, k_batch, &ldb, &beta, score_batch, &ldc,
        group_count, &group_size);

    /* PyTorch math SDPA reduces each causal row across the complete key
     * width. Masked future entries remain -inf and therefore contribute
     * zero to the same vector reduction tree as the valid prefix. */
    for (int h = 0; h < num_heads; ++h) {
        float *score_head = score_batch[h];
        for (int token = 0; token < q_tokens; ++token) {
            float *score_row =
                score_head + (size_t)token * (size_t)kv_tokens;
            const int valid = past_tokens + token + 1;
            for (int key_token = valid; key_token < kv_tokens; ++key_token) {
                score_row[key_token] = -INFINITY;
            }
            (void)ck_pytorch_softmax_f32(score_row, kv_tokens);
        }
    }

    transpose_b = CBLAS_NO_TRANS;
    n = head_dim;
    k = kv_tokens;
    lda = kv_tokens;
    ldb = head_dim;
    ldc = head_dim;
    ck_pytorch_sgemm_batch(
        CBLAS_ROW_MAJOR, &transpose_a, &transpose_b, &m, &n, &k,
        &alpha, probability_batch, &lda, v_batch, &ldb,
        &beta, destination_batch, &ldc, group_count, &group_size);

    for (int h = 0; h < num_heads; ++h) {
        const float *source =
            destination + (size_t)h * (size_t)q_tokens * (size_t)head_dim;
        for (int token = 0; token < q_tokens; ++token) {
            float *out_row = output +
                ((size_t)h * (size_t)q_tokens + (size_t)token) *
                    (size_t)aligned_head_dim;
            const float *source_row =
                source + (size_t)token * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                out_row[d] =
                    bf16_to_float(float_to_bf16(source_row[d]));
            }
            for (int d = head_dim; d < aligned_head_dim; ++d) {
                out_row[d] = 0.0f;
            }
        }
    }

    free(destination_batch);
    free(v_batch);
    free(probability_batch);
    free(score_batch);
    free(k_batch);
    free(q_batch);
    free(destination);
    free(scores);
    free(v_f32);
    free(k_scaled);
    free(q_scaled);
    return CK_ATTENTION_STATUS_OK;
}

static ck_attention_status_t ck_attention_decode_bf16_pytorch_cpu_flash_masked(
    const float *q_token,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    float *out_token,
    const float *selected_indices,
    int selection_width,
    int num_heads,
    int num_kv_heads,
    int kv_tokens,
    int cache_capacity,
    int head_dim,
    int aligned_head_dim,
    ck_attention_reduction_t reduction)
{
    enum { CK_PYTORCH_KV_SPLIT = 512, CK_PYTORCH_MAX_HEAD_DIM = 512 };
    if (head_dim > CK_PYTORCH_MAX_HEAD_DIM || aligned_head_dim > CK_PYTORCH_MAX_HEAD_DIM) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    if (!ck_pytorch_bf16_gemm || !ck_pytorch_attention_expf16) {
        fprintf(stderr,
                "CK BF16 PyTorch SDPA provider requires MKL gemm_bf16bf16f32 "
                "and SLEEF Sleef_expf16_u10; set CK_MKL_LIBRARY and "
                "CK_SLEEF_LIBRARY\n");
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        const uint16_t *k_head = k_cache + (size_t)kv_head * head_stride;
        const uint16_t *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;
        uint16_t q_bf16[CK_PYTORCH_MAX_HEAD_DIM] __attribute__((aligned(64)));
        uint16_t probabilities[CK_PYTORCH_KV_SPLIT] __attribute__((aligned(64)));
        float scores[CK_PYTORCH_KV_SPLIT] __attribute__((aligned(64)));
        float destination[CK_PYTORCH_MAX_HEAD_DIM] __attribute__((aligned(64)));
        for (int d = 0; d < head_dim; ++d) q_bf16[d] = float_to_bf16(q_head[d]);

        float running_max = -INFINITY;
        float running_sum = 0.0f;
        int has_destination = 0;
        for (int start = 0; start < kv_tokens; start += CK_PYTORCH_KV_SPLIT) {
            const int block = kv_tokens - start < CK_PYTORCH_KV_SPLIT
                ? kv_tokens - start : CK_PYTORCH_KV_SPLIT;
            const char transpose = 'T';
            const char no_transpose = 'N';
            const int one = 1;
            const float one_f = 1.0f;
            const float zero_f = 0.0f;
            ck_pytorch_bf16_gemm(
                &transpose, &no_transpose, &block, &one, &head_dim,
                &one_f, k_head + (size_t)start * (size_t)aligned_head_dim,
                &aligned_head_dim, q_bf16, &aligned_head_dim,
                &zero_f, scores, &block);

            if (selected_indices) {
                int selected = 0;
                int cursor = 0;
                while (cursor < selection_width &&
                       (int)selected_indices[cursor] < start) {
                    ++cursor;
                }
                for (int token = 0; token < block; ++token) {
                    const int absolute_token = start + token;
                    while (cursor < selection_width &&
                           selected_indices[cursor] >= 0.0f &&
                           (int)selected_indices[cursor] < absolute_token) {
                        ++cursor;
                    }
                    if (cursor < selection_width &&
                        (int)selected_indices[cursor] == absolute_token) {
                        ++selected;
                        ++cursor;
                    } else {
                        scores[token] = -INFINITY;
                    }
                }
                if (selected == 0 && !has_destination) continue;
            }

            const float block_max = ck_pytorch_scale_max_f32(scores, block, scale);
            const float maximum = running_max > block_max ? running_max : block_max;
            const float block_sum = ck_pytorch_exp_sum_bf16(
                scores, probabilities, block, maximum, reduction);
            const float previous_scale = expf(running_max - maximum);
            running_sum = block_sum + previous_scale * running_sum;
            if (has_destination) {
                const __m512 previous_scale_v = _mm512_set1_ps(previous_scale);
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    _mm512_storeu_ps(
                        destination + d,
                        _mm512_mul_ps(_mm512_loadu_ps(destination + d), previous_scale_v));
                }
                for (; d < head_dim; ++d) destination[d] *= previous_scale;
            }
            const float beta = has_destination ? 1.0f : 0.0f;
            ck_pytorch_bf16_gemm(
                &no_transpose, &no_transpose, &head_dim, &one, &block,
                &one_f, v_head + (size_t)start * (size_t)aligned_head_dim,
                &aligned_head_dim, probabilities, &block,
                &beta, destination, &head_dim);
            running_max = maximum;
            has_destination = 1;
        }

        if (!has_destination) {
            return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
        }
        const float reciprocal = running_sum != 0.0f ? 1.0f / running_sum : 1.0f;
        for (int d = 0; d < head_dim; ++d) {
            out_head[d] = bf16_to_float(float_to_bf16(destination[d] * reciprocal));
        }
        for (int d = head_dim; d < aligned_head_dim; ++d) out_head[d] = 0.0f;
    }
    return CK_ATTENTION_STATUS_OK;
}

#endif

#if !defined(__AVX512F__) && !defined(CK_PORTABLE_BF16)
size_t attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(
    int q_tokens, int kv_tokens, int head_dim)
{
    (void)q_tokens;
    (void)kv_tokens;
    (void)head_dim;
    return 0;
}

int attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int q_tokens, int kv_tokens,
    int head_dim, int aligned_head_dim, int kv_stride_tokens,
    void *workspace, size_t workspace_bytes)
{
    (void)q; (void)k; (void)v; (void)output;
    (void)num_heads; (void)num_kv_heads; (void)q_tokens; (void)kv_tokens;
    (void)head_dim; (void)aligned_head_dim; (void)kv_stride_tokens;
    (void)workspace; (void)workspace_bytes;
    return 0;
}

int attention_forward_causal_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int tokens,
    int head_dim, int aligned_head_dim,
    void *workspace, size_t workspace_bytes)
{
    (void)q; (void)k; (void)v; (void)output;
    (void)num_heads; (void)num_kv_heads; (void)tokens;
    (void)head_dim; (void)aligned_head_dim;
    (void)workspace; (void)workspace_bytes;
    return 0;
}
#endif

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
    int position)
{
    (void)score_scratch;
    if (!query || !key_cache || !value_cache || !selected_indices || !output ||
        rows <= 0 || query_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
        selection_width <= 0 || context_length <= 0 || position < 0 ||
        position + rows > context_length || query_heads % kv_heads != 0) {
        fprintf(stderr, "CK sparse BF16 CPU-flash attention: invalid contract\n");
        abort();
    }

#if defined(__AVX512F__)
    for (int row = 0; row < rows; ++row) {
        const int visible_tokens = position + row + 1;
        const ck_attention_status_t status =
            ck_attention_decode_bf16_pytorch_cpu_flash_masked(
                query + (size_t)row * (size_t)query_heads * (size_t)head_dim,
                key_cache, value_cache,
                output + (size_t)row * (size_t)query_heads * (size_t)head_dim,
                selected_indices + (size_t)row * (size_t)selection_width,
                selection_width, query_heads, kv_heads, visible_tokens,
                context_length, head_dim, head_dim, CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH);
        if (status != CK_ATTENTION_STATUS_OK) {
            fprintf(stderr,
                    "CK sparse BF16 CPU-flash attention unavailable (status=%d)\n",
                    (int)status);
            abort();
        }
    }
#else
    fprintf(stderr,
            "CK sparse BF16 CPU-flash attention requires AVX-512F; "
            "no numerically different fallback is permitted\n");
    abort();
#endif
}

int ck_attention_sparse_bf16_pytorch_gqa_available(void)
{
#if defined(__AVX512F__)
    return ck_attention_bf16_pytorch_gqa_available();
#else
    return 0;
#endif
}

int ck_attention_bf16_pytorch_gqa_available(void)
{
#if defined(__AVX512F__)
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    return ck_pytorch_sgemm_batch != NULL &&
           ck_pytorch_attention_expf16 != NULL;
#else
    return 1;
#endif
}

static size_t ck_muse_attention_checked_product(
    size_t left, size_t right, const char *label)
{
    if (left != 0 && right > SIZE_MAX / left) {
        fprintf(stderr,
                "HARD KERNEL CONTRACT FAULT: Muse eager attention %s "
                "size overflow\n", label);
        abort();
    }
    return left * right;
}

/* Keep the full softmax width while bounding the number of query rows held
 * in planner-owned scratch.  The first tile retains the eager arithmetic for
 * prompts of at most this many tokens. */
#define CK_MUSE_PREFILL_QUERY_TILE 1024

int ck_muse_attention_compiled(void)
{
#if defined(__AVX512F__) && defined(USE_ONEDNN)
    return 1;
#else
    return 0;
#endif
}

static void ck_attention_muse_eager_bf16_storage_impl(
    const float *q,
    const float *k,
    const float *v,
    const float *k_new,
    const float *v_new,
    float *output,
    int num_heads,
    int num_kv_heads,
    int query_tokens,
    int kv_tokens,
    int kv_stride_tokens,
    int past_tokens,
    int head_dim,
    int aligned_head_dim,
    int sliding_window,
    float *scores,
    size_t scores_bytes,
    uint16_t *key_rows,
    size_t key_rows_bytes,
    uint16_t *value_columns,
    size_t value_columns_bytes,
    uint16_t *gemm_rows,
    size_t gemm_rows_bytes,
    uint16_t *gemm_scores,
    size_t gemm_scores_bytes)
{
#if defined(__AVX512F__) && defined(USE_ONEDNN)
    if (!q || !k || !v || !output || num_heads <= 0 || num_kv_heads <= 0 ||
        query_tokens <= 0 || kv_tokens < query_tokens ||
        kv_stride_tokens < kv_tokens || head_dim <= 0 ||
        aligned_head_dim != head_dim || num_heads % num_kv_heads != 0 ||
        (!!k_new != !!v_new) ||
        (k_new && (past_tokens < 0 || past_tokens != kv_tokens - query_tokens))) {
        fprintf(stderr, "HARD KERNEL CONTRACT FAULT: invalid Muse eager attention dimensions\n");
        abort();
    }

    const int workspace_rows = query_tokens < CK_MUSE_PREFILL_QUERY_TILE
        ? query_tokens : CK_MUSE_PREFILL_QUERY_TILE;
    const size_t score_count = ck_muse_attention_checked_product(
        (size_t)workspace_rows, (size_t)kv_tokens, "score");
    const size_t kv_matrix_count = ck_muse_attention_checked_product(
        (size_t)kv_tokens, (size_t)head_dim, "KV matrix");
    const size_t row_count = ck_muse_attention_checked_product(
        (size_t)workspace_rows, (size_t)head_dim, "row matrix");
    if (score_count > SIZE_MAX / sizeof(*scores) ||
        kv_matrix_count > SIZE_MAX / sizeof(*key_rows) ||
        row_count > SIZE_MAX / sizeof(*gemm_rows)) {
        fprintf(stderr,
                "HARD KERNEL CONTRACT FAULT: Muse eager attention workspace "
                "byte size overflow\n");
        abort();
    }
    if (!scores || scores_bytes < score_count * sizeof(*scores) ||
        !key_rows || key_rows_bytes < kv_matrix_count * sizeof(*key_rows) ||
        !value_columns ||
            value_columns_bytes < kv_matrix_count * sizeof(*value_columns) ||
        !gemm_rows || gemm_rows_bytes < row_count * sizeof(*gemm_rows) ||
        !gemm_scores ||
            gemm_scores_bytes < score_count * sizeof(*gemm_scores)) {
        fprintf(stderr,
                "HARD KERNEL CONTRACT FAULT: Muse eager attention received "
                "an undersized planner-owned workspace\n");
        abort();
    }
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    if (!ck_pytorch_attention_expf16) {
        fprintf(stderr,
                "HARD KERNEL CONTRACT FAULT: Muse eager attention requires "
                "Sleef_expf16_u10 from CK_SLEEF_LIBRARY\n");
        abort();
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    const int heads_per_kv = num_heads / num_kv_heads;
    const int query_position_offset = kv_tokens - query_tokens;
    const size_t query_head_stride = ck_muse_attention_checked_product(
        (size_t)query_tokens, (size_t)aligned_head_dim, "query stride");
    const size_t kv_head_stride = ck_muse_attention_checked_product(
        (size_t)kv_stride_tokens, (size_t)aligned_head_dim, "KV stride");
    (void)ck_muse_attention_checked_product(
        (size_t)num_heads, query_head_stride, "query tensor");
    (void)ck_muse_attention_checked_product(
        (size_t)num_kv_heads, kv_head_stride, "KV tensor");

    for (int head = 0; head < num_heads; ++head) {
        const int kv_head = head / heads_per_kv;
        const float *key_head = k + (size_t)kv_head * kv_head_stride;
        const float *value_head = v + (size_t)kv_head * kv_head_stride;
        for (int token = 0; token < kv_tokens; ++token) {
            const float *key_row = token < past_tokens ?
                key_head + (size_t)token * (size_t)aligned_head_dim :
                (k_new ? k_new + ((size_t)kv_head * (size_t)query_tokens +
                    (size_t)(token - past_tokens)) * (size_t)aligned_head_dim :
                    key_head + (size_t)token * (size_t)aligned_head_dim);
            const float *value_row = token < past_tokens ?
                value_head + (size_t)token * (size_t)aligned_head_dim :
                (v_new ? v_new + ((size_t)kv_head * (size_t)query_tokens +
                    (size_t)(token - past_tokens)) * (size_t)aligned_head_dim :
                    value_head + (size_t)token * (size_t)aligned_head_dim);
            for (int dim = 0; dim < head_dim; ++dim) {
                key_rows[(size_t)token * (size_t)head_dim + (size_t)dim] =
                    float_to_bf16(key_row[dim]);
                value_columns[(size_t)dim * (size_t)kv_tokens + (size_t)token] =
                    float_to_bf16(value_row[dim]);
            }
        }

        const float *query_head = q + (size_t)head * query_head_stride;
        float *output_head = output + (size_t)head * query_head_stride;
        for (int query_start = 0; query_start < query_tokens;
             query_start += CK_MUSE_PREFILL_QUERY_TILE) {
            const int tile_rows = query_tokens - query_start < CK_MUSE_PREFILL_QUERY_TILE
                ? query_tokens - query_start : CK_MUSE_PREFILL_QUERY_TILE;
            gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace(
                query_head + (size_t)query_start * (size_t)head_dim,
                key_rows, NULL, scores,
                tile_rows, kv_tokens, head_dim,
                gemm_rows, gemm_rows_bytes, gemm_scores, gemm_scores_bytes,
                NULL, 0);

            for (int query_token = 0; query_token < tile_rows; ++query_token) {
                const int query_position = query_position_offset + query_start + query_token;
                const int visible_end = query_position + 1;
                int visible_begin = 0;
                if (sliding_window > 0 && visible_end > sliding_window) {
                    visible_begin = visible_end - sliding_window;
                }
                float *score_row = scores +
                    (size_t)query_token * (size_t)kv_tokens;
                for (int token = 0; token < kv_tokens; ++token) {
                    score_row[token] = bf16_to_float(
                        float_to_bf16(score_row[token] * scale));
                    if (token < visible_begin || token >= visible_end) {
                        score_row[token] = -INFINITY;
                    }
                }
                (void)ck_pytorch_softmax_f32(score_row, kv_tokens);
            }
            gemm_nt_bf16_pytorch_onednn_3_12_brgemm_bf16_storage_workspace(
                scores, value_columns, NULL,
                output_head + (size_t)query_start * (size_t)head_dim,
                tile_rows, head_dim, kv_tokens,
                gemm_scores, gemm_scores_bytes, gemm_rows, gemm_rows_bytes,
                NULL, 0);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)k_new; (void)v_new; (void)output; (void)num_heads;
    (void)num_kv_heads; (void)query_tokens; (void)kv_tokens;
    (void)kv_stride_tokens; (void)past_tokens; (void)head_dim; (void)aligned_head_dim;
    (void)sliding_window;
    (void)scores; (void)scores_bytes; (void)key_rows; (void)key_rows_bytes;
    (void)value_columns; (void)value_columns_bytes;
    (void)gemm_rows; (void)gemm_rows_bytes;
    (void)gemm_scores; (void)gemm_scores_bytes;
    fprintf(stderr,
            "HARD KERNEL CONTRACT FAULT: Muse eager attention requires "
            "AVX-512 and USE_ONEDNN=1\n");
    abort();
#endif
}

void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes)
{
    ck_attention_muse_eager_bf16_storage_impl(
        q, k, v, NULL, NULL, output, num_heads, num_kv_heads, num_tokens, num_tokens,
        kv_stride_tokens, 0, head_dim, aligned_head_dim, 0,
        scores, scores_bytes, key_rows, key_rows_bytes,
        value_columns, value_columns_bytes, gemm_rows, gemm_rows_bytes,
        gemm_scores, gemm_scores_bytes);
}

void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_sliding(
    const float *q, const float *k, const float *v, float *output,
    int num_heads, int num_kv_heads, int num_tokens, int head_dim,
    int aligned_head_dim, int kv_stride_tokens, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes)
{
    ck_attention_muse_eager_bf16_storage_impl(
        q, k, v, NULL, NULL, output, num_heads, num_kv_heads, num_tokens, num_tokens,
        kv_stride_tokens, 0, head_dim, aligned_head_dim, sliding_window,
        scores, scores_bytes, key_rows, key_rows_bytes,
        value_columns, value_columns_bytes, gemm_rows, gemm_rows_bytes,
        gemm_scores, gemm_scores_bytes);
}

void attention_forward_decode_head_major_gqa_muse_eager_bf16_storage(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes)
{
    ck_attention_muse_eager_bf16_storage_impl(
        q_token, k_cache, v_cache, NULL, NULL, out_token, num_heads, num_kv_heads,
        1, kv_tokens, cache_capacity, 0, head_dim, aligned_head_dim, 0,
        scores, scores_bytes, key_rows, key_rows_bytes,
        value_columns, value_columns_bytes, gemm_rows, gemm_rows_bytes,
        gemm_scores, gemm_scores_bytes);
}

void attention_forward_decode_head_major_gqa_muse_eager_bf16_storage_sliding(
    const float *q_token, const float *k_cache, const float *v_cache,
    float *out_token, int num_heads, int num_kv_heads, int kv_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes)
{
    ck_attention_muse_eager_bf16_storage_impl(
        q_token, k_cache, v_cache, NULL, NULL, out_token, num_heads, num_kv_heads,
        1, kv_tokens, cache_capacity, 0, head_dim, aligned_head_dim,
        sliding_window, scores, scores_bytes, key_rows, key_rows_bytes,
        value_columns, value_columns_bytes, gemm_rows, gemm_rows_bytes,
        gemm_scores, gemm_scores_bytes);
}

void attention_forward_causal_head_major_gqa_muse_eager_bf16_storage_append(
    const float *q, const float *k_new, const float *v_new,
    const float *k_cache, const float *v_cache, float *output,
    int num_heads, int num_kv_heads, int query_tokens, int past_tokens,
    int cache_capacity, int head_dim, int aligned_head_dim, int sliding_window,
    float *scores, size_t scores_bytes,
    uint16_t *key_rows, size_t key_rows_bytes,
    uint16_t *value_columns, size_t value_columns_bytes,
    uint16_t *gemm_rows, size_t gemm_rows_bytes,
    uint16_t *gemm_scores, size_t gemm_scores_bytes)
{
    if (!k_new || !v_new || !k_cache || !v_cache ||
        past_tokens < 0 || query_tokens <= 0 ||
        past_tokens > INT_MAX - query_tokens) {
        fprintf(stderr, "HARD KERNEL CONTRACT FAULT: invalid Muse append positions\n");
        abort();
    }
    ck_attention_muse_eager_bf16_storage_impl(
        q, k_cache, v_cache, k_new, v_new, output, num_heads, num_kv_heads,
        query_tokens, past_tokens + query_tokens, cache_capacity, past_tokens,
        head_dim, aligned_head_dim, sliding_window,
        scores, scores_bytes, key_rows, key_rows_bytes,
        value_columns, value_columns_bytes, gemm_rows, gemm_rows_bytes,
        gemm_scores, gemm_scores_bytes);
}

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
    ck_attention_reduction_t reduction)
{
    if (!q_token || !k_cache || !v_cache || !out_token ||
        num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 ||
        cache_capacity <= 0 || kv_tokens > cache_capacity ||
        head_dim <= 0 || aligned_head_dim < head_dim ||
        num_heads % num_kv_heads != 0) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
#if defined(__AVX512F__)
    if (reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH ||
        reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_212 ||
        reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_28) {
        pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
        return ck_attention_decode_bf16_pytorch_cpu_flash_masked(
            q_token, k_cache, v_cache, out_token, NULL, 0, num_heads,
            num_kv_heads, kv_tokens, cache_capacity, head_dim, aligned_head_dim, reduction);
    }
#endif
    if (reduction != CK_ATTN_REDUCTION_BF16_PYTORCH_SDPA) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

#if defined(__AVX512F__)
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    return ck_attention_decode_bf16_pytorch_math_gqa(
        q_token, k_cache, v_cache, out_token, num_heads, num_kv_heads,
        kv_tokens, cache_capacity, head_dim, aligned_head_dim);
#else
    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;
    for (int h = 0; h < num_heads; ++h) {
        const int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
        const uint16_t *k_head = k_cache + (size_t)kv_head * head_stride;
        const uint16_t *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

        float maximum = -INFINITY;
        for (int token = 0; token < kv_tokens; ++token) {
            const uint16_t *k_row = k_head + (size_t)token * (size_t)aligned_head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = fmaf(q_head[d], bf16_to_float(k_row[d]), dot);
            }
            const float score = dot * scale;
            if (score > maximum) maximum = score;
        }

        for (int d = 0; d < aligned_head_dim; ++d) out_head[d] = 0.0f;
        float denominator = 0.0f;
        for (int token = 0; token < kv_tokens; ++token) {
            const uint16_t *k_row = k_head + (size_t)token * (size_t)aligned_head_dim;
            const uint16_t *v_row = v_head + (size_t)token * (size_t)aligned_head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot = fmaf(q_head[d], bf16_to_float(k_row[d]), dot);
            }
            const float probability = expf(dot * scale - maximum);
            denominator += probability;
            for (int d = 0; d < head_dim; ++d) {
                out_head[d] = fmaf(probability, bf16_to_float(v_row[d]), out_head[d]);
            }
        }
        const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            out_head[d] = bf16_to_float(float_to_bf16(out_head[d] * inverse));
        }
    }
    return CK_ATTENTION_STATUS_OK;
#endif
}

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
    size_t token_workspace_bytes)
{
    if (!q || !k_cache || !v_cache || !output ||
        num_heads <= 0 || num_kv_heads <= 0 || q_tokens <= 0 ||
        past_tokens < 0 || cache_capacity < q_tokens || past_tokens > cache_capacity - q_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    if (reduction != CK_ATTN_REDUCTION_BF16_PYTORCH_SDPA) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

    if (q_tokens >= CK_GGML_FA_TILE_Q) {
        ck_attention_f16_prefill_qtile64_args_t args = {
            .q = q, .k_cache = k_cache, .v_cache = v_cache, .output = output,
            .num_heads = num_heads, .num_kv_heads = num_kv_heads,
            .q_tokens = q_tokens, .past_tokens = past_tokens,
            .cache_capacity = cache_capacity, .head_dim = head_dim,
            .aligned_head_dim = aligned_head_dim, .cache_is_bf16 = 1,
        };
        ck_threadpool_t *pool = ck_threadpool_global();
        int active = pool ? ck_threadpool_n_threads(pool) : 1;
        if (active > num_kv_heads) active = num_kv_heads;
        if (pool && active > 1 && ck_threadpool_thread_id(pool) <= 0) {
            ck_threadpool_dispatch_n(pool, active, ck_attention_f16_prefill_qtile64_work, &args);
        } else {
            ck_attention_f16_prefill_qtile64_work(0, 1, &args);
        }
        const size_t count = (size_t)num_heads * (size_t)q_tokens * (size_t)aligned_head_dim;
        for (size_t i = 0; i < count; ++i) {
            output[i] = bf16_to_float(float_to_bf16(output[i]));
        }
        return CK_ATTENTION_STATUS_OK;
    }

    const size_t token_elems = (size_t)num_heads * (size_t)aligned_head_dim;
    if (token_elems > SIZE_MAX / (2 * sizeof(float)) ||
        !token_workspace || token_workspace_bytes < 2 * token_elems * sizeof(float)) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    float *q_token = token_workspace;
    float *out_token = token_workspace + token_elems;
    ck_attention_status_t status = CK_ATTENTION_STATUS_OK;
    for (int t = 0; t < q_tokens; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            memcpy(q_token + (size_t)h * (size_t)aligned_head_dim,
                   q + ((size_t)h * (size_t)q_tokens + (size_t)t) * (size_t)aligned_head_dim,
                   (size_t)aligned_head_dim * sizeof(float));
        }
        status = attention_forward_decode_head_major_gqa_bf16cache_pytorch_contract(
            q_token, k_cache, v_cache, out_token,
            num_heads, num_kv_heads, past_tokens + t + 1, cache_capacity,
            head_dim, aligned_head_dim, reduction);
        if (status != CK_ATTENTION_STATUS_OK) break;
        for (int h = 0; h < num_heads; ++h) {
            memcpy(output + ((size_t)h * (size_t)q_tokens + (size_t)t) * (size_t)aligned_head_dim,
                   out_token + (size_t)h * (size_t)aligned_head_dim,
                   (size_t)aligned_head_dim * sizeof(float));
        }
    }
    return status;
}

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
    ck_attention_reduction_t reduction)
{
    if (q_tokens >= CK_GGML_FA_TILE_Q) {
        return attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract_workspace(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction,
            NULL, 0);
    }
    if (num_heads <= 0 || aligned_head_dim <= 0 ||
        (size_t) num_heads > SIZE_MAX / (size_t) aligned_head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t token_elements = (size_t) num_heads * (size_t) aligned_head_dim;
    if (token_elements > SIZE_MAX / (2 * sizeof(float))) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
    const size_t workspace_bytes = 2 * token_elements * sizeof(float);
    float *workspace = (float *) malloc(workspace_bytes);
    if (!workspace) return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    const ck_attention_status_t status =
        attention_forward_causal_head_major_gqa_prefill_append_bf16cache_pytorch_contract_workspace(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction,
            workspace, workspace_bytes);
    free(workspace);
    return status;
}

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
    ck_attention_reduction_t reduction)
{
    if (!q || !k_cache || !v_cache || !output ||
        num_heads <= 0 || num_kv_heads <= 0 ||
        num_heads % num_kv_heads != 0 ||
        q_tokens <= 0 || past_tokens < 0 ||
        past_tokens > cache_capacity || q_tokens > cache_capacity - past_tokens ||
        head_dim <= 0 || aligned_head_dim < head_dim) {
        return CK_ATTENTION_STATUS_INVALID_ARGUMENT;
    }
#if defined(__AVX512F__)
    if (reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH ||
        reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_212 ||
        reduction == CK_ATTN_REDUCTION_BF16_PYTORCH_CPU_FLASH_28) {
        pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
        return ck_attention_prefill_bf16_pytorch_cpu_flash(
            q, k_cache, v_cache, output, num_heads, num_kv_heads, q_tokens,
            past_tokens, cache_capacity, head_dim, aligned_head_dim, reduction);
    }
#endif
    if (reduction != CK_ATTN_REDUCTION_BF16_PYTORCH_SDPA) {
        return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
    }

#if defined(__AVX512F__)
    pthread_once(&ck_pytorch_attention_once, ck_bind_pytorch_attention_primitives);
    return ck_attention_prefill_bf16_pytorch_math_gqa_full(
        q, k_cache, v_cache, output,
        num_heads, num_kv_heads, q_tokens, past_tokens, cache_capacity,
        head_dim, aligned_head_dim);
#else
    return CK_ATTENTION_STATUS_UNSUPPORTED_CONTRACT;
#endif
}

void attention_forward_decode_head_major_gqa_flash_f16cache(const float *q_token,
                                                            const uint16_t *k_cache,
                                                            const uint16_t *v_cache,
                                                            float *out_token,
                                                            int num_heads,
                                                            int num_kv_heads,
                                                            int kv_tokens,
                                                            int cache_capacity,
                                                            int head_dim,
                                                            int aligned_head_dim)
{
    if (!q_token || !k_cache || !v_cache || !out_token) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;
    const size_t scratch_elems = (size_t)kv_tokens * (size_t)aligned_head_dim;
    const size_t scratch_bytes = scratch_elems * sizeof(float);
    const size_t max_stack_bytes = 1024u * 1024u;

    if (scratch_bytes * 2u > max_stack_bytes) {
        for (int h = 0; h < num_heads; ++h) {
            int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
            const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
            const uint16_t *k_head = k_cache + (size_t)kv_head * head_stride;
            const uint16_t *v_head = v_cache + (size_t)kv_head * head_stride;
            float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

            for (int d = 0; d < aligned_head_dim; ++d) {
                out_head[d] = 0.0f;
            }

            float max_score = -INFINITY;
            for (int j = 0; j < kv_tokens; ++j) {
                const uint16_t *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_head[d] * CK_FP16_TO_FP32(k_vec[d]);
                }
                const float score = dot * scale;
                if (score > max_score) {
                    max_score = score;
                }
            }

            float sum = 0.0f;
            for (int j = 0; j < kv_tokens; ++j) {
                const uint16_t *k_vec = k_head + (size_t)j * (size_t)aligned_head_dim;
                const uint16_t *v_vec = v_head + (size_t)j * (size_t)aligned_head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_head[d] * CK_FP16_TO_FP32(k_vec[d]);
                }
                const float w = expf(dot * scale - max_score);
                sum += w;
                for (int d = 0; d < head_dim; ++d) {
                    out_head[d] += w * CK_FP16_TO_FP32(v_vec[d]);
                }
            }

            if (sum > 0.0f) {
                const float inv_sum = 1.0f / sum;
                for (int d = 0; d < head_dim; ++d) {
                    out_head[d] *= inv_sum;
                }
            }
            for (int d = head_dim; d < aligned_head_dim; ++d) {
                out_head[d] = 0.0f;
            }
        }
        return;
    }

    float *k_head_fp32 = (float *)alloca(scratch_bytes);
    float *v_head_fp32 = (float *)alloca(scratch_bytes);

    for (int kv_head = 0; kv_head < num_kv_heads; ++kv_head) {
        const uint16_t *k_head = k_cache + (size_t)kv_head * head_stride;
        const uint16_t *v_head = v_cache + (size_t)kv_head * head_stride;
        const int q_begin = (int)((long long)kv_head * (long long)num_heads / (long long)num_kv_heads);
        const int q_end = (int)((long long)(kv_head + 1) * (long long)num_heads / (long long)num_kv_heads);

        ck_local_fp16_to_fp32_2d(k_head, k_head_fp32, kv_tokens, aligned_head_dim, aligned_head_dim, aligned_head_dim);
        ck_local_fp16_to_fp32_2d(v_head, v_head_fp32, kv_tokens, aligned_head_dim, aligned_head_dim, aligned_head_dim);

        for (int h = q_begin; h < q_end; ++h) {
            const float *q_head = q_token + (size_t)h * (size_t)aligned_head_dim;
            float *out_head = out_token + (size_t)h * (size_t)aligned_head_dim;

            attention_flash_decode(out_head,
                                   q_head,
                                   k_head_fp32,
                                   v_head_fp32,
                                   1,
                                   kv_tokens,
                                   1,
                                   aligned_head_dim,
                                   scale);
        }
    }
}

/**
 * @brief WARNING: This is NOT true flash attention!
 *
 * This function is named "flash" but implements regular attention with O(n) complexity.
 * It's kept for reference and as a fallback.
 *
 * TRUE flash attention is implemented in attention_flash_true.c
 * @test test_kv_cache_attention.py::TestKVCacheAttention::test_regular_decode
 * @test test_attention.py::TestAttentionForward::test_regular_decode
 *
 * Regular attention decode (score-matrix version) for fallback.
 *
 * After changes: make test
 */
void attention_forward_decode_head_major_gqa_regular(const float *q_token,
                                                   const float *k_cache,
                                                   const float *v_cache,
                                                   float *out_token,
                                                   int num_heads,
                                                   int num_kv_heads,
                                                   int kv_tokens,
                                                   int cache_capacity,
                                                   int head_dim,
                                                   int aligned_head_dim)
{
    if (!q_token || !k_cache || !v_cache || !out_token) {
        return;
    }
    if (num_heads <= 0 || num_kv_heads <= 0 || kv_tokens <= 0 || cache_capacity <= 0) {
        return;
    }
    if (kv_tokens > cache_capacity || head_dim <= 0 || aligned_head_dim < head_dim) {
        return;
    }

    const int strict = ck_strict_parity_enabled();
    const float scale = strict
        ? ck_attention_strict_scale_f32(head_dim)
        : 1.0f / sqrtf((float) head_dim);
    const size_t head_stride = (size_t)cache_capacity * (size_t)aligned_head_dim;

    // Select SIMD implementation based on compile-time CPU features
#if defined(__AVX512F__)
    #define FLASH_QUERY_IMPL_DECODE attention_flash_query_causal_avx512
#elif defined(__AVX2__)
    #define FLASH_QUERY_IMPL_DECODE attention_flash_query_causal_avx2
#elif defined(__AVX__)
    #define FLASH_QUERY_IMPL_DECODE attention_flash_query_causal_avx
#else
    #define FLASH_QUERY_IMPL_DECODE attention_flash_query_causal
#endif

#ifndef CK_SERIAL_ATTENTION
#pragma omp parallel for schedule(static) if(num_heads > 1)
#endif
    for (int h = 0; h < num_heads; ++h) {
        int kv_head = (int)((long long)h * (long long)num_kv_heads / (long long)num_heads);
        const float *q_vec = q_token + (size_t)h * (size_t)aligned_head_dim;
        const float *k_head = k_cache + (size_t)kv_head * head_stride;
        const float *v_head = v_cache + (size_t)kv_head * head_stride;
        float *out_vec = out_token + (size_t)h * (size_t)aligned_head_dim;

        if (strict) {
            attention_flash_query_causal_exact_f16kv(q_vec,
                                                     k_head,
                                                     v_head,
                                                     kv_tokens,
                                                     head_dim,
                                                     aligned_head_dim,
                                                     scale,
                                                     out_vec);
            continue;
        }

        FLASH_QUERY_IMPL_DECODE(q_vec, k_head, v_head,
                                 kv_tokens, head_dim, aligned_head_dim,
                                 scale, out_vec);
    }

#undef FLASH_QUERY_IMPL_DECODE
}

// ============================================================================
// ATTENTION BACKWARD - Causal, Head-Major, GQA-aware
// ============================================================================
//
// Backward pass for scaled dot-product attention with causal mask.
//
// Given:
//   d_output: gradient from the layer above [num_heads, T, head_dim]
//   q, k, v: saved activations from forward pass
//   attn_weights: saved softmax output from forward [num_heads, T, T]
//
// Computes:
//   d_q: gradient w.r.t. queries  [num_heads, T, head_dim]
//   d_k: gradient w.r.t. keys     [num_kv_heads, T, head_dim]
//   d_v: gradient w.r.t. values   [num_kv_heads, T, head_dim]
//
// Math derivation:
//   Forward: scores = Q @ K^T / sqrt(d)
//            weights = causal_softmax(scores)
//            output = weights @ V
//
//   Backward through V multiply:
//     d_weights = d_output @ V^T           [H, T, T]
//     d_v = weights^T @ d_output           [H_kv, T, d]
//
//   Backward through softmax:
//     d_scores = softmax_backward(d_weights, weights)
//
//   Backward through Q @ K^T:
//     d_q = d_scores @ K / sqrt(d)         [H, T, d]
//     d_k = d_scores^T @ Q / sqrt(d)       [H_kv, T, d]
//
// For GQA: multiple query heads share the same KV head, so we accumulate
// gradients from all query heads that map to each KV head.
//
/**
 * BF16 attention backward with caller-provided scratch buffers
 * @test bf16/test_attention_bf16.py::TestAttentionBF16::test_bf16_backward
 *
 * Accepts BF16 inputs, converts to FP32, runs FP32 backward.
 * Caller provides scratch buffers (no per-call malloc).
 *
 * After changes: make test
 */
void attention_backward_causal_head_major_gqa_bf16(
    const uint16_t *d_output,      // [num_heads, T, aligned_head_dim]
    float *d_x,                    // [num_heads, T, aligned_head_dim]
    const uint16_t *q,             // [num_heads, T, aligned_head_dim]
    const uint16_t *k,             // [num_kv_heads, T, aligned_head_dim]
    const uint16_t *v,             // [num_kv_heads, T, aligned_head_dim]
    const float *attn_weights,     // [num_heads, T, aligned_context_window]
    float *d_q,                    // [num_heads, T, aligned_head_dim] output
    float *d_k,                    // [num_kv_heads, T, aligned_head_dim] output
    float *d_v,                    // [num_kv_heads, T, aligned_head_dim] output
    float *d_scores,               // [num_heads, T, aligned_context_window] scratch
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int aligned_context_window,
    float *scratch_d_output,
    float *scratch_q,
    float *scratch_k,
    float *scratch_v)
{
    (void)d_x;
    const size_t head_elems = (size_t)num_heads * (size_t)num_tokens * (size_t)aligned_head_dim;
    const size_t kv_elems = (size_t)num_kv_heads * (size_t)num_tokens * (size_t)aligned_head_dim;

    if (!scratch_d_output || !scratch_q || !scratch_k || !scratch_v) return;

    convert_bf16_tensor_to_buf(d_output, scratch_d_output, head_elems);
    convert_bf16_tensor_to_buf(q, scratch_q, head_elems);
    convert_bf16_tensor_to_buf(k, scratch_k, kv_elems);
    convert_bf16_tensor_to_buf(v, scratch_v, kv_elems);

    attention_backward_causal_head_major_gqa(scratch_d_output, scratch_q, scratch_k, scratch_v,
                                             attn_weights,
                                             d_q, d_k, d_v, d_scores,
                                             num_heads, num_kv_heads,
                                             num_tokens, head_dim,
                                             aligned_head_dim, aligned_context_window);
    /* No free - caller owns scratch buffers */
}

/**
 * GQA causal attention backward (score-matrix version)
 * @test test_attention_backward.py::TestAttentionBackwardGQA::test_gqa_backward
 * @test test_attention_backward.py::TestAttentionBackwardGQA::test_gqa_vs_separate
 * @test test_parity.py::test_attention_backward_parity
 *
 * Computes dQ, dK, dV given dOutput and attention weights.
 * Supports grouped-query attention with head broadcasting.
 *
 * After changes: make test && make llamacpp-parity-full
 */
void attention_backward_causal_head_major_gqa(
    const float *d_output,      // [num_heads, T, aligned_head_dim]
    const float *q,             // [num_heads, T, aligned_head_dim]
    const float *k,             // [num_kv_heads, T, aligned_head_dim]
    const float *v,             // [num_kv_heads, T, aligned_head_dim]
    const float *attn_weights,  // [num_heads, T, aligned_context_window]
    float *d_q,                 // [num_heads, T, aligned_head_dim] output
    float *d_k,                 // [num_kv_heads, T, aligned_head_dim] output
    float *d_v,                 // [num_kv_heads, T, aligned_head_dim] output
    float *d_scores,            // [num_heads, T, aligned_context_window] scratch
    int num_heads,
    int num_kv_heads,
    int num_tokens,
    int head_dim,
    int aligned_head_dim,
    int aligned_context_window)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    int T = num_tokens;
    int H = num_heads;
    int H_kv = num_kv_heads;
    int hd = head_dim;
    int ad = aligned_head_dim;
    int aw = aligned_context_window;

    const size_t d_q_elems = (size_t)H * (size_t)T * (size_t)ad;
    const size_t kv_elems = (size_t)H_kv * (size_t)T * (size_t)ad;
    /* Zero the aligned outputs so padded lanes never leak garbage to downstream GEMMs. */
    for (size_t idx = 0; idx < d_q_elems; ++idx) {
        d_q[idx] = 0.0f;
    }
    for (size_t idx = 0; idx < kv_elems; ++idx) {
        d_k[idx] = 0.0f;
        d_v[idx] = 0.0f;
    }

    // Process each query head
    for (int h = 0; h < H; ++h) {
        // Which KV head does this query head use?
        int kv_h = (int)((long long)h * (long long)H_kv / (long long)H);

        // ----------------------------------------------------------------
        // Step 1: d_weights = d_output @ V^T  and  d_v += weights^T @ d_output
        // ----------------------------------------------------------------
        // For each query position i, compute d_weights[i, j] for j <= i
        // and accumulate d_v[j] contributions

        for (int i = 0; i < T; ++i) {
            size_t d_out_base = qkv_index(h, i, 0, T, ad);

            for (int j = 0; j <= i; ++j) {
                size_t v_base = qkv_index(kv_h, j, 0, T, ad);
                size_t w_idx = score_index(h, i, j, aw);
                float w = attn_weights[w_idx];

                // d_weights[h, i, j] = d_output[h, i, :] @ v[kv_h, j, :]^T
                float dot = 0.0f;
                for (int dd = 0; dd < hd; ++dd) {
                    dot += d_output[d_out_base + dd] * v[v_base + dd];
                }
                d_scores[w_idx] = dot;

                // d_v[kv_h, j, :] += weights[h, i, j] * d_output[h, i, :]
                for (int dd = 0; dd < hd; ++dd) {
                    d_v[v_base + dd] += w * d_output[d_out_base + dd];
                }
            }

            // Zero out upper triangle of d_scores
            for (int j = i + 1; j < T; ++j) {
                d_scores[score_index(h, i, j, aw)] = 0.0f;
            }
            /* Scores scratch uses aligned_context_window, zero the padded columns. */
            for (int j = T; j < aw; ++j) {
                d_scores[score_index(h, i, j, aw)] = 0.0f;
            }
        }

        // ----------------------------------------------------------------
        // Step 2: Backward through softmax (in-place on d_scores for this head)
        // ----------------------------------------------------------------
        // d_scores = softmax_backward(d_scores, attn_weights)
        // Formula: d_score[i,j] = w[i,j] * (d_w[i,j] - sum_k(w[i,k] * d_w[i,k]))

        for (int i = 0; i < T; ++i) {
            int base = h * aw * aw + i * aw;

            // Compute dot product: sum_j w[i,j] * d_w[i,j]
            float dot_product = 0.0f;
            for (int j = 0; j <= i; ++j) {
                float wt = attn_weights[base + j];
                float dw = d_scores[base + j];
                dot_product += wt * dw;
            }

            // Apply softmax backward formula
            for (int j = 0; j <= i; ++j) {
                float wt = attn_weights[base + j];
                float dw = d_scores[base + j];
                d_scores[base + j] = wt * (dw - dot_product);
            }
        }

        // ----------------------------------------------------------------
        // Step 3: d_q = d_scores @ K * scale
        //         d_k += d_scores^T @ Q * scale
        // ----------------------------------------------------------------

        for (int i = 0; i < T; ++i) {
            size_t d_q_base = qkv_index(h, i, 0, T, ad);
            size_t q_base = qkv_index(h, i, 0, T, ad);

            // d_q[h, i, :] = sum_j d_scores[h, i, j] * k[kv_h, j, :] * scale
            // d_k[kv_h, j, :] += d_scores[h, i, j] * q[h, i, :] * scale
            for (int j = 0; j <= i; ++j) {
                size_t k_base = qkv_index(kv_h, j, 0, T, ad);
                size_t d_k_base = qkv_index(kv_h, j, 0, T, ad);
                float ds = d_scores[score_index(h, i, j, aw)] * scale;

                for (int dd = 0; dd < hd; ++dd) {
                    d_q[d_q_base + dd] += ds * k[k_base + dd];
                    d_k[d_k_base + dd] += ds * q[q_base + dd];
                }
            }
        }
    }
}

/**
 * Causal attention backward (non-GQA version)
 * @test test_attention_backward.py::TestAttentionBackward::test_backward
 * @test test_attention_backward.py::TestAttentionBackward::test_backward_vs_separate
 * @test test_parity.py::test_attention_backward_parity
 *
 * Non-GQA version where num_heads == num_kv_heads.
 * Simpler than GQA, no head broadcasting needed.
 *
 * After changes: make test && make llamacpp-parity-full
 */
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
    int aligned_context_window)
{
    attention_backward_causal_head_major_gqa(
        d_output, q, k, v, attn_weights,
        d_q, d_k, d_v, d_scores,
        num_heads, num_heads,  // num_kv_heads == num_heads
        num_tokens, head_dim, aligned_head_dim, aligned_context_window);
}
