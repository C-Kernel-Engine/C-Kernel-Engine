/* Single-row mixed-precision operations. All counts are in storage elements.
 * The caller owns current and proposed state separately for commit/rollback. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef struct {
    const void *ptr;
    size_t bytes;
} Span;
static int valid_span(size_t n, size_t rows, size_t width, size_t bytes) {
    return n && rows && width && rows <= SIZE_MAX / width && n == rows * width && n <= PTRDIFF_MAX / bytes;
}
static int disjoint(const Span *a, size_t n, size_t outputs) {
    for (size_t i = 0; i < n; i++)
        if ((uintptr_t)a[i].ptr > UINTPTR_MAX - a[i].bytes)
            return 0;
    for (size_t i = n - outputs; i < n; i++)
        for (size_t j = 0; j < i; j++) {
            uintptr_t p = (uintptr_t)a[i].ptr, q = (uintptr_t)a[j].ptr;
            if (p < q + a[j].bytes && q < p + a[i].bytes)
                return 0;
        }
    return 1;
}
static inline float bf(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline float rn(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return bf((uint16_t)((u + 32767 + ((u >> 16) & 1)) >> 16));
}
static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float relu2(float x) {
    float z = rn(16 * tanhf(x / 16));
    return z > 0 ? rn(z * z) : 0;
}
static float norm2(const float *x, size_t n) {
    float s = 0;
    for (size_t j = 0; j < n; j++)
        s += x[j] * x[j];
    return s;
}
static void rms(const float *x, const uint16_t *g, float *y, size_t n) {
    float a = 1.0f / sqrtf(norm2(x, n) / n + 1e-5f);
    for (size_t j = 0; j < n; j++)
        y[j] = rn((x[j] * a) * bf(g[j]));
}
static float dot(const float *x, const uint16_t *w, size_t n) {
    float s[8] = {0};
    for (size_t j = 0; j < n; j += 8)
        for (int i = 0; i < 8; i++)
            s[i] += x[j + i] * bf(w[j + i]);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}
int ck_bf16_token_lookup_checked(const int32_t *token, size_t token_elements, const uint16_t *table,
                                 size_t table_elements, float *output, size_t output_elements, size_t r_dim,
                                 size_t n_dim, size_t k_dim, size_t s_dim) {
    if (!token || !valid_span(token_elements, r_dim, r_dim, 4) || !table ||
        !valid_span(table_elements, n_dim, k_dim, 2) || !output ||
        !valid_span(output_elements, s_dim, k_dim, 4))
        return -1;
    const Span spans[] = {
        {token, token_elements * 4}, {table, table_elements * 2}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1 || token[0] < 0 || (size_t)token[0] >= n_dim)
        return -1;
    for (size_t i = 0; i < s_dim; i++)
        for (size_t j = 0; j < k_dim; j++)
            output[i * k_dim + j] = bf(table[token[0] * k_dim + j]);
    return 0;
}
int ck_wide_read_rms_checked(const float *streams, size_t streams_elements, const uint16_t *reader,
                             size_t reader_elements, const uint16_t *gamma, size_t gamma_elements,
                             float *output, size_t output_elements, size_t s_dim, size_t d_dim,
                             size_t r_dim) {
    if (!streams || !valid_span(streams_elements, s_dim, d_dim, 4) || !reader ||
        !valid_span(reader_elements, 1, s_dim, 2) || !gamma || !valid_span(gamma_elements, 1, d_dim, 2) ||
        !output || !valid_span(output_elements, r_dim, d_dim, 4))
        return -1;
    const Span spans[] = {{streams, streams_elements * 4},
                          {reader, reader_elements * 2},
                          {gamma, gamma_elements * 2},
                          {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1)
        return -1;
    memset(output, 0, d_dim * sizeof(float));
    for (size_t i = 0; i < s_dim; i++) {
        float factor = sigmoid(bf(reader[i]));
        for (size_t j = 0; j < d_dim; j++)
            output[j] += factor * streams[i * d_dim + j];
    }
    rms(output, gamma, output, d_dim);
    return 0;
}
int ck_wide_write_checked(const float *streams, size_t streams_elements, const float *update,
                          size_t update_elements, const uint16_t *writer, size_t writer_elements,
                          const uint16_t *retention, size_t retention_elements, float *output,
                          size_t output_elements, size_t s_dim, size_t d_dim, size_t r_dim) {
    if (!streams || !valid_span(streams_elements, s_dim, d_dim, 4) || !update ||
        !valid_span(update_elements, r_dim, d_dim, 4) || !writer ||
        !valid_span(writer_elements, 1, s_dim, 2) || !retention ||
        !valid_span(retention_elements, 1, s_dim, 2) || !output ||
        !valid_span(output_elements, s_dim, d_dim, 4))
        return -1;
    const Span spans[] = {{streams, streams_elements * 4},
                          {update, update_elements * 4},
                          {writer, writer_elements * 2},
                          {retention, retention_elements * 2},
                          {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1)
        return -1;
    for (size_t i = 0; i < s_dim; i++) {
        float f = 1.0f - 0.1f * sigmoid(-bf(retention[i])), g = 2 * sigmoid(bf(writer[i]));
        for (size_t j = 0; j < d_dim; j++)
            output[i * d_dim + j] = f * streams[i * d_dim + j] + g * update[j];
    }
    return 0;
}
int ck_bf16_matvec_checked(const float *input, size_t input_elements, const uint16_t *matrix,
                           size_t matrix_elements, float *output, size_t output_elements, size_t r_dim,
                           size_t k_dim, size_t n_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !matrix ||
        !valid_span(matrix_elements, n_dim, k_dim, 2) || !output ||
        !valid_span(output_elements, r_dim, n_dim, 4))
        return -1;
    const Span spans[] = {
        {input, input_elements * 4}, {matrix, matrix_elements * 2}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1 || k_dim % 8)
        return -1;
    for (size_t i = 0; i < n_dim; i++)
        output[i] = rn(dot(input, matrix + i * k_dim, k_dim));
    return 0;
}
int ck_bf16_logits_checked(const float *input, size_t input_elements, const uint16_t *matrix,
                           size_t matrix_elements, float *output, size_t output_elements, size_t r_dim,
                           size_t k_dim, size_t n_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !matrix ||
        !valid_span(matrix_elements, n_dim, k_dim, 2) || !output ||
        !valid_span(output_elements, r_dim, n_dim, 4))
        return -1;
    const Span spans[] = {
        {input, input_elements * 4}, {matrix, matrix_elements * 2}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1 || k_dim % 8)
        return -1;
    for (size_t i = 0; i < n_dim; i++)
        output[i] = dot(input, matrix + i * k_dim, k_dim);
    return 0;
}
int ck_rms_bf16_weight_checked(const float *input, size_t input_elements, const uint16_t *gamma,
                               size_t gamma_elements, float *output, size_t output_elements, size_t r_dim,
                               size_t k_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !gamma ||
        !valid_span(gamma_elements, 1, k_dim, 2) || !output || !valid_span(output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {
        {input, input_elements * 4}, {gamma, gamma_elements * 2}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1)
        return -1;
    rms(input, gamma, output, k_dim);
    return 0;
}
int ck_clamped_relu2_checked(const float *input, size_t input_elements, float *output, size_t output_elements,
                             size_t r_dim, size_t k_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !output ||
        !valid_span(output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {{input, input_elements * 4}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    for (size_t i = 0; i < input_elements; i++)
        output[i] = relu2(input[i]);
    return 0;
}
int ck_residual_add_bf16_checked(const float *left, size_t left_elements, const float *right,
                                 size_t right_elements, float *output, size_t output_elements, size_t r_dim,
                                 size_t k_dim) {
    if (!left || !valid_span(left_elements, r_dim, k_dim, 4) || !right ||
        !valid_span(right_elements, r_dim, k_dim, 4) || !output ||
        !valid_span(output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {
        {left, left_elements * 4}, {right, right_elements * 4}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    for (size_t i = 0; i < output_elements; i++)
        output[i] = rn(left[i] + right[i]);
    return 0;
}
int ck_causal_silu_step_checked(const float *input, size_t input_elements, const float *history,
                                size_t history_elements, const uint16_t *coeff, size_t coeff_elements,
                                float *output, size_t output_elements, float *next_history,
                                size_t next_history_elements, size_t r_dim, size_t k_dim, size_t t_dim,
                                size_t f_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !history ||
        !valid_span(history_elements, k_dim, t_dim, 4) || !coeff ||
        !valid_span(coeff_elements, k_dim, f_dim, 2) || !output ||
        !valid_span(output_elements, r_dim, k_dim, 4) || !next_history ||
        !valid_span(next_history_elements, k_dim, t_dim, 4))
        return -1;
    const Span spans[] = {{input, input_elements * 4},
                          {history, history_elements * 4},
                          {coeff, coeff_elements * 2},
                          {output, output_elements * 4},
                          {next_history, next_history_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
        return -1;

    if (r_dim != 1 || f_dim != t_dim + 1)
        return -1;
    for (size_t i = 0; i < k_dim; i++) {
        float v = 0;
        for (size_t j = 0; j < t_dim; j++) {
            v += bf(coeff[i * f_dim + j]) * history[i * t_dim + j];
            next_history[i * t_dim + j] = j + 1 < t_dim ? history[i * t_dim + j + 1] : input[i];
        }
        v += bf(coeff[i * f_dim + t_dim]) * input[i];
        output[i] = rn(v * sigmoid(v));
    }
    return 0;
}
int ck_multi_delta_step_checked(const float *query, size_t query_elements, const float *keys,
                                size_t keys_elements, const float *values, size_t values_elements,
                                const float *beta, size_t beta_elements, const float *decay,
                                size_t decay_elements, const float *gate, size_t gate_elements,
                                const float *state, size_t state_elements, const uint16_t *a,
                                size_t a_elements, const uint16_t *bias, size_t bias_elements,
                                const uint16_t *gamma, size_t gamma_elements, float *output,
                                size_t output_elements, float *next_state, size_t next_state_elements,
                                size_t h_dim, size_t k_dim, size_t b_dim, size_t v_dim, size_t r_dim,
                                size_t o_dim, size_t p_dim) {
    if (!query || !valid_span(query_elements, h_dim, k_dim, 4) || !keys ||
        !valid_span(keys_elements, b_dim, k_dim, 4) || !values ||
        !valid_span(values_elements, b_dim, v_dim, 4) || !beta ||
        !valid_span(beta_elements, r_dim, b_dim, 4) || !decay ||
        !valid_span(decay_elements, r_dim, h_dim, 4) || !gate ||
        !valid_span(gate_elements, r_dim, o_dim, 4) || !state ||
        !valid_span(state_elements, p_dim, v_dim, 4) || !a || !valid_span(a_elements, 1, h_dim, 2) || !bias ||
        !valid_span(bias_elements, 1, h_dim, 2) || !gamma || !valid_span(gamma_elements, 1, o_dim, 2) ||
        !output || !valid_span(output_elements, r_dim, o_dim, 4) || !next_state ||
        !valid_span(next_state_elements, p_dim, v_dim, 4))
        return -1;
    const Span spans[] = {
        {query, query_elements * 4}, {keys, keys_elements * 4},     {values, values_elements * 4},
        {beta, beta_elements * 4},   {decay, decay_elements * 4},   {gate, gate_elements * 4},
        {state, state_elements * 4}, {a, a_elements * 2},           {bias, bias_elements * 2},
        {gamma, gamma_elements * 2}, {output, output_elements * 4}, {next_state, next_state_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
        return -1;

    if (r_dim != 1 || b_dim % h_dim || p_dim != h_dim * k_dim || o_dim != h_dim * v_dim || v_dim > 512)
        return -1;
    for (size_t h = 0; h < h_dim; h++) {
        size_t base = h * v_dim;
        float dt = decay[h] + bf(bias[h]);
        float alpha = expf(-expf(bf(a[h])) * (fmaxf(dt, 0) + log1pf(expf(-fabsf(dt)))));
        float *s = next_state + h * k_dim * v_dim;
        for (size_t j = 0; j < k_dim * v_dim; j++)
            s[j] = alpha * state[h * k_dim * v_dim + j];
        float delta[512];
        for (size_t b = h * (b_dim / h_dim); b < (h + 1) * (b_dim / h_dim); b++) {
            const float *k = keys + b * k_dim;
            float scale = 1.0f / sqrtf(norm2(k, k_dim) + 1e-6f);
            memset(delta, 0, v_dim * sizeof(float));
            for (size_t j = 0; j < k_dim; j++)
                for (size_t l = 0; l < v_dim; l++)
                    delta[l] += (k[j] * scale) * s[j * v_dim + l];
            float strength = sigmoid(beta[b]);
            for (size_t l = 0; l < v_dim; l++)
                delta[l] = strength * (values[b * v_dim + l] - delta[l]);
            for (size_t j = 0; j < k_dim; j++)
                for (size_t l = 0; l < v_dim; l++)
                    s[j * v_dim + l] += (k[j] * scale) * delta[l];
        }
        const float *q = query + h * k_dim;
        float scale = 1.0f / sqrtf((norm2(q, k_dim) + 1e-6f) * k_dim);
        float *o = output + base;
        memset(o, 0, v_dim * sizeof(float));
        for (size_t j = 0; j < k_dim; j++)
            for (size_t l = 0; l < v_dim; l++)
                o[l] += q[j] * scale * s[j * v_dim + l];
        for (size_t l = 0; l < v_dim; l++)
            o[l] = rn(o[l]) * (gate[base + l] * sigmoid(gate[base + l]));
        rms(o, gamma + base, o, v_dim);
    }
    return 0;
}
int ck_causal_mqa_step_checked(const float *query, size_t query_elements, const float *key,
                               size_t key_elements, const float *value, size_t value_elements,
                               const float *cache, size_t cache_elements, const int32_t *position,
                               size_t position_elements, float *output, size_t output_elements,
                               float *next_cache, size_t next_cache_elements, size_t h_dim, size_t k_dim,
                               size_t r_dim, size_t t_dim, size_t c_dim, size_t o_dim) {
    if (!query || !valid_span(query_elements, h_dim, k_dim, 4) || !key ||
        !valid_span(key_elements, r_dim, k_dim, 4) || !value ||
        !valid_span(value_elements, r_dim, k_dim, 4) || !cache ||
        !valid_span(cache_elements, t_dim, c_dim, 4) || !position ||
        !valid_span(position_elements, r_dim, r_dim, 4) || !output ||
        !valid_span(output_elements, r_dim, o_dim, 4) || !next_cache ||
        !valid_span(next_cache_elements, t_dim, c_dim, 4))
        return -1;
    const Span spans[] = {{query, query_elements * 4},          {key, key_elements * 4},
                          {value, value_elements * 4},          {cache, cache_elements * 4},
                          {position, position_elements * 4},    {output, output_elements * 4},
                          {next_cache, next_cache_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
        return -1;

    if (r_dim != 1 || t_dim > 65536 || position[0] < 0 || (size_t)position[0] >= t_dim || c_dim != 2 * k_dim ||
        o_dim != h_dim * k_dim)
        return -1;
    const size_t pos = (size_t)position[0];
    memcpy(next_cache, cache, cache_elements * sizeof(float));
    memcpy(next_cache + pos * c_dim, key, k_dim * sizeof(float));
    memcpy(next_cache + pos * c_dim + k_dim, value, k_dim * sizeof(float));
    /* Bound local scratch independently of context. Keep the short prefix
     * and recompute later scores in the same order after finding the max. */
    enum { SCORE_TILE = 2048 };
    float scores[SCORE_TILE];
    for (size_t h = 0; h < h_dim; h++) {
        float max = -INFINITY, sum = 0;
        for (size_t i = 0; i <= pos; i++) {
            float v = 0;
            for (size_t j = 0; j < k_dim; j++)
                v += query[h * k_dim + j] * next_cache[i * c_dim + j];
            float score = v / sqrtf((float)k_dim);
            if (i < SCORE_TILE)
                scores[i] = score;
            max = fmaxf(max, score);
        }
        float *o = output + h * k_dim;
        memset(o, 0, k_dim * sizeof(float));
        for (size_t i = 0; i <= pos; i++) {
            float score;
            if (i < SCORE_TILE) {
                score = scores[i];
            } else {
                float v = 0;
                for (size_t j = 0; j < k_dim; j++)
                    v += query[h * k_dim + j] * next_cache[i * c_dim + j];
                score = v / sqrtf((float)k_dim);
            }
            float weight = expf(score - max);
            sum += weight;
            for (size_t j = 0; j < k_dim; j++)
                o[j] += weight * next_cache[i * c_dim + k_dim + j];
        }
        for (size_t j = 0; j < k_dim; j++)
            o[j] = rn(o[j] / sum);
    }
    return 0;
}
/* MXFP4 stores two signed E2M1 numbers per byte. An E8M0 exponent
 * scales each group of 32. Do not expand dormant experts. */
static float mx_dot(const float *x, const uint8_t *w, const uint8_t *scale, size_t n) {
    static const float code[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    float sum = 0;
    for (size_t j = 0; j < n; j += 32) {
        float s = 0;
        for (size_t i = 0; i < 32; i += 2) {
            unsigned b = w[(j + i) / 2];
            s += code[b & 15] * x[j + i];
            s += code[b >> 4] * x[j + i + 1];
        }
        sum += ldexpf(s, (int)scale[j / 32] - 127);
    }
    return sum;
}
int ck_latent_mxfp4_checked(const float *input, size_t input_elements, const int32_t *indices,
                            size_t indices_elements, const float *routes, size_t routes_elements,
                            const void *up, size_t up_elements, const void *up_scale,
                            size_t up_scale_elements, const void *down, size_t down_elements,
                            const void *down_scale, size_t down_scale_elements, float *output,
                            size_t output_elements, size_t r_dim, size_t k_dim, size_t a_dim, size_t e_dim,
                            size_t w_dim, size_t l_dim) {
    if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !indices ||
        !valid_span(indices_elements, r_dim, a_dim, 4) || !routes ||
        !valid_span(routes_elements, r_dim, a_dim, 4) || !up || !valid_span(up_elements, e_dim, w_dim, 1) ||
        !up_scale || !valid_span(up_scale_elements, e_dim, l_dim, 1) || !down ||
        !valid_span(down_elements, e_dim, w_dim, 1) || !down_scale ||
        !valid_span(down_scale_elements, e_dim, l_dim, 1) || !output ||
        !valid_span(output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {{input, input_elements * 4},           {indices, indices_elements * 4},
                          {routes, routes_elements * 4},         {up, up_elements * 1},
                          {up_scale, up_scale_elements * 1},     {down, down_elements * 1},
                          {down_scale, down_scale_elements * 1}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1 || k_dim % 32 || w_dim % 16 || l_dim != w_dim / 16 || 2 * w_dim % k_dim)
        return -1;
    size_t inner = 2 * w_dim / k_dim;
    if (inner % 32 || inner > 8192)
        return -1;
    for (size_t i = 0; i < a_dim; i++)
        if (indices[i] < 0 || (size_t)indices[i] >= e_dim || !isfinite(routes[i]))
            return -1;
    float buf[8192];
    memset(output, 0, k_dim * sizeof(float));
    for (size_t i = 0; i < a_dim; i++) {
        size_t e = (size_t)indices[i];
        const uint8_t *w1 = (const uint8_t *)up + e * w_dim, *s1 = (const uint8_t *)up_scale + e * l_dim;
        const uint8_t *w2 = (const uint8_t *)down + e * w_dim, *s2 = (const uint8_t *)down_scale + e * l_dim;
        for (size_t j = 0; j < inner; j++)
            buf[j] = relu2(rn(mx_dot(input, w1 + j * (k_dim / 2), s1 + j * (k_dim / 32), k_dim)));
        for (size_t j = 0; j < k_dim; j++)
            output[j] += routes[i] * mx_dot(buf, w2 + j * (inner / 2), s2 + j * (inner / 32), inner);
    }
    for (size_t j = 0; j < k_dim; j++)
        output[j] = rn(output[j]);
    return 0;
}
int ck_pair_concat_checked(const float *left, size_t left_elements, const float *right, size_t right_elements,
                           float *output, size_t output_elements, size_t r_dim, size_t k_dim, size_t o_dim) {
    if (!left || !valid_span(left_elements, r_dim, k_dim, 4) || !right ||
        !valid_span(right_elements, r_dim, k_dim, 4) || !output ||
        !valid_span(output_elements, r_dim, o_dim, 4))
        return -1;
    const Span spans[] = {
        {left, left_elements * 4}, {right, right_elements * 4}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
        return -1;

    if (r_dim != 1 || o_dim != 2 * k_dim)
        return -1;
    memcpy(output, left, k_dim * sizeof(float));
    memcpy(output + k_dim, right, k_dim * sizeof(float));
    return 0;
}

int ck_bf16_affine_checked(const float *input, size_t input_elements,
                           const uint16_t *matrix, size_t matrix_elements,
                           const uint16_t *bias, size_t bias_elements,
                           float *output, size_t output_elements, size_t r_dim,
                           size_t k_dim, size_t n_dim) {
  if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !matrix ||
      !valid_span(matrix_elements, n_dim, k_dim, 2) || !bias ||
      !valid_span(bias_elements, r_dim, n_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, n_dim, 4))
    return -1;
  const Span spans[] = {{input, input_elements * 4},
                        {matrix, matrix_elements * 2},
                        {bias, bias_elements * 2},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || k_dim % 8)
    return -1;
  for (size_t i = 0; i < n_dim; ++i)
    output[i] = rn(dot(input, matrix + i * k_dim, k_dim) + bf(bias[i]));
  return 0;
}

int ck_yarn_qkv_checked(const float *packed, size_t packed_elements,
                        const int32_t *position, size_t position_elements,
                        float *rotated, size_t rotated_elements, size_t r_dim,
                        size_t p_dim, size_t q_dim, size_t d_dim, size_t c_dim,
                        size_t b_dim, size_t f_dim, size_t s_dim) {
  if (!packed || !valid_span(packed_elements, r_dim, p_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !rotated ||
      !valid_span(rotated_elements, r_dim, p_dim, 4))
    return -1;
  const Span spans[] = {{packed, packed_elements * 4},
                        {position, position_elements * 4},
                        {rotated, rotated_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || d_dim < 2 || d_dim % 2 || !q_dim || q_dim % d_dim ||
      !c_dim || c_dim % (2 * d_dim) || q_dim >= p_dim ||
      p_dim - q_dim != c_dim || position[0] < 0 || b_dim < 2 || !f_dim ||
      !s_dim)
    return -1;
  size_t half = d_dim / 2, end = q_dim + c_dim / 2;
  float low = half * logf(s_dim / (32.f * 6.28318530718f)) / logf(b_dim);
  float high = half * logf(s_dim / 6.28318530718f) / logf(b_dim);
  if (!(high > low))
    return -1;
  float concentration = 1.f + 0.1f * logf(f_dim);
  for (size_t j = 0; j < half; ++j) {
    float freq = powf((float)b_dim, (float)j / half);
    float mask = 1.f - fminf(1.f, fmaxf(0.f, ((float)j - low) / (high - low)));
    float angle = position[0] *
                  ((1.f / (f_dim * freq)) * (1.f - mask) + (1.f / freq) * mask);
    float c = rn(cosf(angle) * concentration),
          s = rn(sinf(angle) * concentration);
    for (size_t i = j; i < end; i += d_dim) {
      float x = packed[i], y = packed[i + half];
      rotated[i] = rn(rn(x * c) - rn(y * s));
      rotated[i + half] = rn(rn(y * c) + rn(x * s));
    }
  }
  memcpy(rotated + end, packed + end, (p_dim - end) * sizeof(float));
  return 0;
}

static int grouped_attention(const float *packed, const float *cache,
                             size_t cache_elements, size_t pos,
                             const uint16_t *sink, float *output,
                             float *next_cache, size_t q_dim, size_t d_dim,
                             size_t h_dim, size_t c_dim, size_t w_dim) {
  size_t first = pos + 1 > w_dim ? pos + 1 - w_dim : 0;
  size_t repeat = h_dim / (c_dim / (2 * d_dim));
  memcpy(next_cache, cache, cache_elements * sizeof(float));
  memcpy(next_cache + pos * c_dim, packed + q_dim, c_dim * sizeof(float));
  float probs[4096], scale = 1.f / sqrtf((float)d_dim);
  for (size_t h = 0; h < h_dim; h++) {
    size_t offset = (h / repeat) * d_dim;
    const float *query = packed + h * d_dim;
    float maximum = sink ? bf(sink[h]) : -INFINITY;
    for (size_t i = first; i <= pos; i++) {
      const float *key = next_cache + i * c_dim + offset;
      float dot_product = 0;
      for (size_t j = 0; j < d_dim; j++)
        dot_product += query[j] * key[j];
      probs[i] = rn(rn(dot_product) * scale);
      maximum = fmaxf(maximum, probs[i]);
    }
    float denom = 0;
    for (size_t i = first; i <= pos; i++)
      denom += (probs[i] = expf(probs[i] - maximum));
    if (sink)
      denom += expf(bf(sink[h]) - maximum);
    float *row = output + h * d_dim;
    memset(row, 0, d_dim * sizeof(float));
    for (size_t i = first; i <= pos; i++) {
      float weight = rn(probs[i] / denom);
      const float *value = next_cache + i * c_dim + offset + c_dim / 2;
      for (size_t j = 0; j < d_dim; j++)
        row[j] += weight * value[j];
    }
    for (size_t j = 0; j < d_dim; j++)
      row[j] = rn(row[j]);
  }
  return 0;
}
int ck_sink_gqa_step_checked(const float *packed, size_t packed_elements,
                             const float *cache, size_t cache_elements,
                             const int32_t *position, size_t position_elements,
                             const uint16_t *sink, size_t sink_elements,
                             float *output, size_t output_elements,
                             float *next_cache, size_t next_cache_elements,
                             size_t r_dim, size_t p_dim, size_t q_dim,
                             size_t d_dim, size_t h_dim, size_t c_dim,
                             size_t t_dim, size_t w_dim) {
  if (!packed || !valid_span(packed_elements, r_dim, p_dim, 4) || !cache ||
      !valid_span(cache_elements, t_dim, c_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !sink ||
      !valid_span(sink_elements, r_dim, h_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, q_dim, 4) || !next_cache ||
      !valid_span(next_cache_elements, t_dim, c_dim, 4))
    return -1;
  const Span spans[] = {
      {packed, packed_elements * 4},     {cache, cache_elements * 4},
      {position, position_elements * 4}, {sink, sink_elements * 2},
      {output, output_elements * 4},     {next_cache, next_cache_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  if (r_dim != 1 || position[0] < 0 || (size_t)position[0] >= t_dim || !w_dim ||
      w_dim > t_dim || t_dim > 4096 || !d_dim || d_dim > q_dim ||
      q_dim % d_dim || h_dim != q_dim / d_dim || p_dim <= q_dim ||
      p_dim - q_dim != c_dim || !c_dim || c_dim % (2 * d_dim) ||
      h_dim % (c_dim / (2 * d_dim)))
    return -1;
  return grouped_attention(packed,cache,cache_elements,(size_t)position[0],sink,output,next_cache,q_dim,d_dim,h_dim,c_dim,w_dim);
}

static int select_scores(const float *scores, int32_t *indices, size_t e_dim,
                         size_t a_dim) {
  for (size_t i = 0; i < e_dim; ++i) {
    if (!isfinite(scores[i]))
      return -1;
    size_t j = i < a_dim ? i : a_dim;
    while (j && scores[i] > scores[indices[j - 1]]) {
      if (j < a_dim)
        indices[j] = indices[j - 1];
      --j;
    }
    if (j < a_dim)
      indices[j] = (int32_t)i;
  }
  return 0;
}
int ck_selected_softmax_checked(const float *scores, size_t scores_elements,
                                int32_t *indices, size_t indices_elements,
                                float *routes, size_t routes_elements,
                                size_t r_dim, size_t e_dim, size_t a_dim) {
  if (!scores || !valid_span(scores_elements, r_dim, e_dim, 4) || !indices ||
      !valid_span(indices_elements, r_dim, a_dim, 4) || !routes ||
      !valid_span(routes_elements, r_dim, a_dim, 4))
    return -1;
  const Span spans[] = {{scores, scores_elements * 4},
                        {indices, indices_elements * 4},
                        {routes, routes_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  if (r_dim != 1 || a_dim > e_dim || e_dim > INT32_MAX)
    return -1;
  if (select_scores(scores, indices, e_dim, a_dim))
    return -1;
  float sum = 0;
  for (size_t i = 0; i < a_dim; ++i)
    sum += (routes[i] = expf(scores[indices[i]] - scores[indices[0]]));
  for (size_t i = 0; i < a_dim; ++i)
    routes[i] = rn(routes[i] / sum);
  return 0;
}

int ck_routed_mxfp4_swiglu_checked(
    const float *input, size_t input_elements, const int32_t *indices,
    size_t indices_elements, const float *routes, size_t routes_elements,
    const void *up, size_t up_elements, const void *up_scale,
    size_t up_scale_elements, const uint16_t *up_bias, size_t up_bias_elements,
    const void *down, size_t down_elements, const void *down_scale,
    size_t down_scale_elements, const uint16_t *down_bias,
    size_t down_bias_elements, float *output, size_t output_elements,
    size_t r_dim, size_t k_dim, size_t a_dim, size_t e_dim, size_t w_dim,
    size_t l_dim, size_t u_dim, size_t m_dim, size_t n_dim) {
  if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !indices ||
      !valid_span(indices_elements, r_dim, a_dim, 4) || !routes ||
      !valid_span(routes_elements, r_dim, a_dim, 4) || !up ||
      !valid_span(up_elements, e_dim, u_dim, 1) || !up_scale ||
      !valid_span(up_scale_elements, e_dim, m_dim, 1) || !up_bias ||
      !valid_span(up_bias_elements, e_dim, n_dim, 2) || !down ||
      !valid_span(down_elements, e_dim, w_dim, 1) || !down_scale ||
      !valid_span(down_scale_elements, e_dim, l_dim, 1) || !down_bias ||
      !valid_span(down_bias_elements, e_dim, k_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{input, input_elements * 4},
                        {indices, indices_elements * 4},
                        {routes, routes_elements * 4},
                        {up, up_elements * 1},
                        {up_scale, up_scale_elements * 1},
                        {up_bias, up_bias_elements * 2},
                        {down, down_elements * 1},
                        {down_scale, down_scale_elements * 1},
                        {down_bias, down_bias_elements * 2},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  /* N is twice the hidden width. Rows store paired gate, linear channels. */
  if (r_dim != 1 || !k_dim || k_dim % 32 || !n_dim || n_dim % 64 ||
      n_dim > 16384 || !a_dim || a_dim > e_dim || k_dim > SIZE_MAX / n_dim ||
      u_dim != n_dim * k_dim / 2 || w_dim != u_dim / 2 || m_dim != u_dim / 16 ||
      l_dim != w_dim / 16)
    return -1;
  for (size_t i = 0; i < a_dim; i++)
    if (indices[i] < 0 || (size_t)indices[i] >= e_dim || !isfinite(routes[i]))
      return -1;
  const size_t inner = n_dim / 2;
  float act[8192];
  memset(output, 0, k_dim * sizeof(float));
  for (size_t i = 0; i < a_dim; i++) {
    size_t id = (size_t)indices[i];
    const uint8_t *uw = (const uint8_t *)up + u_dim * id,
                  *us = (const uint8_t *)up_scale + m_dim * id;
    const uint8_t *dw = (const uint8_t *)down + w_dim * id,
                  *ds = (const uint8_t *)down_scale + l_dim * id;
    for (size_t j = 0; j < inner; j++) {
      size_t a = 2 * j, b = a + 1;
      float gate = rn(rn(mx_dot(input, uw + a * (k_dim / 2),
                                us + a * (k_dim / 32), k_dim)) +
                      bf(up_bias[id * n_dim + a]));
      float linear = rn(rn(mx_dot(input, uw + b * (k_dim / 2),
                                  us + b * (k_dim / 32), k_dim)) +
                        bf(up_bias[id * n_dim + b]));
      gate = fminf(gate, 7.f);
      linear = fmaxf(-7.f, fminf(linear, 7.f));
      act[j] = rn(rn(gate * rn(sigmoid(rn(1.702f * gate)))) * rn(linear + 1.f));
    }
    for (size_t j = 0; j < k_dim; j++) {
      float result = rn(
          rn(mx_dot(act, dw + j * (inner / 2), ds + j * (inner / 32), inner)) +
          bf(down_bias[id * k_dim + j]));
      output[j] += routes[i] * result;
    }
  }
  for (size_t j = 0; j < k_dim; j++)
    output[j] = rn(output[j]);
  return 0;
}

int ck_rms_then_scale_checked(const float *input, size_t input_elements,
                              const uint16_t *gamma, size_t gamma_elements,
                              float *output, size_t output_elements,
                              size_t r_dim, size_t h_dim, size_t k_dim) {
  if (!input || !valid_span(input_elements, h_dim, k_dim, 4) || !gamma ||
      !valid_span(gamma_elements, r_dim, k_dim, 2) || !output ||
      !valid_span(output_elements, h_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{input, input_elements * 4},
                        {gamma, gamma_elements * 2},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1)
    return -1;
  for (size_t i = 0; i < h_dim; i++) {
    const float *x = input + i * k_dim;
    float a = 1.f / sqrtf(norm2(x, k_dim) / k_dim + 1e-5f);
    for (size_t j = 0; j < k_dim; j++)
      output[i * k_dim + j] = rn(rn(x[j] * a) * bf(gamma[j]));
  }
  return 0;
}

int ck_gated_fir_checked(const float *input, size_t input_elements,
                         const float *state, size_t state_elements,
                         const uint16_t *filter, size_t filter_elements,
                         float *output, size_t output_elements,
                         float *next_state, size_t next_state_elements,
                         size_t r_dim, size_t u_dim, size_t k_dim,
                         size_t l_dim) {
  if (!input || !valid_span(input_elements, r_dim, u_dim, 4) || !state ||
      !valid_span(state_elements, l_dim, k_dim, 4) || !filter ||
      !valid_span(filter_elements, k_dim, l_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4) || !next_state ||
      !valid_span(next_state_elements, l_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{input, input_elements * 4},
                        {state, state_elements * 4},
                        {filter, filter_elements * 2},
                        {output, output_elements * 4},
                        {next_state, next_state_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  if (r_dim != 1 || u_dim != 3 * k_dim || k_dim > SIZE_MAX / 3 || l_dim != 3)
    return -1;
  for (size_t i = 0; i < k_dim; i++) {
    float bx = rn(input[i] * input[2 * k_dim + i]);
    next_state[i] = state[k_dim + i];
    next_state[k_dim + i] = state[2 * k_dim + i];
    next_state[2 * k_dim + i] = bx;
    float y = 0.f;
    for (size_t j = 0; j < l_dim; j++)
      y += next_state[j * k_dim + i] * bf(filter[i * l_dim + j]);
    output[i] = rn(input[k_dim + i] * rn(y));
  }
  return 0;
}

int ck_bf16_swiglu_checked(const float *gate, size_t gate_elements,
                           const float *linear, size_t linear_elements,
                           float *output, size_t output_elements, size_t r_dim,
                           size_t k_dim) {
  if (!gate || !valid_span(gate_elements, r_dim, k_dim, 4) || !linear ||
      !valid_span(linear_elements, r_dim, k_dim, 4) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{gate, gate_elements * 4},
                        {linear, linear_elements * 4},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1)
    return -1;
  for (size_t j = 0; j < k_dim; j++)
    output[j] = rn(rn(gate[j] * sigmoid(gate[j])) * linear[j]);
  return 0;
}

int ck_split_rope_pack_checked(const float *query, size_t query_elements,
                               const float *key, size_t key_elements,
                               const float *value, size_t value_elements,
                               const int32_t *position,
                               size_t position_elements, float *packed,
                               size_t packed_elements, size_t r_dim,
                               size_t h_dim, size_t j_dim, size_t d_dim,
                               size_t l_dim, size_t p_dim, size_t b_dim) {
  if (!query || !valid_span(query_elements, h_dim, d_dim, 4) || !key ||
      !valid_span(key_elements, j_dim, d_dim, 4) || !value ||
      !valid_span(value_elements, r_dim, l_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !packed ||
      !valid_span(packed_elements, r_dim, p_dim, 4))
    return -1;
  const Span spans[] = {{query, query_elements * 4},
                        {key, key_elements * 4},
                        {value, value_elements * 4},
                        {position, position_elements * 4},
                        {packed, packed_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || d_dim % 2 || h_dim % j_dim || b_dim < 2 ||
      position[0] < 0 || l_dim != key_elements || p_dim < query_elements ||
      (p_dim - query_elements) != 2 * l_dim)
    return -1;
  size_t half = d_dim / 2;
  for (size_t j = 0; j < half; j++) {
    float theta = position[0] * (1.f / powf((float)b_dim, (float)j / half));
    float c = rn(cosf(theta)), s = rn(sinf(theta));
    for (size_t h = 0; h < h_dim + j_dim; h++) {
      const float *x =
          h < h_dim ? query + h * d_dim : key + (h - h_dim) * d_dim;
      float *y = packed + h * d_dim;
      y[j] = rn(rn(x[j] * c) - rn(x[j + half] * s));
      y[j + half] = rn(rn(x[j + half] * c) + rn(x[j] * s));
    }
  }
  memcpy(packed + query_elements + key_elements, value, l_dim * sizeof(float));
  return 0;
}

int ck_plain_gqa_step_checked(const float *packed, size_t packed_elements,
                              const float *cache, size_t cache_elements,
                              const int32_t *position, size_t position_elements,
                              float *output, size_t output_elements,
                              float *next_cache, size_t next_cache_elements,
                              size_t r_dim, size_t p_dim, size_t q_dim,
                              size_t d_dim, size_t h_dim, size_t c_dim,
                              size_t t_dim) {
  if (!packed || !valid_span(packed_elements, r_dim, p_dim, 4) || !cache ||
      !valid_span(cache_elements, t_dim, c_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !output ||
      !valid_span(output_elements, r_dim, q_dim, 4) || !next_cache ||
      !valid_span(next_cache_elements, t_dim, c_dim, 4))
    return -1;
  const Span spans[] = {{packed, packed_elements * 4},
                        {cache, cache_elements * 4},
                        {position, position_elements * 4},
                        {output, output_elements * 4},
                        {next_cache, next_cache_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  if (r_dim != 1 || position[0] < 0 || (size_t)position[0] >= t_dim ||
      t_dim > 4096 || !d_dim || d_dim > q_dim || q_dim % d_dim ||
      h_dim != q_dim / d_dim || p_dim <= q_dim || p_dim - q_dim != c_dim ||
      c_dim % (2 * d_dim) || h_dim % (c_dim / (2 * d_dim)))
    return -1;
  return grouped_attention(packed, cache, cache_elements, (size_t)position[0],
                           NULL, output, next_cache, q_dim, d_dim, h_dim, c_dim,
                           t_dim);
}

int ck_rms_prefix_checked(const float *input, size_t input_elements,
                          const uint16_t *gamma, size_t gamma_elements,
                          float *output, size_t output_elements, size_t r_dim,
                          size_t p_dim, size_t k_dim) {
  if (!input || !valid_span(input_elements, r_dim, p_dim, 4) || !gamma ||
      !valid_span(gamma_elements, r_dim, k_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{input, input_elements * 4},
                        {gamma, gamma_elements * 2},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || p_dim < k_dim)
    return -1;
  float gain = 1.f / sqrtf(norm2(input, k_dim) / k_dim + 1e-6f);
  for (size_t j = 0; j < k_dim; j++)
    output[j] = rn(rn(input[j] * gain) * bf(gamma[j]));
  return 0;
}

int ck_full_softmax_topk_checked(const float *scores, size_t scores_elements,
                                 int32_t *indices, size_t indices_elements,
                                 float *routes, size_t routes_elements,
                                 size_t r_dim, size_t e_dim, size_t a_dim) {
  if (!scores || !valid_span(scores_elements, r_dim, e_dim, 4) || !indices ||
      !valid_span(indices_elements, r_dim, a_dim, 4) || !routes ||
      !valid_span(routes_elements, r_dim, a_dim, 4))
    return -1;
  const Span spans[] = {{scores, scores_elements * 4},
                        {indices, indices_elements * 4},
                        {routes, routes_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  if (r_dim != 1 || a_dim > e_dim || e_dim > INT32_MAX)
    return -1;
  if (select_scores(scores, indices, e_dim, a_dim))
    return -1;
  float maximum = scores[indices[0]], sum = 0.f;
  for (size_t i = 0; i < e_dim; i++)
    sum += expf(scores[i] - maximum);
  for (size_t i = 0; i < a_dim; i++)
    routes[i] = expf(scores[indices[i]] - maximum) / sum;
  return 0;
}

int ck_routed_bf16_swiglu_checked(
    const float *input, size_t input_elements, const int32_t *indices,
    size_t indices_elements, const float *routes, size_t routes_elements,
    const uint16_t *gate, size_t gate_elements, const uint16_t *up,
    size_t up_elements, const uint16_t *down, size_t down_elements,
    float *output, size_t output_elements, size_t r_dim, size_t k_dim,
    size_t e_dim, size_t a_dim, size_t n_dim, size_t w_dim) {
  if (!input || !valid_span(input_elements, r_dim, k_dim, 4) || !indices ||
      !valid_span(indices_elements, r_dim, a_dim, 4) || !routes ||
      !valid_span(routes_elements, r_dim, a_dim, 4) || !gate ||
      !valid_span(gate_elements, e_dim, w_dim, 2) || !up ||
      !valid_span(up_elements, e_dim, w_dim, 2) || !down ||
      !valid_span(down_elements, e_dim, w_dim, 2) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4))
    return -1;
  const Span spans[] = {
      {input, input_elements * 4},   {indices, indices_elements * 4},
      {routes, routes_elements * 4}, {gate, gate_elements * 2},
      {up, up_elements * 2},         {down, down_elements * 2},
      {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || !n_dim || n_dim > 8192 || n_dim % 8 || k_dim % 8 ||
      w_dim % k_dim || w_dim / k_dim != n_dim || a_dim > e_dim)
    return -1;
  for (size_t i = 0; i < a_dim; i++)
    if (indices[i] < 0 || (size_t)indices[i] >= e_dim || !isfinite(routes[i]))
      return -1;
  float act[8192];
  memset(output, 0, k_dim * sizeof(float));
  for (size_t i = 0; i < a_dim; i++) {
    size_t offset = (size_t)indices[i] * w_dim;
    for (size_t j = 0; j < n_dim; j++) {
      float g = rn(dot(input, gate + offset + j * k_dim, k_dim));
      float v = rn(dot(input, up + offset + j * k_dim, k_dim));
      act[j] = rn(rn(g * sigmoid(g)) * v);
    }
    for (size_t j = 0; j < k_dim; j++)
      output[j] += routes[i] * rn(dot(act, down + offset + j * n_dim, n_dim));
  }
  for (size_t j = 0; j < k_dim; j++)
    output[j] = rn(output[j]);
  return 0;
}

extern void deepseek_mla_attention_decode_bf16_phases_workspace(
    const float *, const float *, const float *, float *, int, int, int, int,
    int, int, int, float, float *, size_t);
int ck_mla_yarn_step_checked(
    const float *raw_query, size_t raw_query_elements, const float *latent,
    size_t latent_elements, const float *expanded, size_t expanded_elements,
    const float *cache, size_t cache_elements, const int32_t *position,
    size_t position_elements, float *output, size_t output_elements,
    float *next_cache, size_t next_cache_elements, size_t r_dim, size_t q_dim,
    size_t p_dim, size_t u_dim, size_t z_dim, size_t a_dim, size_t t_dim,
    size_t n_dim, size_t h_dim, size_t v_dim, size_t d_dim, size_t k_dim,
    size_t b_dim, size_t f_dim, size_t s_dim) {
  if (!raw_query || !valid_span(raw_query_elements, r_dim, q_dim, 4) ||
      !latent || !valid_span(latent_elements, r_dim, p_dim, 4) || !expanded ||
      !valid_span(expanded_elements, r_dim, u_dim, 4) || !cache ||
      !valid_span(cache_elements, z_dim, a_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4) || !next_cache ||
      !valid_span(next_cache_elements, z_dim, a_dim, 4))
    return -1;
  const Span spans[] = {
      {raw_query, raw_query_elements * 4},  {latent, latent_elements * 4},
      {expanded, expanded_elements * 4},    {cache, cache_elements * 4},
      {position, position_elements * 4},    {output, output_elements * 4},
      {next_cache, next_cache_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 2))
    return -1;
  /* Cache rows are K heads followed by V heads. Each head owns T padded rows.
   */
  if (r_dim != 1 || !t_dim || t_dim > 4096 || position[0] < 0 ||
      (size_t)position[0] >= t_dim || !h_dim || h_dim > 128 || !n_dim ||
      n_dim > 256 || !v_dim || v_dim > 256 || !d_dim || d_dim % 2 ||
      d_dim > 128 || p_dim <= d_dim || v_dim > n_dim + d_dim ||
      q_dim != h_dim * (n_dim + d_dim) || q_dim > 8192 ||
      u_dim != h_dim * (n_dim + v_dim) || k_dim != h_dim * v_dim ||
      z_dim != 2 * h_dim || a_dim != t_dim * (n_dim + d_dim) || b_dim < 2 ||
      !s_dim || !f_dim)
    return -1;
  size_t stride = n_dim + d_dim, half = d_dim / 2, pos = position[0];
  double low =
      floor(half * log(s_dim / (32. * 6.283185307179586)) / log((double)b_dim));
  double high =
      ceil(half * log(s_dim / 6.283185307179586) / log((double)b_dim));
  low = fmax(low, 0.);
  high = fmin(high, (double)d_dim - 1.);
  if (high <= low)
    return -1;
  float query[8192], scores[4096], cs[64], sn[64];
  for (size_t j = 0; j < half; j++) {
    float ramp =
        fminf(1.f, fmaxf(0.f, ((float)j - (float)low) / (float)(high - low)));
    float mask = 1.f - ramp;
    float freq = powf((float)b_dim, (float)j / half);
    float theta = pos * ((1.f / (f_dim * freq)) * (1.f - mask) + mask / freq);
    cs[j] = rn(cosf(theta));
    sn[j] = rn(sinf(theta));
  }
  memcpy(next_cache, cache, cache_elements * sizeof(float));
  float *keys = next_cache, *values = next_cache + h_dim * a_dim;
  for (size_t h = 0; h < h_dim; h++) {
    float *q = query + h * stride, *key = keys + h * a_dim + pos * stride;
    const float *src = expanded + h * (n_dim + v_dim);
    memcpy(q, raw_query + h * stride, n_dim * sizeof(float));
    memcpy(key, src, n_dim * sizeof(float));
    memcpy(values + h * a_dim + pos * stride, src + n_dim,
           v_dim * sizeof(float));
    for (size_t i = 0; i < 2; i++) {
      const float *raw =
          i ? latent + p_dim - d_dim : raw_query + h * stride + n_dim;
      float *y = (i ? key : q) + n_dim;
      for (size_t j = 0; j < half; j++) {
        float x = raw[j * 2], z = raw[j * 2 + 1];
        y[j] = rn(rn(x * cs[j]) - rn(z * sn[j]));
        y[half + j] = rn(rn(z * cs[j]) + rn(x * sn[j]));
      }
    }
  }
  double scale = 1. + .0707 * log((double)f_dim);
  deepseek_mla_attention_decode_bf16_phases_workspace(
      query, keys, values, output, (int)h_dim, (int)h_dim, (int)pos + 1,
      (int)stride, (int)v_dim, (int)t_dim, (int)stride,
      (float)(scale * scale / sqrt((double)stride)), scores, sizeof scores);
  return 0;
}

int ck_partial_interleaved_rope_checked(
    const float *query, size_t query_elements, const float *key,
    size_t key_elements, const float *value, size_t value_elements,
    const int32_t *position, size_t position_elements, float *packed,
    size_t packed_elements, size_t r_dim, size_t q_dim, size_t l_dim,
    size_t p_dim, size_t h_dim, size_t j_dim, size_t d_dim, size_t f_dim,
    size_t b_dim) {
  if (!query || !valid_span(query_elements, r_dim, q_dim, 4) || !key ||
      !valid_span(key_elements, r_dim, l_dim, 4) || !value ||
      !valid_span(value_elements, r_dim, l_dim, 4) || !position ||
      !valid_span(position_elements, r_dim, r_dim, 4) || !packed ||
      !valid_span(packed_elements, r_dim, p_dim, 4))
    return -1;
  const Span spans[] = {{query, query_elements * 4},
                        {key, key_elements * 4},
                        {value, value_elements * 4},
                        {position, position_elements * 4},
                        {packed, packed_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || !h_dim || !j_dim || !d_dim || !f_dim || h_dim % j_dim ||
      b_dim < 2 || position[0] < 0 || f_dim % 2 || f_dim > d_dim ||
      q_dim % d_dim || q_dim / d_dim != h_dim || l_dim % d_dim ||
      l_dim / d_dim != j_dim || p_dim < q_dim || p_dim - q_dim != 2 * l_dim)
    return -1;
  memcpy(packed, query, query_elements * sizeof(float));
  memcpy(packed + q_dim, key, key_elements * sizeof(float));
  memcpy(packed + q_dim + l_dim, value, value_elements * sizeof(float));
  for (size_t i = 0; i < f_dim; i += 2) {
    float theta = position[0] * (1.f / powf((float)b_dim, (float)i / f_dim));
    float c = rn(cosf(theta)), s = rn(sinf(theta));
    for (size_t h = 0; h < h_dim + j_dim; h++) {
      float *row = packed + h * d_dim + i;
      float a = row[0], b = row[1];
      row[0] = rn(rn(a * c) - rn(b * s));
      row[1] = rn(rn(b * c) + rn(a * s));
    }
  }
  return 0;
}

int ck_packed_swiglu_checked(const float *pair, size_t pair_elements,
                             float *output, size_t output_elements,
                             size_t r_dim, size_t p_dim, size_t k_dim) {
  if (!pair || !valid_span(pair_elements, r_dim, p_dim, 4) || !output ||
      !valid_span(output_elements, r_dim, k_dim, 4))
    return -1;
  const Span spans[] = {{pair, pair_elements * 4},
                        {output, output_elements * 4}};
  if (!disjoint(spans, sizeof spans / sizeof spans[0], 1))
    return -1;
  if (r_dim != 1 || p_dim != 2 * k_dim)
    return -1;
  return ck_bf16_swiglu_checked(pair, k_dim, pair + k_dim, k_dim, output,
                                output_elements, r_dim, k_dim);
}
