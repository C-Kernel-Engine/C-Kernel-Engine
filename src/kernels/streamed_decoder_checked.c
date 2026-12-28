/* Single-step streaming primitives. Scratch and candidate state are caller owned. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    const void *ptr;
    size_t bytes;
} Span;
static int valid(const void *p, size_t n, size_t r, size_t w, size_t size) {
    return p && !((uintptr_t)p % size) && n && r && w && r <= SIZE_MAX / w && n == r * w &&
           n <= PTRDIFF_MAX / size && (uintptr_t)p <= UINTPTR_MAX - n * size;
}
static int disjoint(const Span *a, size_t n, size_t outputs) {
    for (size_t i = n - outputs; i < n; ++i)
        for (size_t j = 0; j < i; ++j) {
            uintptr_t p = (uintptr_t)a[i].ptr, q = (uintptr_t)a[j].ptr;
            if (p < q + a[j].bytes && q < p + a[i].bytes)
                return 0;
        }
    return 1;
}
static float bf(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}
static float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
static float sumsq(const float *x, size_t n) {
    double s = 0;
    for (size_t j = 0; j < n; j++)
        s += (double)x[j] * x[j];
    return (float)s;
}
static int finite_array(const float *x, size_t n) {
    for (size_t j = 0; j < n; j++)
        if (!isfinite(x[j]))
            return 0;
    return 1;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(CK_E4M3_SCALAR)
#include <cpuid.h>
#include <immintrin.h>
#define CK_E4M3_VECTOR 1
static int has_vector_fp8(void) {
    unsigned a, b, c, d;
    return __builtin_cpu_supports("avx2") && __get_cpuid(1, &a, &b, &c, &d) && (c & bit_F16C);
}

/* Shift sign and magnitude separately into binary16. The exponent bias
 * difference is eight, including for subnormals. Reject both E4M3FN NaNs.
 * Preserve the scalar chain's scale, product, sum and lane order. */
__attribute__((target("avx2,f16c"))) static int fp8_vector(const float *x, const uint8_t *w,
                                                           const float *scales, float *out,
                                                           size_t n, size_t blocks) {
    for (size_t row = 0; row < n; row++) {
        __m256 acc = _mm256_setzero_ps();
        __m128i invalid = _mm_setzero_si128();
        for (size_t b = 0; b < blocks; b++) {
            __m256 gain = _mm256_set1_ps(scales[(row / 128) * blocks + b]);
            for (size_t i = b * 128; i < (b + 1) * 128; i += 8, w += 8) {
                __m128i u = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)w));
                __m128i magnitude = _mm_and_si128(u, _mm_set1_epi16(127));
                invalid = _mm_or_si128(invalid, _mm_cmpeq_epi16(magnitude, _mm_set1_epi16(127)));
                __m128i half =
                    _mm_or_si128(_mm_slli_epi16(magnitude, 7),
                                 _mm_slli_epi16(_mm_and_si128(u, _mm_set1_epi16(128)), 8));
                __m256 v = _mm256_mul_ps(_mm256_cvtph_ps(half), _mm256_set1_ps(256.f));
                acc = _mm256_add_ps(acc,
                                    _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_mul_ps(v, gain)));
            }
        }
        float s[8];
        _mm256_storeu_ps(s, acc);
        float y = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        if (_mm_movemask_epi8(invalid) || !isfinite(y))
            return -3;
        out[row] = y;
    }
    return 0;
}
#endif

int ck_block_e4m3_matvec_checked(const float *input, size_t input_elements, const int8_t *matrix,
                                 size_t matrix_elements, const float *scale, size_t scale_elements,
                                 float *output, size_t output_elements, size_t r_dim, size_t k_dim,
                                 size_t n_dim, size_t u_dim, size_t v_dim) {
    if (!valid(input, input_elements, r_dim, k_dim, 4) ||
        !valid(matrix, matrix_elements, n_dim, k_dim, 1) ||
        !valid(scale, scale_elements, u_dim, v_dim, 4) ||
        !valid(output, output_elements, r_dim, n_dim, 4))
        return -1;
    const Span spans[] = {{input, input_elements * 4},
                          {matrix, matrix_elements * 1},
                          {scale, scale_elements * 4},
                          {output, output_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 1))
        return -1;
    if (r_dim != 1 || k_dim % 128 || v_dim != k_dim / 128 || u_dim != 1 + (n_dim - 1) / 128)
        return -2;
    for (size_t j = 0; j < scale_elements; j++)
        if (!(scale[j] > 0.f) || !isfinite(scale[j]))
            return -3;
#ifdef CK_E4M3_VECTOR
    if (has_vector_fp8())
        return fp8_vector(input, (const uint8_t *)matrix, scale, output, n_dim, v_dim);
#endif
    float lut[256];
    for (unsigned b = 0; b < 256; b++) {
        int e = (b >> 3) & 15, m = b & 7;
        float x = e ? ldexpf((float)(8 + m), e - 10) : ldexpf((float)m, -9);
        lut[b] = (b & 127) == 127 ? NAN : (b & 128 ? -x : x);
    }
    for (size_t n = 0; n < n_dim; n++) {
        float s[8] = {0};
        const uint8_t *w = (const uint8_t *)matrix + n * k_dim;
        for (size_t block = 0; block < v_dim; block++) {
            float gain = scale[(n / 128) * v_dim + block];
            for (size_t i = block * 128; i < (block + 1) * 128; i += 8)
                for (size_t j = 0; j < 8; j++)
                    s[j] += input[i + j] * (lut[w[i + j]] * gain);
        }
        float y = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
        if (!isfinite(y))
            return -3;
        output[n] = y;
    }
    return 0;
}
int ck_rms_prefix_f32_checked(const float *input, size_t input_elements, const uint16_t *gamma,
                              size_t gamma_elements, float *output, size_t output_elements,
                              size_t r_dim, size_t p_dim, size_t k_dim) {
    if (!valid(input, input_elements, r_dim, p_dim, 4) ||
        !valid(gamma, gamma_elements, 1, k_dim, 2) ||
        !valid(output, output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {
        {input, input_elements * 4}, {gamma, gamma_elements * 2}, {output, output_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 1))
        return -1;
    if (p_dim < k_dim)
        return -2;
    for (size_t r = 0; r < r_dim; r++) {
        float a = 1.f / sqrtf(sumsq(input + r * p_dim, k_dim) / k_dim + 1e-6f);
        for (size_t j = 0; j < k_dim; j++)
            output[r * k_dim + j] = input[r * p_dim + j] * a * bf(gamma[j]);
    }
    return finite_array(output, output_elements) ? 0 : -3;
}
int ck_conv4_silu_step_checked(const float *input, size_t input_elements, const float *history,
                               size_t history_elements, const uint16_t *filter,
                               size_t filter_elements, float *output, size_t output_elements,
                               float *candidate, size_t candidate_elements, size_t r_dim,
                               size_t k_dim, size_t t_dim, size_t f_dim) {
    if (!valid(input, input_elements, r_dim, k_dim, 4) ||
        !valid(history, history_elements, t_dim, k_dim, 4) ||
        !valid(filter, filter_elements, k_dim, f_dim, 2) ||
        !valid(output, output_elements, r_dim, k_dim, 4) ||
        !valid(candidate, candidate_elements, t_dim, k_dim, 4))
        return -1;
    const Span spans[] = {{input, input_elements * 4},
                          {history, history_elements * 4},
                          {filter, filter_elements * 2},
                          {output, output_elements * 4},
                          {candidate, candidate_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 2))
        return -1;
    if (r_dim != 1 || t_dim != 3 || f_dim != 4)
        return -2;
    for (size_t j = 0; j < k_dim; j++) {
        float x = 0;
        for (size_t i = 0; i < 3; i++)
            x += history[i * k_dim + j] * bf(filter[4 * j + i]);
        x += input[j] * bf(filter[4 * j + 3]);
        output[j] = x * sigmoid(x);
    }
    if (!finite_array(output, k_dim))
        return -3;
    memcpy(candidate, history + k_dim, 2 * k_dim * sizeof(float));
    memcpy(candidate + 2 * k_dim, input, k_dim * sizeof(float));
    return 0;
}
int ck_channel_delta_step_checked(const float *query, size_t query_elements, const float *key,
                                  size_t key_elements, const float *value, size_t value_elements,
                                  const float *forget, size_t forget_elements, const float *beta,
                                  size_t beta_elements, const float *gate, size_t gate_elements,
                                  const float *state, size_t state_elements, const float *bias,
                                  size_t bias_elements, const float *decay, size_t decay_elements,
                                  const uint16_t *gamma, size_t gamma_elements, float *output,
                                  size_t output_elements, float *candidate,
                                  size_t candidate_elements, size_t r_dim, size_t w_dim,
                                  size_t h_dim, size_t d_dim) {
    if (!valid(query, query_elements, r_dim, w_dim, 4) ||
        !valid(key, key_elements, r_dim, w_dim, 4) ||
        !valid(value, value_elements, r_dim, w_dim, 4) ||
        !valid(forget, forget_elements, r_dim, w_dim, 4) ||
        !valid(beta, beta_elements, r_dim, h_dim, 4) ||
        !valid(gate, gate_elements, r_dim, w_dim, 4) ||
        !valid(state, state_elements, w_dim, d_dim, 4) ||
        !valid(bias, bias_elements, 1, w_dim, 4) || !valid(decay, decay_elements, 1, h_dim, 4) ||
        !valid(gamma, gamma_elements, 1, d_dim, 2) ||
        !valid(output, output_elements, r_dim, w_dim, 4) ||
        !valid(candidate, candidate_elements, w_dim, d_dim, 4))
        return -1;
    const Span spans[] = {{query, query_elements * 4},   {key, key_elements * 4},
                          {value, value_elements * 4},   {forget, forget_elements * 4},
                          {beta, beta_elements * 4},     {gate, gate_elements * 4},
                          {state, state_elements * 4},   {bias, bias_elements * 4},
                          {decay, decay_elements * 4},   {gamma, gamma_elements * 2},
                          {output, output_elements * 4}, {candidate, candidate_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 2))
        return -1;
    if (r_dim != 1 || d_dim > 512 || w_dim % d_dim || w_dim / d_dim != h_dim)
        return -2;
    for (size_t h = 0; h < h_dim; h++) {
        size_t off = h * d_dim;
        float qnorm = 1.f / sqrtf(sumsq(query + off, d_dim) + 1e-6f);
        float knorm = 1.f / sqrtf(sumsq(key + off, d_dim) + 1e-6f);
        float rate = expf(decay[h]), b = sigmoid(beta[h]);
        float delta[512] = {0};
        if (!isfinite(rate))
            return -3;
        for (size_t i = 0; i < d_dim; i++) {
            size_t at = (off + i) * d_dim;
            float mult = expf(-5.f * sigmoid((forget[off + i] + bias[off + i]) * rate));
            float k = key[off + i] * knorm;
            for (size_t j = 0; j < d_dim; j++) {
                candidate[at + j] = state[at + j] * mult;
                delta[j] += candidate[at + j] * k;
            }
        }
        for (size_t j = 0; j < d_dim; j++) {
            delta[j] = (value[off + j] - delta[j]) * b;
            output[off + j] = 0;
        }
        for (size_t i = 0; i < d_dim; i++) {
            size_t at = (off + i) * d_dim;
            float k = key[off + i] * knorm, q = query[off + i] * qnorm;
            for (size_t j = 0; j < d_dim; j++) {
                candidate[at + j] += k * delta[j];
                output[off + j] += q * candidate[at + j];
            }
        }
        float scale = 1.f / sqrtf((float)d_dim);
        for (size_t j = 0; j < d_dim; j++)
            output[off + j] *= scale;
        float norm = 1.f / sqrtf(sumsq(output + off, d_dim) / d_dim + 1e-6f);
        for (size_t j = 0; j < d_dim; j++)
            output[off + j] *= norm * bf(gamma[j]) * sigmoid(gate[off + j]);
    }
    return finite_array(output, w_dim) && finite_array(candidate, candidate_elements) ? 0 : -3;
}
int ck_mla_interleaved_step_checked(
    const float *query, size_t query_elements, const float *features, size_t features_elements,
    const float *projected, size_t projected_elements, const float *gate, size_t gate_elements,
    const int32_t *position, size_t position_elements, const float *cache, size_t cache_elements,
    float *output, size_t output_elements, float *candidate, size_t candidate_elements,
    size_t r_dim, size_t q_dim, size_t p_dim, size_t v_dim, size_t h_dim, size_t c_dim,
    size_t s_dim, size_t w_dim) {
    if (!valid(query, query_elements, r_dim, q_dim, 4) ||
        !valid(features, features_elements, r_dim, p_dim, 4) ||
        !valid(projected, projected_elements, r_dim, v_dim, 4) ||
        !valid(gate, gate_elements, r_dim, h_dim, 4) ||
        !valid(position, position_elements, r_dim, r_dim, 4) ||
        !valid(cache, cache_elements, c_dim, s_dim, 4) ||
        !valid(output, output_elements, r_dim, w_dim, 4) ||
        !valid(candidate, candidate_elements, c_dim, s_dim, 4))
        return -1;
    const Span spans[] = {{query, query_elements * 4},         {features, features_elements * 4},
                          {projected, projected_elements * 4}, {gate, gate_elements * 4},
                          {position, position_elements * 4},   {cache, cache_elements * 4},
                          {output, output_elements * 4},       {candidate, candidate_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 2))
        return -1;
    if (r_dim != 1 || h_dim > SIZE_MAX / 320 || q_dim != 192 * h_dim || w_dim != 128 * h_dim ||
        v_dim != 256 * h_dim || p_dim < 64 || s_dim != 320 * h_dim || position[0] < 0 ||
        (size_t)position[0] >= c_dim)
        return -2;
    size_t pos = (size_t)position[0];
    memcpy(candidate, cache, pos * s_dim * sizeof(float));
    memset(candidate + pos * s_dim, 0, (c_dim - pos) * s_dim * sizeof(float));
    float cs[32], sn[32];
    for (int i = 0; i < 32; i++) {
        float angle = (float)pos * powf(6000000.f, -(float)i / 32.f);
        cs[i] = cosf(angle);
        sn[i] = sinf(angle);
    }
    for (size_t h = 0; h < h_dim; h++) {
        float q[192], *kv = candidate + pos * s_dim + h * 320;
        memcpy(q, query + h * 192, sizeof(q));
        memcpy(kv, projected + h * 256, 128 * sizeof(float));
        memcpy(kv + 192, projected + h * 256 + 128, 128 * sizeof(float));
        for (int i = 0; i < 32; i++) {
            int j = 128 + i * 2;
            float a = q[j], b = q[j + 1], x = features[p_dim - 64 + i * 2],
                  y = features[p_dim - 63 + i * 2];
            q[j] = a * cs[i] - b * sn[i];
            q[j + 1] = a * sn[i] + b * cs[i];
            kv[j] = x * cs[i] - y * sn[i];
            kv[j + 1] = x * sn[i] + y * cs[i];
        }
        float maximum = -INFINITY, sum = 0, acc[128] = {0};
        for (size_t t = 0; t <= pos; t++) {
            const float *row = candidate + t * s_dim + h * 320;
            float logit = 0;
            for (int j = 0; j < 192; j++)
                logit += q[j] * row[j];
            logit /= sqrtf(192.f);
            float next = fmaxf(maximum, logit), old = expf(maximum - next),
                  gain = expf(logit - next);
            sum = sum * old + gain;
            for (int j = 0; j < 128; j++)
                acc[j] = acc[j] * old + gain * row[j + 192];
            maximum = next;
        }
        for (int j = 0; j < 128; j++)
            output[h * 128 + j] = acc[j] / sum * sigmoid(gate[h]);
    }
    return finite_array(output, w_dim) && finite_array(candidate + pos * s_dim, s_dim) ? 0 : -3;
}
int ck_weighted_residual_checked(const float *base, size_t base_elements, const float *input,
                                 size_t input_elements, const float *gain, size_t gain_elements,
                                 float *output, size_t output_elements, size_t r_dim,
                                 size_t k_dim) {
    if (!valid(base, base_elements, r_dim, k_dim, 4) ||
        !valid(input, input_elements, r_dim, k_dim, 4) ||
        !valid(gain, gain_elements, r_dim, r_dim, 4) ||
        !valid(output, output_elements, r_dim, k_dim, 4))
        return -1;
    const Span spans[] = {{base, base_elements * 4},
                          {input, input_elements * 4},
                          {gain, gain_elements * 4},
                          {output, output_elements * 4}};
    if (!disjoint(spans, sizeof(spans) / sizeof(*spans), 1))
        return -1;
    if (r_dim != 1 || !isfinite(gain[0]))
        return -2;
    for (size_t j = 0; j < k_dim; j++)
        output[j] = base[j] + gain[0] * input[j];
    return finite_array(output, k_dim) ? 0 : -3;
}
