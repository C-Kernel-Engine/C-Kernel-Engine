/* Stateless full-prefix adapter. Inputs are pre-projected token-major rows.
 * Each head owns a separate D x D state, reset once per prefix. */
#include "checked_float_buffer.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

void gated_deltanet_autoregressive_forward_ref(const float *, const float *, const float *,
                                               const float *, const float *, const float *, float *,
                                               float *, int, int, float);

int deltanet_rows_checked_f32(const float *q, size_t q_elements, const float *k, size_t k_elements,
                              const float *v, size_t v_elements, const float *g, size_t g_elements,
                              const float *beta, size_t beta_elements, float *state,
                              size_t state_elements, float *output, size_t output_elements,
                              size_t tokens, size_t heads, size_t head_dim) {
    if (!heads || !tokens || !head_dim || head_dim > 256 ||
        heads > SIZE_MAX / head_dim / head_dim || tokens > SIZE_MAX / heads / head_dim)
        return -2;
    const size_t d = head_dim, n = tokens * heads, s = heads * d * d;
    if (q_elements != n * d || k_elements != n * d || v_elements != n * d || g_elements != n ||
        beta_elements != n || state_elements != s || output_elements != n * d)
        return -2;
    if (!ck_checked_region(state, s) || !ck_checked_region(output, n * d) ||
        ck_checked_overlap(state, s, output, n * d))
        return -1;
    const float *inputs[] = {q, k, v, g, beta};
    for (size_t i = 0; i < 5; ++i) {
        size_t count = i < 3 ? n * d : n;
        if (!ck_checked_region(inputs[i], count) ||
            ck_checked_overlap(inputs[i], count, state, s) ||
            ck_checked_overlap(inputs[i], count, output, n * d) ||
            !ck_checked_finite(inputs[i], count))
            return -1;
    }
    memset(state, 0, s * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        float qn[256], kn[256];
        double qq = 1e-6, kk = 1e-6;
        for (size_t j = 0; j < d; ++j) {
            qq += (double)q[i * d + j] * q[i * d + j];
            kk += (double)k[i * d + j] * k[i * d + j];
        }
        double qs = 1.0 / sqrt(qq), ks = 1.0 / sqrt(kk);
        for (size_t j = 0; j < d; ++j) {
            qn[j] = (float)(q[i * d + j] * qs);
            kn[j] = (float)(k[i * d + j] * ks);
        }
        float decay = -fmaxf(g[i], 0.f) - log1pf(expf(-fabsf(g[i])));
        float *memory = state + (i % heads) * d * d;
        gated_deltanet_autoregressive_forward_ref(qn, kn, v + i * d, &decay, beta + i, memory,
                                                  memory, output + i * d, 1, (int)d, 1e-6f);
    }
    return ck_checked_finite(output, n * d) && ck_checked_finite(state, s) ? 0 : -3;
}
