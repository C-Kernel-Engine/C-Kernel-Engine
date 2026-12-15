#include "checked_float_buffer.h"
#include "ckernel_engine.h"

#include <float.h>
#include <math.h>
#include <string.h>

/* Single projected Mamba2 row [gate, xBC, dt]. The state holds a channel-major
 * FIR history followed by the recurrent state. Stage both until all checks pass.
 * Parameters are [conv weight, conv bias, dt bias, -exp(A_log), D, norm]. */
int ck_mamba2_step_checked_f32(const float *projected, size_t projected_elements,
                               const float *params, size_t params_elements,
                               float *state, size_t state_elements,
                               float *output, size_t output_elements,
                               float *work, size_t work_elements,
                               size_t heads, size_t dim, size_t groups, size_t rank,
                               size_t kernel, float dt_min, float eps)
{
    if (!heads || heads > 1024 || !dim || dim > 256 || !groups || heads % groups ||
        !rank || rank > 512 || !kernel || kernel > 64 ||
        !isfinite(dt_min) || dt_min < 0 || !isfinite(eps) || eps <= 0) return -1;
    const size_t inner = heads * dim, conv = inner + 2 * groups * rank;
    const size_t history = conv * kernel;
    const size_t row = inner + conv + heads, span = history + inner * rank;
    const size_t rows = projected_elements == row ? 1 : 2;
    if (projected_elements != rows * row ||
        params_elements != history + conv + heads * 3 + inner ||
        state_elements != rows * span || output_elements != rows * inner ||
        work_elements != span + conv + heads + 2 * inner) return -1;
    const float *ptr[] = {projected, params, state, output, work};
    const size_t len[] = {projected_elements, params_elements, state_elements,
                          output_elements, work_elements};
    for (size_t i = 0; i < 5; ++i) {
        if (!ck_checked_region(ptr[i], len[i])) return -1;
        for (size_t j = 0; j < i; ++j)
            if (ck_checked_overlap(ptr[i], len[i], ptr[j], len[j])) return -1;
        if (rows == 1 && i < 3 && !ck_checked_finite_bulk(ptr[i], len[i])) return -2;
    }
    /* Verification keeps both state frontiers. Only the accepted frontier
     * is copied from the private verification arena into the live session. */
    if (rows == 2) {
        int rc = ck_mamba2_step_checked_f32(projected, row, params, params_elements,
            state, span, output, inner, work, work_elements, heads, dim, groups, rank,
            kernel, dt_min, eps);
        if (rc) return rc;
        memcpy(state + span, state, span * sizeof(float));
        return ck_mamba2_step_checked_f32(projected + row, row, params, params_elements,
            state + span, span, output + inner, inner, work, work_elements,
            heads, dim, groups, rank, kernel, dt_min, eps);
    }
    const float *bias = params + history, *dt_bias = bias + conv;
    const float *a = dt_bias + heads, *d = a + heads, *norm = d + heads;
    float *xbc = work + state_elements, *dt = xbc + conv, *y = dt + heads;
    float *staged = y + inner;
    mamba2_conv1d_decode_f32(state, projected + inner, params, bias,
                            xbc, work, 1, (int)conv, (int)kernel);
    mamba2_dt_softplus_f32(projected + inner + conv, dt_bias, dt,
                           1, (int)heads, dt_min, FLT_MAX);
    mamba2_selective_state_update_decode_f32(
        state + history, xbc, dt, a, xbc, xbc, d, work + history, y,
        1, (int)heads, (int)dim, (int)rank, (int)groups);
    mamba2_rmsnorm_gate_f32(y, projected, norm, staged, 1, (int)inner,
                           (int)(inner / groups), eps);
    if (!ck_checked_finite_bulk(work, work_elements)) return -2;
    memcpy(state, work, state_elements * sizeof(float));
    memcpy(output, staged, inner * sizeof(float));
    return 0;
}
