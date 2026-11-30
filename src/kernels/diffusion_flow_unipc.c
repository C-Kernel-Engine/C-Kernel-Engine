#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float sample_scale, clean_scale, ratio, older_weight, current_weight;
} FlowUpdate;

static float flow_log_snr(float sigma)
{
    return logf(1.0f - sigma) - logf(sigma);
}

static FlowUpdate flow_update(float from, float to, float older)
{
    const float h = flow_log_snr(to) - flow_log_snr(from);
    const float phi = expm1f(-h);
    return (FlowUpdate){
        .sample_scale = to / from,
        .clean_scale = (1.0f - to) * phi,
        .ratio = older > 0.0f ? (flow_log_snr(older) - flow_log_snr(from)) / h : 1.0f,
        .older_weight = 0.5f,
        .current_weight = 0.5f,
    };
}

static FlowUpdate flow_correct(float from, float to, float older)
{
    FlowUpdate update = flow_update(from, to, older);
    if (older > 0.0f) {
        const float hh = flow_log_snr(from) - flow_log_snr(to);
        const float bh = expm1f(hh);
        const float phi2 = bh / hh - 1.0f;
        const float b0 = phi2 / bh;
        const float b1 = 2.0f * (phi2 / hh - 0.5f) / bh;
        update.older_weight = (b0 - b1) / (1.0f - update.ratio);
        update.current_weight = b0 - update.older_weight;
    }
    return update;
}

static int valid_region(const float *ptr, size_t count)
{
    return ptr && (uintptr_t)ptr % _Alignof(float) == 0 &&
           count <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(float);
}

static int overlaps(const float *a, size_t ac, const float *b, size_t bc)
{
    return (uintptr_t)a < (uintptr_t)b + bc * sizeof(float) &&
           (uintptr_t)b < (uintptr_t)a + ac * sizeof(float);
}

/* Flow-prediction, x0, BH2, order-two UniPC. All arithmetic and exposed
 * history use FP32. Only the first and terminal updates lower their order. */
int ck_diffusion_flow_unipc_step_f32(
    const float *latent, const float *velocity, const float *last_sample,
    const float *last_clean, const float *older_clean, float *next_latent,
    float *corrected_sample, float *clean, float *scratch,
    size_t count, size_t scratch_count, size_t step,
    float older_sigma, float last_sigma, float sigma, float next_sigma)
{
    if (!count || count > SIZE_MAX / 3 || scratch_count < 3 * count ||
        !valid_region(scratch, 3 * count) || step > 1023)
        return -2;
    const float *ports[] = {latent, velocity, last_sample, last_clean, older_clean,
                            next_latent, corrected_sample, clean};
    for (size_t i = 0; i < 8; ++i) {
        if (!valid_region(ports[i], count) || overlaps(ports[i], count, scratch, 3 * count))
            return -2;
        if (i >= 5)
            for (size_t j = 0; j < i; ++j)
                if (overlaps(ports[i], count, ports[j], count))
                    return -2;
    }
    if (!(sigma < 1.0f && sigma > next_sigma && next_sigma >= 0.0f) ||
        (step == 0 ? last_sigma != 0.0f : !(last_sigma < 1.0f && last_sigma > sigma)) ||
        (step < 2 ? older_sigma != 0.0f : !(older_sigma < 1.0f && older_sigma > last_sigma)))
        return -2;

    const int terminal = next_sigma == 0.0f;
    FlowUpdate correction = {0}, prediction = {0};
    if (step)
        correction = flow_correct(last_sigma, sigma, older_sigma);
    if (!terminal)
        prediction = flow_update(sigma, next_sigma, last_sigma);
    for (size_t i = 0; i < count; ++i) {
        const float step_clean = latent[i] - sigma * velocity[i];
        float sample = latent[i];
        if (step) {
            const float delta = step_clean - last_clean[i];
            float residual = correction.current_weight * delta;
            if (step > 1)
                residual += correction.older_weight * ((older_clean[i] - last_clean[i]) / correction.ratio);
            sample = correction.sample_scale * last_sample[i] - correction.clean_scale * last_clean[i];
            sample -= correction.clean_scale * residual;
        }
        float next = step_clean;
        if (!terminal) {
            next = prediction.sample_scale * sample - prediction.clean_scale * step_clean;
            if (step)
                next -= prediction.clean_scale * (prediction.older_weight * ((last_clean[i] - step_clean) / prediction.ratio));
        }
        if (!isfinite(step_clean) || !isfinite(sample) || !isfinite(next))
            return -3;
        scratch[i] = next;
        scratch[count + i] = sample;
        scratch[2 * count + i] = step_clean;
    }
    memcpy(next_latent, scratch, count * sizeof(float));
    memcpy(corrected_sample, scratch + count, count * sizeof(float));
    memcpy(clean, scratch + 2 * count, count * sizeof(float));
    return 0;
}
