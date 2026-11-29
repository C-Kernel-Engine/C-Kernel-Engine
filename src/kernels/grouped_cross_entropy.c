/* Mean per-group cross entropy and its logits VJP. No allocations or model state. */
#include "checked_float_buffer.h"
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static int grouped_cross_entropy_f32(
    const float *logits, size_t logits_elements,
    const int32_t *counts, size_t count_elements,
    const int32_t *targets, size_t target_elements,
    float *d_logits, size_t gradient_elements,
    float *loss, size_t loss_elements,
    float *scratch, size_t scratch_elements,
    size_t groups, size_t options, size_t row_width) {
    if (!groups || !options || groups > options || options == SIZE_MAX ||
        options > SIZE_MAX / sizeof(float) - 1 || logits_elements < options ||
        gradient_elements < options || count_elements < groups || target_elements < groups ||
        !loss_elements || scratch_elements < options + 1) return -2;
    const void *ptrs[] = {logits, counts, targets, d_logits, loss, scratch};
    size_t sizes[] = {options, groups, groups, options, 1, options+1};
    for (size_t i=0; i<6; ++i) if (!ck_checked_region(ptrs[i], sizes[i])) return -1;
    for (size_t i=3; i<6; ++i) for (size_t j=0; j<i; ++j)
        if (ck_checked_overlap(ptrs[i], sizes[i], ptrs[j], sizes[j])) return -1;
    size_t start = 0;
    for (size_t group = 0; group < groups; ++group) {
        int32_t count = counts[group];
        size_t available = row_width ? row_width : options - start;
        if (count <= 0 || (size_t)count > available ||
            targets[group] < 0 || targets[group] >= count) return -2;
        start += row_width ? row_width : (size_t)count;
    }
    if (start != options) return -3;
    start = 0;
    for (size_t group = 0; group < groups; ++group) {
        size_t count = (size_t)counts[group];
        if (!ck_checked_finite(logits + start, count)) return -3;
        start += row_width ? row_width : count;
    }

    double accumulated_loss = 0.0;
    start = 0;
    for (size_t group = 0; group < groups; ++group) {
        size_t count = (size_t)counts[group];
        size_t width = row_width ? row_width : count;
        const float *scores = logits + start;
        float *gradient = scratch + start;
        size_t target = (size_t)targets[group];
        double maximum = scores[0];
        for (size_t i = 1; i < count; ++i)
            if ((double)scores[i] > maximum) maximum = scores[i];
        double sum = 0.0;
        for (size_t i = 0; i < count; ++i) sum += exp((double)scores[i] - maximum);
        /* Subtract before adding log(sum), avoiding cancellation for large offsets. */
        double group_loss = (maximum - (double)scores[target]) + log(sum);
        accumulated_loss += group_loss / (double)groups;
        if (!isfinite(accumulated_loss) || accumulated_loss > FLT_MAX) return -4;
        for (size_t i = 0; i < count; ++i) {
            double probability = exp((double)scores[i] - maximum) / sum;
            gradient[i] = (float)((probability - (i == target ? 1.0 : 0.0)) / (double)groups);
        }
        for (size_t i = count; i < width; ++i) gradient[i] = 0.0f;
        start += width;
    }
    scratch[options]=(float)accumulated_loss;
    memcpy(d_logits,scratch,options*sizeof(float));
    loss[0]=scratch[options];
    return 0;
}

int ck_grouped_cross_entropy_f32(
    const float *logits, size_t logits_elements,
    const int32_t *counts, size_t count_elements,
    const int32_t *targets, size_t target_elements,
    float *d_logits, size_t gradient_elements,
    float *loss, size_t loss_elements,
    float *scratch, size_t scratch_elements,
    size_t groups, size_t options) {
    return grouped_cross_entropy_f32(logits, logits_elements, counts, count_elements,
        targets, target_elements, d_logits, gradient_elements, loss, loss_elements,
        scratch, scratch_elements, groups, options, 0);
}

int ck_prefix_cross_entropy_f32(
    const float *logits, size_t logits_elements,
    const int32_t *counts, size_t count_elements,
    const int32_t *targets, size_t target_elements,
    float *d_logits, size_t gradient_elements,
    float *loss, size_t loss_elements,
    float *scratch, size_t scratch_elements,
    size_t groups, size_t columns) {
    if (!columns || groups > SIZE_MAX / columns) return -2;
    return grouped_cross_entropy_f32(logits, logits_elements, counts, count_elements,
        targets, target_elements, d_logits, gradient_elements, loss, loss_elements,
        scratch, scratch_elements, groups, groups * columns, columns);
}
