#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "bf16_utils.h"

#include "ckernel_engine.h"

static int valid_span(const void *base, size_t length, size_t element_size)
{
    return base && (uintptr_t)base % element_size == 0 &&
           length <= (UINTPTR_MAX - (uintptr_t)base) / element_size;
}

static int overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes)
{
    return (uintptr_t)a < (uintptr_t)b + b_bytes &&
           (uintptr_t)b < (uintptr_t)a + a_bytes;
}

typedef void (*rmsnorm_forward_fn)(const float *, const float *, float *, float *,
                                  int, int, int, float);

static int rmsnorm_rows_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *gamma,
    size_t gamma_elements, uint16_t *output, size_t output_elements,
    float *work, size_t work_elements, size_t rows, size_t width, float epsilon,
    rmsnorm_forward_fn normalize)
{
    if (!rows || !width || rows > INT_MAX || width > INT_MAX ||
        rows > (SIZE_MAX - width) / width || !isfinite(epsilon) || epsilon <= 0.0f) {
        return -2;
    }
    const size_t count = rows * width;
    const size_t required_work = count + width;
    if (input_elements < count || gamma_elements < width ||
        output_elements < count || work_elements < required_work) {
        return -2;
    }
    if (!valid_span(input, count, sizeof(*input)) ||
        !valid_span(gamma, width, sizeof(*gamma)) ||
        !valid_span(output, count, sizeof(*output)) ||
        !valid_span(work, required_work, sizeof(*work))) {
        return -1;
    }
    const size_t work_bytes = required_work * sizeof(*work);
    const size_t row_bytes = count * sizeof(*output);
    const size_t gamma_bytes = width * sizeof(*gamma);
    if (overlap(work, work_bytes, input, row_bytes) ||
        overlap(work, work_bytes, gamma, gamma_bytes) ||
        overlap(work, work_bytes, output, row_bytes) ||
        overlap(output, row_bytes, input, row_bytes) ||
        overlap(output, row_bytes, gamma, gamma_bytes)) {
        return -1;
    }
    float *expanded_gamma = work + count;
    for (size_t i = 0; i < width; ++i) {
        expanded_gamma[i] = bf16_to_float(gamma[i]);
        if (!isfinite(expanded_gamma[i])) {
            return -3;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        work[i] = bf16_to_float(input[i]);
        if (!isfinite(work[i])) {
            return -3;
        }
    }
    normalize(
        work, expanded_gamma, work, NULL, (int)rows, (int)width, (int)width, epsilon);
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(work[i])) {
            return -3;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        output[i] = float_to_bf16(work[i]);
    }
    return 0;
}

int ck_rmsnorm_rows_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *gamma,
    size_t gamma_elements, uint16_t *output, size_t output_elements,
    float *work, size_t work_elements, size_t rows, size_t width, float epsilon)
{
    return rmsnorm_rows_bf16_checked(input, input_elements, gamma, gamma_elements,
        output, output_elements, work, work_elements, rows, width, epsilon,
        rmsnorm_forward_pytorch_bf16_storage);
}

int ck_rmsnorm_rows_weighted_single_round_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *gamma,
    size_t gamma_elements, uint16_t *output, size_t output_elements,
    float *work, size_t work_elements, size_t rows, size_t width, float epsilon)
{
    return rmsnorm_rows_bf16_checked(input, input_elements, gamma, gamma_elements,
        output, output_elements, work, work_elements, rows, width, epsilon,
        rmsnorm_forward_muse_weighted_pytorch_bf16_storage);
}

int ck_rmsnorm_rows_centered_single_round_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *gamma,
    size_t gamma_elements, uint16_t *output, size_t output_elements,
    float *work, size_t work_elements, size_t rows, size_t width, float epsilon)
{
    return rmsnorm_rows_bf16_checked(input, input_elements, gamma, gamma_elements,
        output, output_elements, work, work_elements, rows, width, epsilon,
        rmsnorm_forward_muse_centered_pytorch_bf16_storage);
}

int ck_adaptive_rmsnorm_rows_bf16_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *modulation, size_t modulation_elements,
    const uint16_t *register_weight, size_t register_weight_elements,
    uint16_t *output, size_t output_elements, uint16_t *gate, size_t gate_elements,
    float *work, size_t work_elements, size_t rows, size_t width,
    size_t register_rows, float epsilon)
{
    if (!rows || !width || width > SIZE_MAX / 3 || rows > SIZE_MAX / width ||
        register_rows > rows || !isfinite(epsilon) || epsilon <= 0.0f) {
        return -2;
    }
    const size_t count = rows * width;
    if (input_elements < count || output_elements < count || gate_elements < count ||
        work_elements < count || modulation_elements < 3 * width ||
        register_weight_elements < width) {
        return -2;
    }
    const void *buffers[] = {input, modulation, register_weight, output, gate, work};
    const size_t lengths[] = {count, 3 * width, width, count, count, count};
    const size_t sizes[] = {2, 2, 2, 2, 2, 4};
    for (size_t i = 0; i < 6; ++i) {
        if (!valid_span(buffers[i], lengths[i], sizes[i])) {
            return -1;
        }
    }
    for (size_t i = 3; i < 6; ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (overlap(buffers[i], lengths[i] * sizes[i], buffers[j], lengths[j] * sizes[j])) {
                return -1;
            }
        }
    }
    for (size_t c = 0; c < width; ++c) {
        if (!isfinite(bf16_to_float(register_weight[c])) ||
            !isfinite(bf16_to_float(modulation[c])) ||
            !isfinite(bf16_to_float(modulation[width + c])) ||
            !isfinite(bf16_to_float(modulation[2 * width + c]))) {
            return -3;
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        const size_t start = r * width;
        const int is_register = r < register_rows;
        double sum = 0.0;
        for (size_t c = 0; c < width; ++c) {
            const float value = bf16_to_float(input[start + c]);
            const float square = value * value;
            sum += square;
        }
        const float mean = (float)(sum / (double)width);
        if (!isfinite(mean + epsilon)) {
            return -3;
        }
        const float reciprocal = 1.0f / sqrtf(mean + epsilon);
        for (size_t c = 0; c < width; ++c) {
            const float normed = bf16_to_float(input[start + c]) * reciprocal;
            const float scale = bf16_to_float(is_register ? register_weight[c] : modulation[c]);
            const float shift = is_register ? 0.0f : bf16_to_float(modulation[width + c]);
            const float scaled = normed * (1.0f + scale);
            const float result = is_register ? scaled : scaled + shift;
            if (!isfinite(result) || !isfinite(bf16_to_float(float_to_bf16(result)))) {
                return -3;
            }
            work[start + c] = result;
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < width; ++c) {
            const size_t index = r * width + c;
            output[index] = float_to_bf16(work[index]);
            gate[index] = r < register_rows ? float_to_bf16(1.0f) : modulation[2 * width + c];
        }
    }
    return 0;
}
