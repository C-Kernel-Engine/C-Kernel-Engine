#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"
#include "ckernel_engine.h"

static int valid_span(const void *ptr, size_t count, size_t element)
{
    return ptr && (uintptr_t)ptr % element == 0 &&
           count <= (UINTPTR_MAX - (uintptr_t)ptr) / element;
}

static int overlaps(const void *a, size_t abytes, const void *b, size_t bbytes)
{
    return (uintptr_t)a < (uintptr_t)b + bbytes &&
           (uintptr_t)b < (uintptr_t)a + abytes;
}

int ck_prepend_weight_row_bf16_checked(const uint16_t *input, const uint16_t *row,
                                       uint16_t *out, size_t input_elements,
                                       size_t row_elements, size_t output_elements)
{
    if (!row_elements || !input_elements || input_elements % row_elements ||
        input_elements > SIZE_MAX - row_elements ||
        output_elements != input_elements + row_elements ||
        !valid_span(input, input_elements, 2) || !valid_span(row, row_elements, 2) ||
        !valid_span(out, output_elements, 2) ||
        overlaps(out, output_elements * 2, input, input_elements * 2) ||
        overlaps(out, output_elements * 2, row, row_elements * 2))
        return -2;
    memcpy(out, row, row_elements * 2);
    memcpy(out + row_elements, input, input_elements * 2);
    return 0;
}

static int binary_bf16(const uint16_t *left, const uint16_t *right, size_t rhs_count,
                       uint16_t *out, uint16_t *stage, size_t n, int multiply)
{
    if (!n || !rhs_count || n % rhs_count ||
        !valid_span(left, n, 2) || !valid_span(right, rhs_count, 2) ||
        !valid_span(out, n, 2) || !valid_span(stage, n, 2))
        return -2;
    const size_t bytes = n * 2;
    if (overlaps(stage, bytes, left, bytes) || overlaps(stage, bytes, right, rhs_count * 2) ||
        overlaps(stage, bytes, out, bytes) || overlaps(out, bytes, left, bytes) ||
        overlaps(out, bytes, right, rhs_count * 2))
        return -2;

    size_t column = 0;
    for (size_t i = 0; i < n; ++i) {
        const float a = bf16_to_float(left[i]), b = bf16_to_float(right[column]);
        if (++column == rhs_count)
            column = 0;
        const uint16_t value = float_to_bf16(multiply ? a * b : a + b);
        if (!isfinite(a) || !isfinite(b) || !isfinite(bf16_to_float(value)))
            return -3;
        stage[i] = value;
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_add_bf16_checked(const uint16_t *left, const uint16_t *right,
                       uint16_t *out, uint16_t *stage, size_t elements)
{
    return binary_bf16(left, right, elements, out, stage, elements, 0);
}

int ck_mul_bf16_checked(const uint16_t *left, const uint16_t *right,
                       uint16_t *out, uint16_t *stage, size_t elements)
{
    return binary_bf16(left, right, elements, out, stage, elements, 1);
}

int ck_bias_rows_bf16_checked(const uint16_t *input, const uint16_t *bias,
                             uint16_t *out, uint16_t *stage, size_t elements,
                             size_t bias_elements)
{
    return binary_bf16(input, bias, bias_elements, out, stage, elements, 0);
}

int ck_scale_bf16_checked(const uint16_t *input, const uint16_t *weight,
                         uint16_t *out, uint16_t *stage, size_t elements, size_t gain_elements)
{
    if (gain_elements != 1)
        return -2;
    return binary_bf16(input, weight, 1, out, stage, elements, 1);
}

int ck_scale_rows_bf16_checked(const uint16_t *input, const uint16_t *weight,
                              uint16_t *out, uint16_t *stage, size_t elements, size_t gain_elements)
{
    return binary_bf16(input, weight, gain_elements, out, stage, elements, 1);
}

int ck_widen_bf16_checked(const uint16_t *input, float *out, size_t elements)
{
    if (!elements || !valid_span(input, elements, sizeof(*input)) ||
        !valid_span(out, elements, sizeof(*out)) ||
        overlaps(input, elements * sizeof(*input), out, elements * sizeof(*out)))
        return -2;
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(bf16_to_float(input[i])))
            return -3;
    for (size_t i = 0; i < elements; ++i)
        out[i] = bf16_to_float(input[i]);
    return 0;
}

int ck_relu2_bf16_checked(const uint16_t *input, uint16_t *out,
                          float *stage, size_t elements)
{
    if (!elements || !valid_span(input, elements, 2) ||
        !valid_span(out, elements, 2) || !valid_span(stage, elements, 4))
        return -2;
    const size_t bytes = elements * sizeof(*input);
    const size_t stage_bytes = elements * sizeof(*stage);
    if (overlaps(input, bytes, out, bytes) || overlaps(input, bytes, stage, stage_bytes) ||
        overlaps(out, bytes, stage, stage_bytes))
        return -2;
    for (size_t i = 0; i < elements; ++i) {
        const float x = bf16_to_float(input[i]);
        const float positive = x > 0.0f ? x : 0.0f;
        stage[i] = positive * positive;
        if (!isfinite(x) || !isfinite(bf16_to_float(float_to_bf16(stage[i]))))
            return -3;
    }
    for (size_t i = 0; i < elements; ++i)
        out[i] = float_to_bf16(stage[i]);
    return 0;
}

static int gated_bf16(const uint16_t *gate, const uint16_t *up, uint16_t *out,
                      float *stage, size_t n, void (*activate)(float *, size_t))
{
    if (!n || !valid_span(gate, n, 2) || !valid_span(up, n, 2) ||
        !valid_span(out, n, 2) || !valid_span(stage, n, 4))
        return -2;
    if (overlaps(stage, n * 4, gate, n * 2) || overlaps(stage, n * 4, up, n * 2) ||
        overlaps(stage, n * 4, out, n * 2) || overlaps(out, n * 2, gate, n * 2) ||
        overlaps(out, n * 2, up, n * 2))
        return -2;
    for (size_t i = 0; i < n; ++i) {
        stage[i] = bf16_to_float(gate[i]);
        if (!isfinite(stage[i]) || !isfinite(bf16_to_float(up[i])))
            return -3;
    }
    activate(stage, n);
    for (size_t i = 0; i < n; ++i) {
        stage[i] *= bf16_to_float(up[i]);
        if (!isfinite(bf16_to_float(float_to_bf16(stage[i]))))
            return -3;
    }
    for (size_t i = 0; i < n; ++i)
        out[i] = float_to_bf16(stage[i]);
    return 0;
}

int ck_geglu_tanh_bf16_checked(const uint16_t *gate, const uint16_t *up,
                             uint16_t *out, float *stage, size_t elements)
{
    return gated_bf16(gate, up, out, stage, elements, gelu_pytorch_tanh_bf16_storage);
}

static void silu_bf16_storage(float *values, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        const float x = values[i];
        values[i] = bf16_to_float(float_to_bf16(x / (1.0f + expf(-x))));
    }
}

int ck_swiglu_bf16_checked(const uint16_t *gate, const uint16_t *up,
                          uint16_t *out, float *stage, size_t elements)
{
    return gated_bf16(gate, up, out, stage, elements, silu_bf16_storage);
}

static void sigmoid_bf16_storage(float *values, size_t count)
{
    for (size_t i = 0; i < count; ++i)
        values[i] = bf16_to_float(float_to_bf16(1.0f / (1.0f + expf(-values[i]))));
}

int ck_sigmoid_mul_bf16_checked(const uint16_t *gate, const uint16_t *up,
                               uint16_t *out, float *stage, size_t elements)
{
    return gated_bf16(gate, up, out, stage, elements, sigmoid_bf16_storage);
}

static int rope_split_positions_bf16_checked(
    const uint16_t *input, const void *positions, const float *inv_freq,
    uint16_t *out, uint16_t *stage, size_t tokens, size_t heads, size_t dim,
    size_t elements, size_t frequencies, size_t axes, size_t position_elements,
    size_t axis1_pairs, size_t axis2_pairs, int fp32_positions)
{
    if (!tokens || !heads || !dim || dim % 2 || tokens > SIZE_MAX / heads ||
        tokens * heads > SIZE_MAX / dim || tokens > SIZE_MAX / axes ||
        position_elements != tokens * axes)
        return -2;
    const size_t count = tokens * heads * dim;
    const size_t half = dim / 2;
    if (elements != count || frequencies != half ||
        axis1_pairs > (half + 1) / 3 || axis2_pairs > half / 3)
        return -2;
    if (!valid_span(input, count, 2) || !valid_span(out, count, 2) ||
        !valid_span(stage, count, 2) || !valid_span(positions, position_elements, 4) ||
        !valid_span(inv_freq, half, 4))
        return -2;
    const size_t bytes = count * 2;
    const size_t position_bytes = position_elements * 4;
    if (overlaps(stage, bytes, out, bytes) || overlaps(stage, bytes, input, bytes) ||
        overlaps(stage, bytes, positions, position_bytes) || overlaps(stage, bytes, inv_freq, half * 4) ||
        overlaps(out, bytes, input, bytes) || overlaps(out, bytes, positions, position_bytes) ||
        overlaps(out, bytes, inv_freq, half * 4))
        return -2;
    for (size_t d = 0; d < half; ++d)
        if (!isfinite(inv_freq[d]) || inv_freq[d] < 0.0f)
            return -3;
    for (size_t t = 0; t < tokens; ++t) {
        float position[3];
        for (size_t axis = 0; axis < axes; ++axis) {
            const size_t index = t * axes + axis;
            position[axis] = fp32_positions ? ((const float *)positions)[index]
                                           : (float)((const int32_t *)positions)[index];
            if (!isfinite(position[axis]) || position[axis] < 0.0f)
                return -2;
        }
        for (size_t d = 0; d < half; ++d) {
            size_t axis = 0;
            if (axes == 3) {
                if (d % 3 == 1 && d / 3 < axis1_pairs)
                    axis = 1;
                else if (d % 3 == 2 && d / 3 < axis2_pairs)
                    axis = 2;
            }
            const float angle = position[axis] * inv_freq[d];
            if (!isfinite(angle))
                return -3;
            const float cosine = bf16_to_float(float_to_bf16(cosf(angle)));
            const float sine = bf16_to_float(float_to_bf16(sinf(angle)));
            for (size_t h = 0; h < heads; ++h) {
                const size_t i = (t * heads + h) * dim + d;
                const float x = bf16_to_float(input[i]), y = bf16_to_float(input[i + half]);
                if (!isfinite(x) || !isfinite(y))
                    return -3;
                const float xc = bf16_to_float(float_to_bf16(x * cosine));
                const float ys = bf16_to_float(float_to_bf16(y * sine));
                const float yc = bf16_to_float(float_to_bf16(y * cosine));
                const float xs = bf16_to_float(float_to_bf16(x * sine));
                stage[i] = float_to_bf16(xc - ys);
                stage[i + half] = float_to_bf16(yc + xs);
                if (!isfinite(bf16_to_float(stage[i])) || !isfinite(bf16_to_float(stage[i + half])))
                    return -3;
            }
        }
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_rope_split_positions_bf16_checked(
    const uint16_t *input, const int32_t *positions, const float *inv_freq,
    uint16_t *out, uint16_t *stage, size_t tokens, size_t heads, size_t dim,
    size_t elements, size_t frequencies)
{
    return rope_split_positions_bf16_checked(input, positions, inv_freq, out, stage,
        tokens, heads, dim, elements, frequencies, 1, tokens, 0, 0, 0);
}

int ck_rope_split_interleaved_3d_bf16_checked(
    const uint16_t *input, const int32_t *positions, const float *inv_freq,
    uint16_t *out, uint16_t *stage, size_t tokens, size_t heads, size_t dim,
    size_t elements, size_t frequencies, size_t position_elements,
    size_t axis1_pairs, size_t axis2_pairs)
{
    return rope_split_positions_bf16_checked(input, positions, inv_freq, out, stage,
        tokens, heads, dim, elements, frequencies, 3, position_elements, axis1_pairs, axis2_pairs, 0);
}

int ck_rope_split_interleaved_3d_fp32_pos_bf16_checked(
    const uint16_t *input, const float *positions, const float *inv_freq,
    uint16_t *out, uint16_t *stage, size_t tokens, size_t heads, size_t dim,
    size_t elements, size_t frequencies, size_t position_elements,
    size_t axis1_pairs, size_t axis2_pairs)
{
    return rope_split_positions_bf16_checked(input, positions, inv_freq, out, stage,
        tokens, heads, dim, elements, frequencies, 3, position_elements, axis1_pairs, axis2_pairs, 1);
}

int ck_rope_interleaved_partial_bf16_checked(const uint16_t *input, const int32_t *positions,
                                            const float *inv_freq, uint16_t *out, uint16_t *stage,
                                            size_t tokens, size_t heads, size_t dim,
                                            size_t elements, size_t frequencies)
{
    if (!tokens || !heads || !dim || !frequencies || frequencies > dim / 2 ||
        tokens > SIZE_MAX / heads || tokens * heads > SIZE_MAX / dim ||
        elements != tokens * heads * dim)
        return -2;
    if (!valid_span(input, elements, 2) || !valid_span(out, elements, 2) ||
        !valid_span(stage, elements, 2) || !valid_span(positions, tokens, 4) ||
        !valid_span(inv_freq, frequencies, 4))
        return -2;
    const size_t bytes = elements * 2;
    if (overlaps(out, bytes, stage, bytes))
        return -2;
    const void *operands[] = {input, positions, inv_freq};
    const size_t sizes[] = {bytes, tokens * 4, frequencies * 4};
    for (size_t i = 0; i < 3; ++i)
        if (overlaps(out, bytes, operands[i], sizes[i]) ||
            overlaps(stage, bytes, operands[i], sizes[i]))
            return -2;

    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(bf16_to_float(input[i])))
            return -3;
    memcpy(stage, input, bytes);
    for (size_t token = 0; token < tokens; ++token) {
        if (positions[token] < 0)
            return -2;
        for (size_t pair = 0; pair < frequencies; ++pair) {
            const float angle = (float)positions[token] * inv_freq[pair];
            if (!isfinite(angle) || inv_freq[pair] < 0.0f)
                return -3;
            const float cosine = cosf(angle), sine = sinf(angle);
            for (size_t head = 0; head < heads; ++head) {
                const size_t i = (token * heads + head) * dim + pair * 2;
                const float x = bf16_to_float(input[i]), y = bf16_to_float(input[i + 1]);
                const volatile float xc = x * cosine, ys = y * sine;
                const volatile float yc = y * cosine, xs = x * sine;
                const uint16_t even = float_to_bf16(xc - ys), odd = float_to_bf16(yc + xs);
                if (!isfinite(bf16_to_float(even)) || !isfinite(bf16_to_float(odd)))
                    return -3;
                stage[i] = even;
                stage[i + 1] = odd;
            }
        }
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_scale_scalar_f32_bf16_checked(const uint16_t *input, uint16_t *out,
                                    uint16_t *stage, size_t elements, float scale)
{
    if (!elements || !isfinite(scale) || !valid_span(input, elements, 2) ||
        !valid_span(out, elements, 2) || !valid_span(stage, elements, 2))
        return -2;
    const size_t bytes = elements * 2;
    if (overlaps(input, bytes, out, bytes) || overlaps(input, bytes, stage, bytes) ||
        overlaps(stage, bytes, out, bytes))
        return -2;
    for (size_t i = 0; i < elements; ++i) {
        const float value = bf16_to_float(input[i]);
        stage[i] = float_to_bf16(value * scale);
        if (!isfinite(value) || !isfinite(bf16_to_float(stage[i])))
            return -3;
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_argmax_values_bf16_checked(const uint16_t *values, int32_t *index,
                                  size_t elements, size_t index_elements)
{
    if (!elements || elements > INT32_MAX || index_elements != 1 || !valid_span(values, elements, 2) ||
        !valid_span(index, 1, 4) || overlaps(values, elements * 2, index, 4))
        return -2;
    size_t best = 0;
    float maximum = -INFINITY;
    for (size_t i = 0; i < elements; ++i) {
        const float value = bf16_to_float(values[i]);
        if (!isfinite(value))
            return -3;
        if (value > maximum) {
            maximum = value;
            best = i;
        }
    }
    *index = (int32_t)best;
    return 0;
}

int ck_narrow_f32_bf16_checked(const float *input, uint16_t *out, size_t elements)
{
    if (!elements || !valid_span(input, elements, 4) || !valid_span(out, elements, 2) ||
        overlaps(input, elements * 4, out, elements * 2))
        return -2;
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(bf16_to_float(float_to_bf16(input[i]))))
            return -3;
    for (size_t i = 0; i < elements; ++i)
        out[i] = float_to_bf16(input[i]);
    return 0;
}

/* Table-driven split-half RoPE. The tables share the rows of the input,
 * broadcast across heads, and contain only the unique half of each angle. */
int ck_rope_split_tables_bf16_checked(
    const uint16_t *input, const uint16_t *cosine, const uint16_t *sine,
    uint16_t *out, uint16_t *stage, size_t tokens, size_t heads, size_t dim,
    size_t rotary_dim, size_t elements, size_t table_elements)
{
    if (!tokens || !heads || !dim || !rotary_dim || rotary_dim > dim || rotary_dim % 2 ||
        tokens > SIZE_MAX / heads || tokens * heads > SIZE_MAX / dim)
        return -2;
    const size_t half = rotary_dim / 2;
    if (elements != tokens * heads * dim || table_elements != tokens * half ||
        !valid_span(input, elements, 2) || !valid_span(out, elements, 2) ||
        !valid_span(stage, elements, 2) || !valid_span(cosine, table_elements, 2) ||
        !valid_span(sine, table_elements, 2))
        return -2;
    const size_t bytes = elements * 2;
    const void *operands[] = {input, cosine, sine};
    const size_t lengths[] = {bytes, table_elements * 2, table_elements * 2};
    if (overlaps(stage, bytes, out, bytes))
        return -2;
    for (size_t i = 0; i < 3; ++i) {
        if (overlaps(stage, bytes, operands[i], lengths[i]) ||
            overlaps(out, bytes, operands[i], lengths[i]))
            return -2;
    }
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t base = (t * heads + h) * dim;
            for (size_t d = 0; d < half; ++d) {
                const size_t i = base + d, table = t * half + d;
                const float x = bf16_to_float(input[i]), y = bf16_to_float(input[i + half]);
                const float c = bf16_to_float(cosine[table]), s = bf16_to_float(sine[table]);
                const float xc = bf16_to_float(float_to_bf16(x * c));
                const float ys = bf16_to_float(float_to_bf16(y * s));
                const float yc = bf16_to_float(float_to_bf16(y * c));
                const float xs = bf16_to_float(float_to_bf16(x * s));
                stage[i] = float_to_bf16(xc - ys);
                stage[i + half] = float_to_bf16(yc + xs);
                if (!isfinite(bf16_to_float(stage[i])) || !isfinite(bf16_to_float(stage[i + half])))
                    return -3;
            }
            for (size_t d = rotary_dim; d < dim; ++d) {
                const uint16_t value = input[base + d];
                if (!isfinite(bf16_to_float(value)))
                    return -3;
                stage[base + d] = value;
            }
        }
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_slice_bf16_checked(const uint16_t *input, uint16_t *out,
                          size_t input_elements, size_t offset, size_t elements)
{
    if (!elements || offset > input_elements || elements > input_elements - offset ||
        !valid_span(input, input_elements, sizeof(*input)) ||
        !valid_span(out, elements, sizeof(*out)) ||
        overlaps(input, input_elements * sizeof(*input), out, elements * sizeof(*out)))
        return -2;
    memcpy(out, input + offset, elements * sizeof(*out));
    return 0;
}

/* Validate all row IDs and mutable spans before staging either transform. */
static int indexed_transform_valid(const uint16_t *input, const int32_t *indices,
    const uint16_t *scale, const uint16_t *other, size_t other_count,
    uint16_t *out, uint16_t *stage, size_t rows, size_t width, size_t banks,
    size_t elements, size_t bank_elements)
{
    if (!rows || !width || !banks || rows > SIZE_MAX / width || banks > SIZE_MAX / width ||
        elements != rows * width || bank_elements != banks * width ||
        !valid_span(input, elements, 2) || !valid_span(indices, rows, 4) ||
        !valid_span(scale, bank_elements, 2) || !valid_span(other, other_count, 2) ||
        !valid_span(out, elements, 2) || !valid_span(stage, elements, 2))
        return 0;

    const size_t bytes = elements * sizeof(*out);
    const void *inputs[] = {input, indices, scale, other};
    const size_t sizes[] = {bytes, rows * sizeof(*indices),
                            bank_elements * sizeof(*scale), other_count * sizeof(*other)};
    if (overlaps(stage, bytes, out, bytes))
        return 0;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        if (overlaps(stage, bytes, inputs[i], sizes[i]) || overlaps(out, bytes, inputs[i], sizes[i]))
            return 0;
    }
    for (size_t r = 0; r < rows; ++r) {
        if (indices[r] < 0 || (size_t)indices[r] >= banks)
            return 0;
    }
    return 1;
}

/* Apply one learned scale and shift per row ID with BF16 stage boundaries. */
int ck_indexed_affine_bf16_checked(
    const uint16_t *input, const int32_t *indices, const uint16_t *scale,
    const uint16_t *shift, uint16_t *out, uint16_t *stage,
    size_t rows, size_t width, size_t banks, size_t elements, size_t bank_elements)
{
    if (!indexed_transform_valid(input, indices, scale, shift, bank_elements, out, stage,
                                 rows, width, banks, elements, bank_elements))
        return -2;
    const size_t bytes = elements * sizeof(*out);
    for (size_t r = 0; r < rows; ++r) {
        const size_t bank = (size_t)indices[r] * width;
        for (size_t c = 0; c < width; ++c) {
            const float gain = bf16_to_float(float_to_bf16(1.0f + bf16_to_float(scale[bank + c])));
            const float value = bf16_to_float(input[r * width + c]);
            const float product = bf16_to_float(float_to_bf16(value * gain));
            const uint16_t result = float_to_bf16(product + bf16_to_float(shift[bank + c]));
            if (!isfinite(product) || !isfinite(bf16_to_float(result)))
                return -3;
            stage[r * width + c] = result;
        }
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_indexed_residual_bf16_checked(
    const uint16_t *input, const int32_t *indices, const uint16_t *scale,
    const uint16_t *update, uint16_t *out, uint16_t *stage,
    size_t rows, size_t width, size_t banks, size_t elements, size_t bank_elements)
{
    if (!indexed_transform_valid(input, indices, scale, update, elements, out, stage,
                                 rows, width, banks, elements, bank_elements))
        return -2;
    const size_t bytes = elements * sizeof(*out);
    for (size_t r = 0; r < rows; ++r) {
        const size_t bank = (size_t)indices[r] * width;
        for (size_t c = 0; c < width; ++c) {
            const size_t i = r * width + c;
            const float product = bf16_to_float(float_to_bf16(
                bf16_to_float(update[i]) * bf16_to_float(scale[bank + c])));
            const uint16_t result = float_to_bf16(bf16_to_float(input[i]) + product);
            if (!isfinite(product) || !isfinite(bf16_to_float(result)))
                return -3;
            stage[i] = result;
        }
    }
    memcpy(out, stage, bytes);
    return 0;
}

int ck_silu_bf16_checked(const uint16_t *input, uint16_t *out,
                         uint16_t *stage, size_t elements)
{
    if (!elements || !valid_span(input, elements, 2) ||
        !valid_span(out, elements, 2) || !valid_span(stage, elements, 2))
        return -2;
    const size_t bytes = elements * sizeof(*input);
    if (overlaps(input, bytes, out, bytes) || overlaps(input, bytes, stage, bytes) ||
        overlaps(out, bytes, stage, bytes))
        return -2;
    for (size_t i = 0; i < elements; ++i) {
        const float x = bf16_to_float(input[i]);
        if (!isfinite(x))
            return -3;
        stage[i] = float_to_bf16(x / (1.0f + expf(-x)));
    }
    memcpy(out, stage, bytes);
    return 0;
}

/* Greedy block verification. packet[0] counts the valid candidate IDs that
 * follow. A zero count bootstraps a sequence from the first target row.
 * Window indices start after the accepted candidates and target bonus. */
int ck_speculative_prefix_bf16_checked(
    const uint16_t *logits, const int32_t *packet, int32_t *accepted,
    int32_t *bonus, int32_t *indices, size_t rows, size_t vocab,
    size_t logit_elements, size_t packet_elements, size_t index_elements, size_t scalar_elements)
{
    if (scalar_elements != 1 || rows < 2 || rows > INT32_MAX / 2 || !vocab || vocab > INT32_MAX ||
        rows > SIZE_MAX / vocab || logit_elements != rows * vocab ||
        packet_elements != rows || index_elements != rows - 1 ||
        !valid_span(logits, logit_elements, 2) || !valid_span(packet, rows, 4) ||
        !valid_span(accepted, 1, 4) || !valid_span(bonus, 1, 4) ||
        !valid_span(indices, index_elements, 4))
        return -2;
    const void *outputs[] = {accepted, bonus, indices};
    const size_t sizes[] = {4, 4, index_elements * 4};
    for (size_t i = 0; i < 3; ++i) {
        if (overlaps(outputs[i], sizes[i], logits, logit_elements * 2) ||
            overlaps(outputs[i], sizes[i], packet, rows * 4))
            return -2;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(outputs[i], sizes[i], outputs[j], sizes[j]))
                return -2;
    }
    if (packet[0] < 0 || (size_t)packet[0] >= rows)
        return -2;
    int32_t matched = 0, token = -1;
    for (int32_t i = 0; i <= packet[0]; ++i) {
        if (i && (packet[i] < 0 || (size_t)packet[i] >= vocab))
            return -2;
        int32_t best;
        int status = ck_argmax_values_bf16_checked(logits + (size_t)i * vocab, &best, vocab, 1);
        if (status) return status;
        if (i == matched) {
            token = best;
            if (i < packet[0] && best == packet[i + 1])
                ++matched;
        }
    }
    *accepted = matched;
    *bonus = token;
    for (size_t i = 0; i < index_elements; ++i)
        indices[i] = matched + 1 + (int32_t)i;
    return 0;
}
