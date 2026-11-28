/* Bounded bidirectional FP32 LSTM scan over token-major rows.
 * Reuses the PyTorch-IFGO single-step kernel; all state and scratch are caller owned.
 */
#include "ckernel_audio.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static int checked_product(size_t left, size_t right, size_t *result)
{
    if (right != 0u && left > SIZE_MAX / right) {
        return 0;
    }
    *result = left * right;
    return 1;
}

static int checked_span(size_t rows, size_t stride, size_t width,
                        size_t *result)
{
    size_t prefix;
    if (rows == 0u || !checked_product(rows - 1u, stride, &prefix) ||
        prefix > SIZE_MAX - width) {
        return 0;
    }
    *result = prefix + width;
    return 1;
}

struct lstm_span {
    uintptr_t start;
    uintptr_t end;
};

static int float_span(const float *pointer, size_t count, struct lstm_span *span)
{
    size_t bytes;
    const uintptr_t start = (uintptr_t)pointer;
    if (!start || start % _Alignof(float) || !checked_product(count, sizeof(float), &bytes) ||
        start > UINTPTR_MAX - bytes)
        return 0;
    *span = (struct lstm_span){start, start + bytes};
    return 1;
}

static int spans_overlap(struct lstm_span a, struct lstm_span b)
{
    return a.start < b.end && b.start < a.end;
}

int audio_lstm_step_out_of_place_f32(
    const float *input, const float *hidden_in, const float *cell_in,
    const float *weight_ih, const float *weight_hh, const float *bias_ih, const float *bias_hh,
    float *hidden_out, float *cell_out, float *workspace, size_t workspace_bytes,
    int input_size, int hidden_size)
{
    if (input_size <= 0 || hidden_size <= 0 || hidden_size > INT_MAX / 4)
        return -2;
    const size_t width = (size_t)hidden_size;
    size_t gate_count, workspace_count, required, input_weights, hidden_weights;
    if (!checked_product(width, 4, &gate_count) ||
        !checked_product(width, 6, &workspace_count) ||
        !checked_product(workspace_count, sizeof(float), &required) ||
        !checked_product(gate_count, (size_t)input_size, &input_weights) ||
        !checked_product(gate_count, width, &hidden_weights) || workspace_bytes < required)
        return -2;
    const float *input_buffers[] = {
        input, hidden_in, cell_in, weight_ih, weight_hh, bias_ih, bias_hh,
    };
    const size_t counts[] = {
        (size_t)input_size, width, width, input_weights, hidden_weights, gate_count, gate_count,
    };
    struct lstm_span writable[3];
    if (!float_span(hidden_out, width, &writable[0]) ||
        !float_span(cell_out, width, &writable[1]) ||
        !float_span(workspace, workspace_count, &writable[2]))
        return -1;
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < i; ++j)
            if (spans_overlap(writable[i], writable[j]))
                return -1;
    for (size_t i = 0; i < sizeof(counts) / sizeof(counts[0]); ++i) {
        struct lstm_span source;
        if (!float_span(input_buffers[i], counts[i], &source))
            return -1;
        for (size_t j = 0; j < 3; ++j)
            if (spans_overlap(source, writable[j]))
                return -1;
    }
    for (int i = 0; i < input_size; ++i)
        if (!isfinite(input[i]))
            return -1;
    for (size_t i = 0; i < width; ++i)
        if (!isfinite(hidden_in[i]) || !isfinite(cell_in[i]))
            return -1;

    const size_t state_bytes = width * sizeof(float);
    float *hidden = workspace;
    float *cell = hidden + width;
    float *gates = cell + width;
    memcpy(hidden, hidden_in, state_bytes);
    memcpy(cell, cell_in, state_bytes);
    const int result = audio_lstm_step_f32(
        input, weight_ih, weight_hh, bias_ih, bias_hh, hidden, cell, hidden,
        gates, gate_count * sizeof(float), input_size, hidden_size);
    if (result)
        return result;
    for (size_t i = 0; i < width; ++i)
        if (!isfinite(hidden[i]) || !isfinite(cell[i]))
            return -1;
    memcpy(hidden_out, hidden, state_bytes);
    memcpy(cell_out, cell, state_bytes);
    return 0;
}

int audio_lstm_bidirectional_scan_f32(
    const float *input, size_t input_elements,
    const float *weight_ih, size_t weight_ih_elements,
    const float *weight_hh, size_t weight_hh_elements,
    const float *bias_ih, size_t bias_ih_elements,
    const float *bias_hh, size_t bias_hh_elements,
    float *output, size_t output_elements,
    float *hidden_state, size_t hidden_state_elements,
    float *cell_state, size_t cell_state_elements,
    float *gates_scratch, size_t gates_scratch_bytes,
    int tokens, int input_size, int hidden_size,
    size_t input_stride, size_t output_stride)
{
    if (input == NULL || weight_ih == NULL || weight_hh == NULL ||
        bias_ih == NULL || bias_hh == NULL || output == NULL ||
        hidden_state == NULL || cell_state == NULL || gates_scratch == NULL) {
        return -1;
    }
    if (tokens <= 0 || input_size <= 0 || hidden_size <= 0 ||
        hidden_size > INT_MAX / 4) {
        return -2;
    }

    const size_t token_count = (size_t)tokens;
    const size_t input_width = (size_t)input_size;
    const size_t hidden_width = (size_t)hidden_size;
    const size_t output_width = hidden_width * 2u;
    size_t input_required, output_required, gates_count;
    size_t ih_per_direction, hh_per_direction, bias_required;
    size_t ih_required, hh_required, gates_bytes, state_bytes;
    if (input_stride < input_width || output_stride < output_width ||
        !checked_span(token_count, input_stride, input_width, &input_required) ||
        !checked_span(token_count, output_stride, output_width, &output_required) ||
        !checked_product(hidden_width, 4u, &gates_count) ||
        !checked_product(gates_count, input_width, &ih_per_direction) ||
        !checked_product(gates_count, hidden_width, &hh_per_direction) ||
        !checked_product(ih_per_direction, 2u, &ih_required) ||
        !checked_product(hh_per_direction, 2u, &hh_required) ||
        !checked_product(gates_count, 2u, &bias_required) ||
        !checked_product(gates_count, sizeof(float), &gates_bytes) ||
        !checked_product(output_width, sizeof(float), &state_bytes)) {
        return -2;
    }
    if (input_elements < input_required || output_elements < output_required ||
        weight_ih_elements < ih_required || weight_hh_elements < hh_required ||
        bias_ih_elements < bias_required || bias_hh_elements < bias_required ||
        hidden_state_elements < output_width ||
        cell_state_elements < output_width ||
        gates_scratch_bytes < gates_bytes) {
        return -3;
    }

    /* Every invocation starts from zero state, as a batch-one PyTorch LSTM
     * called without initial (h, c) does. Padding outside valid rows is not touched.
     */
    memset(hidden_state, 0, state_bytes);
    memset(cell_state, 0, state_bytes);
    for (size_t index = 0u; index < token_count; ++index) {
        const int status = audio_lstm_step_f32(
            input + index * input_stride,
            weight_ih, weight_hh, bias_ih, bias_hh,
            hidden_state, cell_state,
            output + index * output_stride,
            gates_scratch, gates_scratch_bytes, input_size, hidden_size);
        if (status != 0) {
            return status;
        }
    }
    for (size_t reverse_index = 0u; reverse_index < token_count;
         ++reverse_index) {
        const size_t index = token_count - 1u - reverse_index;
        const int status = audio_lstm_step_f32(
            input + index * input_stride,
            weight_ih + ih_per_direction,
            weight_hh + hh_per_direction,
            bias_ih + gates_count,
            bias_hh + gates_count,
            hidden_state + hidden_width,
            cell_state + hidden_width,
            output + index * output_stride + hidden_width,
            gates_scratch, gates_scratch_bytes, input_size, hidden_size);
        if (status != 0) {
            return status;
        }
    }
    return 0;
}
