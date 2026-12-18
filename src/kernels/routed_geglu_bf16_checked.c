#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"
#include "checked_softmax_fp32.h"

int ck_linear_rows_bf16_tree64_checked(const uint16_t *, size_t, const uint16_t *, size_t,
                                uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t);
int ck_linear_rows_bf16_checked(const uint16_t *, size_t, const uint16_t *, size_t,
                                uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t);
int ck_linear_rows_bf16_blas_checked(const uint16_t *, size_t, const uint16_t *, size_t,
                                     uint16_t *, size_t, uint16_t *, size_t, double *, size_t,
                                     size_t, size_t, size_t);
int ck_linear_rows_bf16_cblas_checked(const uint16_t *, size_t, const uint16_t *, size_t,
                                      uint16_t *, size_t, float *, size_t, size_t, size_t, size_t);
int ck_linear_rows_bf16_packed_checked(
    const uint16_t *, size_t, const uint16_t *, size_t, uint16_t *, size_t, uint16_t *,
    size_t, size_t, size_t, size_t, size_t);
int ck_geglu_tanh_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, float *, size_t);
int ck_swiglu_bf16_checked(const uint16_t *, const uint16_t *, uint16_t *, float *, size_t);

typedef struct {
    double *blas;
    size_t blas_elements;
    uint16_t *stage;
    size_t stage_elements;
    int projection_mode;
    size_t single_row_pairs, multi_row_pairs;
} projection_workspace;

static int project(const uint16_t *input, const uint16_t *weight, uint16_t *out,
                   size_t rows, size_t in_width, size_t out_width, projection_workspace work)
{
    if (work.projection_mode == 4)
        return ck_linear_rows_bf16_tree64_checked(
            input, rows * in_width, weight, in_width * out_width, out,
            rows * out_width, work.stage, work.stage_elements, rows, in_width, out_width);
    if (work.projection_mode == 3) {
        const size_t pairs = rows == 1 ? work.single_row_pairs : work.multi_row_pairs;
        return ck_linear_rows_bf16_packed_checked(
            input, rows * in_width, weight, in_width * out_width, out,
            rows * out_width, work.stage, work.stage_elements, rows, in_width, out_width, pairs);
    }
    if (work.projection_mode == 2)
        return ck_linear_rows_bf16_cblas_checked(
            input, rows * in_width, weight, in_width * out_width, out,
            rows * out_width, (float *)work.blas, work.blas_elements, rows, in_width, out_width);
    if (work.projection_mode == 1)
        return ck_linear_rows_bf16_blas_checked(
            input, rows * in_width, weight, in_width * out_width, out,
            rows * out_width, work.stage, work.stage_elements, work.blas,
            work.blas_elements, rows, in_width, out_width);
    return ck_linear_rows_bf16_checked(
        input, rows * in_width, weight, in_width * out_width, out,
        rows * out_width, work.stage, work.stage_elements, rows, in_width, out_width);
}

static int span(const void *ptr, size_t bytes, size_t alignment)
{
    return ptr && (uintptr_t)ptr % alignment == 0 && bytes <= UINTPTR_MAX - (uintptr_t)ptr;
}

static int overlaps(const void *a, size_t a_bytes, const void *b, size_t b_bytes)
{
    return (uintptr_t)a < (uintptr_t)b + b_bytes && (uintptr_t)b < (uintptr_t)a + a_bytes;
}

typedef struct {
    int projection_mode;
    float gate_cap, up_cap;
    int staged_swiglu;
    size_t single_row_pairs, multi_row_pairs;
} expert_arithmetic;

static int softcapped_swiglu(const uint16_t *gate, const uint16_t *up,
                            uint16_t *output, size_t inner, expert_arithmetic math)
{
    const float gate_scale = 1.0f / math.gate_cap, up_scale = 1.0f / math.up_cap;
    for (size_t i = 0; i < inner; ++i) {
        const float g = bf16_to_float(gate[i]), u = bf16_to_float(up[i]);
        const float bounded_gate = tanhf(g * gate_scale) * math.gate_cap;
        const float bounded_up = tanhf(u * up_scale) * math.up_cap;
        const float sigmoid = 1.0f / (1.0f + expf(-g));
        const uint16_t value = float_to_bf16((bounded_gate * sigmoid) * bounded_up);
        if (!isfinite(bf16_to_float(value))) return -3;
        output[i] = value;
    }
    return 0;
}

static int routed_experts_bf16_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, expert_arithmetic math,
    size_t hidden_elements, size_t selected_elements, size_t route_elements,
    size_t gate_elements, size_t down_elements)
{
    // Each sized domain fits a signed 32-bit BLAS extent. Cap products before
    // multiplying so all subsequent byte calculations also fit size_t.
    if (!rows || !width || !inner || !experts || !top_k || top_k > experts ||
        rows > INT_MAX || width > INT_MAX || inner > INT_MAX / 2 || experts > INT32_MAX ||
        width > SIZE_MAX / 64 || inner > SIZE_MAX / 64 || rows > SIZE_MAX / (64 * (width + inner)) ||
        experts > SIZE_MAX / (64 * width) / inner || top_k > SIZE_MAX / (64 * rows) / width)
        return -2;
    const int softcapped = math.gate_cap > 0.0f;
    const int staged_swiglu = math.staged_swiglu;
    const int projection_mode = math.projection_mode;
    const size_t rh = rows * width, ri = rows * inner;
    const size_t rk = rows * top_k, routed = rk * width;
    const size_t hi = width * inner;
    const size_t blas_elements = softcapped || staged_swiglu ? 0 : rh + 2 * ri + (projection_mode == 2 ? 0 : 2 * hi);
    const size_t blas_bytes = blas_elements * (projection_mode == 2 ? sizeof(float) : sizeof(double));
    const size_t float_elements = softcapped ? rh : inner;
    const size_t work_bytes = blas_bytes + 4 * float_elements + 2 * (4 * rh + 5 * ri + routed);
    if (workspace_bytes < work_bytes ||
        hidden_elements != rh || selected_elements != rk || route_elements != routed ||
        gate_elements != experts * 2 * hi || down_elements != experts * hi)
        return -2;
    const void *inputs[] = {input, ids, scores, gate_up, down};
    const size_t sizes[] = {rh * 2, rk * 4, rk * 4, experts * hi * 4, experts * hi * 2};
    const size_t aligns[] = {2, 4, 4, 2, 2};
    if (!span(out, rh * 2, 2) || !span(routes, routed * 2, 2) ||
        !span(workspace, work_bytes, _Alignof(double)) ||
        overlaps(out, rh * 2, routes, routed * 2) ||
        overlaps(out, rh * 2, workspace, work_bytes) ||
        overlaps(routes, routed * 2, workspace, work_bytes))
        return -2;
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i)
        if (!span(inputs[i], sizes[i], aligns[i]) ||
            overlaps(inputs[i], sizes[i], out, rh * 2) ||
            overlaps(inputs[i], sizes[i], routes, routed * 2) ||
            overlaps(inputs[i], sizes[i], workspace, work_bytes))
            return -2;

    for (size_t row = 0; row < rows; ++row) {
        for (size_t k = 0; k < top_k; ++k) {
            const size_t index = row * top_k + k;
            if (ids[index] < 0 || (size_t)ids[index] >= experts || !isfinite(scores[index]))
                return -3;
            for (size_t previous = 0; previous < k; ++previous)
                if (ids[index] == ids[row * top_k + previous])
                    return -3;
        }
    }

    double *blas = workspace;
    float *float_work = (float *)((uint8_t *)workspace + blas_bytes);
    uint16_t *gathered = (uint16_t *)(float_work + float_elements);
    uint16_t *gate = gathered + rh;
    uint16_t *active = gate + 2 * ri;
    uint16_t *projected = active + ri;
    uint16_t *stage = projected + rh;
    uint16_t *accum = stage + rh + 2 * ri;
    uint16_t *route_stage = accum + rh;
    if (softcapped) memset(float_work, 0, rh * sizeof(*float_work));
    else if (!staged_swiglu) memset(accum, 0, rh * sizeof(*accum));
    const projection_workspace projection = {
        blas, blas_elements, stage, rh + 2 * ri, projection_mode, math.single_row_pairs, math.multi_row_pairs
    };

    // Match expert-major index_add order. The route slot is used only to
    // associate the input row and scaled probability with this expert.
    for (size_t expert = 0; expert < experts; ++expert) {
        size_t count = 0;
        for (size_t index = 0; index < rk; ++index)
            if ((size_t)ids[index] == expert) {
                memcpy(gathered + count * width, input + (index / top_k) * width, width * 2);
                ++count;
            }
        if (!count)
            continue;
        int status = project(gathered, gate_up + expert * 2 * hi, gate, count, width, 2 * inner, projection);
        if (status)
            return status;
        for (size_t row = 0; row < count; ++row) {
            const uint16_t *gate_row = gate + row * 2 * inner;
            uint16_t *active_row = active + row * inner;
            if (softcapped)
                status = softcapped_swiglu(gate_row, gate_row + inner, active_row, inner, math);
            else if (staged_swiglu)
                status = ck_swiglu_bf16_checked(gate_row, gate_row + inner, active_row, float_work, inner);
            else
                status = ck_geglu_tanh_bf16_checked(gate_row, gate_row + inner, active_row, float_work, inner);
            if (status)
                return status;
        }
        status = project(active, down + expert * hi, projected, count, inner, width, projection);
        if (status)
            return status;
        size_t row = 0;
        for (size_t index = 0; index < rk; ++index) {
            if ((size_t)ids[index] != expert)
                continue;
            uint16_t *destination = accum + (index / top_k) * width;
            const uint16_t *unweighted = projected + row * width;
            memcpy(route_stage + index * width, unweighted, width * 2);
            if (staged_swiglu) {
                ++row;
                continue;
            }
            if (softcapped) {
                float *sum = float_work + (index / top_k) * width;
                for (size_t col = 0; col < width; ++col) {
                    volatile float scaled = bf16_to_float(unweighted[col]) * scores[index];
                    sum[col] += scaled;
                }
                ++row;
                continue;
            }
            for (size_t col = 0; col < width; ++col) {
                const uint16_t scaled = float_to_bf16(bf16_to_float(unweighted[col]) * scores[index]);
                const uint16_t sum = float_to_bf16(bf16_to_float(destination[col]) + bf16_to_float(scaled));
                if (!isfinite(bf16_to_float(sum)))
                    return -3;
                destination[col] = sum;
            }
            ++row;
        }
    }
    if (staged_swiglu) {
        for (size_t row = 0; row < rows; ++row)
            for (size_t col = 0; col < width; ++col) {
                float sum = 0.0f;
                for (size_t slot = 0; slot < top_k; ++slot) {
                    const size_t index = row * top_k + slot;
                    volatile float scaled = bf16_to_float(route_stage[index * width + col]) * scores[index];
                    sum += scaled;
                }
                accum[row * width + col] = float_to_bf16(sum);
                if (!isfinite(bf16_to_float(accum[row * width + col])))
                    return -3;
            }
    } else if (softcapped)
        for (size_t i = 0; i < rh; ++i) {
            accum[i] = float_to_bf16(float_work[i]);
            if (!isfinite(bf16_to_float(accum[i]))) return -3;
        }
    memcpy(out, accum, rh * 2);
    memcpy(routes, route_stage, routed * 2);
    return 0;
}


int ck_routed_geglu_bf16_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, int use_blas,
    size_t hidden_elements, size_t selected_elements, size_t route_elements,
    size_t gate_elements, size_t down_elements)
{
    if (use_blas != 0 && use_blas != 1)
        return -2;
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, (expert_arithmetic){.projection_mode = use_blas},
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

int ck_routed_geglu_bf16_cblas_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k,
    size_t hidden_elements, size_t selected_elements, size_t route_elements,
    size_t gate_elements, size_t down_elements)
{
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, (expert_arithmetic){.projection_mode = 2},
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

int ck_routed_softcapped_experts_checked_bf16(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, float gate_cap, float up_cap,
    size_t hidden_elements, size_t selected_elements, size_t route_elements,
    size_t gate_elements, size_t down_elements)
{
    if (!isfinite(gate_cap) || gate_cap <= 0 || !isfinite(1.0f / gate_cap) ||
        !isfinite(up_cap) || up_cap <= 0 || !isfinite(1.0f / up_cap)) return -2;
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, (expert_arithmetic){.gate_cap = gate_cap, .up_cap = up_cap},
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

int ck_routed_swiglu_fp32_route_sum_bf16_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, size_t hidden_elements,
    size_t selected_elements, size_t route_elements, size_t gate_elements,
    size_t down_elements)
{
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, (expert_arithmetic){.staged_swiglu = 1},
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

int ck_routed_swiglu_tree64_fp32_route_sum_bf16_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, size_t hidden_elements,
    size_t selected_elements, size_t route_elements, size_t gate_elements,
    size_t down_elements)
{
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, (expert_arithmetic){.staged_swiglu = 1, .projection_mode = 4},
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

/* Packed expert banks use the same layout as the dense packed projection.
 * The circuit declares the reduction partition for each actual expert batch. */
int ck_routed_swiglu_packed_bf16_checked(
    const uint16_t *input, const int32_t *ids, const float *scores,
    const uint16_t *gate_up, const uint16_t *down, uint16_t *out, uint16_t *routes,
    void *workspace, size_t workspace_bytes, size_t rows, size_t width,
    size_t inner, size_t experts, size_t top_k, size_t hidden_elements,
    size_t selected_elements, size_t route_elements, size_t gate_elements, size_t down_elements,
    size_t single_row_pairs, size_t multi_row_pairs)
{
    const size_t pairs = (width < inner ? width : inner) / 2;
    if (width % 16 || inner % 8 || !single_row_pairs || single_row_pairs > pairs ||
        !multi_row_pairs || multi_row_pairs > pairs)
        return -2;
    const expert_arithmetic math = {
        .projection_mode = 3, .staged_swiglu = 1,
        .single_row_pairs = single_row_pairs, .multi_row_pairs = multi_row_pairs
    };
    return routed_experts_bf16_checked(input, ids, scores, gate_up, down, out, routes,
        workspace, workspace_bytes, rows, width, inner, experts, top_k, math,
        hidden_elements, selected_elements, route_elements, gate_elements, down_elements);
}

/* Partition the unsorted top-k by descending probability. FP32 route sums
 * depend on the order of the selected slots, even with an identical set. */
static void swap_slot(int32_t *a, int32_t *b)
{
    int32_t tmp = *a;
    *a = *b;
    *b = tmp;
}

static void partition_routes(const float *prob, int32_t *ids, float *scores,
                             size_t count, size_t k)
{
    int32_t slots[64];
    for (size_t i = 0; i < count; ++i) slots[i] = (int32_t)i;
    size_t begin = 0, end = count;
    while (end - begin > 3) {
        size_t a = begin+1, b = begin+(end-begin)/2, c = end-1;
        float x = prob[slots[a]], y = prob[slots[b]], z = prob[slots[c]];
        size_t median = x > y ? (y > z ? b : x > z ? c : a)
                              : (x > z ? a : y > z ? c : b);
        swap_slot(&slots[begin], &slots[median]);
        float pivot = prob[slots[begin]];
        size_t left = begin+1, right = end;
        for (;;) {
            while (left < end && prob[slots[left]] > pivot) ++left;
            do { --right; } while (right > begin && prob[slots[right]] < pivot);
            if (left >= right) break;
            swap_slot(&slots[left++], &slots[right]);
        }
        if (left >= end) break;
        if (left < k) begin = left;
        else end = left;
    }
    for (size_t i = begin+1; i < end; ++i)
        for (size_t j = i; j > begin && prob[slots[j]] > prob[slots[j-1]]; --j)
            swap_slot(&slots[j], &slots[j-1]);
    for (size_t i = 0; i < k; ++i) {
        ids[i] = slots[i];
        scores[i] = prob[slots[i]];
    }
}

static int full_softmax_topk(
    const float *logits, int32_t *ids, float *scores, float *work,
    size_t rows, size_t experts, size_t top_k, size_t logits_elements,
    size_t route_elements, int lanes8)
{
    if (!rows || !experts || !top_k || top_k > experts || experts > INT32_MAX || (lanes8 && experts > 64) ||
        rows > SIZE_MAX / sizeof(float) / experts ||
        logits_elements != rows * experts || route_elements != rows * top_k)
        return -2;
    const void *ptr[] = {logits, ids, scores, work};
    const size_t bytes[] = {logits_elements * 4, route_elements * 4, route_elements * 4, experts * 4};
    for (size_t i = 0; i < 4; ++i) {
        if (!span(ptr[i], bytes[i], 4)) return -2;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(ptr[i], bytes[i], ptr[j], bytes[j])) return -2;
    }
    for (size_t i = 0; i < logits_elements; ++i)
        if (!isfinite(logits[i])) return -3;
    for (size_t row = 0; row < rows; ++row) {
        const float *x = logits + row * experts;
        float largest = x[0];
        for (size_t i = 1; i < experts; ++i)
            if (x[i] > largest) largest = x[i];
        double total = 0;
        float sums[8] = {0};
        for (size_t i = 0; i < experts; ++i) {
            work[i] = lanes8 ? ck_softmax_exp_fp32(x[i] - largest) : expf(x[i] - largest);
            if (lanes8) sums[i % 8] += work[i];
            else total += work[i];
        }
        if (lanes8) {
            for (size_t stride = 4; stride; stride /= 2)
                for (size_t i = 0; i < stride; ++i) sums[i] += sums[i+stride];
            const float inv = 1.0f / sums[0];
            for (size_t i = 0; i < experts; ++i) work[i] *= inv;
        } else {
            for (size_t i = 0; i < experts; ++i) work[i] = (float)(work[i] / total);
        }
        if (lanes8) {
            partition_routes(work, ids+row*top_k, scores+row*top_k, experts, top_k);
            continue;
        }
        for (size_t slot = 0; slot < top_k; ++slot) {
            size_t best = 0;
            for (size_t i = 1; i < experts; ++i)
                if (work[i] > work[best]) best = i;
            ids[row * top_k + slot] = (int32_t)best;
            scores[row * top_k + slot] = work[best];
            work[best] = -1.0f;
        }
    }
    return 0;
}

int ck_full_softmax_topk_unrenormalized_f32_checked(
    const float *logits, int32_t *ids, float *scores, float *work,
    size_t rows, size_t experts, size_t top_k, size_t logits_elements,
    size_t route_elements)
{
    return full_softmax_topk(logits, ids, scores, work, rows, experts, top_k,
                             logits_elements, route_elements, 0);
}

int ck_full_softmax_topk_unrenormalized_lanes8_f32_checked(
    const float *logits, int32_t *ids, float *scores, float *work,
    size_t rows, size_t experts, size_t top_k, size_t logits_elements,
    size_t route_elements)
{
    return full_softmax_topk(logits, ids, scores, work, rows, experts, top_k,
                             logits_elements, route_elements, 1);
}
