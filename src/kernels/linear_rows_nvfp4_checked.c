#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include "packed_q8_activation_checked.h"

struct nvfp4_projection {
    const unsigned char *weights, *packed;
    float *staged;
    size_t width, channels, weight_stride, packed_stride;
};

static void nvfp4_projection_dot(size_t begin, size_t end, void *opaque)
{
    const struct nvfp4_projection *p = opaque;
    while (begin < end) {
        const size_t row = begin / p->channels;
        const size_t channel = begin % p->channels;
        const size_t count = end - begin < p->channels - channel ? end - begin : p->channels - channel;
        gemv_nvfp4_q8_0(p->staged + begin, p->weights + channel * p->weight_stride, NULL,
                         p->packed + row * p->packed_stride, (int)count, (int)p->width);
        begin += count;
    }
}

int linear_rows_nvfp4_q8_0_checked_f32(
    const float *input, size_t input_elements, const void *weight, size_t weight_bytes,
    float *output, size_t output_elements, size_t rows, size_t width, size_t channels,
    float *work, size_t work_elements)
{
    size_t in, out;
    if (!width || width % QK_NVFP4 || width > INT_MAX || channels > INT_MAX ||
        !ck_checked_span(rows, width, width, &in) ||
        !ck_checked_span(rows, channels, channels, &out) ||
        input_elements < in || output_elements < out) return -2;
    const size_t weight_stride = width / QK_NVFP4 * sizeof(block_nvfp4);
    const size_t packed_stride = width / QK8_0 * sizeof(block_q8_0);
    if (channels > SIZE_MAX / weight_stride || weight_bytes != channels * weight_stride ||
        rows > (SIZE_MAX - 3) / packed_stride) return -2;
    const size_t packed_elements = (rows * packed_stride + 3) / 4;
    if (packed_elements > work_elements || out > work_elements - packed_elements) return -2;
    const size_t needed = packed_elements + out;
    if (!weight || (uintptr_t)weight > UINTPTR_MAX - weight_bytes || !ck_checked_region(input, in) ||
        !ck_checked_region(output, out) || !ck_checked_region(work, needed) ||
        ck_checked_overlap(input, in, output, out) || ck_checked_overlap(work, needed, input, in) ||
        ck_checked_overlap(work, needed, output, out)) return -1;
    const uintptr_t src = (uintptr_t)weight, dst = (uintptr_t)output, tmp = (uintptr_t)work;
    if ((dst < src + weight_bytes && src < dst + out * sizeof(float)) ||
        (tmp < src + weight_bytes && src < tmp + needed * sizeof(float))) return -1;
    if (!ck_checked_finite(input, in)) return -3;
    unsigned char *packed = (unsigned char *)work;
    for (size_t row = 0; row < rows; ++row)
        if (ck_pack_q8_activation_rne(input + row * width, packed + row * packed_stride, width))
            return -3;
    struct nvfp4_projection task = {
        .weights = weight, .packed = packed, .staged = work + packed_elements, .width = width,
        .channels = channels, .weight_stride = weight_stride, .packed_stride = packed_stride,
    };
    ck_checked_parallel_for(out, 128, nvfp4_projection_dot, &task);
    if (!ck_checked_finite(task.staged, out)) return -3;
    memcpy(output, task.staged, out * sizeof(float));
    return 0;
}
