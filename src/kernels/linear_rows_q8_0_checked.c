#include "checked_float_buffer.h"
#include "checked_parallel.h"
#include "packed_q8_dot_ordered.h"
#include "packed_q8_activation_checked.h"

#include <stdatomic.h>
#include <string.h>

struct q8_projection {
    const unsigned char *weights, *packed;
    unsigned char *staged;
    const float *input;
    int preflight;
    size_t width, channels, row_bytes;
    atomic_int failed;
};

static void q8_projection_dot(size_t begin, size_t end, void *opaque)
{
    struct q8_projection *task = opaque;
    while (begin < end) {
        const size_t row = begin / task->channels;
        const size_t channel = begin % task->channels;
        const size_t remaining = task->channels - channel;
        const size_t count = end - begin < remaining ? end - begin : remaining;
        const unsigned char *activation = task->packed ? task->packed + row * task->row_bytes : NULL;
        const unsigned char *weight = task->weights + channel * task->row_bytes;
        unsigned char *output = task->staged + begin * sizeof(float);
        for (size_t c = 0; c < count; ++c) {
            const unsigned char *w = weight + c * task->row_bytes;
            const float dot = activation ? ck_q8_activation_dot(w, activation, task->width)
                                         : ck_packed_q8_dot_ordered(task->input + row * task->width, w, task->width);
            if (!isfinite(dot)) {
                atomic_store_explicit(&task->failed, 1, memory_order_relaxed);
                return;
            }
            if (!task->preflight) memcpy(output + c * sizeof(dot), &dot, sizeof(dot));
        }
        begin += count;
    }
}

#ifdef CK_Q8_X86_SIMD
enum { Q8_TOKEN_TILE = 4 };

static inline __attribute__((target("avx2,fma,f16c"))) __m256
q8_accumulate_token_block(const unsigned char *input, __m256i codes, __m256i magnitude,
                          float weight_scale, __m256 sum)
{
    const __m256i values = _mm256_loadu_si256((const __m256i *)(input + 2));
    const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(values, codes));
    const __m256 dot = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    const __m256 scale = _mm256_set1_ps(weight_scale * _cvtsh_ss(ck_q8_x86_scale_bits(input)));
    return _mm256_fmadd_ps(scale, dot, sum);
}

/* Keep four independent accumulators in registers and follow the existing
 * block order for each one. Each weight block is loaded and decoded once. */
static __attribute__((target("avx2,fma,f16c"))) int
q8_projection_token_tile(const struct q8_projection *task, size_t row, size_t channel)
{
    const unsigned char *weight = task->weights + channel * task->row_bytes;
    const unsigned char *input0 = task->packed + row * task->row_bytes;
    const unsigned char *input1 = input0 + task->row_bytes;
    const unsigned char *input2 = input1 + task->row_bytes;
    const unsigned char *input3 = input2 + task->row_bytes;
    __m256 sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps(), sum3 = _mm256_setzero_ps();
    for (size_t block = 0; block < task->row_bytes; block += sizeof(block_q8_0)) {
        const __m256i codes = _mm256_loadu_si256((const __m256i *)(weight + block + 2));
        const __m256i magnitude = _mm256_abs_epi8(codes);
        const float scale = _cvtsh_ss(ck_q8_x86_scale_bits(weight + block));
        sum0 = q8_accumulate_token_block(input0 + block, codes, magnitude, scale, sum0);
        sum1 = q8_accumulate_token_block(input1 + block, codes, magnitude, scale, sum1);
        sum2 = q8_accumulate_token_block(input2 + block, codes, magnitude, scale, sum2);
        sum3 = q8_accumulate_token_block(input3 + block, codes, magnitude, scale, sum3);
    }
    const float dots[Q8_TOKEN_TILE] = {
        ck_q8_activation_reduce(sum0), ck_q8_activation_reduce(sum1),
        ck_q8_activation_reduce(sum2), ck_q8_activation_reduce(sum3),
    };
    for (size_t token = 0; token < Q8_TOKEN_TILE; ++token) {
        if (!isfinite(dots[token])) return -3;
        memcpy(task->staged + ((row + token) * task->channels + channel) * sizeof(float),
               &dots[token], sizeof(float));
    }
    return 0;
}

static void q8_projection_tiles(size_t begin, size_t end, void *opaque)
{
    struct q8_projection *task = opaque;
    while (begin < end) {
        const size_t row = begin / task->channels * Q8_TOKEN_TILE;
        const size_t channel = begin % task->channels;
        const size_t remaining = task->channels - channel;
        const size_t count = end - begin < remaining ? end - begin : remaining;
        for (size_t c = 0; c < count; ++c) {
            if (q8_projection_token_tile(task, row, channel + c)) {
                atomic_store_explicit(&task->failed, 1, memory_order_relaxed);
                return;
            }
        }
        begin += count;
    }
}
#endif

static int linear_rows_q8_0_checked(const float *input, size_t input_elements,
                                    const void *weight, size_t weight_bytes,
                                    float *output, size_t output_elements,
                                    size_t rows, size_t width, size_t channels,
                                    unsigned char *activation, size_t activation_bytes)
{
    size_t in, out;
    if (!width || width % QK8_0 || width / QK8_0 > SIZE_MAX / sizeof(block_q8_0) ||
        !ck_checked_span(rows, width, width, &in) ||
        !ck_checked_span(rows, channels, channels, &out) ||
        input_elements < in || output_elements < out) return -2;
    const size_t row_bytes = width / QK8_0 * sizeof(block_q8_0);
    if (channels > SIZE_MAX / row_bytes || weight_bytes != channels * row_bytes) return -2;
    if (!weight || (uintptr_t)weight > UINTPTR_MAX - weight_bytes ||
        !ck_checked_region(input, in) || !ck_checked_region(output, out) ||
        ck_checked_overlap(input, in, output, out)) return -1;
    const uintptr_t a = (uintptr_t)output, b = (uintptr_t)weight;
    if (a < b + weight_bytes && b < a + out * sizeof(float)) return -1;
    size_t scratch_bytes = row_bytes;
    int stage = 0;
    if (activation) {
        if (rows <= (SIZE_MAX - out * sizeof(float)) / row_bytes) {
            const size_t staged_bytes = rows * row_bytes + out * sizeof(float);
            if (activation_bytes >= staged_bytes) {
                scratch_bytes = staged_bytes;
                stage = 1;
            }
        }
        const uintptr_t scratch = (uintptr_t)activation, src = (uintptr_t)input;
        if (activation_bytes < scratch_bytes || scratch > UINTPTR_MAX - scratch_bytes) return -2;
        if ((scratch < src + in * sizeof(float) && src < scratch + scratch_bytes) ||
            (scratch < a + out * sizeof(float) && a < scratch + scratch_bytes) ||
            (scratch < b + weight_bytes && b < scratch + scratch_bytes)) return -1;
    }
    if (!ck_checked_finite(input, in)) return -3;

    const unsigned char *packed = weight;
    if (stage) {
        unsigned char *staged = activation + rows * row_bytes;
        for (size_t r = 0; r < rows; ++r) {
            if (ck_pack_q8_activation_rne(input + r * width, activation + r * row_bytes, width))
                return -3;
        }
        struct q8_projection task = {
            .weights = packed, .packed = activation, .staged = staged,
            .width = width, .channels = channels, .row_bytes = row_bytes,
        };
        atomic_init(&task.failed, 0);
#ifdef CK_Q8_X86_SIMD
        /* Complete tiles keep the small and uneven calls on their existing path. */
        if (rows >= Q8_TOKEN_TILE && rows % Q8_TOKEN_TILE == 0 && out >= 8192 && ck_q8_activation_has_f16c()) {
            const size_t tiles = rows / Q8_TOKEN_TILE;
            ck_checked_parallel_for(tiles * channels, 64, q8_projection_tiles, &task);
        } else
#endif
        if (out >= 8192) ck_checked_parallel_for(out, 128, q8_projection_dot, &task);
        else q8_projection_dot(0, out, &task);
        if (atomic_load_explicit(&task.failed, memory_order_relaxed)) return -3;
        memcpy(output, staged, out * sizeof(float));
        return 0;
    }
    /* Parallelize wide single-token projections, including shared experts.
     * Publish the private row only after all channels have passed. */
    if (!activation && rows == 1 && width >= 256 && out >= 1024 && out <= 4096) {
        float staged[4096];
        struct q8_projection task = {
            .weights = packed, .input = input, .staged = (unsigned char *)staged,
            .width = width, .channels = channels, .row_bytes = row_bytes,
        };
        atomic_init(&task.failed, 0);
        ck_checked_parallel_for(out, 64, q8_projection_dot, &task);
        if (atomic_load_explicit(&task.failed, memory_order_relaxed)) return -3;
        memcpy(output, staged, out * sizeof(float));
        return 0;
    }
    /* Partition outputs, never the reduction. Without scratch the complete
     * validation pass must succeed before any worker publishes a result. */
    if (!activation && out >= 8192) {
        struct q8_projection task = {
            .weights = packed, .input = input, .staged = (unsigned char *)output,
            .width = width, .channels = channels, .row_bytes = row_bytes, .preflight = 1,
        };
        atomic_init(&task.failed, 0);
        ck_checked_parallel_for(out, 128, q8_projection_dot, &task);
        if (atomic_load_explicit(&task.failed, memory_order_relaxed)) return -3;
        task.preflight = 0;
        ck_checked_parallel_for(out, 128, q8_projection_dot, &task);
        return atomic_load_explicit(&task.failed, memory_order_relaxed) ? -3 : 0;
    }
    /* Preflight all rows before publishing output. Scratch may change on error. */
    for (int publish = 0; publish < 2; ++publish) {
        for (size_t r = 0; r < rows; ++r) {
            const float *x = input + r * width;
            if (activation && ck_pack_q8_activation_rne(x, activation, width)) return -3;
            for (size_t c = 0; c < channels; ++c) {
                const unsigned char *w = packed + c * row_bytes;
                const float dot = activation ? ck_q8_activation_dot(w, activation, width)
                                             : ck_packed_q8_dot_ordered(x, w, width);
                if (!isfinite(dot)) return -3;
                if (publish) output[r * channels + c] = dot;
            }
        }
    }
    return 0;
}

int linear_rows_q8_0_checked_f32(const float *input, size_t input_elements,
                                 const void *weight, size_t weight_bytes,
                                 float *output, size_t output_elements,
                                 size_t rows, size_t width, size_t channels)
{
    return linear_rows_q8_0_checked(input, input_elements, weight, weight_bytes, output,
                                    output_elements, rows, width, channels, NULL, 0);
}

int linear_rows_q8_0_checked_q8_activation(const float *input, size_t input_elements,
                                          const void *weight, size_t weight_bytes,
                                          float *output, size_t output_elements,
                                          size_t rows, size_t width, size_t channels,
                                          unsigned char *activation, size_t activation_bytes)
{
    if (!activation) return -1;
    return linear_rows_q8_0_checked(input, input_elements, weight, weight_bytes, output,
                                    output_elements, rows, width, channels, activation, activation_bytes);
}
