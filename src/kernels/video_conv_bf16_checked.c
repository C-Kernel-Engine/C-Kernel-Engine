#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"
#include "checked_parallel.h"
#include <stdatomic.h>

static int region_valid(const uint16_t *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(*ptr);
}

static int overlap(const uint16_t *a, size_t a_count, const uint16_t *b, size_t b_count)
{
    return (uintptr_t)a < (uintptr_t)b + b_count * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + a_count * sizeof(*a);
}

static int all_finite(const uint16_t *ptr, size_t elements)
{
    for (size_t i = 0; i < elements; ++i)
        if (!isfinite(bf16_to_float(ptr[i])))
            return 0;
    return 1;
}

static int extent_product(const size_t dims[], size_t n, size_t *count)
{
    *count = 1;
    for (size_t i = 0; i < n; ++i) {
        if (!dims[i] || dims[i] > 65536 || *count > SIZE_MAX / dims[i])
            return 0;
        *count *= dims[i];
    }
    return 1;
}

/* Move each patch's X and Y offsets into the channel axis, in that order. */
int ck_video_space_to_depth_bf16_checked(
    const uint16_t *input, size_t input_elements, uint16_t *output, size_t output_elements,
    size_t channels, size_t frames, size_t height, size_t width, size_t patch)
{
    size_t elements;
    const size_t dims[] = {channels, frames, height, width};
    if (!extent_product(dims, 4, &elements) || !patch || height % patch || width % patch ||
        input_elements < elements || output_elements < elements ||
        !region_valid(input, elements) || !region_valid(output, elements) ||
        overlap(input, elements, output, elements))
        return -2;
    if (!all_finite(input, elements))
        return -3;

    size_t index = 0;
    for (size_t c = 0; c < channels; ++c)
        for (size_t x = 0; x < patch; ++x)
            for (size_t y = 0; y < patch; ++y)
                for (size_t t = 0; t < frames; ++t)
                    for (size_t h = y; h < height; h += patch)
                        for (size_t w = x; w < width; w += patch)
                            output[index++] = input[((c * frames + t) * height + h) * width + w];
    return 0;
}

struct video_conv_job {
    const uint16_t *input, *weight, *bias;
    uint16_t *staged;
    size_t channels, frames, height, width, kernel_t, kernel_h, kernel_w;
    size_t out_height, out_width, stride, pad_h, pad_w;
    atomic_int failed;
};

/*
 * Tile independent output positions, keeping each FP64 accumulation in
 * channel, time, row, column order. Fixed-stride interior lanes let the
 * compiler vectorize the BF16 expansion without gather instructions.
 */
#if defined(__x86_64__) && defined(__GNUC__) && defined(__ELF__)
__attribute__((target_clones("avx512f", "avx2", "default")))
#endif
static void video_conv_planes(size_t begin, size_t end, void *opaque)
{
    struct video_conv_job *job = opaque;
    const size_t channels = job->channels, frames = job->frames;
    const size_t height = job->height, width = job->width;
    const size_t kernel_t = job->kernel_t, kernel_h = job->kernel_h, kernel_w = job->kernel_w;
    const size_t out_height = job->out_height, out_width = job->out_width;
    const size_t stride = job->stride, pad_h = job->pad_h, pad_w = job->pad_w;
    enum { TILE = 16 };
    for (size_t oc = begin; oc < end; ++oc) {
        const uint16_t *filter = job->weight + oc * channels * kernel_t * kernel_h * kernel_w;
        const double offset = bf16_to_float(job->bias[oc]);
        for (size_t t = 0; t < frames; ++t) {
            const size_t first_tap_t = kernel_t - 1 > t ? kernel_t - 1 - t : 0;
            for (size_t h = 0; h < out_height; ++h) {
                const size_t y = h * stride;
                const size_t first_tap_h = pad_h > y ? pad_h - y : 0;
                const size_t limit_h = height + pad_h > y ? height + pad_h - y : 0;
                const size_t end_tap_h = limit_h < kernel_h ? limit_h : kernel_h;
                for (size_t w = 0; w < out_width; w += TILE) {
                    const size_t count = out_width - w < TILE ? out_width - w : TILE;
                    const size_t x = w * stride;
                    const int interior = count == TILE && x >= pad_w &&
                        x - pad_w + (TILE - 1) * stride + kernel_w <= width;
                    double sums[TILE] = {0.0};
                    for (size_t ic = 0; ic < channels; ++ic)
                        for (size_t kt = first_tap_t; kt < kernel_t; ++kt)
                            for (size_t kh = first_tap_h; kh < end_tap_h; ++kh) {
                                const size_t row_index = ((ic * frames + (t + kt + 1 - kernel_t)) * height +
                                                          y + kh - pad_h) * width;
                                const uint16_t *row = job->input + row_index;
                                const uint16_t *taps = filter + ((ic * kernel_t + kt) * kernel_h + kh) * kernel_w;
                                for (size_t kw = 0; kw < kernel_w; ++kw) {
                                    const double wt = bf16_to_float(taps[kw]);
                                    if (interior && stride == 1) {
                                        const uint16_t *pixels = row + (x + kw - pad_w);
                                        for (size_t lane = 0; lane < TILE; ++lane)
                                            sums[lane] += wt * (double)bf16_to_float(pixels[lane]);
                                    } else if (interior && stride == 2) {
                                        const uint16_t *pixels = row + (x + kw - pad_w);
                                        for (size_t lane = 0; lane < TILE; ++lane)
                                            sums[lane] += wt * (double)bf16_to_float(pixels[lane * 2]);
                                    } else {
                                        for (size_t lane = 0; lane < count; ++lane) {
                                            const size_t pos = x + kw + lane * stride;
                                            if (pos >= pad_w && pos - pad_w < width)
                                                sums[lane] += wt * (double)bf16_to_float(row[pos - pad_w]);
                                        }
                                    }
                                }
                            }
                    const size_t position = ((oc * frames + t) * out_height + h) * out_width + w;
                    for (size_t lane = 0; lane < count; ++lane) {
                        const uint16_t value = float_to_bf16((float)(sums[lane] + offset));
                        if (!isfinite(bf16_to_float(value))) {
                            atomic_store_explicit(&job->failed, 1, memory_order_relaxed);
                            return;
                        }
                        job->staged[position + lane] = value;
                    }
                }
            }
        }
    }
}

static int video_conv_run(struct video_conv_job *job, uint16_t *output,
                          size_t output_count, size_t weight_count, size_t out_channels)
{
    if (output_count >= 1024 && weight_count >= 32768)
        ck_checked_parallel_for(out_channels, 1, video_conv_planes, job);
    else
        video_conv_planes(0, out_channels, job);
    if (atomic_load_explicit(&job->failed, memory_order_relaxed))
        return -3;
    memcpy(output, job->staged, output_count * sizeof(*output));
    return 0;
}

/* CTHW causal convolution with zero past and same spatial extent. */
int ck_video_causal_conv3d_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements, uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements, size_t channels, size_t out_channels,
    size_t frames, size_t height, size_t width, size_t kernel_t, size_t kernel_h, size_t kernel_w)
{
    size_t source_count, weight_count, output_count;
    const size_t source_dims[] = {channels, frames, height, width};
    const size_t weight_dims[] = {out_channels, channels, kernel_t, kernel_h, kernel_w};
    const size_t output_dims[] = {out_channels, frames, height, width};
    if (!extent_product(source_dims, 4, &source_count) || !extent_product(weight_dims, 5, &weight_count) ||
        !extent_product(output_dims, 4, &output_count) || !(kernel_h & 1) || !(kernel_w & 1) ||
        input_elements < source_count || weight_elements < weight_count || bias_elements < out_channels ||
        output_elements < output_count || staged_elements < output_count)
        return -2;

    const uint16_t *p[] = {input, weight, bias, output, staged};
    const size_t count[] = {source_count, weight_count, out_channels, output_count, output_count};
    for (size_t i = 0; i < 5; ++i) {
        if (!region_valid(p[i], count[i]))
            return -2;
        if (i >= 3)
            for (size_t j = 0; j < i; ++j)
                if (overlap(p[i], count[i], p[j], count[j]))
                    return -2;
    }
    for (size_t i = 0; i < 3; ++i)
        if (!all_finite(p[i], count[i]))
            return -3;

    struct video_conv_job job = {input, weight, bias, staged, channels, frames, height, width,
                                 kernel_t, kernel_h, kernel_w, height, width, 1, kernel_h / 2, kernel_w / 2, 0};
    return video_conv_run(&job, output, output_count, weight_count, out_channels);
}

/* Channel-first L2 normalization with separate BF16 stores around scaling. */
int ck_channel_l2_scale_bf16_checked(const uint16_t *input, const uint16_t *gamma,
                                     uint16_t *output, uint16_t *staged,
                                     size_t channels, size_t positions, size_t elements)
{
    if (!channels || channels > 65536 || !positions || positions > SIZE_MAX / channels)
        return -2;
    const size_t count = channels * positions;
    if (elements < count || !region_valid(input, count) || !region_valid(gamma, channels) ||
        !region_valid(output, count) || !region_valid(staged, count) ||
        overlap(output, count, input, count) || overlap(output, count, gamma, channels) ||
        overlap(staged, count, input, count) || overlap(staged, count, gamma, channels) ||
        overlap(staged, count, output, count))
        return -2;
    if (!all_finite(input, count) || !all_finite(gamma, channels))
        return -3;

    const float scale = sqrtf((float)channels);
    for (size_t p = 0; p < positions; ++p) {
        double sum = 0.0;
        for (size_t c = 0; c < channels; ++c) {
            const double x = bf16_to_float(input[c * positions + p]);
            sum += x * x;
        }
        const float norm = fmaxf(sqrtf((float)sum), 1e-12f);
        if (!isfinite(norm))
            return -3;
        for (size_t c = 0; c < channels; ++c) {
            const size_t i = c * positions + p;
            const uint16_t unit = float_to_bf16(bf16_to_float(input[i]) / norm);
            const uint16_t scaled = float_to_bf16(bf16_to_float(unit) * scale);
            staged[i] = float_to_bf16(bf16_to_float(scaled) * bf16_to_float(gamma[c]));
            if (!isfinite(bf16_to_float(staged[i])))
                return -3;
        }
    }
    memcpy(output, staged, count * sizeof(*output));
    return 0;
}

/* Apply the same strided spatial convolution independently to each CTHW frame. */
int ck_video_spatial_conv2d_bf16_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements, uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements, size_t channels, size_t out_channels,
    size_t frames, size_t height, size_t width, size_t kernel_h, size_t kernel_w,
    size_t out_height, size_t out_width, size_t stride, size_t pad_bottom, size_t pad_right)
{
    size_t source_count, weight_count, output_count;
    const size_t source_dims[] = {channels, frames, height, width};
    const size_t weight_dims[] = {out_channels, channels, kernel_h, kernel_w};
    const size_t output_dims[] = {out_channels, frames, out_height, out_width};
    if (!extent_product(source_dims, 4, &source_count) ||
        !extent_product(weight_dims, 4, &weight_count) ||
        !extent_product(output_dims, 4, &output_count) ||
        !stride || stride > 65536 || pad_bottom > 65536 || pad_right > 65536 ||
        height + pad_bottom < kernel_h || width + pad_right < kernel_w ||
        out_height != 1 + (height + pad_bottom - kernel_h) / stride ||
        out_width != 1 + (width + pad_right - kernel_w) / stride ||
        input_elements < source_count || weight_elements < weight_count || bias_elements < out_channels ||
        output_elements < output_count || staged_elements < output_count)
        return -2;

    const uint16_t *p[] = {input, weight, bias, output, staged};
    const size_t count[] = {source_count, weight_count, out_channels, output_count, output_count};
    for (size_t i = 0; i < 5; ++i) {
        if (!region_valid(p[i], count[i]))
            return -2;
        if (i >= 3)
            for (size_t j = 0; j < i; ++j)
                if (overlap(p[i], count[i], p[j], count[j]))
                    return -2;
    }
    for (size_t i = 0; i < 3; ++i)
        if (!all_finite(p[i], count[i]))
            return -3;

    struct video_conv_job job = {input, weight, bias, staged, channels, frames, height, width,
                                 1, kernel_h, kernel_w, out_height, out_width, stride, 0, 0, 0};
    return video_conv_run(&job, output, output_count, weight_count, out_channels);
}

/* Average contiguous groups of channels and block offsets after packing CTHW. */
int ck_video_block_mean_bf16_checked(
    const uint16_t *input, uint16_t *output, uint16_t *staged,
    size_t input_elements, size_t output_elements, size_t channels, size_t out_channels,
    size_t frames, size_t height, size_t width, size_t out_frames, size_t out_height,
    size_t out_width, size_t temporal_factor, size_t spatial_factor)
{
    size_t source_count, output_count, factor;
    const size_t source_dims[] = {channels, frames, height, width};
    const size_t output_dims[] = {out_channels, out_frames, out_height, out_width};
    const size_t factors[] = {temporal_factor, spatial_factor, spatial_factor, channels};
    if (!extent_product(source_dims, 4, &source_count) ||
        !extent_product(output_dims, 4, &output_count) ||
        !extent_product(factors, 4, &factor) || factor % out_channels ||
        height % spatial_factor || width % spatial_factor ||
        out_height != height / spatial_factor || out_width != width / spatial_factor ||
        out_frames != 1 + (frames - 1) / temporal_factor ||
        input_elements < source_count || output_elements < output_count ||
        !region_valid(input, source_count) || !region_valid(output, output_count) ||
        !region_valid(staged, output_count) || overlap(input, source_count, output, output_count) ||
        overlap(input, source_count, staged, output_count) || overlap(output, output_count, staged, output_count))
        return -2;
    if (!all_finite(input, source_count))
        return -3;

    const size_t area = spatial_factor * spatial_factor;
    const size_t block = temporal_factor * area;
    const size_t group = factor / out_channels;
    const size_t pad = out_frames * temporal_factor - frames;
    size_t out = 0;
    for (size_t oc = 0; oc < out_channels; ++oc)
        for (size_t t = 0; t < out_frames; ++t)
            for (size_t h = 0; h < out_height; ++h)
                for (size_t w = 0; w < out_width; ++w) {
                    double sum = 0.0;
                    for (size_t k = oc * group; k < (oc + 1) * group; ++k) {
                        const size_t padded_time = t * temporal_factor + (k % block) / area;
                        if (padded_time < pad)
                            continue;
                        const size_t in_h = h * spatial_factor + (k % area) / spatial_factor;
                        const size_t in_w = w * spatial_factor + k % spatial_factor;
                        const size_t in_t = padded_time - pad;
                        const size_t index = (((k / block) * frames + in_t) * height + in_h) * width + in_w;
                        sum += bf16_to_float(input[index]);
                    }
                    staged[out++] = float_to_bf16((float)(sum / (double)group));
                }
    memcpy(output, staged, output_count * sizeof(*output));
    return 0;
}

/* Keep the first input frame and sample the filtered stream at the stride. */
int ck_video_temporal_stride_bf16_checked(
    const uint16_t *first, const uint16_t *filtered, uint16_t *output,
    size_t input_elements, size_t output_elements, size_t channels, size_t frames,
    size_t height, size_t width, size_t out_frames, size_t stride)
{
    size_t source_count, output_count;
    const size_t source_dims[] = {channels, frames, height, width};
    const size_t output_dims[] = {channels, out_frames, height, width};
    if (!extent_product(source_dims, 4, &source_count) ||
        !extent_product(output_dims, 4, &output_count) ||
        !stride || out_frames != 1 + (frames - 1) / stride ||
        input_elements < source_count || output_elements < output_count ||
        !region_valid(first, source_count) || !region_valid(filtered, source_count) ||
        !region_valid(output, output_count) || overlap(output, output_count, first, source_count) ||
        overlap(output, output_count, filtered, source_count))
        return -2;

    const size_t area = height * width;
    for (size_t c = 0; c < channels; ++c) {
        if (!all_finite(first + c * frames * area, area))
            return -3;
        for (size_t t = 1; t < out_frames; ++t)
            if (!all_finite(filtered + (c * frames + t * stride) * area, area))
                return -3;
    }
    for (size_t c = 0; c < channels; ++c) {
        memcpy(output + c * out_frames * area, first + c * frames * area, area * sizeof(*output));
        for (size_t t = 1; t < out_frames; ++t)
            memcpy(output + (c * out_frames + t) * area,
                   filtered + (c * frames + t * stride) * area, area * sizeof(*output));
    }
    return 0;
}

/* Each frame is an independent one-head spatial attention sequence. */
int ck_video_spatial_attention_bf16_checked(
    const uint16_t *qkv, uint16_t *output, uint16_t *staged, float *scores,
    size_t input_elements, size_t output_elements, size_t positions,
    size_t channels, size_t frames, size_t height, size_t width, size_t qkv_channels)
{
    size_t count, area;
    const size_t dims[] = {channels, frames, height, width};
    const size_t spatial_dims[] = {height, width};
    if (!extent_product(dims, 4, &count) || !extent_product(spatial_dims, 2, &area) ||
        count > SIZE_MAX / 3 || area > SIZE_MAX / 2 || positions != area || qkv_channels != 3 * channels ||
        input_elements < count * 3 || output_elements < count ||
        (uintptr_t)scores % _Alignof(float) ||
        !region_valid((const uint16_t *)scores, area * 2))
        return -2;
    const uint16_t *buffers[] = {qkv, output, staged, (const uint16_t *)scores};
    const size_t sizes[] = {count * 3, count, count, area * 2};
    for (size_t i = 0; i < 4; ++i) {
        if (!region_valid(buffers[i], sizes[i]))
            return -2;
        for (size_t j = 0; j < i; ++j)
            if (overlap(buffers[i], sizes[i], buffers[j], sizes[j]))
                return -2;
    }
    if (!all_finite(qkv, count * 3))
        return -3;

    const float scale = 1.0f / sqrtf((float)channels);
    for (size_t t = 0; t < frames; ++t) {
        for (size_t q = 0; q < area; ++q) {
            float max_score = -INFINITY;
            for (size_t k = 0; k < area; ++k) {
                double dot = 0.0;
                for (size_t c = 0; c < channels; ++c) {
                    const size_t base = (c * frames + t) * area;
                    dot += (double)bf16_to_float(qkv[base + q]) * bf16_to_float(qkv[count + base + k]);
                }
                scores[k] = (float)dot * scale;
                if (!isfinite(scores[k]))
                    return -3;
                max_score = fmaxf(max_score, scores[k]);
            }
            double total = 0.0;
            for (size_t k = 0; k < area; ++k) {
                scores[k] = expf(scores[k] - max_score);
                total += scores[k];
            }
            for (size_t c = 0; c < channels; ++c) {
                const size_t base = (c * frames + t) * area;
                double sum = 0.0;
                for (size_t k = 0; k < area; ++k)
                    sum += (double)scores[k] * bf16_to_float(qkv[2 * count + base + k]);
                const uint16_t value = float_to_bf16((float)(sum / total));
                if (!isfinite(bf16_to_float(value)))
                    return -3;
                staged[base + q] = value;
            }
        }
    }
    memcpy(output, staged, count * sizeof(*output));
    return 0;
}

/* Pack normalized mean frames into row-major spatial patches, with channel innermost. */
int ck_video_mean_patch_rows_bf16_checked(
    const uint16_t *moments, const uint16_t *mean, const uint16_t *inv_std,
    uint16_t *output, uint16_t *staged, size_t input_elements, size_t output_elements,
    size_t channels, size_t moment_channels, size_t frames, size_t height, size_t width,
    size_t selected_frames, size_t patch, size_t rows, size_t row_width)
{
    size_t source_count, output_count, expected_rows, expected_width;
    if (!patch || patch > 65536 || !channels || channels > 32768 ||
        moment_channels != 2 * channels || !selected_frames || selected_frames > frames)
        return -2;
    const size_t input_dims[] = {moment_channels, frames, height, width};
    const size_t output_dims[] = {rows, row_width};
    if (!extent_product(input_dims, 4, &source_count) || !extent_product(output_dims, 2, &output_count) ||
        input_elements < source_count || output_elements < output_count)
        return -2;
    const size_t hp = 1 + (height - 1) / patch, wp = 1 + (width - 1) / patch;
    const size_t row_dims[] = {selected_frames, hp, wp};
    const size_t column_dims[] = {patch, patch, channels};
    if (!extent_product(row_dims, 3, &expected_rows) || !extent_product(column_dims, 3, &expected_width) ||
        rows != expected_rows || row_width != expected_width)
        return -2;

    const uint16_t *p[] = {moments, mean, inv_std, output, staged};
    const size_t sizes[] = {source_count, channels, channels, output_count, output_count};
    for (size_t i = 0; i < 5; ++i) {
        if (!region_valid(p[i], sizes[i]))
            return -2;
        if (i >= 3)
            for (size_t j = 0; j < i; ++j)
                if (overlap(p[i], sizes[i], p[j], sizes[j]))
                    return -2;
    }
    for (size_t c = 0; c < channels; ++c)
        if (!isfinite(bf16_to_float(mean[c])) || !isfinite(bf16_to_float(inv_std[c])) ||
            bf16_to_float(inv_std[c]) <= 0.0f)
            return -3;

    size_t offset = 0;
    for (size_t t = 0; t < selected_frames; ++t)
        for (size_t ph = 0; ph < hp; ++ph)
            for (size_t pw = 0; pw < wp; ++pw)
                for (size_t dh = 0; dh < patch; ++dh)
                    for (size_t dw = 0; dw < patch; ++dw) {
                        const size_t h = ph * patch + dh, w = pw * patch + dw;
                        if (h >= height || w >= width) {
                            memset(staged + offset, 0, channels * sizeof(*staged));
                            offset += channels;
                            continue;
                        }
                        for (size_t c = 0; c < channels; ++c) {
                            const float x = bf16_to_float(moments[((c * frames + t) * height + h) * width + w]);
                            const float centered = bf16_to_float(float_to_bf16(x - bf16_to_float(mean[c])));
                            const uint16_t value = float_to_bf16(centered * bf16_to_float(inv_std[c]));
                            if (!isfinite(x) || !isfinite(bf16_to_float(value)))
                                return -3;
                            staged[offset++] = value;
                        }
                    }
    memcpy(output, staged, output_count * sizeof(*output));
    return 0;
}
