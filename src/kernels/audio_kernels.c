/**
 * @file audio_kernels.c
 * @brief Numerically explicit audio frontend reference kernels.
 */

#include "ckernel_audio.h"
#include "ckernel_engine.h"
#include "ck_threadpool.h"
#include "bf16_utils.h"
#include "pytorch_avx_mathfun_f32.h"
#include "checked_float_buffer.h"

#include <math.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#define CK_AUDIO_PI_F 3.14159265358979323846f
#define CK_AUDIO_PI_D 3.14159265358979323846264338327950288

/* Shared production GEMM; provided by the engine in generated runtimes. */
void gemm_nt_f32_llama_production_parallel_dispatch(
    const float *A,
    const float *B,
    const float *bias,
    float *C,
    int M,
    int N,
    int K);

void layernorm_naive_serial_matched_precision(
    const float *input,
    const float *gamma,
    const float *beta,
    float *output,
    float *mean_cache,
    float *rstd_cache,
    int tokens,
    int d_model,
    float eps);

void recurrent_silu_forward(
    const float *input,
    float *output,
    int rows,
    int dim);

static int checked_mul_size(size_t left, size_t right, size_t *result)
{
    if (result == NULL || (right != 0 && left > SIZE_MAX / right)) {
        return -1;
    }
    *result = left * right;
    return 0;
}

static int checked_add_size(size_t left, size_t right, size_t *result)
{
    if (result == NULL || left > SIZE_MAX - right) {
        return -1;
    }
    *result = left + right;
    return 0;
}

static int conv_output_extent(int input, int kernel, int stride, int padding)
{
    if (input <= 0 || kernel <= 0 || stride <= 0 || padding < 0 ||
        input > INT_MAX - 2 * padding || input + 2 * padding < kernel) {
        return -1;
    }
    return (input + 2 * padding - kernel) / stride + 1;
}

static int reflect_index(int index, int length)
{
    while (index < 0 || index >= length) {
        if (index < 0) {
            index = -index;
        } else {
            index = 2 * length - index - 2;
        }
    }
    return index;
}

static uint16_t read_u16_le(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

int audio_wav_parse_memory(
    const uint8_t *bytes,
    size_t byte_count,
    CKAudioWavInfo *info)
{
    if (bytes == NULL || info == NULL) {
        return -1;
    }
    if (byte_count < 12 || memcmp(bytes, "RIFF", 4) != 0 ||
        memcmp(bytes + 8, "WAVE", 4) != 0) {
        return -2;
    }
    const size_t riff_end = (size_t)read_u32_le(bytes + 4) + 8u;
    if (riff_end < 12 || riff_end > byte_count) {
        return -3;
    }
    memset(info, 0, sizeof(*info));
    int found_format = 0;
    int found_data = 0;
    size_t offset = 12;
    while (offset + 8 <= riff_end) {
        const uint8_t *chunk = bytes + offset;
        const uint32_t chunk_bytes = read_u32_le(chunk + 4);
        const size_t payload = offset + 8;
        if ((size_t)chunk_bytes > riff_end - payload) {
            return -3;
        }
        if (!found_format && memcmp(chunk, "fmt ", 4) == 0) {
            if (chunk_bytes < 16) {
                return -4;
            }
            info->format_tag = (int)read_u16_le(bytes + payload);
            info->channels = (int)read_u16_le(bytes + payload + 2);
            info->sample_rate = (int)read_u32_le(bytes + payload + 4);
            info->bits_per_sample = (int)read_u16_le(bytes + payload + 14);
            found_format = 1;
        } else if (!found_data && memcmp(chunk, "data", 4) == 0) {
            info->data_offset = payload;
            info->data_bytes = chunk_bytes;
            found_data = 1;
        }
        const size_t padded = (size_t)chunk_bytes + ((size_t)chunk_bytes & 1u);
        if (padded > SIZE_MAX - payload) {
            return -3;
        }
        offset = payload + padded;
    }
    if (!found_format || !found_data || info->format_tag != 1 ||
        info->channels <= 0 || info->sample_rate <= 0 ||
        info->bits_per_sample != 16) {
        return -5;
    }
    const size_t bytes_per_frame = (size_t)info->channels * 2u;
    if (bytes_per_frame == 0 || info->data_bytes % bytes_per_frame != 0 ||
        info->data_bytes / bytes_per_frame > (size_t)INT_MAX) {
        return -6;
    }
    info->frames = (int)(info->data_bytes / bytes_per_frame);
    return info->frames > 0 ? 0 : -6;
}

int audio_wav_decode_pcm16_mono_f32(
    const uint8_t *bytes,
    size_t byte_count,
    const CKAudioWavInfo *info,
    float *mono,
    int mono_capacity)
{
    if (bytes == NULL || info == NULL || mono == NULL) {
        return -1;
    }
    if (info->format_tag != 1 || info->bits_per_sample != 16 ||
        info->channels <= 0 || info->frames <= 0 || mono_capacity < info->frames ||
        info->data_offset > byte_count || info->data_bytes > byte_count - info->data_offset) {
        return -2;
    }
    const uint8_t *pcm = bytes + info->data_offset;
    const float scale = 1.0f / 32768.0f;
    for (int frame = 0; frame < info->frames; ++frame) {
        float sum = 0.0f;
        for (int channel = 0; channel < info->channels; ++channel) {
            const size_t index = ((size_t)frame * info->channels + channel) * 2u;
            sum += (float)(int16_t)read_u16_le(pcm + index);
        }
        mono[frame] = (sum / (float)info->channels) * scale;
    }
    return info->frames;
}

int audio_wav_decode_memory_pcm16_mono_f32(
    const uint8_t *bytes,
    size_t byte_count,
    float *mono,
    int mono_capacity,
    CKAudioWavInfo *info)
{
    return audio_wav_decode_memory_pcm16_mono_window_f32(
        bytes, byte_count, 0, mono, mono_capacity, info);
}

int audio_wav_decode_memory_pcm16_mono_window_f32(
    const uint8_t *bytes,
    size_t byte_count,
    int start_frame,
    float *mono,
    int mono_capacity,
    CKAudioWavInfo *info)
{
    const int status = audio_wav_parse_memory(bytes, byte_count, info);
    if (status != 0) {
        return status;
    }
    if (start_frame < 0 || start_frame >= info->frames || mono_capacity <= 0) {
        return -7;
    }
    const int available = info->frames - start_frame;
    const int decoded = available < mono_capacity ? available : mono_capacity;
    const uint8_t *pcm = bytes + info->data_offset;
    const float scale = 1.0f / 32768.0f;
    for (int frame = 0; frame < decoded; ++frame) {
        float sum = 0.0f;
        const size_t source_frame = (size_t)start_frame + (size_t)frame;
        for (int channel = 0; channel < info->channels; ++channel) {
            const size_t index =
                (source_frame * (size_t)info->channels + (size_t)channel) * 2u;
            sum += (float)(int16_t)read_u16_le(pcm + index);
        }
        mono[frame] = (sum / (float)info->channels) * scale;
    }
    return decoded;
}

int audio_pcm_s16_to_mono_f32(
    const int16_t *interleaved,
    int n_frames,
    int n_channels,
    float *mono)
{
    if (interleaved == NULL || mono == NULL) {
        return -1;
    }
    if (n_frames <= 0 || n_channels <= 0) {
        return -2;
    }
    const float scale = 1.0f / 32768.0f;
    for (int frame = 0; frame < n_frames; ++frame) {
        float sum = 0.0f;
        for (int channel = 0; channel < n_channels; ++channel) {
            sum += (float)interleaved[(size_t)frame * n_channels + channel];
        }
        mono[frame] = (sum / (float)n_channels) * scale;
    }
    return 0;
}

int audio_resampled_frame_count(
    int input_frames,
    int input_rate,
    int output_rate)
{
    if (input_frames <= 0 || input_rate <= 0 || output_rate <= 0) {
        return -1;
    }
    return 1 + (int)(((long long)(input_frames - 1) * output_rate) / input_rate);
}

int audio_resample_linear_f32(
    const float *input,
    int input_frames,
    int input_rate,
    float *output,
    int output_frames,
    int output_rate)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    const int expected = audio_resampled_frame_count(input_frames, input_rate, output_rate);
    if (expected <= 0 || output_frames != expected) {
        return -2;
    }
    for (int frame = 0; frame < output_frames; ++frame) {
        const long long numerator = (long long)frame * input_rate;
        const int left = (int)(numerator / output_rate);
        const int right = left + 1 < input_frames ? left + 1 : left;
        const float fraction = (float)(numerator % output_rate) / (float)output_rate;
        output[frame] = fmaf(input[right] - input[left], fraction, input[left]);
    }
    return 0;
}

int audio_resample_windowed_sinc_f32(
    const float *input,
    int input_frames,
    int input_rate,
    float *output,
    int output_frames,
    int output_rate,
    int radius)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    const int expected = audio_resampled_frame_count(input_frames, input_rate, output_rate);
    if (expected <= 0 || output_frames != expected || radius < 2 || radius > 128) {
        return -2;
    }
    const double ratio = (double)output_rate / (double)input_rate;
    const double cutoff = ratio < 1.0 ? ratio : 1.0;
    for (int frame = 0; frame < output_frames; ++frame) {
        const double source = (double)frame * (double)input_rate / (double)output_rate;
        const int center = (int)floor(source);
        double weighted = 0.0;
        double weight_sum = 0.0;
        for (int tap = center - radius + 1; tap <= center + radius; ++tap) {
            if (tap < 0 || tap >= input_frames) {
                continue;
            }
            const double distance = source - (double)tap;
            const double scaled = cutoff * distance;
            const double sinc = fabs(scaled) < 1.0e-12 ? 1.0 :
                sin(CK_AUDIO_PI_D * scaled) / (CK_AUDIO_PI_D * scaled);
            const double window_x = distance / (double)radius;
            if (fabs(window_x) >= 1.0) {
                continue;
            }
            const double window = 0.5 * (1.0 + cos(CK_AUDIO_PI_D * window_x));
            const double weight = cutoff * sinc * window;
            weighted += (double)input[tap] * weight;
            weight_sum += weight;
        }
        output[frame] = weight_sum != 0.0 ? (float)(weighted / weight_sum) : 0.0f;
    }
    return 0;
}

int audio_pad_or_truncate_f32(
    const float *input,
    int input_frames,
    float *output,
    int output_frames)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    if (input_frames <= 0 || output_frames <= 0) {
        return -2;
    }
    const int copied = input_frames < output_frames ? input_frames : output_frames;
    memmove(output, input, (size_t)copied * sizeof(float));
    if (copied < output_frames) {
        memset(
            output + copied,
            0,
            (size_t)(output_frames - copied) * sizeof(float));
    }
    return copied;
}

int audio_hann_window_f32(float *output, int frames, int periodic)
{
    if (output == NULL) {
        return -1;
    }
    if (frames <= 1 || (periodic != 0 && periodic != 1)) {
        return -2;
    }
    const double denominator = (double)(periodic ? frames : frames - 1);
    for (int frame = 0; frame < frames; ++frame) {
        const double phase = 2.0 * CK_AUDIO_PI_D * (double)frame / denominator;
        output[frame] = (float)(0.5 - 0.5 * cos(phase));
    }
    return 0;
}

int audio_preemphasis_f32(
    const float *input,
    float *output,
    int frames,
    float coefficient)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    if (frames <= 0 || !isfinite(coefficient)) {
        return -2;
    }
    if (input == output) {
        for (int frame = frames - 1; frame > 0; --frame) {
            output[frame] = input[frame] - coefficient * input[frame - 1];
        }
    } else {
        output[0] = input[0];
        for (int frame = 1; frame < frames; ++frame) {
            output[frame] = input[frame] - coefficient * input[frame - 1];
        }
    }
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
int audio_preemphasis_pytorch_f32(
    const float *input,
    float *output,
    int frames,
    float coefficient)
{
    if (input == NULL || output == NULL) return -1;
    if (frames <= 0 || !isfinite(coefficient) || input == output) return -2;
    output[0] = input[0];
    int frame = 1;
#if defined(__AVX512F__)
    const __m512 coefficient_vector = _mm512_set1_ps(coefficient);
    for (; frame + 16 <= frames; frame += 16) {
        const __m512 current = _mm512_loadu_ps(input + frame);
        const __m512 previous = _mm512_loadu_ps(input + frame - 1);
        const __m512 product = _mm512_mul_ps(coefficient_vector, previous);
        _mm512_storeu_ps(output + frame, _mm512_sub_ps(current, product));
    }
#elif defined(__AVX2__)
    const __m256 coefficient_vector = _mm256_set1_ps(coefficient);
    for (; frame + 8 <= frames; frame += 8) {
        const __m256 current = _mm256_loadu_ps(input + frame);
        const __m256 previous = _mm256_loadu_ps(input + frame - 1);
        const __m256 product = _mm256_mul_ps(coefficient_vector, previous);
        _mm256_storeu_ps(output + frame, _mm256_sub_ps(current, product));
    }
#endif
    for (; frame < frames; ++frame) {
        /* Volatile preserves the reference's separate FP32 multiply/store
         * boundary even under the repository's aggressive optimization. */
        volatile float product = coefficient * input[frame - 1];
        output[frame] = input[frame] - product;
    }
    return 0;
}

#if defined(__AVX2__) && defined(__FMA__)
#define CK_TORCH_MT_STATE_N 624
#define CK_TORCH_MT_STATE_M 397
#define CK_TORCH_MT_MATRIX_A UINT32_C(0x9908b0df)

typedef struct {
    int left;
    uint32_t next;
    uint32_t state[CK_TORCH_MT_STATE_N];
} ck_torch_mt19937;

static inline uint32_t ck_torch_mt_twist(uint32_t first, uint32_t second)
{
    const uint32_t mixed =
        (first & UINT32_C(0x80000000)) | (second & UINT32_C(0x7fffffff));
    return (mixed >> 1) ^ ((second & 1u) ? CK_TORCH_MT_MATRIX_A : 0u);
}

static void ck_torch_mt_next_state(ck_torch_mt19937 *generator)
{
    uint32_t *cursor = generator->state;
    generator->left = CK_TORCH_MT_STATE_N;
    generator->next = 0;
    for (int remaining = CK_TORCH_MT_STATE_N - CK_TORCH_MT_STATE_M + 1;
         --remaining; ++cursor) {
        *cursor = cursor[CK_TORCH_MT_STATE_M] ^
            ck_torch_mt_twist(cursor[0], cursor[1]);
    }
    for (int remaining = CK_TORCH_MT_STATE_M; --remaining; ++cursor) {
        *cursor = cursor[CK_TORCH_MT_STATE_M - CK_TORCH_MT_STATE_N] ^
            ck_torch_mt_twist(cursor[0], cursor[1]);
    }
    *cursor = cursor[CK_TORCH_MT_STATE_M - CK_TORCH_MT_STATE_N] ^
        ck_torch_mt_twist(cursor[0], generator->state[0]);
}

static void ck_torch_mt_seed(ck_torch_mt19937 *generator, uint64_t seed)
{
    generator->state[0] = (uint32_t)seed;
    for (uint32_t index = 1; index < CK_TORCH_MT_STATE_N; ++index) {
        const uint32_t previous = generator->state[index - 1];
        generator->state[index] = UINT32_C(1812433253) *
            (previous ^ (previous >> 30)) + index;
    }
    generator->left = 1;
    generator->next = 0;
}

static uint32_t ck_torch_mt_random(ck_torch_mt19937 *generator)
{
    if (--generator->left == 0) ck_torch_mt_next_state(generator);
    uint32_t value = generator->state[generator->next++];
    value ^= value >> 11;
    value ^= (value << 7) & UINT32_C(0x9d2c5680);
    value ^= (value << 15) & UINT32_C(0xefc60000);
    value ^= value >> 18;
    return value;
}

static float ck_torch_uniform_f32(ck_torch_mt19937 *generator)
{
    const uint32_t mantissa =
        ck_torch_mt_random(generator) & UINT32_C(0x00ffffff);
    return (float)mantissa * (1.0f / 16777216.0f);
}

static void ck_torch_normal_fill_16_f32(float *data)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 minus_two = _mm256_set1_ps(-2.0f);
    const __m256 two_pi = _mm256_set1_ps(
        (float)(2.0f * 3.14159265358979323846));
    const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(data));
    const __m256 u2 = _mm256_loadu_ps(data + 8);
    const __m256 radius = _mm256_sqrt_ps(_mm256_mul_ps(
        minus_two, ck_pytorch_log256_ps(u1)));
    const __m256 theta = _mm256_mul_ps(two_pi, u2);
    __m256 sine;
    __m256 cosine;
    ck_pytorch_sincos256_ps(theta, &sine, &cosine);
    const __m256 zero = _mm256_setzero_ps();
    _mm256_storeu_ps(data, _mm256_fmadd_ps(
        _mm256_mul_ps(radius, cosine), one, zero));
    _mm256_storeu_ps(data + 8, _mm256_fmadd_ps(
        _mm256_mul_ps(radius, sine), one, zero));
}
#endif

int audio_torch_cpu_randn_f32(float *output, int frames, uint64_t seed)
{
    if (output == NULL) return -1;
    if (frames < 16) return -2;
#if !defined(__AVX2__) || !defined(__FMA__)
    (void)seed;
    return -3;
#else
    ck_torch_mt19937 generator;
    ck_torch_mt_seed(&generator, seed);
    for (int index = 0; index < frames; ++index) {
        output[index] = ck_torch_uniform_f32(&generator);
    }
    for (int index = 0; index < frames - 15; index += 16) {
        ck_torch_normal_fill_16_f32(output + index);
    }
    if ((frames & 15) != 0) {
        float *tail = output + frames - 16;
        for (int index = 0; index < 16; ++index) {
            tail[index] = ck_torch_uniform_f32(&generator);
        }
        ck_torch_normal_fill_16_f32(tail);
    }
    return 0;
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
int audio_dither_pytorch_f32(
    const float *input,
    const float *noise,
    float *output,
    int frames,
    float scale)
{
    if (input == NULL || noise == NULL || output == NULL) return -1;
    if (frames <= 0 || !isfinite(scale) || output == input || output == noise) {
        return -2;
    }
    int index = 0;
#if defined(__AVX2__)
    const __m256 scale_vector = _mm256_set1_ps(scale);
    for (; index + 8 <= frames; index += 8) {
        const __m256 scaled = _mm256_mul_ps(
            _mm256_loadu_ps(noise + index), scale_vector);
        _mm256_storeu_ps(output + index, _mm256_add_ps(
            _mm256_loadu_ps(input + index), scaled));
    }
#endif
    for (; index < frames; ++index) {
        volatile float scaled = noise[index] * scale;
        output[index] = input[index] + scaled;
    }
    return 0;
}

int audio_feature_normalize_per_feature_f32(
    const float *input,
    float *output,
    int channels,
    int frames,
    float epsilon)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0 || !isfinite(epsilon) || epsilon < 0.0f) {
        return -2;
    }
    const int denominator = frames > 1 ? frames - 1 : 1;
    for (int channel = 0; channel < channels; ++channel) {
        double sum = 0.0;
        double sum_squared_difference = 0.0;
        for (int frame = 0; frame < frames; ++frame) {
            sum += (double)input[(size_t)frame * channels + channel];
        }
        const double mean = sum / (double)frames;
        for (int frame = 0; frame < frames; ++frame) {
            const double difference =
                (double)input[(size_t)frame * channels + channel] - mean;
            sum_squared_difference += difference * difference;
        }
        float standard_deviation = sqrtf(
            (float)(sum_squared_difference / (double)denominator));
        if (isnan(standard_deviation)) {
            standard_deviation = 0.0f;
        }
        const float inverse_standard_deviation =
            1.0f / (standard_deviation + epsilon);
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = (size_t)frame * channels + channel;
            output[index] = (float)((double)input[index] - mean) *
                inverse_standard_deviation;
        }
    }
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
int audio_masked_group_norm_channel_major_f32(
    const float *input,
    const uint8_t *frame_mask,
    const float *weight,
    const float *bias,
    float *output,
    int channels,
    int frames,
    float epsilon)
{
    if (input == NULL || frame_mask == NULL || weight == NULL ||
        bias == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0 || !isfinite(epsilon) || epsilon < 0.0f ||
        output == input) {
        return -2;
    }
    size_t valid_elements = 0;
    float sum = 0.0f;
    for (int channel = 0; channel < channels; ++channel) {
        const float *row = input + (size_t)channel * (size_t)frames;
        for (int frame = 0; frame < frames; ++frame) {
            if (frame_mask[frame] != 0) {
                sum += row[frame];
                ++valid_elements;
            }
        }
    }
    if (valid_elements == 0 || valid_elements > (size_t)INT_MAX) return -3;
    const float mean = sum / (float)valid_elements;
    float squared_sum = 0.0f;
    for (int channel = 0; channel < channels; ++channel) {
        const float *row = input + (size_t)channel * (size_t)frames;
        for (int frame = 0; frame < frames; ++frame) {
            if (frame_mask[frame] != 0) {
                const float difference = row[frame] - mean;
                squared_sum += difference * difference;
            }
        }
    }
    const float inverse_stddev = 1.0f / sqrtf(
        squared_sum / (float)valid_elements + epsilon);
    if (!isfinite(inverse_stddev)) return -4;
    for (int channel = 0; channel < channels; ++channel) {
        const float *input_row = input + (size_t)channel * (size_t)frames;
        float *output_row = output + (size_t)channel * (size_t)frames;
        for (int frame = 0; frame < frames; ++frame) {
            if (frame_mask[frame] == 0) {
                output_row[frame] = 0.0f;
                continue;
            }
            const float normalized = (input_row[frame] - mean) * inverse_stddev;
            const float scaled = normalized * weight[channel];
            output_row[frame] = scaled + bias[channel];
        }
    }
    return 0;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
int audio_subframe_expand_add_f32(
    const float *token_major,
    const float *subframe_embeddings,
    float *channel_major,
    int tokens,
    int channels,
    int subframes,
    int output_frames)
{
    if (token_major == NULL || subframe_embeddings == NULL ||
        channel_major == NULL) {
        return -1;
    }
    if (tokens <= 0 || channels <= 0 || subframes <= 0 || output_frames <= 0) {
        return -2;
    }
    const int64_t expanded_frames = (int64_t)tokens * (int64_t)subframes;
    for (int channel = 0; channel < channels; ++channel) {
        float *output_row = channel_major + (size_t)channel * (size_t)output_frames;
        for (int frame = 0; frame < output_frames; ++frame) {
            if ((int64_t)frame >= expanded_frames) {
                output_row[frame] = 0.0f;
                continue;
            }
            const int token = frame / subframes;
            const int subframe = frame % subframes;
            output_row[frame] =
                token_major[(size_t)token * (size_t)channels + (size_t)channel] +
                subframe_embeddings[(size_t)subframe * (size_t)channels + (size_t)channel];
        }
    }
    return 0;
}

int audio_apply_frame_mask_channel_major_f32(
    const float *input,
    const uint8_t *frame_mask,
    float *output,
    int channels,
    int frames)
{
    if (input == NULL || frame_mask == NULL || output == NULL) return -1;
    if (channels <= 0 || frames <= 0) return -2;
    for (int channel = 0; channel < channels; ++channel) {
        const float *input_row = input + (size_t)channel * (size_t)frames;
        float *output_row = output + (size_t)channel * (size_t)frames;
        for (int frame = 0; frame < frames; ++frame) {
            output_row[frame] = frame_mask[frame] ? input_row[frame] : 0.0f;
        }
    }
    return 0;
}

int audio_relative_sinusoidal_position_f32(
    float *output,
    int frames,
    int channels)
{
    if (output == NULL) {
        return -1;
    }
    if (frames <= 0 || frames > (INT_MAX / 2) + 1 ||
        channels <= 0 || (channels & 1) != 0) {
        return -2;
    }
    if ((size_t)(2 * frames - 1) > SIZE_MAX / (size_t)channels) {
        return -3;
    }
    const int positions = 2 * frames - 1;
    for (int row = 0; row < positions; ++row) {
        const float position = (float)(frames - 1 - row);
        for (int channel = 0; channel < channels; channel += 2) {
            const float exponent = (float)channel / (float)channels;
            const float inverse_frequency = 1.0f / powf(10000.0f, exponent);
            const float frequency = inverse_frequency * position;
            output[(size_t)row * channels + channel] = sinf(frequency);
            output[(size_t)row * channels + channel + 1] = cosf(frequency);
        }
    }
    return 0;
}

int audio_batch_norm_inference_channel_major_f32(
    const float *input,
    const float *running_mean,
    const float *running_variance,
    const float *weight,
    const float *bias,
    float *output,
    int channels,
    int frames,
    float epsilon)
{
    if (input == NULL || running_mean == NULL || running_variance == NULL ||
        weight == NULL || bias == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0 || !isfinite(epsilon) || epsilon < 0.0f) {
        return -2;
    }
    for (int channel = 0; channel < channels; ++channel) {
        const float variance = running_variance[channel];
        if (!isfinite(variance) || variance + epsilon <= 0.0f) {
            return -3;
        }
    }
    for (int channel = 0; channel < channels; ++channel) {
        const float variance = running_variance[channel];
        const float scale = weight[channel] / sqrtf(variance + epsilon);
        const float offset = bias[channel] - running_mean[channel] * scale;
        for (int frame = 0; frame < frames; ++frame) {
            const size_t index = (size_t)channel * frames + frame;
            output[index] = input[index] * scale + offset;
        }
    }
    return 0;
}

int audio_batch_norm_inference_channel_major_pytorch_bf16_storage(
    const float *input,
    const float *running_mean,
    const float *running_variance,
    const float *weight,
    const float *bias,
    float *output,
    int channels,
    int frames,
    float epsilon)
{
    if (input == NULL || running_mean == NULL || running_variance == NULL ||
        weight == NULL || bias == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0 || !isfinite(epsilon) || epsilon < 0.0f) {
        return -2;
    }
    for (int channel = 0; channel < channels; ++channel) {
        const float variance = running_variance[channel];
        if (!isfinite(variance) || variance + epsilon <= 0.0f) return -3;
        /* Match ATen's BF16 batch_norm_cpu_contiguous_impl: invstd is
         * rounded before multiplication by weight, and vector lanes perform
         * separate multiply/add operations rather than a fused FMA. */
        const float invstd = 1.0f / sqrtf(variance + epsilon);
        const float alpha = invstd * weight[channel];
        const float beta = bias[channel] - running_mean[channel] * alpha;
        const size_t base = (size_t)channel * (size_t)frames;
        int frame = 0;
        const int vector_end = frames - frames % 32;
#if defined(__AVX512F__)
        const __m512 alpha_vec = _mm512_set1_ps(alpha);
        const __m512 beta_vec = _mm512_set1_ps(beta);
        for (; frame < vector_end; frame += 32) {
            const __m512 input0 = _mm512_loadu_ps(input + base + (size_t)frame);
            const __m512 input1 = _mm512_loadu_ps(input + base + (size_t)frame + 16u);
            _mm512_storeu_ps(
                output + base + (size_t)frame,
                _mm512_add_ps(_mm512_mul_ps(input0, alpha_vec), beta_vec));
            _mm512_storeu_ps(
                output + base + (size_t)frame + 16u,
                _mm512_add_ps(_mm512_mul_ps(input1, alpha_vec), beta_vec));
        }
#else
        (void)vector_end;
#endif
        for (; frame < frames; ++frame) {
            output[base + (size_t)frame] =
                input[base + (size_t)frame] * alpha + beta;
        }
        for (frame = 0; frame < frames; ++frame) {
            const size_t index = base + (size_t)frame;
            output[index] = bf16_to_float(float_to_bf16(output[index]));
        }
    }
    return 0;
}

int audio_lstm_step_f32(
    const float *input,
    const float *weight_ih,
    const float *weight_hh,
    const float *bias_ih,
    const float *bias_hh,
    float *hidden_state,
    float *cell_state,
    float *output,
    float *gates_scratch,
    size_t gates_scratch_bytes,
    int input_size,
    int hidden_size)
{
    if (input == NULL || weight_ih == NULL || weight_hh == NULL ||
        bias_ih == NULL || bias_hh == NULL || hidden_state == NULL ||
        cell_state == NULL || output == NULL || gates_scratch == NULL) {
        return -1;
    }
    /* The IFGO update indexes gates[3 * hidden_size + index] with signed int. */
    if (input_size <= 0 || hidden_size <= 0 ||
        hidden_size > INT_MAX / 4 ||
        (size_t)hidden_size > SIZE_MAX / 4u) {
        return -2;
    }
    const size_t gate_count = (size_t)hidden_size * 4u;
    if (gate_count > SIZE_MAX / sizeof(float) ||
        gates_scratch_bytes < gate_count * sizeof(float)) {
        return -3;
    }

    for (size_t gate = 0; gate < gate_count; ++gate) {
        float sum = bias_ih[gate] + bias_hh[gate];
        const float *input_weight = weight_ih + gate * (size_t)input_size;
        const float *hidden_weight = weight_hh + gate * (size_t)hidden_size;
        for (int index = 0; index < input_size; ++index) {
            sum += input_weight[index] * input[index];
        }
        for (int index = 0; index < hidden_size; ++index) {
            sum += hidden_weight[index] * hidden_state[index];
        }
        gates_scratch[gate] = sum;
    }

    for (int index = 0; index < hidden_size; ++index) {
        const float input_gate = 1.0f /
            (1.0f + expf(-gates_scratch[index]));
        const float forget_gate = 1.0f /
            (1.0f + expf(-gates_scratch[hidden_size + index]));
        const float cell_gate = tanhf(gates_scratch[2 * hidden_size + index]);
        const float output_gate = 1.0f /
            (1.0f + expf(-gates_scratch[3 * hidden_size + index]));
        const float cell = forget_gate * cell_state[index] +
            input_gate * cell_gate;
        const float hidden = output_gate * tanhf(cell);
        cell_state[index] = cell;
        hidden_state[index] = hidden;
        output[index] = hidden;
    }
    return 0;
}

int audio_stft_precompute_tables_f32(
    int n_fft,
    float *window,
    float *cos_table,
    float *sin_table)
{
    if (window == NULL || cos_table == NULL || sin_table == NULL) {
        return -1;
    }
    if (n_fft <= 0 || (n_fft & 1) != 0) {
        return -2;
    }
    const int bins = n_fft / 2 + 1;
    for (int sample = 0; sample < n_fft; ++sample) {
        window[sample] = 0.5f - 0.5f * cosf(
            2.0f * CK_AUDIO_PI_F * (float)sample / (float)n_fft);
    }
    for (int bin = 0; bin < bins; ++bin) {
        for (int sample = 0; sample < n_fft; ++sample) {
            const float angle = -2.0f * CK_AUDIO_PI_F *
                (float)(bin * sample) / (float)n_fft;
            const size_t index = (size_t)bin * n_fft + sample;
            cos_table[index] = cosf(angle);
            sin_table[index] = sinf(angle);
        }
    }
    return 0;
}

/* Use an exact integer cycle and FP64 phase before the FP32 table store. */
int audio_stft_precompute_tables_fp64_phase_f32(
    int n_fft, float *window, float *cos_table, float *sin_table)
{
    if (!window || !cos_table || !sin_table) return -1;
    if (n_fft < 2 || (n_fft & 1) != 0 ||
        (size_t)(n_fft / 2 + 1) > SIZE_MAX / sizeof(float) / (size_t)n_fft)
        return -2;
    int status = audio_hann_window_f32(window, n_fft, 1);
    if (status) return status;
    for (int bin = 0; bin <= n_fft / 2; ++bin) {
        for (int sample = 0; sample < n_fft; ++sample) {
            uint64_t cycle = ((uint64_t)bin * (uint64_t)sample) % (uint64_t)n_fft;
            double angle = -2.0 * CK_AUDIO_PI_D * (double)cycle / (double)n_fft;
            size_t index = (size_t)bin * (size_t)n_fft + (size_t)sample;
            cos_table[index] = (float)cos(angle);
            sin_table[index] = (float)sin(angle);
        }
    }
    return 0;
}

static double audio_hz_to_mel_slaney(double hz)
{
    if (hz < 1000.0) {
        return hz / (200.0 / 3.0);
    }
    return 15.0 + log(hz / 1000.0) / (log(6.4) / 27.0);
}

static double audio_mel_to_hz_slaney(double mel)
{
    if (mel < 15.0) {
        return (200.0 / 3.0) * mel;
    }
    return 1000.0 * exp((log(6.4) / 27.0) * (mel - 15.0));
}

static int audio_mel_filters_slaney(
    int sample_rate,
    int n_fft,
    int n_mels,
    float *mel_filters,
    int round_triangle)
{
    if (mel_filters == NULL) {
        return -1;
    }
    if (sample_rate <= 0 || n_fft <= 0 || (n_fft & 1) != 0 || n_mels <= 0) {
        return -2;
    }
    const int bins = n_fft / 2 + 1;
    const double mel_min = audio_hz_to_mel_slaney(0.0);
    const double mel_max = audio_hz_to_mel_slaney((double)sample_rate / 2.0);
    for (int mel = 0; mel < n_mels; ++mel) {
        const double left_mel =
            mel_min + (mel_max - mel_min) * (double)mel / (double)(n_mels + 1);
        const double center_mel =
            mel_min + (mel_max - mel_min) * (double)(mel + 1) / (double)(n_mels + 1);
        const double right_mel =
            mel_min + (mel_max - mel_min) * (double)(mel + 2) / (double)(n_mels + 1);
        const double left = audio_mel_to_hz_slaney(left_mel);
        const double center = audio_mel_to_hz_slaney(center_mel);
        const double right = audio_mel_to_hz_slaney(right_mel);
        const double normalization = 2.0 / (right - left);
        for (int bin = 0; bin < bins; ++bin) {
            const double hz =
                ((double)sample_rate / 2.0) * (double)bin / (double)(bins - 1);
            const double lower = (hz - left) / (center - left);
            const double upper = (right - hz) / (right - center);
            const double triangle = fmax(0.0, fmin(lower, upper));
            /* Some processors store the triangle in FP32 before normalization. */
            const double unnormalized = round_triangle ? (double)(float)triangle : triangle;
            float value = (float)(unnormalized * normalization);
            if (round_triangle && mel == 0 && bin == 0) value = -0.0f;
            mel_filters[(size_t)mel * bins + bin] = value;
        }
    }
    return 0;
}

int audio_whisper_mel_filters_slaney_f32(
    int sample_rate, int n_fft, int n_mels, float *mel_filters)
{
    return audio_mel_filters_slaney(sample_rate, n_fft, n_mels, mel_filters, 0);
}

int audio_mel_filters_slaney_round_triangle_f32(
    int sample_rate, int n_fft, int n_mels, float *mel_filters)
{
    return audio_mel_filters_slaney(sample_rate, n_fft, n_mels, mel_filters, 1);
}

int audio_stft_power_precomputed_f32(
    const float *samples,
    int n_samples,
    const float *window,
    const float *cos_table,
    const float *sin_table,
    int n_fft,
    int hop_length,
    float *power,
    int n_frames)
{
    if (samples == NULL || window == NULL || cos_table == NULL ||
        sin_table == NULL || power == NULL) {
        return -1;
    }
    if (n_fft <= 0 || hop_length <= 0 || n_samples <= n_fft / 2 ||
        (n_fft & 1) != 0 || n_frames <= 0) {
        return -2;
    }
    if (n_frames != n_samples / hop_length) {
        return -3;
    }
    const int bins = n_fft / 2 + 1;
    const int center = n_fft / 2;
    for (int frame = 0; frame < n_frames; ++frame) {
        for (int bin = 0; bin < bins; ++bin) {
            const float *cos_row = cos_table + (size_t)bin * n_fft;
            const float *sin_row = sin_table + (size_t)bin * n_fft;
            float real = 0.0f;
            float imag = 0.0f;
            for (int sample = 0; sample < n_fft; ++sample) {
                const int source = reflect_index(
                    frame * hop_length + sample - center, n_samples);
                const float value = samples[source] * window[sample];
                real = fmaf(value, cos_row[sample], real);
                imag = fmaf(value, sin_row[sample], imag);
            }
            power[(size_t)frame * bins + bin] =
                fmaf(real, real, imag * imag);
        }
    }
    return 0;
}

int audio_stft_power_centered_window_f32(
    const float *samples,
    int n_samples,
    const float *window,
    int window_length,
    const float *cos_table,
    const float *sin_table,
    int n_fft,
    int hop_length,
    int reflect_padding,
    float *power,
    int n_frames)
{
    if (samples == NULL || window == NULL || cos_table == NULL ||
        sin_table == NULL || power == NULL) {
        return -1;
    }
    if (n_samples <= 0 || window_length <= 0 || n_fft <= 0 ||
        window_length > n_fft || (n_fft & 1) != 0 || hop_length <= 0 ||
        n_frames <= 0 || (reflect_padding != 0 && reflect_padding != 1)) {
        return -2;
    }
    if (n_frames != n_samples / hop_length + 1) {
        return -3;
    }

    const int bins = n_fft / 2 + 1;
    const int center = n_fft / 2;
    const int window_start = (n_fft - window_length) / 2;
    for (int frame = 0; frame < n_frames; ++frame) {
        for (int bin = 0; bin < bins; ++bin) {
            const float *cos_row = cos_table + (size_t)bin * n_fft;
            const float *sin_row = sin_table + (size_t)bin * n_fft;
            float real = 0.0f;
            float imag = 0.0f;
            for (int sample = 0; sample < window_length; ++sample) {
                const int fft_sample = window_start + sample;
                int source = frame * hop_length + fft_sample - center;
                if (source < 0 || source >= n_samples) {
                    if (!reflect_padding) {
                        continue;
                    }
                    source = reflect_index(source, n_samples);
                }
                const float value = samples[source] * window[sample];
                real = fmaf(value, cos_row[fft_sample], real);
                imag = fmaf(value, sin_row[fft_sample], imag);
            }
            power[(size_t)frame * bins + bin] =
                fmaf(real, real, imag * imag);
        }
    }
    return 0;
}

int audio_log_mel_time_major_f32(
    const float *power,
    const float *mel_filters,
    float *log_mel,
    int frames,
    int bins,
    int channels,
    float epsilon)
{
    if (power == NULL || mel_filters == NULL || log_mel == NULL) {
        return -1;
    }
    if (frames <= 0 || bins <= 0 || channels <= 0 || epsilon <= 0.0f) {
        return -2;
    }
    for (int frame = 0; frame < frames; ++frame) {
        const float *spectrum = power + (size_t)frame * bins;
        float *output = log_mel + (size_t)frame * channels;
        for (int channel = 0; channel < channels; ++channel) {
            const float *filter = mel_filters + (size_t)channel * bins;
            float sum = 0.0f;
            for (int bin = 0; bin < bins; ++bin) {
                sum = fmaf(spectrum[bin], filter[bin], sum);
            }
            output[channel] = logf(sum + epsilon);
        }
    }
    return 0;
}

int audio_raw_log_mel_left_checked_f32(
    const float *pcm, size_t pcm_elements, const float *filters, size_t filter_elements,
    float *output, size_t output_elements, float *work, size_t work_elements,
    size_t samples, size_t padded_samples, size_t window_samples, size_t fft,
    size_t hop, size_t channels, size_t frames, float coefficient, float epsilon)
{
    if (samples < 2 || samples > padded_samples || padded_samples > 1048576 ||
        window_samples < 2 || window_samples > fft || fft > 4096 || (fft & 1) ||
        hop < 32 || hop > fft || !channels || channels > 512 ||
        frames != samples / hop + 1 || !isfinite(coefficient) ||
        !isfinite(epsilon) || epsilon <= 0.0f) return -1;
    const size_t bins = fft / 2 + 1;
    const size_t filter_count = channels * bins;
    const size_t output_count = frames * channels;
    const size_t full_frames = padded_samples / hop + 1;
    const size_t table_count = bins * fft;
    const size_t scratch = 2 * padded_samples + fft + 2 * table_count +
                           full_frames * bins + output_count;
    if (pcm_elements < samples || filter_elements != filter_count ||
        output_elements < output_count || work_elements < scratch ||
        !ck_checked_region(pcm, samples) || !ck_checked_region(filters, filter_count) ||
        !ck_checked_region(output, output_count) || !ck_checked_region(work, scratch) ||
        ck_checked_overlap(work, scratch, pcm, samples) ||
        ck_checked_overlap(work, scratch, filters, filter_count) ||
        ck_checked_overlap(work, scratch, output, output_count) ||
        ck_checked_overlap(output, output_count, pcm, samples) ||
        ck_checked_overlap(output, output_count, filters, filter_count) ||
        !ck_checked_finite_bulk(pcm, samples) || !ck_checked_finite_bulk(filters, filter_count)) return -1;

    float *preemphasized = work + padded_samples;
    float *window = preemphasized + padded_samples;
    float *cosine = window + fft;
    float *sine = cosine + table_count;
    float *power = sine + table_count;
    float *staged = power + full_frames * bins;
    memcpy(work, pcm, samples * sizeof(float));
    memset(work + samples, 0, (padded_samples - samples) * sizeof(float));
    if (audio_preemphasis_pytorch_f32(work, preemphasized, (int)padded_samples, coefficient) ||
        audio_stft_precompute_tables_fp64_phase_f32((int)fft, window, cosine, sine) ||
        audio_hann_window_f32(window, (int)window_samples, 1)) return -1;
    /* A full-width window with a zero suffix preserves left alignment. */
    memset(window + window_samples, 0, (fft - window_samples) * sizeof(float));
    if (audio_stft_power_centered_window_f32(preemphasized, (int)padded_samples, window,
            (int)fft, cosine, sine, (int)fft, (int)hop, 0, power, (int)full_frames) ||
        audio_log_mel_time_major_f32(power, filters, staged, (int)frames, (int)bins,
                                   (int)channels, epsilon) ||
        !ck_checked_finite_bulk(staged, output_count)) return -1;
    memcpy(output, staged, output_count * sizeof(float));
    return 0;
}

static void audio_stft_power_fft400_frame_f32(
    const float *samples,
    int n_samples,
    int frame,
    const float *window,
    const float *cos_table,
    const float *sin_table,
    float *power,
    float *fft_scratch);

int audio_stft_power_fft400_f32(
    const float *samples,
    int n_samples,
    const float *window,
    const float *cos_table,
    const float *sin_table,
    int hop_length,
    float *power,
    int n_frames,
    float *fft_scratch)
{
    const int n_fft = CK_AUDIO_WHISPER_N_FFT;
    if (samples == NULL || window == NULL || cos_table == NULL ||
        sin_table == NULL || power == NULL || fft_scratch == NULL) {
        return -1;
    }
    if (hop_length != CK_AUDIO_WHISPER_HOP_LENGTH ||
        n_samples <= n_fft / 2 || n_frames <= 0 ||
        n_frames != n_samples / hop_length) {
        return -2;
    }
    for (int frame = 0; frame < n_frames; ++frame) {
        audio_stft_power_fft400_frame_f32(
            samples,
            n_samples,
            frame,
            window,
            cos_table,
            sin_table,
            power + (size_t)frame * CK_AUDIO_WHISPER_POWER_BINS,
            fft_scratch);
    }
    return 0;
}

static void audio_stft_power_fft400_frame_f32(
    const float *samples,
    int n_samples,
    int frame,
    const float *window,
    const float *cos_table,
    const float *sin_table,
    float *power,
    float *fft_scratch)
{
    const int radix = 20;
    const int center = CK_AUDIO_WHISPER_N_FFT / 2;
    float *stage_real = fft_scratch;
    float *stage_imag = fft_scratch + CK_AUDIO_WHISPER_N_FFT;
    for (int p = 0; p < radix; ++p) {
        for (int k = 0; k < radix; ++k) {
            float real = 0.0f;
            float imag = 0.0f;
            for (int q = 0; q < radix; ++q) {
                const int sample = p + radix * q;
                const int source = reflect_index(
                    frame * CK_AUDIO_WHISPER_HOP_LENGTH + sample - center,
                    n_samples);
                const float value = samples[source] * window[sample];
                const size_t twiddle =
                    (size_t)k * CK_AUDIO_WHISPER_N_FFT + radix * q;
                real = fmaf(value, cos_table[twiddle], real);
                imag = fmaf(value, sin_table[twiddle], imag);
            }
            stage_real[p * radix + k] = real;
            stage_imag[p * radix + k] = imag;
        }
    }
    for (int frequency = 0;
         frequency < CK_AUDIO_WHISPER_POWER_BINS;
         ++frequency) {
        const int k = frequency % radix;
        float real = 0.0f;
        float imag = 0.0f;
        for (int p = 0; p < radix; ++p) {
            const float a = stage_real[p * radix + k];
            const float b = stage_imag[p * radix + k];
            const size_t twiddle =
                (size_t)frequency * CK_AUDIO_WHISPER_N_FFT + p;
            const float c = cos_table[twiddle];
            const float s = sin_table[twiddle];
            real = fmaf(a, c, fmaf(-b, s, real));
            imag = fmaf(a, s, fmaf(b, c, imag));
        }
        power[frequency] = fmaf(real, real, imag * imag);
    }
}

int audio_whisper_log_mel_window_wav_pcm16_f32(
    const uint8_t *bytes,
    size_t byte_count,
    int start_frame,
    int target_sample_rate,
    const float *window,
    const float *cos_table,
    const float *sin_table,
    const float *mel_filters,
    int n_mels,
    int output_frames,
    float *log_mel)
{
    if (bytes == NULL || window == NULL || cos_table == NULL ||
        sin_table == NULL || mel_filters == NULL || log_mel == NULL) {
        return -1;
    }
    CKAudioWavInfo info;
    if (audio_wav_parse_memory(bytes, byte_count, &info) != 0 ||
        info.sample_rate != target_sample_rate ||
        target_sample_rate != CK_AUDIO_WHISPER_SAMPLE_RATE ||
        start_frame < 0 ||
        start_frame % CK_AUDIO_WHISPER_HOP_LENGTH != 0 ||
        n_mels <= 0 || output_frames <= 0) {
        return -2;
    }
    float *samples = (float *)malloc((size_t)info.frames * sizeof(float));
    if (samples == NULL) {
        return -3;
    }
    const int decoded = audio_wav_decode_pcm16_mono_f32(
        bytes, byte_count, &info, samples, info.frames);
    if (decoded != info.frames) {
        free(samples);
        return -4;
    }

    memset(
        log_mel,
        0,
        (size_t)n_mels * (size_t)output_frames * sizeof(float));
    const int global_frames = info.frames / CK_AUDIO_WHISPER_HOP_LENGTH;
    const int start_feature = start_frame / CK_AUDIO_WHISPER_HOP_LENGTH;
    float maximum = -INFINITY;
    float power[CK_AUDIO_WHISPER_POWER_BINS];
    float fft_scratch[2 * CK_AUDIO_WHISPER_N_FFT];
    for (int frame = 0; frame < global_frames; ++frame) {
        audio_stft_power_fft400_frame_f32(
            samples,
            info.frames,
            frame,
            window,
            cos_table,
            sin_table,
            power,
            fft_scratch);
        for (int mel = 0; mel < n_mels; ++mel) {
            const float *filter =
                mel_filters + (size_t)mel * CK_AUDIO_WHISPER_POWER_BINS;
            float sum = 0.0f;
            for (int bin = 0; bin < CK_AUDIO_WHISPER_POWER_BINS; ++bin) {
                sum = fmaf(filter[bin], power[bin], sum);
            }
            const float value = log10f(fmaxf(sum, 1.0e-10f));
            maximum = fmaxf(maximum, value);
            const int output_frame = frame - start_feature;
            if (output_frame >= 0 && output_frame < output_frames) {
                log_mel[(size_t)mel * output_frames + output_frame] = value;
            }
        }
    }
    free(samples);
    if (!isfinite(maximum)) {
        return -5;
    }

    const int available = global_frames - start_feature;
    const int valid_frames =
        available < output_frames ? (available > 0 ? available : 0) : output_frames;
    const float floor = maximum - 8.0f;
    for (int mel = 0; mel < n_mels; ++mel) {
        float *output = log_mel + (size_t)mel * output_frames;
        for (int frame = 0; frame < valid_frames; ++frame) {
            output[frame] = (fmaxf(output[frame], floor) + 4.0f) / 4.0f;
        }
    }
    return valid_frames;
}

size_t audio_fastconformer_subsampling_workspace_bytes(
    int feature_frames,
    int feature_channels,
    int conv_channels,
    int kernel_size,
    int stride)
{
    if (feature_frames <= 0 || feature_channels <= 0 || conv_channels <= 0 ||
        kernel_size != 3 || stride != 2) {
        return 0;
    }
    const int padding = kernel_size / 2;
    const int stage_frames = conv_output_extent(
        feature_frames, kernel_size, stride, padding);
    const int stage_width = conv_output_extent(
        feature_channels, kernel_size, stride, padding);
    if (stage_frames <= 0 || stage_width <= 0) {
        return 0;
    }
    size_t elements = 0;
    size_t bytes = 0;
    if (checked_mul_size((size_t)stage_frames, (size_t)stage_width, &elements) != 0 ||
        checked_mul_size(elements, (size_t)conv_channels, &elements) != 0 ||
        checked_mul_size(elements, 2u * sizeof(float), &bytes) != 0) {
        return 0;
    }
    return bytes;
}

static void zero_subsampling_padding(
    float *value,
    int channels,
    int frames,
    int width,
    int live_frames)
{
    if (live_frames >= frames) {
        return;
    }
    const size_t row_bytes = (size_t)width * sizeof(float);
    for (int channel = 0; channel < channels; ++channel) {
        float *channel_data = value + (size_t)channel * (size_t)frames * (size_t)width;
        for (int frame = live_frames; frame < frames; ++frame) {
            memset(channel_data + (size_t)frame * (size_t)width, 0, row_bytes);
        }
    }
}

static void relu_subsampling_inplace(float *value, size_t elements)
{
    for (size_t index = 0; index < elements; ++index) {
        if (value[index] < 0.0f) {
            value[index] = 0.0f;
        }
    }
}

int audio_fastconformer_subsampling_f32(
    const float *features,
    const float *conv0_weight,
    const float *conv0_bias,
    const float *depthwise1_weight,
    const float *depthwise1_bias,
    const float *pointwise1_weight,
    const float *pointwise1_bias,
    const float *depthwise2_weight,
    const float *depthwise2_bias,
    const float *pointwise2_weight,
    const float *pointwise2_bias,
    const float *linear_weight,
    const float *linear_bias,
    float *output,
    void *workspace,
    size_t workspace_bytes,
    int feature_frames,
    int live_frames,
    int feature_channels,
    int conv_channels,
    int hidden_size,
    int kernel_size,
    int stride,
    int output_capacity_frames,
    int *output_frames)
{
    if (features == NULL || conv0_weight == NULL || conv0_bias == NULL ||
        depthwise1_weight == NULL || depthwise1_bias == NULL ||
        pointwise1_weight == NULL || pointwise1_bias == NULL ||
        depthwise2_weight == NULL || depthwise2_bias == NULL ||
        pointwise2_weight == NULL || pointwise2_bias == NULL ||
        linear_weight == NULL || linear_bias == NULL || output == NULL ||
        workspace == NULL || output_frames == NULL || feature_frames <= 0 ||
        live_frames <= 0 || live_frames > feature_frames || feature_channels <= 0 ||
        conv_channels <= 0 || hidden_size <= 0 || kernel_size != 3 || stride != 2 ||
        output_capacity_frames <= 0) {
        return -1;
    }

    const size_t required_workspace = audio_fastconformer_subsampling_workspace_bytes(
        feature_frames, feature_channels, conv_channels, kernel_size, stride);
    if (required_workspace == 0 || workspace_bytes < required_workspace) {
        return -2;
    }

    const int padding = kernel_size / 2;
    int heights[3];
    int widths[3];
    int live_heights[3];
    heights[0] = conv_output_extent(feature_frames, kernel_size, stride, padding);
    widths[0] = conv_output_extent(feature_channels, kernel_size, stride, padding);
    live_heights[0] = conv_output_extent(live_frames, kernel_size, stride, padding);
    for (int stage = 1; stage < 3; ++stage) {
        heights[stage] = conv_output_extent(heights[stage - 1], kernel_size, stride, padding);
        widths[stage] = conv_output_extent(widths[stage - 1], kernel_size, stride, padding);
        live_heights[stage] = conv_output_extent(
            live_heights[stage - 1], kernel_size, stride, padding);
    }
    if (heights[2] <= 0 || widths[2] <= 0 || live_heights[2] <= 0 ||
        output_capacity_frames < heights[2]) {
        return -3;
    }

    size_t stage0_elements = 0;
    if (checked_mul_size((size_t)conv_channels, (size_t)heights[0], &stage0_elements) != 0 ||
        checked_mul_size(stage0_elements, (size_t)widths[0], &stage0_elements) != 0) {
        return -4;
    }
    float *ping = (float *)workspace;
    float *pong = ping + stage0_elements;

    int status = audio_conv2d_whc_grouped_f32(
        features, conv0_weight, conv0_bias, ping,
        feature_channels, feature_frames, 1, conv_channels,
        kernel_size, kernel_size, stride, stride, padding, padding, 1,
        widths[0], heights[0]);
    if (status != 0) return -10;
    zero_subsampling_padding(ping, conv_channels, heights[0], widths[0], live_heights[0]);
    relu_subsampling_inplace(ping, stage0_elements);

    status = audio_conv2d_whc_grouped_f32(
        ping, depthwise1_weight, depthwise1_bias, pong,
        widths[0], heights[0], conv_channels, conv_channels,
        kernel_size, kernel_size, stride, stride, padding, padding, conv_channels,
        widths[1], heights[1]);
    if (status != 0) return -11;
    zero_subsampling_padding(pong, conv_channels, heights[1], widths[1], live_heights[1]);

    status = audio_conv2d_whc_grouped_f32(
        pong, pointwise1_weight, pointwise1_bias, ping,
        widths[1], heights[1], conv_channels, conv_channels,
        1, 1, 1, 1, 0, 0, 1, widths[1], heights[1]);
    if (status != 0) return -12;
    size_t stage1_elements = 0;
    if (checked_mul_size((size_t)conv_channels, (size_t)heights[1], &stage1_elements) != 0 ||
        checked_mul_size(stage1_elements, (size_t)widths[1], &stage1_elements) != 0) {
        return -4;
    }
    zero_subsampling_padding(ping, conv_channels, heights[1], widths[1], live_heights[1]);
    relu_subsampling_inplace(ping, stage1_elements);

    status = audio_conv2d_whc_grouped_f32(
        ping, depthwise2_weight, depthwise2_bias, pong,
        widths[1], heights[1], conv_channels, conv_channels,
        kernel_size, kernel_size, stride, stride, padding, padding, conv_channels,
        widths[2], heights[2]);
    if (status != 0) return -13;
    zero_subsampling_padding(pong, conv_channels, heights[2], widths[2], live_heights[2]);

    status = audio_conv2d_whc_grouped_f32(
        pong, pointwise2_weight, pointwise2_bias, ping,
        widths[2], heights[2], conv_channels, conv_channels,
        1, 1, 1, 1, 0, 0, 1, widths[2], heights[2]);
    if (status != 0) return -14;
    size_t final_elements = 0;
    if (checked_mul_size((size_t)conv_channels, (size_t)heights[2], &final_elements) != 0 ||
        checked_mul_size(final_elements, (size_t)widths[2], &final_elements) != 0) {
        return -4;
    }
    zero_subsampling_padding(ping, conv_channels, heights[2], widths[2], live_heights[2]);
    relu_subsampling_inplace(ping, final_elements);

    if (widths[2] > INT_MAX / conv_channels) return -4;
    const int flattened_width = conv_channels * widths[2];
    for (int frame = 0; frame < heights[2]; ++frame) {
        float *row = pong + (size_t)frame * (size_t)flattened_width;
        for (int channel = 0; channel < conv_channels; ++channel) {
            const float *source = ping +
                ((size_t)channel * (size_t)heights[2] + (size_t)frame) * (size_t)widths[2];
            memcpy(row + (size_t)channel * (size_t)widths[2], source,
                   (size_t)widths[2] * sizeof(float));
        }
    }

    gemm_nt_f32_llama_production_parallel_dispatch(
        pong, linear_weight, linear_bias, output,
        heights[2], hidden_size, flattened_width);
    *output_frames = heights[2];
    return 0;
}

typedef struct {
    const float *input;
    const float *weight;
    const float *bias;
    float *output;
    int input_channels;
    int output_channels;
    int input_frames;
    int kernel_size;
    int stride;
    int padding;
    int output_frames;
    int groups;
    int input_channels_per_group;
    int output_channels_per_group;
    int use_stride2_contiguous;
} ck_audio_conv1d_f32_args_t;

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 ck_audio_load_stride2_8(const float *input)
{
    const __m256i select_even = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    const __m256 lo = _mm256_permutevar8x32_ps(
        _mm256_loadu_ps(input), select_even);
    const __m256 hi = _mm256_permutevar8x32_ps(
        _mm256_loadu_ps(input + 8), select_even);
    return _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm256_castps256_ps128(lo)),
        _mm256_castps256_ps128(hi), 1);
}

#endif

static void ck_audio_conv1d_channel_major_f32_work(
    int ith,
    int nth,
    void *opaque)
{
    const ck_audio_conv1d_f32_args_t *args =
        (const ck_audio_conv1d_f32_args_t *)opaque;
    for (int out_channel = ith; out_channel < args->output_channels;
         out_channel += nth) {
        const int group = out_channel / args->output_channels_per_group;
        const int input_channel_offset = group * args->input_channels_per_group;
        const float *weight_channel = args->weight +
            (size_t)out_channel * args->input_channels_per_group * args->kernel_size;
        float *output_channel = args->output +
            (size_t)out_channel * args->output_frames;
        int out_frame = 0;
        const int interior_begin =
            (args->padding + args->stride - 1) / args->stride;
        for (; out_frame < interior_begin && out_frame < args->output_frames;
             ++out_frame) {
            float sum = args->bias != NULL ? args->bias[out_channel] : 0.0f;
            for (int local_channel = 0;
                 local_channel < args->input_channels_per_group;
                 ++local_channel) {
                const int in_channel = input_channel_offset + local_channel;
                const float *input_channel = args->input +
                    (size_t)in_channel * args->input_frames;
                const float *weight_row = weight_channel +
                    (size_t)local_channel * args->kernel_size;
                for (int kernel = 0; kernel < args->kernel_size; ++kernel) {
                    const int in_frame =
                        out_frame * args->stride + kernel - args->padding;
                    if (in_frame >= 0 && in_frame < args->input_frames) {
                        sum = fmaf(input_channel[in_frame], weight_row[kernel], sum);
                    }
                }
            }
            output_channel[out_frame] = sum;
        }
#if defined(__AVX2__) && defined(__FMA__)
        for (; out_frame + 7 < args->output_frames &&
               (out_frame + 7) * args->stride + args->kernel_size - 1 -
                   args->padding < args->input_frames;
             out_frame += 8) {
            __m256 sums = _mm256_set1_ps(
                args->bias != NULL ? args->bias[out_channel] : 0.0f);
            for (int local_channel = 0;
                 local_channel < args->input_channels_per_group;
                 ++local_channel) {
                const int in_channel = input_channel_offset + local_channel;
                const float *input_channel = args->input +
                    (size_t)in_channel * args->input_frames;
                const float *weight_row = weight_channel +
                    (size_t)local_channel * args->kernel_size;
                for (int kernel = 0; kernel < args->kernel_size; ++kernel) {
                    const int base =
                        out_frame * args->stride + kernel - args->padding;
                    __m256 samples;
                    if (args->stride == 1) {
                        samples = _mm256_loadu_ps(input_channel + base);
                    } else if (args->stride == 2 &&
                               args->use_stride2_contiguous &&
                               base + 15 < args->input_frames) {
                        samples = ck_audio_load_stride2_8(input_channel + base);
                    } else if (args->stride == 2) {
                        const __m256i indices = _mm256_setr_epi32(
                            base, base + 2, base + 4, base + 6,
                            base + 8, base + 10, base + 12, base + 14);
                        samples = _mm256_i32gather_ps(input_channel, indices, 4);
                    } else {
                        samples = _mm256_setr_ps(
                            input_channel[base],
                            input_channel[base + args->stride],
                            input_channel[base + 2 * args->stride],
                            input_channel[base + 3 * args->stride],
                            input_channel[base + 4 * args->stride],
                            input_channel[base + 5 * args->stride],
                            input_channel[base + 6 * args->stride],
                            input_channel[base + 7 * args->stride]);
                    }
                    sums = _mm256_fmadd_ps(
                        samples, _mm256_set1_ps(weight_row[kernel]), sums);
                }
            }
            _mm256_storeu_ps(output_channel + out_frame, sums);
        }
#endif
        for (; out_frame < args->output_frames; ++out_frame) {
            float sum = args->bias != NULL ? args->bias[out_channel] : 0.0f;
            for (int local_channel = 0;
                 local_channel < args->input_channels_per_group;
                 ++local_channel) {
                const int in_channel = input_channel_offset + local_channel;
                const float *input_channel = args->input +
                    (size_t)in_channel * args->input_frames;
                const float *weight_row = weight_channel +
                    (size_t)local_channel * args->kernel_size;
                for (int kernel = 0; kernel < args->kernel_size; ++kernel) {
                    const int in_frame =
                        out_frame * args->stride + kernel - args->padding;
                    if (in_frame >= 0 && in_frame < args->input_frames) {
                        sum = fmaf(input_channel[in_frame], weight_row[kernel], sum);
                    }
                }
            }
            output_channel[out_frame] = sum;
        }
    }
}

int audio_conv1d_channel_major_f32(
    const float *input,
    const float *weight,
    const float *bias,
    float *output,
    int input_channels,
    int output_channels,
    int input_frames,
    int kernel_size,
    int stride,
    int padding,
    int output_frames)
{
    return audio_conv1d_channel_major_grouped_f32(
        input, weight, bias, output, input_channels, output_channels,
        input_frames, kernel_size, stride, padding, 1, output_frames);
}

int audio_conv1d_channel_major_grouped_f32(
    const float *input,
    const float *weight,
    const float *bias,
    float *output,
    int input_channels,
    int output_channels,
    int input_frames,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int output_frames)
{
    if (input == NULL || weight == NULL || output == NULL) {
        return -1;
    }
    if (input_channels <= 0 || output_channels <= 0 || input_frames <= 0 ||
        kernel_size <= 0 || stride <= 0 || padding < 0 || groups <= 0 ||
        output_frames <= 0 || input_channels % groups != 0 ||
        output_channels % groups != 0) {
        return -2;
    }
    const int64_t padded_frames =
        (int64_t)input_frames + 2 * (int64_t)padding - kernel_size;
    if (padded_frames < 0 || padded_frames / stride + 1 > INT_MAX ||
        output_frames != (int)(padded_frames / stride + 1)) {
        return -3;
    }
    const char *disable_stride2 =
        getenv("CK_DISABLE_AUDIO_CONV_STRIDE2_CONTIGUOUS");
    ck_audio_conv1d_f32_args_t args = {
        .input = input,
        .weight = weight,
        .bias = bias,
        .output = output,
        .input_channels = input_channels,
        .output_channels = output_channels,
        .input_frames = input_frames,
        .kernel_size = kernel_size,
        .stride = stride,
        .padding = padding,
        .output_frames = output_frames,
        .groups = groups,
        .input_channels_per_group = input_channels / groups,
        .output_channels_per_group = output_channels / groups,
        .use_stride2_contiguous = !(
            disable_stride2 && disable_stride2[0] &&
            strcmp(disable_stride2, "0") != 0),
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > output_channels) active = output_channels;
    if (pool != NULL && active > 1) {
        ck_threadpool_dispatch_n(
            pool, active, ck_audio_conv1d_channel_major_f32_work, &args);
    } else {
        ck_audio_conv1d_channel_major_f32_work(0, 1, &args);
    }
    return 0;
}

typedef struct {
    const float *input;
    const float *weight;
    const float *bias;
    float *output;
    int input_width;
    int input_height;
    int input_channels;
    int output_channels;
    int kernel_width;
    int kernel_height;
    int stride_width;
    int stride_height;
    int padding_width;
    int padding_height;
    int groups;
    int output_width;
    int output_height;
    int use_width_simd;
    int pointwise_tiles;
} ck_audio_conv2d_whc_f32_args_t;

#if defined(__AVX512F__) && defined(__FMA__)
static inline float depthwise3x3_border(const ck_audio_conv2d_whc_f32_args_t *a,
                                      const float *in, const float *w,
                                      float sum, int iy, int ix)
{
    for (int ky = 0; ky < 3; ++ky) {
        const int y = iy + ky;
        if (y < 0 || y >= a->input_height) continue;
        const float *row = in+(size_t)y*a->input_width;
        for (int kx = 0; kx < 3; ++kx) {
            const int x = ix + kx;
            if (x >= 0 && x < a->input_width)
                sum = fmaf(row[x],w[3*ky+kx],sum);
        }
    }
    return sum;
}

static void depthwise3x3_worker(int ith, int nth, void *opaque)
{
    const ck_audio_conv2d_whc_f32_args_t *a = opaque;
    const int rows = a->output_channels*a->output_height;
    const int n = rows/nth, tail = rows%nth;
    const int begin = ith*n + (ith < tail ? ith : tail);
    const int end = begin + n + (ith < tail);
    const int iw = a->input_width, ow = a->output_width, sx = a->stride_width;
    const __m512i even = _mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    for (int row = begin; row < end; ++row) {
        const int c = row / a->output_height;
        const int iy = (row % a->output_height)*a->stride_height-a->padding_height;
        const int group = c/(a->output_channels/a->groups);
        const float *const in = a->input+(size_t)group*a->input_height*iw, *const w = a->weight+(size_t)c*9;
        float *out = a->output+(size_t)row*ow;
        const float bias = a->bias ? a->bias[c] : 0.0f;
        const __m512 init = _mm512_set1_ps(bias);
        const int first_row = iy < 0 ? -iy : 0;
        const int last_row = a->input_height-iy < 3 ? a->input_height-iy : 3;
        const float *src[3] = {NULL,NULL,NULL};
        __m512 wv[9];
        for (int k = first_row; k < last_row; ++k) {
            src[k] = in+(size_t)(iy+k)*iw;
            wv[3*k] = _mm512_set1_ps(w[3*k]);
            wv[3*k+1] = _mm512_set1_ps(w[3*k+1]);
            wv[3*k+2] = _mm512_set1_ps(w[3*k+2]);
        }
        int x = 0;
        for (; x < ow && x*sx < a->padding_width; ++x)
            out[x] = depthwise3x3_border(a,in,w,bias,iy,x*sx-a->padding_width);
        const int load_tail = sx == 1 ? 17 : 33;
        for (; ow-x >= 16 && x*sx-a->padding_width <= iw-1-load_tail; x += 16) {
            const int ix = x*sx-a->padding_width;
            __m512 accum = init;
            for (int k = first_row; k < last_row; ++k) {
                const float *p = src[k]+ix;
                if (sx == 1) {
                    accum = _mm512_fmadd_ps(_mm512_loadu_ps(p),wv[3*k],accum);
                    accum = _mm512_fmadd_ps(_mm512_loadu_ps(p+1),wv[3*k+1],accum);
                    accum = _mm512_fmadd_ps(_mm512_loadu_ps(p+2),wv[3*k+2],accum);
                } else {
                    for (int j = 0; j < 3; ++j) {
                        const __m512 values = _mm512_permutex2var_ps(
                            _mm512_loadu_ps(p+j),even,_mm512_loadu_ps(p+j+16));
                        accum = _mm512_fmadd_ps(values,wv[3*k+j],accum);
                    }
                }
            }
            _mm512_storeu_ps(out+x,accum);
        }
        for (; x < ow; ++x)
            out[x] = depthwise3x3_border(a,in,w,bias,iy,x*sx-a->padding_width);
    }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
enum { CK_POINTWISE_SPATIAL_TILE = 128, CK_POINTWISE_CHANNEL_TILE = 4 };

static void ck_audio_conv2d_pointwise_fma_tiles(int begin, int end, void *opaque)
{
    const ck_audio_conv2d_whc_f32_args_t *args = opaque;
    const int plane = args->output_width * args->output_height;
    const int ni = args->input_channels / args->groups;
    const int no = args->output_channels / args->groups;
    const int panels = (no - 1) / CK_POINTWISE_CHANNEL_TILE + 1;
    for (int tile = begin; tile < end; ++tile) {
        const int panel = tile / args->pointwise_tiles;
        const int group = panel / panels;
        const int channel = (panel % panels) * CK_POINTWISE_CHANNEL_TILE;
        const int start = (tile % args->pointwise_tiles) * CK_POINTWISE_SPATIAL_TILE;
        const int stop = plane - start < CK_POINTWISE_SPATIAL_TILE ? plane : start + CK_POINTWISE_SPATIAL_TILE;
        const int channels = no - channel < CK_POINTWISE_CHANNEL_TILE ? no - channel : CK_POINTWISE_CHANNEL_TILE;
        const int oc = group * no + channel;
        const float *in = args->input + (size_t)group * ni * plane;
        const float *w = args->weight + (size_t)oc * ni;
        float *out = args->output + (size_t)oc * plane;
        int s = start;
        if (channels == CK_POINTWISE_CHANNEL_TILE) {
            const __m256 b0 = _mm256_set1_ps(args->bias ? args->bias[oc] : 0.0f);
            const __m256 b1 = _mm256_set1_ps(args->bias ? args->bias[oc+1] : 0.0f);
            const __m256 b2 = _mm256_set1_ps(args->bias ? args->bias[oc+2] : 0.0f);
            const __m256 b3 = _mm256_set1_ps(args->bias ? args->bias[oc+3] : 0.0f);
            const float *w1 = w + ni, *w2 = w1 + ni, *w3 = w2 + ni;
            float *out1 = out + plane, *out2 = out1 + plane, *out3 = out2 + plane;
            for (; stop - s >= 16; s += 16) {
                __m256 a00=b0,a01=b0,a10=b1,a11=b1,a20=b2,a21=b2,a30=b3,a31=b3;
                const float *p = in + s;
                /* Reuse loads across output channels without changing each sum's order. */
                for (int k = 0; k < ni; ++k) {
                    const __m256 x0 = _mm256_loadu_ps(p), x1 = _mm256_loadu_ps(p+8);
                    __m256 v = _mm256_set1_ps(w[k]);
                    a00 = _mm256_fmadd_ps(x0,v,a00); a01 = _mm256_fmadd_ps(x1,v,a01);
                    v = _mm256_set1_ps(w1[k]);
                    a10 = _mm256_fmadd_ps(x0,v,a10); a11 = _mm256_fmadd_ps(x1,v,a11);
                    v = _mm256_set1_ps(w2[k]);
                    a20 = _mm256_fmadd_ps(x0,v,a20); a21 = _mm256_fmadd_ps(x1,v,a21);
                    v = _mm256_set1_ps(w3[k]);
                    a30 = _mm256_fmadd_ps(x0,v,a30); a31 = _mm256_fmadd_ps(x1,v,a31);
                    if (k + 1 < ni) p += plane;
                }
                _mm256_storeu_ps(out+s,a00); _mm256_storeu_ps(out+s+8,a01);
                _mm256_storeu_ps(out1+s,a10); _mm256_storeu_ps(out1+s+8,a11);
                _mm256_storeu_ps(out2+s,a20); _mm256_storeu_ps(out2+s+8,a21);
                _mm256_storeu_ps(out3+s,a30); _mm256_storeu_ps(out3+s+8,a31);
            }
        }
        for (int o = 0; o < channels; ++o) {
            const float bias = args->bias ? args->bias[oc+o] : 0.0f;
            const float *weight = w + (size_t)o * ni;
            float *dst = out + (size_t)o * plane;
            int x = s;
            for (; stop - x >= 8; x += 8) {
                __m256 sum = _mm256_set1_ps(bias);
                for (int k = 0; k < ni; ++k)
                    sum = _mm256_fmadd_ps(_mm256_loadu_ps(in+(size_t)k*plane+x),
                                          _mm256_set1_ps(weight[k]), sum);
                _mm256_storeu_ps(dst+x, sum);
            }
            for (; x < stop; ++x) {
                float sum = bias;
                for (int k = 0; k < ni; ++k)
                    sum = fmaf(in[(size_t)k*plane+x], weight[k], sum);
                dst[x] = sum;
            }
        }
    }
}
#endif

static void ck_audio_conv2d_whc_grouped_f32_range(
    int begin,
    int end,
    void *opaque)
{
    const ck_audio_conv2d_whc_f32_args_t *args =
        (const ck_audio_conv2d_whc_f32_args_t *)opaque;
    const int outputs_per_channel = args->output_width * args->output_height;
    const int input_channels_per_group = args->input_channels / args->groups;
    const int output_channels_per_group = args->output_channels / args->groups;
    int index = begin;
    while (index < end) {
        const int output_channel = index / outputs_per_channel;
        const int spatial = index - output_channel * outputs_per_channel;
        const int output_y = spatial / args->output_width;
        const int output_x = spatial - output_y * args->output_width;
        const int group = output_channel / output_channels_per_group;
        const int input_channel_begin = group * input_channels_per_group;
#if defined(__AVX2__) && defined(__FMA__)
        const int input_x_begin = output_x * args->stride_width - args->padding_width;
        const int vector_tail = args->stride_width == 1 ? 7 : 15;
        if (args->use_width_simd && args->stride_width <= 2 &&
            args->output_width - output_x >= 8 && end - index >= 8 &&
            input_x_begin >= 0 && input_x_begin <= args->input_width &&
            args->kernel_width <= args->input_width - input_x_begin &&
            vector_tail <= args->input_width - input_x_begin - args->kernel_width) {
            __m256 sums = _mm256_set1_ps(
                args->bias != NULL ? args->bias[output_channel] : 0.0f);
            const __m256i even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
            for (int input_channel_offset = 0;
                 input_channel_offset < input_channels_per_group;
                 ++input_channel_offset) {
                const int input_channel =
                    input_channel_begin + input_channel_offset;
                for (int kernel_y = 0; kernel_y < args->kernel_height; ++kernel_y) {
                    const int input_y =
                        output_y * args->stride_height + kernel_y -
                        args->padding_height;
                    if (input_y < 0 || input_y >= args->input_height) {
                        continue;
                    }
                    for (int kernel_x = 0; kernel_x < args->kernel_width; ++kernel_x) {
                        const size_t input_index =
                            ((size_t)input_channel * args->input_height + input_y) *
                            args->input_width + input_x_begin + kernel_x;
                        const size_t weight_index =
                            (((size_t)output_channel * input_channels_per_group +
                              input_channel_offset) * args->kernel_height + kernel_y) *
                            args->kernel_width + kernel_x;
                        const float *src = args->input + input_index;
                        __m256 samples = _mm256_loadu_ps(src);
                        if (args->stride_width == 2) {
                            const __m256 low = _mm256_permutevar8x32_ps(samples, even);
                            const __m256 high = _mm256_permutevar8x32_ps(_mm256_loadu_ps(src + 8), even);
                            samples = _mm256_permute2f128_ps(low, high, 0x20);
                        }
                        sums = _mm256_fmadd_ps(
                            samples,
                            _mm256_set1_ps(args->weight[weight_index]), sums);
                    }
                }
            }
            _mm256_storeu_ps(args->output + index, sums);
            index += 8;
            continue;
        }
#endif
        float sum = args->bias != NULL ? args->bias[output_channel] : 0.0f;
        for (int input_channel_offset = 0;
             input_channel_offset < input_channels_per_group;
             ++input_channel_offset) {
            const int input_channel = input_channel_begin + input_channel_offset;
            for (int kernel_y = 0; kernel_y < args->kernel_height; ++kernel_y) {
                const int input_y = output_y * args->stride_height + kernel_y -
                    args->padding_height;
                if (input_y < 0 || input_y >= args->input_height) {
                    continue;
                }
                for (int kernel_x = 0; kernel_x < args->kernel_width; ++kernel_x) {
                    const int input_x = output_x * args->stride_width + kernel_x -
                        args->padding_width;
                    if (input_x < 0 || input_x >= args->input_width) {
                        continue;
                    }
                    const size_t input_index =
                        ((size_t)input_channel * args->input_height + input_y) *
                        args->input_width + input_x;
                    const size_t weight_index =
                        (((size_t)output_channel * input_channels_per_group +
                          input_channel_offset) * args->kernel_height + kernel_y) *
                        args->kernel_width + kernel_x;
                    sum = fmaf(args->input[input_index], args->weight[weight_index], sum);
                }
            }
        }
        args->output[index] = sum;
        ++index;
    }
}

int audio_conv2d_whc_grouped_f32(
    const float *input,
    const float *weight,
    const float *bias,
    float *output,
    int input_width,
    int input_height,
    int input_channels,
    int output_channels,
    int kernel_width,
    int kernel_height,
    int stride_width,
    int stride_height,
    int padding_width,
    int padding_height,
    int groups,
    int output_width,
    int output_height)
{
    if (input == NULL || weight == NULL || output == NULL) {
        return -1;
    }
    if (input_width <= 0 || input_height <= 0 || input_channels <= 0 ||
        output_channels <= 0 || kernel_width <= 0 || kernel_height <= 0 ||
        stride_width <= 0 || stride_height <= 0 || padding_width < 0 ||
        padding_height < 0 || groups <= 0 || output_width <= 0 ||
        output_height <= 0 || input_channels % groups != 0 ||
        output_channels % groups != 0) {
        return -2;
    }
    const int64_t padded_width = (int64_t)input_width + 2 * (int64_t)padding_width;
    const int64_t padded_height = (int64_t)input_height + 2 * (int64_t)padding_height;
    if (padded_width > INT_MAX || padded_height > INT_MAX ||
        padded_width < kernel_width || padded_height < kernel_height ||
        output_width != (padded_width - kernel_width) / stride_width + 1 ||
        output_height != (padded_height - kernel_height) / stride_height + 1 ||
        output_width > INT_MAX / output_height ||
        output_channels > INT_MAX / (output_width * output_height)) {
        return -3;
    }
    ck_audio_conv2d_whc_f32_args_t args = {
        .input = input,
        .weight = weight,
        .bias = bias,
        .output = output,
        .input_width = input_width,
        .input_height = input_height,
        .input_channels = input_channels,
        .output_channels = output_channels,
        .kernel_width = kernel_width,
        .kernel_height = kernel_height,
        .stride_width = stride_width,
        .stride_height = stride_height,
        .padding_width = padding_width,
        .padding_height = padding_height,
        .groups = groups,
        .output_width = output_width,
        .output_height = output_height,
        .use_width_simd = 1,
    };
    const char *disable_width_simd = getenv("CK_AUDIO_DISABLE_CONV2D_WIDTH_SIMD");
    if (disable_width_simd != NULL && disable_width_simd[0] != '\0' &&
        strcmp(disable_width_simd, "0") != 0) {
        args.use_width_simd = 0;
    }
    const int output_elements = output_channels * output_height * output_width;
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_get_num_threads() : 1;
    if (pool && active > ck_threadpool_capacity(pool)) {
        active = ck_threadpool_capacity(pool);
    }
#if defined(__AVX512F__) && defined(__FMA__)
    if (args.use_width_simd && kernel_height == 3 && kernel_width == 3 &&
        input_channels / groups == 1 && stride_width <= 2 && stride_height <= 2 &&
        padding_width <= 1 && padding_height <= 1 && output_width >= 16) {
        const int rows = output_channels*output_height;
        if (active > rows) active = rows;
        if (pool && active > 1) ck_threadpool_dispatch_n(pool,active,depthwise3x3_worker,&args);
        else depthwise3x3_worker(0,1,&args);
        return 0;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (args.use_width_simd && kernel_width == 1 && kernel_height == 1 &&
        stride_width == 1 && stride_height == 1 && padding_width == 0 && padding_height == 0 &&
        output_width * output_height >= 16) {
        args.pointwise_tiles = (output_width * output_height - 1) / CK_POINTWISE_SPATIAL_TILE + 1;
        const int panels = (output_channels / groups - 1) / CK_POINTWISE_CHANNEL_TILE + 1;
        const int jobs = args.pointwise_tiles * panels * groups;
        if (active > jobs) active = jobs;
        if (pool && active > 1) {
            ck_threadpool_parallel_for_n(pool, active, 0, jobs, 1, ck_audio_conv2d_pointwise_fma_tiles, &args);
        } else {
            ck_audio_conv2d_pointwise_fma_tiles(0, jobs, &args);
        }
        return 0;
    }
#endif
    if (active > output_elements) {
        active = output_elements;
    }
    if (pool != NULL && active > 1) {
        const int grain = output_width > 0 ? output_width : 1;
        ck_threadpool_parallel_for_n(
            pool, active, 0, output_elements, grain,
            ck_audio_conv2d_whc_grouped_f32_range, &args);
    } else {
        ck_audio_conv2d_whc_grouped_f32_range(0, output_elements, &args);
    }
    return 0;
}

typedef struct {
    const float *value;
    const float *gate;
    float *output;
} ck_audio_glu_split_f32_args_t;

static void ck_audio_glu_split_f32_range(int begin, int end, void *opaque)
{
    const ck_audio_glu_split_f32_args_t *args =
        (const ck_audio_glu_split_f32_args_t *)opaque;
    for (int index = begin; index < end; ++index) {
        const float gate = args->gate[index];
        const float sigmoid = 1.0f / (1.0f + expf(-gate));
        args->output[index] = args->value[index] * sigmoid;
    }
}

int audio_glu_split_channel_major_f32(
    const float *input,
    float *output,
    int channels,
    int frames)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0) {
        return -2;
    }
    const int elements = channels * frames;
    ck_audio_glu_split_f32_args_t args = {
        .value = input,
        .gate = input + elements,
        .output = output,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > elements) {
        active = elements;
    }
    if (pool != NULL && active > 1) {
        ck_threadpool_parallel_for_n(
            pool, active, 0, elements, 256,
            ck_audio_glu_split_f32_range, &args);
    } else {
        ck_audio_glu_split_f32_range(0, elements, &args);
    }
    return 0;
}

typedef struct {
    const float *raw_scores;
    float *scores;
    int query_frames;
    int raw_key_frames;
} ck_audio_relative_shift_f32_args_t;

static void ck_audio_relative_shift_f32_range(
    int begin, int end, void *opaque)
{
    const ck_audio_relative_shift_f32_args_t *args =
        (const ck_audio_relative_shift_f32_args_t *)opaque;
    const int frames = args->query_frames;
    const int raw_frames = args->raw_key_frames;
    for (int row = begin; row < end; ++row) {
        const int query = row % frames;
        const float *raw = args->raw_scores + (size_t)row * raw_frames;
        float *output = args->scores + (size_t)row * frames;
        const int origin = frames - 1 - query;
        for (int key = 0; key < frames; ++key) {
            output[key] = raw[origin + key];
        }
    }
}

int audio_relative_shift_f32(
    const float *raw_scores,
    float *scores,
    int heads,
    int query_frames)
{
    if (raw_scores == NULL || scores == NULL) {
        return -1;
    }
    if (heads <= 0 || query_frames <= 0) {
        return -2;
    }
    const int rows = heads * query_frames;
    ck_audio_relative_shift_f32_args_t args = {
        .raw_scores = raw_scores,
        .scores = scores,
        .query_frames = query_frames,
        .raw_key_frames = 2 * query_frames - 1,
    };
    ck_threadpool_t *pool = ck_threadpool_global();
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    if (active > rows) {
        active = rows;
    }
    if (pool != NULL && active > 1) {
        ck_threadpool_parallel_for_n(
            pool, active, 0, rows, 1,
            ck_audio_relative_shift_f32_range, &args);
    } else {
        ck_audio_relative_shift_f32_range(0, rows, &args);
    }
    return 0;
}

typedef struct {
    const float *query;
    const float *key;
    const float *value;
    const float *relative_key;
    const float *bias_u;
    const float *bias_v;
    float *output;
    float *scores_scratch;
    ck_threadpool_t *pool;
    int frames;
    int heads;
    int head_dim;
    int channels;
    float scale;
} ck_audio_conformer_relative_attention_f32_args_t;

static void ck_audio_conformer_relative_attention_f32_row_range(
    int begin,
    int end,
    void *opaque)
{
    const ck_audio_conformer_relative_attention_f32_args_t *args =
        (const ck_audio_conformer_relative_attention_f32_args_t *)opaque;
    int scratch_slot = args->pool
        ? ck_threadpool_thread_id(args->pool) : 0;
    if (scratch_slot < 0) scratch_slot = 0;
    float *scores = args->scores_scratch +
        (size_t)scratch_slot * (size_t)args->frames;
    for (int row = begin; row < end; ++row) {
        const int head = row / args->frames;
        const int query_frame = row % args->frames;
        const int head_offset = head * args->head_dim;
        const float *u = args->bias_u + head_offset;
        const float *v = args->bias_v + head_offset;
        const float *q = args->query +
            (size_t)query_frame * args->channels + head_offset;
        float maximum = -INFINITY;
        for (int key_frame = 0; key_frame < args->frames; ++key_frame) {
            const float *k = args->key +
                (size_t)key_frame * args->channels + head_offset;
            const int relative_frame =
                args->frames - 1 + key_frame - query_frame;
            const float *r = args->relative_key +
                (size_t)relative_frame * args->channels + head_offset;
            float content = 0.0f;
            float position = 0.0f;
            for (int dim = 0; dim < args->head_dim; ++dim) {
                content += (q[dim] + u[dim]) * k[dim];
                position += (q[dim] + v[dim]) * r[dim];
            }
            const float score = (content + position) * args->scale;
            scores[key_frame] = score;
            if (score > maximum) {
                maximum = score;
            }
        }
        float denominator = 0.0f;
        for (int key_frame = 0; key_frame < args->frames; ++key_frame) {
            const float probability = expf(scores[key_frame] - maximum);
            scores[key_frame] = probability;
            denominator += probability;
        }
        const float inverse_denominator = 1.0f / denominator;
        float *out = args->output +
            (size_t)query_frame * args->channels + head_offset;
        for (int dim = 0; dim < args->head_dim; ++dim) {
            float sum = 0.0f;
            for (int key_frame = 0; key_frame < args->frames; ++key_frame) {
                const float *value_row = args->value +
                    (size_t)key_frame * args->channels + head_offset;
                sum += scores[key_frame] * inverse_denominator * value_row[dim];
            }
            out[dim] = sum;
        }
    }
}

/* Every row traverses the same number of keys. Assign contiguous rows so
 * each active worker owns a nonempty range even on a busy shared host. */
static void ck_audio_conformer_relative_attention_worker(int ith, int nth, void *opaque)
{
    const ck_audio_conformer_relative_attention_f32_args_t *args = opaque;
    const int64_t rows = (int64_t)args->heads * args->frames;
    ck_audio_conformer_relative_attention_f32_row_range(
        (int)(rows * ith / nth), (int)(rows * (ith + 1) / nth), opaque);
}

int audio_conformer_relative_attention_f32(
    const float *query,
    const float *key,
    const float *value,
    const float *relative_key,
    const float *bias_u,
    const float *bias_v,
    float *output,
    int frames,
    int heads,
    int head_dim,
    float scale,
    float *scores_scratch,
    size_t scores_scratch_bytes)
{
    if (query == NULL || key == NULL || value == NULL || relative_key == NULL ||
        bias_u == NULL || bias_v == NULL || output == NULL ||
        scores_scratch == NULL) {
        return -1;
    }
    if (frames <= 0 || frames > (INT_MAX / 2) + 1 || heads <= 0 ||
        head_dim <= 0 || heads > INT_MAX / head_dim ||
        heads > INT_MAX / frames || !isfinite(scale) || scale <= 0.0f) {
        return -2;
    }
    if ((size_t)frames > SIZE_MAX / (size_t)heads ||
        (size_t)frames * (size_t)heads > SIZE_MAX / sizeof(float) ||
        scores_scratch_bytes <
            (size_t)frames * (size_t)heads * sizeof(float)) {
        return -3;
    }
    const int channels = heads * head_dim;
    ck_threadpool_t *pool = ck_threadpool_global();
    ck_audio_conformer_relative_attention_f32_args_t args = {
        .query = query,
        .key = key,
        .value = value,
        .relative_key = relative_key,
        .bias_u = bias_u,
        .bias_v = bias_v,
        .output = output,
        .scores_scratch = scores_scratch,
        .pool = pool,
        .frames = frames,
        .heads = heads,
        .head_dim = head_dim,
        .channels = channels,
        .scale = scale,
    };
    int active = pool ? ck_threadpool_n_threads(pool) : 1;
    const size_t scratch_slots = scores_scratch_bytes /
        ((size_t)frames * sizeof(float));
    const int rows = heads * frames;
    if ((size_t)active > scratch_slots) active = (int)scratch_slots;
    if (active > rows) active = rows;
    if (pool != NULL && active > 1) {
        ck_threadpool_dispatch_n(
            pool, active, ck_audio_conformer_relative_attention_worker, &args);
    } else {
        ck_audio_conformer_relative_attention_f32_row_range(0, rows, &args);
    }
    return 0;
}

int audio_transpose_channel_to_token_f32(
    const float *input,
    float *output,
    int channels,
    int frames)
{
    if (input == NULL || output == NULL) {
        return -1;
    }
    if (channels <= 0 || frames <= 0) {
        return -2;
    }
    for (int frame = 0; frame < frames; ++frame) {
        for (int channel = 0; channel < channels; ++channel) {
            output[(size_t)frame * channels + channel] =
                input[(size_t)channel * frames + frame];
        }
    }
    return 0;
}

int audio_scaled_residual_add_f32(
    const float *residual,
    const float *branch,
    float scale,
    float *output,
    size_t elements)
{
    if (residual == NULL || branch == NULL || output == NULL) {
        return -1;
    }
    if (elements == 0 || !isfinite(scale)) {
        return -2;
    }
    for (size_t index = 0; index < elements; ++index) {
        /* Preserve the pinned elementwise multiply then add cast boundary. */
        volatile float scaled = branch[index] * scale;
        output[index] = residual[index] + scaled;
    }
    return 0;
}

static size_t audio_fastconformer_block_workspace_bytes_for_score_slots(
    int frames,
    int hidden_size,
    int intermediate_size,
    int heads,
    size_t score_slots)
{
    if (frames <= 0 || frames > (INT_MAX / 2) + 1 || hidden_size <= 0 ||
        intermediate_size <= 0 || heads <= 0 || hidden_size % heads != 0 ||
        score_slots < (size_t)heads) {
        return 0;
    }
    size_t token_elements = 0;
    size_t ff_elements = 0;
    size_t relative_elements = 0;
    size_t doubled_token_elements = 0;
    size_t score_elements = 0;
    if (checked_mul_size((size_t)frames, (size_t)hidden_size, &token_elements) != 0 ||
        checked_mul_size((size_t)frames, (size_t)intermediate_size, &ff_elements) != 0 ||
        checked_mul_size((size_t)(2 * frames - 1), (size_t)hidden_size,
                         &relative_elements) != 0 ||
        checked_mul_size(token_elements, 2u, &doubled_token_elements) != 0 ||
        checked_mul_size(score_slots, (size_t)frames, &score_elements) != 0) {
        return 0;
    }
    size_t large_elements = ff_elements;
    if (relative_elements > large_elements) large_elements = relative_elements;
    if (doubled_token_elements > large_elements) {
        large_elements = doubled_token_elements;
    }
    size_t total_elements = 0;
    size_t token_buffers = 0;
    if (checked_mul_size(token_elements, 5u, &token_buffers) != 0 ||
        checked_add_size(token_buffers, large_elements, &total_elements) != 0 ||
        checked_add_size(total_elements, score_elements, &total_elements) != 0 ||
        checked_mul_size(total_elements, sizeof(float), &total_elements) != 0) {
        return 0;
    }
    return total_elements;
}

size_t audio_fastconformer_block_workspace_bytes(
    int frames,
    int hidden_size,
    int intermediate_size,
    int heads)
{
    ck_threadpool_t *pool = ck_threadpool_global();
    const int requested_threads = pool ? ck_threadpool_n_threads(pool) : 1;
    const size_t score_slots = (size_t)(requested_threads > heads
        ? requested_threads : heads);
    return audio_fastconformer_block_workspace_bytes_for_score_slots(
        frames, hidden_size, intermediate_size, heads, score_slots);
}

int audio_fastconformer_block_f32(
    const float *input,
    const float *relative_positions,
    const float *ff1_norm_weight,
    const float *ff1_norm_bias,
    const float *ff1_up_weight,
    const float *ff1_up_bias,
    const float *ff1_down_weight,
    const float *ff1_down_bias,
    const float *attn_norm_weight,
    const float *attn_norm_bias,
    const float *q_weight,
    const float *q_bias,
    const float *k_weight,
    const float *k_bias,
    const float *v_weight,
    const float *v_bias,
    const float *relative_weight,
    const float *attn_bias_u,
    const float *attn_bias_v,
    const float *attn_out_weight,
    const float *attn_out_bias,
    const float *conv_norm_weight,
    const float *conv_norm_bias,
    const float *conv_pw1_weight,
    const float *conv_pw1_bias,
    const float *conv_dw_weight,
    const float *conv_dw_bias,
    const float *conv_bn_mean,
    const float *conv_bn_variance,
    const float *conv_bn_weight,
    const float *conv_bn_bias,
    const float *conv_pw2_weight,
    const float *conv_pw2_bias,
    const float *ff2_norm_weight,
    const float *ff2_norm_bias,
    const float *ff2_up_weight,
    const float *ff2_up_bias,
    const float *ff2_down_weight,
    const float *ff2_down_bias,
    const float *out_norm_weight,
    const float *out_norm_bias,
    float *output,
    void *workspace,
    size_t workspace_bytes,
    int frames,
    int hidden_size,
    int intermediate_size,
    int heads,
    int head_dim,
    int conv_kernel_size,
    float layer_norm_epsilon,
    float batch_norm_epsilon)
{
    if (input == NULL || relative_positions == NULL ||
        ff1_norm_weight == NULL || ff1_norm_bias == NULL ||
        ff1_up_weight == NULL || ff1_down_weight == NULL ||
        attn_norm_weight == NULL || attn_norm_bias == NULL ||
        q_weight == NULL || k_weight == NULL || v_weight == NULL ||
        relative_weight == NULL || attn_bias_u == NULL || attn_bias_v == NULL ||
        attn_out_weight == NULL || conv_norm_weight == NULL ||
        conv_norm_bias == NULL || conv_pw1_weight == NULL ||
        conv_dw_weight == NULL || conv_bn_mean == NULL ||
        conv_bn_variance == NULL || conv_bn_weight == NULL ||
        conv_bn_bias == NULL || conv_pw2_weight == NULL ||
        ff2_norm_weight == NULL || ff2_norm_bias == NULL ||
        ff2_up_weight == NULL || ff2_down_weight == NULL ||
        out_norm_weight == NULL || out_norm_bias == NULL || output == NULL ||
        workspace == NULL) {
        return -1;
    }
    if (frames <= 0 || hidden_size <= 0 || intermediate_size <= 0 ||
        heads <= 0 || head_dim <= 0 || heads > INT_MAX / head_dim ||
        heads * head_dim != hidden_size || conv_kernel_size <= 0 ||
        (conv_kernel_size & 1) == 0 || !isfinite(layer_norm_epsilon) ||
        layer_norm_epsilon <= 0.0f || !isfinite(batch_norm_epsilon) ||
        batch_norm_epsilon <= 0.0f) {
        return -2;
    }
    const size_t minimum_workspace =
        audio_fastconformer_block_workspace_bytes_for_score_slots(
            frames, hidden_size, intermediate_size, heads, (size_t)heads);
    if (minimum_workspace == 0 || workspace_bytes < minimum_workspace) {
        return -3;
    }

    const size_t token_elements = (size_t)frames * (size_t)hidden_size;
    const size_t ff_elements = (size_t)frames * (size_t)intermediate_size;
    const size_t relative_elements =
        (size_t)(2 * frames - 1) * (size_t)hidden_size;
    const size_t doubled_token_elements = 2u * token_elements;
    size_t large_elements = ff_elements;
    if (relative_elements > large_elements) large_elements = relative_elements;
    if (doubled_token_elements > large_elements) {
        large_elements = doubled_token_elements;
    }

    float *cursor = (float *)workspace;
    float *norm = cursor;
    cursor += token_elements;
    float *large = cursor;
    cursor += large_elements;
    float *buffer2 = cursor;
    cursor += token_elements;
    float *buffer3 = cursor;
    cursor += token_elements;
    float *buffer4 = cursor;
    cursor += token_elements;
    float *buffer5 = cursor;
    cursor += token_elements;
    float *scores = cursor;
    const size_t scores_offset = (size_t)(
        (unsigned char *)scores - (unsigned char *)workspace);

    memcpy(output, input, token_elements * sizeof(float));

    layernorm_naive_serial_matched_precision(
        output, ff1_norm_weight, ff1_norm_bias, norm, NULL, NULL,
        frames, hidden_size, layer_norm_epsilon);
    gemm_nt_f32_llama_production_parallel_dispatch(
        norm, ff1_up_weight, ff1_up_bias, large,
        frames, intermediate_size, hidden_size);
    recurrent_silu_forward(large, large, frames, intermediate_size);
    gemm_nt_f32_llama_production_parallel_dispatch(
        large, ff1_down_weight, ff1_down_bias, buffer2,
        frames, hidden_size, intermediate_size);
    if (audio_scaled_residual_add_f32(
            output, buffer2, 0.5f, output, token_elements) != 0) {
        return -10;
    }

    layernorm_naive_serial_matched_precision(
        output, attn_norm_weight, attn_norm_bias, norm, NULL, NULL,
        frames, hidden_size, layer_norm_epsilon);
    gemm_nt_f32_llama_production_parallel_dispatch(
        norm, q_weight, q_bias, buffer2, frames, hidden_size, hidden_size);
    gemm_nt_f32_llama_production_parallel_dispatch(
        norm, k_weight, k_bias, buffer3, frames, hidden_size, hidden_size);
    gemm_nt_f32_llama_production_parallel_dispatch(
        norm, v_weight, v_bias, buffer4, frames, hidden_size, hidden_size);
    gemm_nt_f32_llama_production_parallel_dispatch(
        relative_positions, relative_weight, NULL, large,
        2 * frames - 1, hidden_size, hidden_size);
    if (audio_conformer_relative_attention_f32(
            buffer2, buffer3, buffer4, large, attn_bias_u, attn_bias_v,
            buffer5, frames, heads, head_dim, 1.0f / sqrtf((float)head_dim),
            scores, workspace_bytes - scores_offset) != 0) {
        return -11;
    }
    gemm_nt_f32_llama_production_parallel_dispatch(
        buffer5, attn_out_weight, attn_out_bias, norm,
        frames, hidden_size, hidden_size);
    if (audio_scaled_residual_add_f32(
            output, norm, 1.0f, output, token_elements) != 0) {
        return -12;
    }

    layernorm_naive_serial_matched_precision(
        output, conv_norm_weight, conv_norm_bias, norm, NULL, NULL,
        frames, hidden_size, layer_norm_epsilon);
    for (int frame = 0; frame < frames; ++frame) {
        for (int channel = 0; channel < hidden_size; ++channel) {
            buffer2[(size_t)channel * (size_t)frames + (size_t)frame] =
                norm[(size_t)frame * (size_t)hidden_size + (size_t)channel];
        }
    }
    if (audio_conv1d_channel_major_grouped_f32(
            buffer2, conv_pw1_weight, conv_pw1_bias, large,
            hidden_size, 2 * hidden_size, frames, 1, 1, 0, 1, frames) != 0 ||
        audio_glu_split_channel_major_f32(
            large, buffer3, hidden_size, frames) != 0 ||
        audio_conv1d_channel_major_grouped_f32(
            buffer3, conv_dw_weight, conv_dw_bias, buffer4,
            hidden_size, hidden_size, frames, conv_kernel_size, 1,
            conv_kernel_size / 2, hidden_size, frames) != 0 ||
        audio_batch_norm_inference_channel_major_f32(
            buffer4, conv_bn_mean, conv_bn_variance, conv_bn_weight,
            conv_bn_bias, buffer5, hidden_size, frames,
            batch_norm_epsilon) != 0) {
        return -13;
    }
    recurrent_silu_forward(buffer5, buffer5, hidden_size, frames);
    if (audio_conv1d_channel_major_grouped_f32(
            buffer5, conv_pw2_weight, conv_pw2_bias, buffer3,
            hidden_size, hidden_size, frames, 1, 1, 0, 1, frames) != 0) {
        return -14;
    }
    for (int frame = 0; frame < frames; ++frame) {
        for (int channel = 0; channel < hidden_size; ++channel) {
            norm[(size_t)frame * (size_t)hidden_size + (size_t)channel] =
                buffer3[(size_t)channel * (size_t)frames + (size_t)frame];
        }
    }
    if (audio_scaled_residual_add_f32(
            output, norm, 1.0f, output, token_elements) != 0) {
        return -15;
    }

    layernorm_naive_serial_matched_precision(
        output, ff2_norm_weight, ff2_norm_bias, norm, NULL, NULL,
        frames, hidden_size, layer_norm_epsilon);
    gemm_nt_f32_llama_production_parallel_dispatch(
        norm, ff2_up_weight, ff2_up_bias, large,
        frames, intermediate_size, hidden_size);
    recurrent_silu_forward(large, large, frames, intermediate_size);
    gemm_nt_f32_llama_production_parallel_dispatch(
        large, ff2_down_weight, ff2_down_bias, buffer2,
        frames, hidden_size, intermediate_size);
    if (audio_scaled_residual_add_f32(
            output, buffer2, 0.5f, output, token_elements) != 0) {
        return -16;
    }
    layernorm_naive_serial_matched_precision(
        output, out_norm_weight, out_norm_bias, norm, NULL, NULL,
        frames, hidden_size, layer_norm_epsilon);
    memcpy(output, norm, token_elements * sizeof(float));
    return 0;
}

int audio_argmax_first_f32(const float *values, int elements, int *selected)
{
    if (values == NULL || selected == NULL) {
        return -1;
    }
    if (elements <= 0) {
        return -2;
    }
    if (!isfinite(values[0])) {
        return -3;
    }
    int best = 0;
    float maximum = values[0];
    for (int index = 1; index < elements; ++index) {
        if (!isfinite(values[index])) {
            return -3;
        }
        if (values[index] > maximum) {
            maximum = values[index];
            best = index;
        }
    }
    *selected = best;
    return 0;
}

int audio_whisper_stft_power_reference_f32(
    const float *samples,
    int n_samples,
    float *power,
    int n_frames)
{
    if (samples == NULL || power == NULL) {
        return -1;
    }
    if (n_samples <= CK_AUDIO_WHISPER_N_FFT / 2 || n_frames <= 0) {
        return -2;
    }
    if (n_frames != n_samples / CK_AUDIO_WHISPER_HOP_LENGTH) {
        return -3;
    }

    const int center = CK_AUDIO_WHISPER_N_FFT / 2;
    for (int frame = 0; frame < n_frames; ++frame) {
        for (int bin = 0; bin < CK_AUDIO_WHISPER_POWER_BINS; ++bin) {
            float real = 0.0f;
            float imag = 0.0f;
            for (int sample = 0; sample < CK_AUDIO_WHISPER_N_FFT; ++sample) {
                const int source = reflect_index(
                    frame * CK_AUDIO_WHISPER_HOP_LENGTH + sample - center,
                    n_samples);
                const float window = 0.5f - 0.5f * cosf(
                    2.0f * CK_AUDIO_PI_F * (float)sample /
                    (float)CK_AUDIO_WHISPER_N_FFT);
                const float value = samples[source] * window;
                const float angle = -2.0f * CK_AUDIO_PI_F *
                    (float)(bin * sample) / (float)CK_AUDIO_WHISPER_N_FFT;
                real = fmaf(value, cosf(angle), real);
                imag = fmaf(value, sinf(angle), imag);
            }
            power[(size_t)frame * CK_AUDIO_WHISPER_POWER_BINS + bin] =
                fmaf(real, real, imag * imag);
        }
    }
    return 0;
}

int audio_whisper_log_mel_from_power_reference_f32(
    const float *power,
    const float *mel_filters,
    int n_mels,
    int n_frames,
    float *log_mel)
{
    if (power == NULL || mel_filters == NULL || log_mel == NULL) {
        return -1;
    }
    if (n_mels <= 0 || n_frames <= 0) {
        return -2;
    }

    float maximum = -INFINITY;
    for (int mel = 0; mel < n_mels; ++mel) {
        const float *filter = mel_filters + (size_t)mel * CK_AUDIO_WHISPER_POWER_BINS;
        float *output = log_mel + (size_t)mel * n_frames;
        for (int frame = 0; frame < n_frames; ++frame) {
            const float *spectrum = power + (size_t)frame * CK_AUDIO_WHISPER_POWER_BINS;
            float sum = 0.0f;
            for (int bin = 0; bin < CK_AUDIO_WHISPER_POWER_BINS; ++bin) {
                sum = fmaf(filter[bin], spectrum[bin], sum);
            }
            const float value = log10f(fmaxf(sum, 1.0e-10f));
            output[frame] = value;
            maximum = fmaxf(maximum, value);
        }
    }

    const float floor = maximum - 8.0f;
    for (int mel = 0; mel < n_mels; ++mel) {
        float *output = log_mel + (size_t)mel * n_frames;
        for (int frame = 0; frame < n_frames; ++frame) {
            output[frame] = (fmaxf(output[frame], floor) + 4.0f) / 4.0f;
        }
    }
    return 0;
}

int audio_whisper_log_mel_reference_f32(
    const float *samples,
    int n_samples,
    const float *mel_filters,
    int n_mels,
    float *power_scratch,
    float *log_mel,
    int n_frames)
{
    const int stft_status = audio_whisper_stft_power_reference_f32(
        samples, n_samples, power_scratch, n_frames);
    if (stft_status != 0) {
        return stft_status;
    }
    return audio_whisper_log_mel_from_power_reference_f32(
        power_scratch, mel_filters, n_mels, n_frames, log_mel);
}
