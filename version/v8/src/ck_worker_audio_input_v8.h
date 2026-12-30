#ifndef CK_WORKER_AUDIO_INPUT_V8_H
#define CK_WORKER_AUDIO_INPUT_V8_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

typedef int (*CKResampleV8)(const float *, int, int, float *, int, int, int);

#include "ck_wave_parse.h"

/* ITU G.711 A-law (WAVE tag 6) and mu-law (tag 7). */
static int ck_g711_linear(uint8_t byte, int tag) {
    unsigned code = byte ^ (tag == 6 ? 0x55u : 0xffu);
    unsigned exponent = (code >> 4) & 7;
    int mantissa = code & 15;
    if (tag == 6) {
        int value = (mantissa << 4) + 8;
        if (exponent) value = (value + 256) << (exponent - 1);
        return code & 128 ? value : -value;
    }
    int value = (((mantissa << 3) + 132) << exponent) - 132;
    return code & 128 ? -value : value;
}

static void audio_le16(uint8_t *p, uint32_t n) { p[0] = n; p[1] = n >> 8; }
static void audio_le32(uint8_t *p, uint32_t n) {
    audio_le16(p, n);
    audio_le16(p + 2, n >> 16);
}

/* Takes ownership of mono float samples, including on conversion failure. */
static int ck_pcm_wave(float *samples, int used, int source, unsigned rate, unsigned limit,
                       int radius, CKResampleV8 resample, uint8_t **owned, size_t *wav_bytes) {
    float *converted = NULL;
    uint8_t *wav = NULL;
    uint64_t frames = 1 + (uint64_t)(used - 1) * rate / source;
    if (frames > limit || frames > SIZE_MAX / sizeof(float)) goto done;
    if ((unsigned)source != rate) {
        converted = malloc(frames * sizeof(float));
        if (!converted || resample(samples, used, source, converted, frames, rate, radius)) goto done;
    }
    size_t length = 44 + 2 * frames;
    wav = calloc(length, 1);
    if (!wav) goto done;
    memcpy(wav, "RIFF", 4);
    audio_le32(wav+4, length-8);
    memcpy(wav+8, "WAVEfmt ", 8);
    audio_le32(wav+16, 16);
    audio_le16(wav+20, 1);
    audio_le16(wav+22, 1);
    audio_le32(wav+24, rate);
    audio_le32(wav+28, rate*2);
    audio_le16(wav+32, 2);
    audio_le16(wav+34, 16);
    memcpy(wav+36, "data", 4);
    audio_le32(wav+40, length-44);
    for (size_t i = 0; i < frames; ++i) {
        float v = (converted ? converted : samples)[i] * 32768.0f;
        if (!isfinite(v)) { free(wav); wav = NULL; goto done; }
        int value = v >= 32767 ? 32767 : v <= -32768 ? -32768 : (int)roundf(v);
        audio_le16(wav+44+i*2, (uint16_t)value);
    }
    *wav_bytes = length;
done:
    free(converted);
    free(samples);
    *owned = wav;
    return wav ? 0 : -1;
}

/* PCM16 is borrowed unchanged. Companded input yields a request-owned WAV. */
static int ck_wave_input(const uint8_t *input, size_t bytes, unsigned rate,
                         unsigned limit, int radius, CKResampleV8 resample,
                         uint8_t **owned, size_t *wav_bytes) {
    CKAudioWavInfo info;
    *owned = NULL;
    if (!rate || rate > 48000 || !limit || limit > (UINT32_MAX - 44) / 2 ||
        ck_wave_parse(input, bytes, &info, 1)) return -1;
    if (info.format_tag == 1) return 0;
    if (!resample || info.sample_rate < 8000 || info.sample_rate > 48000 ||
        info.channels > 2 || (uint64_t)info.frames * rate > (uint64_t)limit * info.sample_rate)
        return -1;
    int source = info.sample_rate, used = info.frames;
    if ((size_t)used > SIZE_MAX / sizeof(float)) return -1;
    float *samples = malloc((size_t)used * sizeof(float));
    if (!samples) return -1;
    const uint8_t *pcm = input + info.data_offset;
    for (int i = 0; i < used; ++i) {
        int sum = ck_g711_linear(*pcm++, info.format_tag);
        if (info.channels == 2) sum += ck_g711_linear(*pcm++, info.format_tag);
        samples[i] = sum / (32768.0f * info.channels);
    }
    return ck_pcm_wave(samples, used, source, rate, limit, radius, resample, owned, wav_bytes);
}

#include "ck_worker_v8.h"
static inline int ck_prepare_audio(const CKWorkerRouteV8 *r, CKResampleV8 resample, const uint8_t *bytes, size_t *size,
                         int full, int encoded, uint8_t **owned) {
    *owned = NULL;
    if (!r || !r->resample_radius) return 0;
    if (*size > (full ? r->file_bytes : r->max_bytes)) return -1;
    if (encoded) {
        float *mono;
        int frames, rate;
        unsigned limit = full ? r->file_frames : r->max_frames;
        if (!r->decode_mono || r->decode_mono(bytes, *size, r->sample_rate, limit, &mono, &frames, &rate))
            return -1;
        return ck_pcm_wave(mono, frames, rate, r->sample_rate, limit,
                           r->resample_radius, resample, owned, size);
    }
    return ck_wave_input(bytes, *size, r->sample_rate, full ? r->file_frames : r->max_frames,
                         r->resample_radius, resample, owned, size);
}

#endif
