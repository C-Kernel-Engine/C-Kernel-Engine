#ifndef CK_WORKER_AUDIO_INPUT_V8_H
#define CK_WORKER_AUDIO_INPUT_V8_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

typedef int (*CKResampleV8)(const float *, int, int, float *, int, int, int);

#include "ck_wave_parse.h"

#include "ck_worker_v8.h"

static void audio_le16(uint8_t *p, uint32_t n) { p[0] = n; p[1] = n >> 8; }
static void audio_le32(uint8_t *p, uint32_t n) {
    audio_le16(p, n);
    audio_le16(p + 2, n >> 16);
}

/* Takes ownership of mono float samples, including on conversion failure. */
static int ck_pcm_wave(const CKWaveBindingsV8 *codec, float *samples, int used, int source, unsigned rate, unsigned limit,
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
    if (!codec->encode || codec->encode(converted ? converted : samples, wav+44, frames, length-44)) {
        free(wav);
        wav = NULL;
        goto done;
    }
    *wav_bytes = length;
done:
    free(converted);
    free(samples);
    *owned = wav;
    return wav ? 0 : -1;
}

/* PCM16 is borrowed unchanged. Companded input yields a request-owned WAV. */
static int ck_wave_input(const CKWaveBindingsV8 *codec, const uint8_t *input, size_t bytes, unsigned rate,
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
    CKExpandV8 *expand = info.format_tag == 6 ? codec->alaw : codec->mulaw;
    if (!expand || !codec->mean) { free(samples); return -1; }
    if (info.channels == 1) {
        if (expand(pcm, samples, used)) { free(samples); return -1; }
    } else {
        /* Deinterleave in bounded blocks. The selected kernels own all arithmetic. */
        uint8_t a[256], b[256];
        float left[256], right[256];
        for (int i = 0; i < used;) {
            int n = used - i > 256 ? 256 : used - i;
            for (int j = 0; j < n; ++j) { a[j] = *pcm++; b[j] = *pcm++; }
            if (expand(a, left, n) || expand(b, right, n) || codec->mean(left, right, samples+i, n)) {
                free(samples);
                return -1;
            }
            i += n;
        }
    }
    return ck_pcm_wave(codec, samples, used, source, rate, limit, radius, resample, owned, wav_bytes);
}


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
        return ck_pcm_wave(&r->codec, mono, frames, rate, r->sample_rate, limit,
                           r->resample_radius, resample, owned, size);
    }
    return ck_wave_input(&r->codec, bytes, *size, r->sample_rate, full ? r->file_frames : r->max_frames,
                         r->resample_radius, resample, owned, size);
}

#endif
