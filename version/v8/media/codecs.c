/* Stateless transport codecs shared by the native CLI, HTTP and file workers. */
#include "ck_media_v8.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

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

int ck_media_g711_mono(const uint8_t *pcm, size_t bytes, int tag, int channels,
                       float *samples, size_t frames) {
    if (!pcm || !samples || (tag != 6 && tag != 7) ||
        (channels != 1 && channels != 2) || frames > bytes / channels) return -1;
    for (size_t i = 0; i < frames; ++i) {
        int sum = ck_g711_linear(*pcm++, tag);
        if (channels == 2) sum += ck_g711_linear(*pcm++, tag);
        samples[i] = sum / (32768.0f * channels);
    }
    return 0;
}

int ck_media_pack_s16le(const float *samples, size_t frames, uint8_t *pcm, size_t bytes) {
    if (!samples || !pcm || frames > bytes / 2) return -1;
    for (size_t i = 0; i < frames; ++i) {
        float v = samples[i] * 32768.0f;
        if (!isfinite(v)) return -1;
        int value = v >= 32767 ? 32767 : v <= -32768 ? -32768 : (int)roundf(v);
        pcm[2*i] = (uint8_t)value;
        pcm[2*i+1] = (uint8_t)((uint16_t)value >> 8);
    }
    return 0;
}
