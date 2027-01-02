#ifndef CK_WAVE_PARSE_H
#define CK_WAVE_PARSE_H
#include "ckernel_audio.h"
#include <limits.h>
#include <string.h>

/* The encoder ABI remains PCM16-only. Ingress may opt into companded WAV. */
static inline uint16_t ck_wave_u16(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t ck_wave_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline int ck_wave_parse(
    const uint8_t *bytes,
    size_t byte_count,
    CKAudioWavInfo *result, int allow_g711)
{
    if (bytes == NULL || result == NULL) {
        return -1;
    }
    if (byte_count < 12 || memcmp(bytes, "RIFF", 4) != 0 ||
        memcmp(bytes + 8, "WAVE", 4) != 0) {
        return -2;
    }
    const uint32_t riff_bytes = ck_wave_u32(bytes + 4);
    if (riff_bytes < 4 || riff_bytes > byte_count - 8u) {
        return -3;
    }
    const size_t riff_end = (size_t)riff_bytes + 8u;
    /* Publish metadata only after validating the entire declared RIFF body. */
    CKAudioWavInfo parsed = {0};
    int found_format = 0;
    int found_data = 0;
    size_t offset = 12;
    while (offset < riff_end) {
        if (riff_end - offset < 8) {
            return -3;
        }
        const uint8_t *chunk = bytes + offset;
        const uint32_t chunk_bytes = ck_wave_u32(chunk + 4);
        const size_t payload = offset + 8;
        if ((size_t)chunk_bytes > riff_end - payload) {
            return -3;
        }
        if (memcmp(chunk, "fmt ", 4) == 0) {
            if (found_format || chunk_bytes < 16) {
                return -4;
            }
            parsed.format_tag = (int)ck_wave_u16(bytes + payload);
            parsed.channels = (int)ck_wave_u16(bytes + payload + 2);
            const uint32_t sample_rate = ck_wave_u32(bytes + payload + 4);
            if (sample_rate > INT_MAX) {
                return -5;
            }
            parsed.sample_rate = (int)sample_rate;
            parsed.bits_per_sample = (int)ck_wave_u16(bytes + payload + 14);
            found_format = 1;
        } else if (memcmp(chunk, "data", 4) == 0) {
            if (found_data) {
                return -5;
            }
            parsed.data_offset = payload;
            parsed.data_bytes = chunk_bytes;
            found_data = 1;
        }
        offset = payload + chunk_bytes;
        /* Pad between chunks. Some writers omit the final odd sample's pad. */
        if ((chunk_bytes & 1u) && offset < riff_end) {
            ++offset;
        }
    }
    int g711 = allow_g711 && (parsed.format_tag == 6 || parsed.format_tag == 7);
    if (!found_format || !found_data || (!g711 && parsed.format_tag != 1) ||
        parsed.channels <= 0 || parsed.sample_rate <= 0 ||
        parsed.bits_per_sample != (g711 ? 8 : 16)) {
        return -5;
    }
    const size_t bytes_per_frame = (size_t)parsed.channels * (g711 ? 1u : 2u);
    if (!parsed.data_bytes || parsed.data_bytes % bytes_per_frame != 0 ||
        parsed.data_bytes / bytes_per_frame > (size_t)INT_MAX) {
        return -6;
    }
    parsed.frames = (int)(parsed.data_bytes / bytes_per_frame);
    *result = parsed;
    return 0;
}

#endif
