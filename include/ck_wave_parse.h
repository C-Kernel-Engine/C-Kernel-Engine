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
    CKAudioWavInfo *info, int allow_g711)
{
    if (bytes == NULL || info == NULL) {
        return -1;
    }
    if (byte_count < 12 || memcmp(bytes, "RIFF", 4) != 0 ||
        memcmp(bytes + 8, "WAVE", 4) != 0) {
        return -2;
    }
    const size_t riff_end = (size_t)ck_wave_u32(bytes + 4) + 8u;
    if (riff_end < 12 || riff_end > byte_count) {
        return -3;
    }
    memset(info, 0, sizeof(*info));
    int found_format = 0;
    int found_data = 0;
    size_t offset = 12;
    while (offset + 8 <= riff_end) {
        const uint8_t *chunk = bytes + offset;
        const uint32_t chunk_bytes = ck_wave_u32(chunk + 4);
        const size_t payload = offset + 8;
        if ((size_t)chunk_bytes > riff_end - payload) {
            return -3;
        }
        if (!found_format && memcmp(chunk, "fmt ", 4) == 0) {
            if (chunk_bytes < 16) {
                return -4;
            }
            info->format_tag = (int)ck_wave_u16(bytes + payload);
            info->channels = (int)ck_wave_u16(bytes + payload + 2);
            info->sample_rate = (int)ck_wave_u32(bytes + payload + 4);
            info->bits_per_sample = (int)ck_wave_u16(bytes + payload + 14);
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
    int g711 = allow_g711 && (info->format_tag == 6 || info->format_tag == 7);
    if (!found_format || !found_data || (!g711 && info->format_tag != 1) ||
        info->channels <= 0 || info->sample_rate <= 0 ||
        info->bits_per_sample != (g711 ? 8 : 16)) {
        return -5;
    }
    const size_t bytes_per_frame = (size_t)info->channels * (g711 ? 1u : 2u);
    if (bytes_per_frame == 0 || info->data_bytes % bytes_per_frame != 0 ||
        info->data_bytes / bytes_per_frame > (size_t)INT_MAX) {
        return -6;
    }
    info->frames = (int)(info->data_bytes / bytes_per_frame);
    return info->frames > 0 ? 0 : -6;
}

#endif
