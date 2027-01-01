#ifndef CK_MEDIA_V8_H
#define CK_MEDIA_V8_H
#include <stddef.h>
#include <stdint.h>

/* Bounded codec adapters. The caller owns output storage except for the
 * allocated PPM returned by the optional raster decoder. */
int ck_media_g711_mono(const uint8_t *pcm, size_t bytes, int tag, int channels,
                       float *samples, size_t frames);
int ck_media_pack_s16le(const float *samples, size_t frames, uint8_t *pcm, size_t bytes);
#endif
