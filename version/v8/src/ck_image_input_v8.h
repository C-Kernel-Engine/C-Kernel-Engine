#ifndef CK_IMAGE_INPUT_V8_H
#define CK_IMAGE_INPUT_V8_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "ck_media_v8.h"

typedef int (*CKReadRasterV8)(void *, const uint8_t *, size_t, char **);

/* HTTP supplies a validated content type. Files are identified by signature
 * so that misleading extensions cannot bypass the decoder or its bounds. */
static int ck_reader_submit_image_v8(void *provider, CKReadRasterV8 read_raster, const char *type,
                            const uint8_t *bytes, size_t n, char **json) {
    if (!bytes || !n || !read_raster || !json) return 400;
    if (n > 8u * 1024 * 1024) return 413;
    if (!type) {
        if (n >= 8 && !memcmp(bytes, "\x89PNG\r\n\x1a\n", 8)) type = "image/png";
        else if (n >= 2 && bytes[0] == 0xff && bytes[1] == 0xd8) type = "image/jpeg";
        else if (n >= 2 && bytes[0] == 'P' && bytes[1] == '6') type = "image/x-portable-pixmap";
        else return 415;
    }
    if (!strcasecmp(type, "image/x-portable-pixmap"))
        return read_raster(provider, bytes, n, json);
#ifdef CK_HTTP_CODECS
    size_t size;
    uint8_t *ppm = ck_decode_image_v8(type, bytes, n, &size);
    if (!ppm) return 400;
    int status = read_raster(provider, ppm, size, json);
    free(ppm);
    return status;
#else
    return 415;
#endif
}
#endif
