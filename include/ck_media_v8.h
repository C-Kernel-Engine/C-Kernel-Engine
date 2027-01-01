#ifndef CK_MEDIA_V8_H
#define CK_MEDIA_V8_H
#include <stddef.h>
#include <stdint.h>

#ifdef CK_HTTP_CODECS
uint8_t *ck_decode_image_v8(const char *type, const uint8_t *bytes, size_t n, size_t *size);
#endif
#endif
