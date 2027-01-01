#include "ck_media_v8.h"

static int read_upload(Host *host, const char *type, const uint8_t *bytes, size_t n, char **json) {
    if (!strcasecmp(type, "image/x-portable-pixmap"))
        return host->read_image(host->provider, bytes, n, json);
#ifdef CK_HTTP_CODECS
    size_t size;
    uint8_t *ppm = ck_decode_image_v8(type, bytes, n, &size);
    if (!ppm) return 400;
    int status = host->read_image(host->provider, ppm, size, json);
    free(ppm);
    return status;
#else
    return 415;
#endif
}
