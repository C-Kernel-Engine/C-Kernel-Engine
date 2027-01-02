/* Verify codec boundaries without model weights or external image fixtures. */
#include "ck_image_input_v8.h"
#ifdef CK_HTTP_CODECS
#include <png.h>
#include <jpeglib.h>
#endif
#include <assert.h>

static int reads;
static const unsigned char pixel[] = "P6\n1 1\n255\n\xff\xff\xff";

static int check_pixel(void *provider, const uint8_t *data, size_t size, char **json) {
    assert(provider == &reads && json && !*json);
    assert(size == sizeof(pixel) - 1 && !memcmp(pixel, data, size));
    ++reads;
    return 200;
}

static int submit(const char *mime, const uint8_t *data, size_t size) {
    char *json = NULL;
    return ck_reader_submit_image_v8(&reads, check_pixel, mime, data, size, &json);
}

int main(void) {
    assert(submit(NULL, pixel, sizeof(pixel) - 1) == 200);
    assert(submit(NULL, pixel, 8388609u) == 413);
    assert(submit(NULL, (const uint8_t *)"bad", 3) == 415);
    assert(reads == 1);
#ifdef CK_HTTP_CODECS
    png_image png = {.version = PNG_IMAGE_VERSION, .width = 1, .height = 1,
                     .format = PNG_FORMAT_RGB};
    uint8_t white[3] = {255, 255, 255};
    uint8_t encoded[1024];
    png_alloc_size_t n = sizeof(encoded);
    assert(png_image_write_to_memory(&png, encoded, &n, 0, white, 0, NULL));
    assert(submit(NULL, encoded, 12) == 400);
    assert(submit("image/jpeg", encoded, n) == 400);
    assert(submit(NULL, encoded, n) == 200);
    assert(submit("image/png", encoded, n) == 200);
    struct jpeg_compress_struct jpeg = {0};
    struct jpeg_error_mgr error;
    unsigned char *out = NULL;
    unsigned long bytes = 0;
    jpeg.err = jpeg_std_error(&error);
    jpeg_create_compress(&jpeg);
    jpeg_mem_dest(&jpeg, &out, &bytes);
    jpeg.image_width = jpeg.image_height = 1;
    jpeg.input_components = 3;
    jpeg.in_color_space = JCS_RGB;
    jpeg_set_defaults(&jpeg);
    jpeg_start_compress(&jpeg, TRUE);
    JSAMPROW row = white;
    assert(jpeg_write_scanlines(&jpeg, &row, 1) == 1);
    jpeg_finish_compress(&jpeg);
    jpeg_destroy_compress(&jpeg);
    assert(submit(NULL, out, 12) == 400);
    assert(submit("image/png", out, bytes) == 400);
    assert(submit(NULL, out, bytes) == 200);
    assert(submit("image/jpeg", out, bytes) == 200);
    free(out);
    assert(reads == 5);
#else
    assert(submit(NULL, (const uint8_t *)"\xff\xd8", 2) == 415);
#endif
    return 0;
}
