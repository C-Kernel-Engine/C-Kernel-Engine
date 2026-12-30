#ifndef CK_IMAGE_INPUT_V8_H
#define CK_IMAGE_INPUT_V8_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* Convert bounded image inputs to the existing reader ABI. Do not resize or rotate. */
#ifdef CK_HTTP_CODECS
#include <png.h>
#include <jpeglib.h>
#include <setjmp.h>

static unsigned char *ppm_buffer(unsigned w, unsigned h, size_t *size, size_t *header) {
    if (!w || !h || w > 4096 || h > 4096) return NULL;
    char prefix[40];
    *header = (size_t)snprintf(prefix, sizeof(prefix), "P6\n%u %u\n255\n", w, h);
    *size = *header + (size_t)w*h*3;
    if (*size > 8u*1024*1024) return NULL;
    unsigned char *out = malloc(*size);
    if (out) memcpy(out, prefix, *header);
    return out;
}

typedef struct {
    struct jpeg_error_mgr error;
    jmp_buf failure;
    struct jpeg_decompress_struct jpeg;
    unsigned char *out;
} JpegUpload;

static void jpeg_fail(j_common_ptr info) {
    JpegUpload *state = (JpegUpload *)info->err;
    longjmp(state->failure, 1);
}

static int decode_jpeg(JpegUpload *state, const uint8_t *bytes, size_t n, size_t *size) {
    struct jpeg_decompress_struct *jpeg = &state->jpeg;
    jpeg->err = jpeg_std_error(&state->error);
    state->error.error_exit = jpeg_fail;
    if (setjmp(state->failure)) return 0;
    jpeg_create_decompress(jpeg);
    jpeg_mem_src(jpeg, bytes, n);
    if (jpeg_read_header(jpeg, TRUE) != JPEG_HEADER_OK || jpeg->num_components > 3) return 0;
    size_t header;
    state->out = ppm_buffer(jpeg->image_width, jpeg->image_height, size, &header);
    jpeg->out_color_space = JCS_RGB;
    if (!state->out || !jpeg_start_decompress(jpeg) || jpeg->output_components != 3 ||
        jpeg->output_width != jpeg->image_width || jpeg->output_height != jpeg->image_height) return 0;
    while (jpeg->output_scanline < jpeg->image_height) {
        JSAMPROW row = state->out + header + 3u*jpeg->output_scanline*jpeg->image_width;
        if (jpeg_read_scanlines(jpeg, &row, 1) != 1) return 0;
    }
    return jpeg_finish_decompress(jpeg) && !state->error.num_warnings;
}

static uint8_t *ck_decode_image_v8(const char *type, const uint8_t *bytes, size_t n, size_t *size) {
    if (!strcasecmp(type, "image/jpeg")) {
        JpegUpload state = {0};
        int valid = decode_jpeg(&state, bytes, n, size);
        jpeg_destroy_decompress(&state.jpeg);
        if (valid) return state.out;
        free(state.out);
    } else if (!strcasecmp(type, "image/png")) {
        png_image image = { .version = PNG_IMAGE_VERSION };
        if (!png_image_begin_read_from_memory(&image, bytes, n)) {
            png_image_free(&image);
            return NULL;
        }
        size_t header;
        unsigned char *out = ppm_buffer(image.width, image.height, size, &header);
        image.format = PNG_FORMAT_RGB;
        png_color white = {255,255,255};
        if (out && !png_image_finish_read(&image, &white, out+header, 0, NULL)) {
            free(out);
            out = NULL;
        }
        png_image_free(&image);
        return out;
    }
    return NULL;
}
#endif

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
