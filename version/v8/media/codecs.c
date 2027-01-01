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

uint8_t *ck_decode_image_v8(const char *type, const uint8_t *bytes, size_t n, size_t *size) {
    if (!type || !bytes || !n || n > 8u * 1024 * 1024 || !size) return NULL;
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
