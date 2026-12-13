/* Small frozen GGML projections. The compiler emits immutable 32-bit words
 * containing a format tag and the little-endian block stream, padded once.
 * Only FP32 activations are differentiated. Decode one block at a time. */
#include "ckernel_engine.h"
#include "ckernel_quant.h"
#include <string.h>

static int finite_array(const float *x, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, x + i, sizeof(bits));
        if ((bits & 0x7f800000u) == 0x7f800000u) return 0;
    }
    return 1;
}

static int project(const float *src, const int32_t *packed, float *dst,
                   size_t rows, size_t width, size_t channels, size_t words,
                   int format, int backward)
{
    /* GGML type IDs, independent of the engine dtype enumeration. */
    size_t lanes, bytes;
    void (*decode)(const void *, float *, size_t);
    union {
        block_q4_0 q40; block_q4_1 q41; block_q5_0 q50; block_q5_1 q51;
        block_q8_0 q80; block_q4_K q4k; block_q5_K q5k; block_q6_K q6k;
    } block;
    switch (format) {
        case 2: lanes = 32; bytes = sizeof(block.q40); decode = dequant_q4_0_row; break;
        case 3: lanes = 32; bytes = sizeof(block.q41); decode = dequant_q4_1_row; break;
        case 6: lanes = 32; bytes = sizeof(block.q50); decode = dequant_q5_0_row; break;
        case 7: lanes = 32; bytes = sizeof(block.q51); decode = dequant_q5_1_row; break;
        case 8: lanes = 32; bytes = sizeof(block.q80); decode = dequant_q8_0_row; break;
        case 12: lanes = 256; bytes = sizeof(block.q4k); decode = dequant_q4_k_row; break;
        case 13: lanes = 256; bytes = sizeof(block.q5k); decode = dequant_q5_k_row; break;
        case 14: lanes = 256; bytes = sizeof(block.q6k); decode = dequant_q6_k_row; break;
        default: return -1;
    }
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1 || !src || !packed || !dst ||
        !rows || !width || !channels || width % lanes || words > 262145 ||
        width / lanes > SIZE_MAX / bytes / channels ||
        rows > SIZE_MAX / sizeof(float) / width ||
        rows > SIZE_MAX / sizeof(float) / channels) return -1;

    size_t blocks = width / lanes, length = channels * blocks * bytes;
    if (length > 1048576 || words != 1 + (length + 3) / 4) return -2;
    size_t in = rows * (backward ? channels : width);
    size_t out = rows * (backward ? width : channels);
    uintptr_t a = (uintptr_t)src, b = (uintptr_t)packed, c = (uintptr_t)dst;
    if ((a | b | c) % 4 || a > UINTPTR_MAX - in * 4 ||
        b > UINTPTR_MAX - words * 4 || c > UINTPTR_MAX - out * 4 ||
        (c < a + in * 4 && a < c + out * 4) ||
        (c < b + words * 4 && b < c + out * 4) ||
        packed[0] != format || !finite_array(src, in)) return -1;

    const unsigned char *data = (const unsigned char *)(packed + 1);
    memset(dst, 0, out * sizeof(float));
    for (size_t j = 0; j < channels; ++j) {
        for (size_t k = 0; k < width; k += lanes, data += bytes) {
            float w[256];
            memcpy(&block, data, bytes);
            decode(&block, w, lanes);
            if (!finite_array(w, lanes)) return -3;
            for (size_t r = 0; r < rows; ++r) {
                size_t x = r * width + k, y = r * channels + j;
                if (backward) {
                    for (size_t i = 0; i < lanes; ++i) dst[x+i] += src[y] * w[i];
                } else {
                    for (size_t i = 0; i < lanes; ++i) dst[y] += src[x+i] * w[i];
                }
            }
        }
    }
    return finite_array(dst, out) ? 0 : -3;
}

int ck_packed_projection_forward(const float *input, const int32_t *packed, float *output,
                                 size_t rows, size_t width, size_t channels, size_t words, int format)
{
    return project(input, packed, output, rows, width, channels, words, format, 0);
}

int ck_packed_projection_backward(const float *d_output, const int32_t *packed, float *d_input,
                                  size_t rows, size_t width, size_t channels, size_t words, int format)
{
    return project(d_output, packed, d_input, rows, width, channels, words, format, 1);
}
