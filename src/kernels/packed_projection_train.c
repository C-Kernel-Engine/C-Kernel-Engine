/* Small frozen packed projections. The compiler emits immutable 32-bit words
 * containing a format tag and the little-endian block stream, padded once.
 * Only FP32 activations are differentiated. Decode one block at a time. */
#include "ckernel_engine.h"
#include "ckernel_quant.h"
#include "ck_e4m3fn.h"
#include <math.h>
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

/* GGML pairs the low half with the high half of each scale group.
 * This is distinct from the adjacent nibble layout in ModelOpt rows. */
static int unpack_fp4(const unsigned char *data, float *w, int nv, float tensor_scale)
{
    static const float e2m1[16] = {
        0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6
    };
    const int groups = nv ? 4 : 1, half = nv ? 8 : 16;
    const unsigned char *pairs = data + groups;
    for (int g = 0; g < groups; ++g) {
        unsigned raw = data[g];
        float scale;
        if (nv) {
            if (raw >= 127) return -3;  /* unsigned finite E4M3 */
            int e = (int)(raw >> 3), m = raw & 7;
            scale = (e ? ldexpf((float)(8 + m), e - 10) : (float)m / 512) * tensor_scale;
        } else {
            if (raw == 255) return -3;  /* reserved E8M0 exponent */
            scale = ldexpf(1.f, (int)raw - 127);
        }
        for (int j = 0; j < half; ++j) {
            unsigned pair = *pairs++;
            w[j] = scale * e2m1[pair & 15];
            w[j + half] = scale * e2m1[pair >> 4];
        }
        w += 2 * half;
    }
    return 0;
}

/* Private signed-byte and E4M3FN rows use one FP32 multiplier per tensor.
 * The input stays FP32. ModelOpt activation rounding is a separate operation. */
#define CK_SCALED_INT8 0x4938
#define CK_SCALED_E4M3FN 0x4534

/* Private CKE tag. NF4 is not a GGML type. The offline importer resolves
 * nested statistics once. Each scale covers 64 adjacent high-first codes. */
#define CK_BNB_NF4 0x4e4634
static int unpack_nf4(const unsigned char *data, float *w)
{
    static const float levels[16] = {
        -1.f, -.696192801f, -.525073051f, -.394917488f,
        -.284441382f, -.184773430f, -.0910500363f, 0.f,
        .0795802996f, .160930201f, .246112302f, .337915242f,
        .440709829f, .562617004f, .722956836f, 1.f
    };
    float scale;
    memcpy(&scale, data, sizeof(scale));
    if (!finite_array(&scale, 1) || scale < 0) return -1;
    for (size_t i = 0; i < 32; ++i) {
        unsigned byte = data[4 + i];
        w[2*i] = levels[byte >> 4] * scale;
        w[2*i+1] = levels[byte & 15] * scale;
    }
    return 0;
}

static int project(const float *src, const int32_t *packed, float *dst,
                   size_t rows, size_t width, size_t channels, size_t words,
                   int format, int backward)
{
    /* GGML type IDs, independent of the engine dtype enumeration. */
    size_t lanes, bytes;
    void (*decode)(const void *, float *, size_t) = NULL;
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
        case 30: lanes = 1; bytes = 2; break; /* GGML BF16 */
        case CK_SCALED_INT8:
        case CK_SCALED_E4M3FN: lanes = 1; bytes = 1; break;
        case CK_BNB_NF4: lanes = 64; bytes = 36; break;
        case 39: lanes = 32; bytes = 17; break; /* GGML MXFP4 */
        case 40: lanes = QK_NVFP4; bytes = sizeof(block_nvfp4); break;
        default: return -1;
    }
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1 || !src || !packed || !dst ||
        !rows || !width || !channels || width % lanes || words > 262145 ||
        width / lanes > SIZE_MAX / bytes / channels ||
        rows > SIZE_MAX / sizeof(float) / width ||
        rows > SIZE_MAX / sizeof(float) / channels) return -1;

    size_t blocks = width / lanes, length = channels * blocks * bytes;
    const int scaled_byte = format == CK_SCALED_INT8 || format == CK_SCALED_E4M3FN;
    const size_t extra = (scaled_byte || format == 40) ? sizeof(float) : 0;
    if (length > 1048576 - extra || words != 1 + (length + extra + 3) / 4) return -2;
    size_t in = rows * (backward ? channels : width);
    size_t out = rows * (backward ? width : channels);
    uintptr_t a = (uintptr_t)src, b = (uintptr_t)packed, c = (uintptr_t)dst;
    if ((a | b | c) % 4 || a > UINTPTR_MAX - in * 4 ||
        b > UINTPTR_MAX - words * 4 || c > UINTPTR_MAX - out * 4 ||
        (c < a + in * 4 && a < c + out * 4) ||
        (c < b + words * 4 && b < c + out * 4) ||
        packed[0] != format || !finite_array(src, in)) return -1;

    const unsigned char *data = (const unsigned char *)(packed + 1);
    float tensor_scale = 1.f;
    if (extra) {
        memcpy(&tensor_scale, data, sizeof(float));
        if (!finite_array(&tensor_scale, 1) || tensor_scale <= 0) return -3;
        data += extra;
    }
    memset(dst, 0, out * sizeof(float));
    for (size_t j = 0; j < channels; ++j) {
        for (size_t k = 0; k < width; k += lanes, data += bytes) {
            float w[256];
            if (decode) {
                memcpy(&block, data, bytes);
                decode(&block, w, lanes);
            } else if (scaled_byte) {
                int code = *data;
                if (format == CK_SCALED_E4M3FN && (code & 127) == 127) return -3;
                float value = format == CK_SCALED_E4M3FN ? ck_e4m3fn(code)
                                                         : (float)(code < 128 ? code : code - 256);
                w[0] = value * tensor_scale;
            } else if (format == 30) {
                uint16_t value;
                memcpy(&value, data, sizeof(value));
                uint32_t bits = (uint32_t)value << 16;
                memcpy(w, &bits, sizeof(bits));
            } else if (format == CK_BNB_NF4) {
                if (unpack_nf4(data, w)) return -3;
            } else if (unpack_fp4(data, w, format == 40, tensor_scale)) {
                return -3;
            }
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
