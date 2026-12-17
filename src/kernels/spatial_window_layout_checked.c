#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int spatial_window_layout(
    const uint8_t *input, uint8_t *output, size_t input_elements, size_t output_elements,
    size_t height, size_t width, size_t window_h, size_t window_w, size_t heads, size_t channels,
    size_t unpack, size_t item_bytes)
{
    if (!height || height > 512 || !width || width > 512 ||
        !window_h || window_h > 128 || !window_w || window_w > 128 ||
        !heads || heads > 32 || !channels || channels > 1024 || heads * channels > 4096 ||
        unpack > 1)
        return -2;
    const size_t ny = (height + window_h - 1) / window_h;
    const size_t nx = (width + window_w - 1) / window_w;
    const size_t raster = height * width * heads * channels;
    const size_t packed = ny * nx * heads * window_h * window_w * channels;
    if (packed > (1u << 26) ||
        input_elements != (unpack ? packed : raster) || output_elements != (unpack ? raster : packed))
        return -2;

    const size_t in_bytes = input_elements * item_bytes;
    const size_t out_bytes = output_elements * item_bytes;
    const uintptr_t in = (uintptr_t)input, out = (uintptr_t)output;
    if (!input || !output || in % item_bytes || out % item_bytes ||
        in > UINTPTR_MAX - in_bytes || out > UINTPTR_MAX - out_bytes ||
        (in < out + out_bytes && out < in + in_bytes))
        return -1;

    const size_t row_bytes = channels * item_bytes;
    for (size_t wy = 0; wy < ny; ++wy) {
        for (size_t wx = 0; wx < nx; ++wx) {
            for (size_t h = 0; h < heads; ++h) {
                const size_t plane = ((wy * nx + wx) * heads + h) * window_h * window_w;
                for (size_t y = 0; y < window_h; ++y) {
                    const size_t iy = wy * window_h + y;
                    for (size_t x = 0; x < window_w; ++x) {
                        const size_t ix = wx * window_w + x;
                        const size_t p = (plane + y * window_w + x) * channels;
                        if (iy >= height || ix >= width) {
                            if (!unpack)
                                memset(output + p * item_bytes, 0, row_bytes);
                            continue;
                        }
                        const size_t r = ((iy * width + ix) * heads + h) * channels;
                        if (unpack)
                            memcpy(output + r * item_bytes, input + p * item_bytes, row_bytes);
                        else
                            memcpy(output + p * item_bytes, input + r * item_bytes, row_bytes);
                    }
                }
            }
        }
    }
    return 0;
}

int ck_spatial_window_layout_bf16_checked(
    const uint16_t *input, uint16_t *output, size_t input_elements, size_t output_elements,
    size_t height, size_t width, size_t window_h, size_t window_w, size_t heads, size_t channels,
    size_t unpack)
{
    return spatial_window_layout((const uint8_t *)input, (uint8_t *)output, input_elements, output_elements,
                                 height, width, window_h, window_w, heads, channels, unpack, sizeof(*input));
}

int ck_spatial_window_layout_f32_checked(
    const float *input, float *output, size_t input_elements, size_t output_elements,
    size_t height, size_t width, size_t window_h, size_t window_w, size_t heads, size_t channels,
    size_t unpack)
{
    return spatial_window_layout((const uint8_t *)input, (uint8_t *)output, input_elements, output_elements,
                                 height, width, window_h, window_w, heads, channels, unpack, sizeof(*input));
}
