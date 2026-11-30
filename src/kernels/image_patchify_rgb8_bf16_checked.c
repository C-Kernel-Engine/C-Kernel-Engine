#include "bf16_utils.h"

int ck_image_patchify_rgb8_bf16_checked(const uint8_t *rgb, uint16_t *patches,
                                        size_t rgb_elements, size_t patch_elements,
                                        size_t height, size_t width, size_t patch)
{
    if (!height || height > 1024 || !width || width > 1024 ||
        !patch || patch > 32 || height % patch || width % patch)
        return -2;
    const size_t elements = height * width * 3;
    if (rgb_elements != elements || patch_elements != elements)
        return -2;
    const uintptr_t in = (uintptr_t)rgb, out = (uintptr_t)patches;
    const size_t bytes = elements * sizeof(*patches);
    if (!rgb || !patches || out % sizeof(*patches) ||
        in > UINTPTR_MAX - elements || out > UINTPTR_MAX - bytes ||
        (in < out + bytes && out < in + elements))
        return -1;

    uint16_t lut[256];
    for (unsigned i = 0; i < 256; ++i) {
        const float unit = (float)i / 255.0f;
        lut[i] = float_to_bf16((unit - 0.5f) / 0.5f);
    }
    // Match the OIHW convolution weights: raster patches, then channel/y/x within a patch.
    for (size_t y = 0; y < height; y += patch)
        for (size_t x = 0; x < width; x += patch)
            for (size_t c = 0; c < 3; ++c)
                for (size_t dy = 0; dy < patch; ++dy)
                    for (size_t dx = 0; dx < patch; ++dx)
                        *patches++ = lut[rgb[((y + dy) * width + x + dx) * 3 + c]];
    return 0;
}
