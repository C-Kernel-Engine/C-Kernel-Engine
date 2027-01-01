#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int valid_input(const uint8_t *input, size_t bytes, uintptr_t out, size_t out_bytes)
{
    const uintptr_t start = (uintptr_t)input;
    return input && start <= UINTPTR_MAX - bytes &&
           (start + bytes <= out || out + out_bytes <= start);
}

/* Straight RGBA8 in stored color space. Interpolate premultiplied colors,
 * then unpremultiply before rounding. This is replacement, not source-over. */
int ck_image_masked_replace_rgba8_checked(const uint8_t *original, const uint8_t *candidate,
                                         const uint8_t *mask, uint8_t *output,
                                         size_t original_elements, size_t candidate_elements,
                                         size_t mask_elements, size_t output_elements, size_t pixels)
{
    if (!pixels || pixels > SIZE_MAX / 4 || mask_elements != pixels ||
        original_elements != 4 * pixels || candidate_elements != 4 * pixels ||
        output_elements != 4 * pixels)
        return -2;
    const uintptr_t out = (uintptr_t)output;
    if (!output || out > UINTPTR_MAX - output_elements ||
        !valid_input(original, original_elements, out, output_elements) ||
        !valid_input(candidate, candidate_elements, out, output_elements) ||
        !valid_input(mask, mask_elements, out, output_elements))
        return -1;

    for (size_t i = 0; i < pixels; ++i) {
        const uint8_t *a = original + 4 * i, *b = candidate + 4 * i;
        uint8_t *dst = output + 4 * i;
        const int32_t m = mask[i];
        if (m == 0 || m == 255) {
            memcpy(dst, m ? b : a, 4);
            continue;
        }
        const int32_t wa = (255 - m) * a[3], wb = m * b[3];
        const int32_t sum = wa + wb;  /* <= 65025 */
        if (!sum) {
            /* Both transparent. Keep the original hidden RGB. */
            memcpy(dst, a, 4);
            continue;
        }
        for (int c = 0; c < 3; ++c)
            dst[c] = (uint8_t)((a[c] * wa + b[c] * wb + sum / 2) / sum);
        dst[3] = (uint8_t)((sum + 127) / 255);
    }
    return 0;
}
