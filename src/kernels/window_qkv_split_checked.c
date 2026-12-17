#include <stddef.h>
#include <stdint.h>
#include <string.h>

static int valid(const uint16_t *p, size_t bytes)
{
    return p && (uintptr_t)p % sizeof(*p) == 0 && (uintptr_t)p <= UINTPTR_MAX - bytes;
}

static int overlaps(const uint16_t *a, size_t na, const uint16_t *b, size_t nb)
{
    return (uintptr_t)a < (uintptr_t)b + nb && (uintptr_t)b < (uintptr_t)a + na;
}

int ck_window_qkv_split_bf16_checked(const uint16_t *packed, uint16_t *query, uint16_t *key,
                                     uint16_t *value, size_t packed_elements, size_t plane_elements,
                                     size_t windows, size_t tokens, size_t heads, size_t channels)
{
    if (!windows || windows > 384 || !tokens || tokens > 128 * 128 ||
        !heads || heads > 32 || !channels || channels > 128 || windows * heads > 1200 ||
        windows * heads * tokens > 64 * 64 * 64)
        return -2;
    const size_t width = heads * channels, elements = windows * tokens * width;
    if (plane_elements != elements || packed_elements != 3 * elements)
        return -2;
    const size_t bytes = elements * sizeof(*query), packed_bytes = 3 * bytes;
    uint16_t *outputs[] = {query, key, value};
    if (!valid(packed, packed_bytes))
        return -1;
    for (size_t i = 0; i < 3; ++i) {
        if (!valid(outputs[i], bytes) || overlaps(outputs[i], bytes, packed, packed_bytes))
            return -1;
        for (size_t j = 0; j < i; ++j)
            if (overlaps(outputs[i], bytes, outputs[j], bytes))
                return -1;
    }
    // Packed rows hold [Q,K,V][head,channel]; a plane is one (window, head).
    for (size_t w = 0; w < windows; ++w) {
        for (size_t h = 0; h < heads; ++h) {
            for (size_t t = 0; t < tokens; ++t) {
                const size_t src = (w * tokens + t) * 3 * width + h * channels;
                const size_t dst = ((w * heads + h) * tokens + t) * channels;
                for (size_t i = 0; i < 3; ++i)
                    memcpy(outputs[i] + dst, packed + src + i * width, channels * sizeof(*packed));
            }
        }
    }
    return 0;
}
