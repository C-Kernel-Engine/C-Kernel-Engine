#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bf16_utils.h"

static int region_valid(const uint16_t *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           elements <= SIZE_MAX / sizeof(uint16_t) &&
           (uintptr_t)ptr <= UINTPTR_MAX - elements * sizeof(uint16_t);
}

static int overlap(const uint16_t *a, size_t a_count,
                   const uint16_t *b, size_t b_count)
{
    return (uintptr_t)a < (uintptr_t)b + b_count * sizeof(uint16_t) &&
           (uintptr_t)b < (uintptr_t)a + a_count * sizeof(uint16_t);
}

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

/* Each input pair is adjacent across 64 output channels. Independent
 * tiles retain the order of the pair additions within every channel. */
__attribute__((target("avx512f,avx512bf16,avx512bw")))
static int project_interleaved64(const uint16_t *input, const uint16_t *packed,
                                 uint16_t *stage, size_t rows, size_t channels,
                                 size_t width, size_t chunk)
{
    const __m512i exponent = _mm512_set1_epi16(0x7f80);
    const size_t pairs = width / 2;
    for (size_t n = 0; n < channels; n += 64) {
        const uint16_t *w = packed + n * width;
        __m512 sum[2][4] = {0};
        for (size_t start = 0; start < pairs;) {
            __m512 part[2][4] = {0};
            const size_t stop = pairs - start < chunk ? pairs : start + chunk;
            for (size_t k = start; k < stop; ++k) {
                int32_t pair0;
                memcpy(&pair0, input + 2 * k, sizeof(pair0));
                const __m512bh x0 = (__m512bh)_mm512_set1_epi32(pair0);
                __m512bh x1 = (__m512bh)_mm512_setzero_ps();
                if (rows == 2) {
                    int32_t pair1;
                    memcpy(&pair1, input + width + 2 * k, sizeof(pair1));
                    x1 = (__m512bh)_mm512_set1_epi32(pair1);
                }
                for (size_t tile = 0; tile < 4; ++tile) {
                    const __m512bh y = (__m512bh)_mm512_loadu_si512(w + 128 * k + 32 * tile);
                    if (_mm512_cmpeq_epi16_mask(_mm512_and_si512((__m512i)y, exponent), exponent))
                        return -3;
                    part[0][tile] = _mm512_dpbf16_ps(part[0][tile], x0, y);
                    if (rows == 2) part[1][tile] = _mm512_dpbf16_ps(part[1][tile], x1, y);
                }
            }
            for (size_t r = 0; r < rows; ++r)
                for (size_t tile = 0; tile < 4; ++tile)
                    sum[r][tile] = _mm512_add_ps(sum[r][tile], part[r][tile]);
            start = stop;
        }
        for (size_t r = 0; r < rows; ++r)
            for (size_t tile = 0; tile < 4; ++tile)
                _mm256_storeu_si256((void *)(stage + r * channels + n + 16 * tile),
                                    (__m256i)_mm512_cvtneps_pbh(sum[r][tile]));
    }
    return 0;
}
#endif

int ck_linear_rows_bf16_interleaved64_checked(
    const uint16_t *input, size_t input_elements, const uint16_t *weight,
    size_t weight_elements, uint16_t *output, size_t output_elements,
    uint16_t *staged, size_t staged_elements, size_t rows, size_t input_width,
    size_t output_width, size_t pair_chunk)
{
    if (!rows || rows > 2 || !input_width || !output_width || input_width % 2 ||
        output_width % 64 || !pair_chunk || pair_chunk > input_width / 2 ||
        rows > SIZE_MAX / input_width || output_width > SIZE_MAX / input_width ||
        rows > SIZE_MAX / output_width)
        return -2;
    const size_t in = rows * input_width, w = output_width * input_width, out = rows * output_width;
    if (input_elements < in || weight_elements < w || output_elements < out || staged_elements < out ||
        !region_valid(input, in) || !region_valid(weight, w) ||
        !region_valid(output, out) || !region_valid(staged, out) ||
        overlap(output, out, input, in) || overlap(output, out, weight, w) ||
        overlap(output, out, staged, out) || overlap(staged, out, input, in) ||
        overlap(staged, out, weight, w))
        return -2;
#if defined(__x86_64__) && defined(__GNUC__)
    if (!__builtin_cpu_supports("avx512bf16") || !__builtin_cpu_supports("avx512bw"))
        return -4;
#else
    return -4;
#endif
    for (size_t i = 0; i < in; ++i)
        if (!isfinite(bf16_to_float(input[i]))) return -3;
#if defined(__x86_64__) && defined(__GNUC__)
    if (project_interleaved64(input, weight, staged, rows, output_width, input_width, pair_chunk))
        return -3;
#endif
    for (size_t i = 0; i < out; ++i)
        if (!isfinite(bf16_to_float(staged[i]))) return -3;
    memcpy(output, staged, out * sizeof(*output));
    return 0;
}
