#include "checked_float_buffer.h"
#include "bf16_utils.h"

static float rounded(float value, int bf16) {
    return bf16 ? bf16_to_float(float_to_bf16(value)) : value;
}

/* Explicit per-position trigonometric tables separate frequency generation
 * from rotation. Both Q and K can use this same checked operation. */
static int rotate_rows(const float *input, size_t input_elements,
    const float *cosine, const float *sine, size_t table_elements,
    float *output, size_t output_elements, size_t tokens, size_t heads,
    size_t head_dim, int bf16, int split_half)
{
    size_t ni, nt;
    if (!head_dim || (head_dim & 1) || !heads || heads > SIZE_MAX / head_dim ||
        !ck_checked_span(tokens, heads * head_dim, heads * head_dim, &ni) ||
        !ck_checked_span(tokens, head_dim / 2, head_dim / 2, &nt) ||
        input_elements < ni || output_elements < ni || table_elements < nt) return -2;
    if (!ck_checked_region(input, ni) || !ck_checked_region(output, ni) ||
        !ck_checked_region(cosine, nt) || !ck_checked_region(sine, nt) ||
        ck_checked_overlap(input, ni, output, ni) ||
        ck_checked_overlap(cosine, nt, output, ni) ||
        ck_checked_overlap(sine, nt, output, ni)) return -1;
    if (!ck_checked_finite(input, ni) || !ck_checked_finite(cosine, nt) ||
        !ck_checked_finite(sine, nt)) return -3;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t t = 0; t < tokens; ++t)
            for (size_t h = 0; h < heads; ++h)
                for (size_t d = 0; d < head_dim / 2; ++d) {
                    size_t at = (t * heads + h) * head_dim + (split_half ? d : 2 * d);
                    size_t other = at + (split_half ? head_dim / 2 : 1);
                    size_t phase = t * (head_dim / 2) + d;
                    float a = input[at], b = input[other];
                    float c = cosine[phase], s = sine[phase];
                    if (bf16 && (rounded(a, 1) != a || rounded(b, 1) != b ||
                        rounded(c, 1) != c || rounded(s, 1) != s)) return -3;
                    float left = rounded(rounded(a * c, bf16) - rounded(b * s, bf16), bf16);
                    float right = rounded(rounded(b * c, bf16) + rounded(a * s, bf16), bf16);
                    if (!isfinite(left) || !isfinite(right)) return -3;
                    if (pass) { output[at] = left; output[other] = right; }
                }
    return 0;
}

int rope_pairwise_rows_f32_checked(const float *input, size_t input_elements,
    const float *cosine, const float *sine, size_t table_elements,
    float *output, size_t output_elements, size_t tokens, size_t heads, size_t head_dim)
{
    return rotate_rows(input, input_elements, cosine, sine, table_elements,
        output, output_elements, tokens, heads, head_dim, 0, 0);
}

int rope_pairwise_rows_bf16_storage_checked(const float *input, size_t input_elements,
    const float *cosine, const float *sine, size_t table_elements,
    float *output, size_t output_elements, size_t tokens, size_t heads, size_t head_dim)
{
    return rotate_rows(input, input_elements, cosine, sine, table_elements,
        output, output_elements, tokens, heads, head_dim, 1, 0);
}

int rope_split_rows_f32_checked(const float *input, size_t input_elements,
    const float *cosine, const float *sine, size_t table_elements,
    float *output, size_t output_elements, size_t tokens, size_t heads, size_t head_dim)
{
    return rotate_rows(input, input_elements, cosine, sine, table_elements,
        output, output_elements, tokens, heads, head_dim, 0, 1);
}

int rope_split_yarn_position_f32_checked(const float *input, size_t input_elements,
    float *output, size_t output_elements, size_t heads, size_t head_dim,
    size_t rotary_dim, size_t capacity, size_t position, float freq_base,
    float factor, float low, float high)
{
    if (!isfinite(factor) || factor < 1.0f || !isfinite(low) ||
        !isfinite(high) || low < 0.0f || high <= low)
        return -2;
    size_t n;
    if (!rotary_dim || (rotary_dim & 1) || rotary_dim > head_dim ||
        position >= capacity || !isfinite(freq_base) || freq_base <= 1.0f ||
        !ck_checked_span(heads, head_dim, head_dim, &n) ||
        input_elements != n || output_elements != n) return -2;
    if (!ck_checked_region(input, n) || !ck_checked_region(output, n) ||
        ck_checked_overlap(input, n, output, n)) return -1;
    if (!ck_checked_finite(input, n)) return -3;
    const size_t half = rotary_dim / 2;
    for (int publish = 0; publish < 2; ++publish)
        for (size_t d = 0; d < half; ++d) {
            const double ramp = fmin(1.0, fmax(0.0, ((double)d - low) / (high - low)));
            const double scale = 1.0 + ramp * (1.0 / factor - 1.0);
            const double angle = (double)position * pow((double)freq_base, -(double)d / half) * scale;
            const float c = (float)cos(angle), s = (float)sin(angle);
            for (size_t h = 0; h < heads; ++h) {
                const size_t a = h * head_dim + d, b = a + half;
                const float left = input[a] * c - input[b] * s;
                const float right = input[b] * c + input[a] * s;
                if (!isfinite(left) || !isfinite(right)) return -3;
                if (publish) {
                    output[a] = left;
                    output[b] = right;
                }
            }
        }
    for (size_t h = 0; h < heads; ++h)
        for (size_t d = rotary_dim; d < head_dim; ++d)
            output[h * head_dim + d] = input[h * head_dim + d];
    return 0;
}

int rope_split_partial_position_f32_checked(const float *input, size_t input_elements,
    float *output, size_t output_elements, size_t heads, size_t head_dim,
    size_t rotary_dim, size_t capacity, size_t position, float freq_base)
{
    return rope_split_yarn_position_f32_checked(input, input_elements, output, output_elements,
        heads, head_dim, rotary_dim, capacity, position, freq_base, 1.0f, 0.0f, 1.0f);
}
