#include <stddef.h>
#include <stdint.h>
#include <string.h>

int ck_linear_rows_bias_bf16_packed_checked(
    const uint16_t *, size_t, const uint16_t *, size_t, const uint16_t *, size_t,
    uint16_t *, size_t, uint16_t *, size_t, size_t, size_t, size_t, size_t);

static int span(const uint16_t *ptr, size_t elements)
{
    return ptr && (uintptr_t)ptr % _Alignof(uint16_t) == 0 &&
           elements <= (UINTPTR_MAX - (uintptr_t)ptr) / sizeof(*ptr);
}

static int overlaps(const uint16_t *a, size_t a_count, const uint16_t *b, size_t b_count)
{
    return (uintptr_t)a < (uintptr_t)b + b_count * sizeof(*b) &&
           (uintptr_t)b < (uintptr_t)a + a_count * sizeof(*a);
}

/* Stride-one valid grouped convolution. Each filter bank is prepared in
 * output tiles of 16, with input pairs in tap order within each input block. */
int ck_conv1d_token_major_bf16_packed_checked(
    const uint16_t *input, size_t input_elements,
    const uint16_t *weight, size_t weight_elements,
    const uint16_t *bias, size_t bias_elements,
    uint16_t *output, size_t output_elements,
    uint16_t *workspace, size_t workspace_elements,
    size_t input_rows, size_t rows, size_t channels, size_t out_channels,
    size_t taps, size_t groups, size_t input_group_width, size_t input_block, size_t pair_chunk)
{
    if (!taps || taps > input_rows || rows != input_rows - taps + 1 ||
        !groups || !channels || !out_channels || channels % groups || out_channels % groups ||
        channels / groups != input_group_width || input_rows > SIZE_MAX / channels ||
        taps > SIZE_MAX / input_group_width)
        return -2;
    const size_t inner = input_group_width * taps;
    const size_t out_group = out_channels / groups;
    if (!input_block || input_block % 2 || input_group_width % input_block ||
        inner % 2 || out_group % 16 || !pair_chunk || pair_chunk > inner / 2 ||
        rows > SIZE_MAX / inner || out_channels > SIZE_MAX / rows || out_channels > SIZE_MAX / inner)
        return -2;
    const size_t ni = input_rows * channels, nw = out_channels * inner;
    const size_t no = rows * out_channels, nu = rows * inner, np = rows * out_group;
    if (nu > SIZE_MAX - no || np > (SIZE_MAX - no - nu) / 2)
        return -2;
    const size_t ns = no + nu + 2 * np;
    if (input_elements < ni || weight_elements < nw || bias_elements < out_channels ||
        output_elements < no || workspace_elements < ns ||
        !span(input, ni) || !span(weight, nw) || !span(bias, out_channels) ||
        !span(output, no) || !span(workspace, ns))
        return -2;
    const uint16_t *sources[] = { input, weight, bias };
    const size_t source_counts[] = { ni, nw, out_channels };
    if (overlaps(output, no, workspace, ns))
        return -2;
    for (size_t i = 0; i < sizeof(sources) / sizeof(*sources); ++i)
        if (overlaps(sources[i], source_counts[i], output, no) ||
            overlaps(sources[i], source_counts[i], workspace, ns))
            return -2;

    uint16_t *unfolded = workspace + no;
    uint16_t *projected = unfolded + nu;
    uint16_t *stage = projected + np;
    for (size_t group = 0; group < groups; ++group) {
        for (size_t row = 0; row < rows; ++row)
            for (size_t col = 0; col < input_group_width; col += input_block)
                for (size_t tap = 0; tap < taps; ++tap)
                    memcpy(unfolded + row * inner + col * taps + tap * input_block,
                           input + (row + tap) * channels + group * input_group_width + col,
                           input_block * sizeof(*input));
        const int status = ck_linear_rows_bias_bf16_packed_checked(
            unfolded, nu, weight + group * out_group * inner, out_group * inner,
            bias + group * out_group, out_group, projected, np, stage, np,
            rows, inner, out_group, pair_chunk);
        if (status) return status;
        for (size_t row = 0; row < rows; ++row)
            memcpy(workspace + row * out_channels + group * out_group,
                   projected + row * out_group, out_group * sizeof(*projected));
    }
    memcpy(output, workspace, no * sizeof(*output));
    return 0;
}
