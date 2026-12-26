#include "checked_float_buffer.h"

/* Four residual streams. Each coefficient row contains four pre weights,
 * four post weights, then a source-major 4x4 transport matrix. */
static void normalize_axis(float *a, int stride, float epsilon)
{
    for (int k = 0; k < 4; ++k) {
        float *v = a + k * (stride == 1 ? 4 : 1);
        float sum = 0;
        for (int j = 0; j < 4; ++j) sum += v[j*stride];
        for (int j = 0; j < 4; ++j) v[j*stride] /= sum + epsilon;
    }
}

int manifold_coefficients4_checked_f32(
    const float *mix, size_t mix_elements, const float *scale, size_t scale_elements,
    const float *base, size_t base_elements, float *output, size_t output_elements,
    size_t rows, size_t iterations, float epsilon)
{
    size_t n;
    if (!ck_checked_span(rows, 24, 24, &n) || mix_elements < n || output_elements < n ||
        scale_elements < 3 || base_elements < 24 || !iterations || iterations > 1024) return -2;
    if (!(epsilon > 0 && epsilon < 1) || !ck_checked_region(mix, n) ||
        !ck_checked_region(scale, 3) || !ck_checked_region(base, 24) ||
        !ck_checked_region(output, n) || ck_checked_overlap(mix, n, output, n) ||
        ck_checked_overlap(scale, 3, output, n) || ck_checked_overlap(base, 24, output, n)) return -1;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = i % 24;
        if (!isfinite(mix[i]*scale[j < 8 ? j/4 : 2] + base[j])) return -3;
    }
    for (size_t r = 0; r < rows; ++r) {
        float *v = output + 24*r;
        for (int j = 0; j < 24; ++j)
            v[j] = mix[24*r+j]*scale[j < 8 ? j/4 : 2] + base[j];
        for (int j = 0; j < 4; ++j) {
            v[j] = 1.0f / (1.0f + expf(-v[j])) + epsilon;
            v[4+j] = 2.0f / (1.0f + expf(-v[4+j]));
        }
        float *a = v + 8;
        for (int i = 0; i < 16; i += 4) {
            float maximum = a[i], sum = 0;
            for (int j = 1; j < 4; ++j) maximum = fmaxf(maximum, a[i+j]);
            for (int j = 0; j < 4; ++j) {
                a[i+j] = expf(a[i+j] - maximum);
                sum += a[i+j];
            }
            for (int j = 0; j < 4; ++j) a[i+j] = a[i+j] / sum + epsilon;
        }
        normalize_axis(a, 4, epsilon);
        for (size_t k = 1; k < iterations; ++k) {
            normalize_axis(a, 1, epsilon);
            normalize_axis(a, 4, epsilon);
        }
    }
    return 0;
}

static int stream_mix(const float *streams, size_t stream_elements,
    const float *coefficients, size_t coefficient_elements,
    const float *branch, size_t branch_elements, float *output, size_t output_elements,
    size_t rows, size_t width, int post)
{
    size_t n, nc;
    if (!ck_checked_span(rows, width, width, &n) || n > SIZE_MAX/sizeof(float)/4 ||
        !ck_checked_span(rows, 24, 24, &nc) || stream_elements < 4*n ||
        coefficient_elements < nc || (post && branch_elements < n)) return -2;
    const size_t count = post ? 4*n : n;
    if (output_elements < count) return -2;
    if (!ck_checked_region(streams, 4*n) || !ck_checked_region(coefficients, nc) ||
        !ck_checked_region(output, count) || ck_checked_overlap(streams, 4*n, output, count) ||
        ck_checked_overlap(coefficients, nc, output, count) ||
        (post && (!ck_checked_region(branch, n) || ck_checked_overlap(branch, n, output, count)))) return -1;
    for (int publish = 0; publish < 2; ++publish) {
        for (size_t r = 0; r < rows; ++r) {
            const float *c = coefficients + 24*r;
            const size_t destinations = post ? 4 : 1;
            for (size_t dst = 0; dst < destinations; ++dst) {
                for (size_t j = 0; j < width; ++j) {
                    float value = post ? branch[r*width+j] * c[4+dst] : 0;
                    for (size_t src = 0; src < 4; ++src)
                        value += streams[(4*r+src)*width+j] * c[post ? 8+4*src+dst : src];
                    if (!isfinite(value)) return -3;
                    if (publish) output[(destinations*r+dst)*width+j] = value;
                }
            }
        }
    }
    return 0;
}

int manifold_pre4_checked_f32(const float *streams, size_t stream_elements,
    const float *coefficients, size_t coefficient_elements, float *output, size_t output_elements,
    size_t rows, size_t width)
{
    return stream_mix(streams, stream_elements, coefficients, coefficient_elements,
                      NULL, 0, output, output_elements, rows, width, 0);
}

int manifold_post4_checked_f32(const float *streams, size_t stream_elements,
    const float *coefficients, size_t coefficient_elements, const float *branch, size_t branch_elements,
    float *output, size_t output_elements, size_t rows, size_t width)
{
    return stream_mix(streams, stream_elements, coefficients, coefficient_elements,
                      branch, branch_elements, output, output_elements, rows, width, 1);
}
