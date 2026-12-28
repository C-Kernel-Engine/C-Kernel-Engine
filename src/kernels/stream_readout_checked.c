#include "checked_float_buffer.h"

/* Scale the already rounded linear projection by the RMS of four streams.
 * Applying the denominator before rounding changes near-tied router scores. */
static int stream_inv(const float *streams, size_t count, size_t width,
                      float *output, size_t n, double *inv)
{
    if (!width || width > SIZE_MAX/4 || count < 4*width ||
        !ck_checked_region(streams,4*width) || !ck_checked_region(output,n) ||
        ck_checked_overlap(streams,4*width,output,n)) return -1;
    double sum = 0;
    for (size_t j = 0; j < 4*width; ++j)
        sum += (double)streams[j]*streams[j];
    if (!isfinite(sum)) return -3;
    *inv = 1.0/sqrt(sum/(4*width) + 1e-6);
    return 0;
}

int stream_rescale4_checked_f32(
    const float *streams, size_t streams_elements, const float *mix, size_t mix_elements,
    float *output, size_t output_elements, size_t width)
{
    if (mix_elements < 24 || output_elements < 24 || !ck_checked_region(mix,24) ||
        ck_checked_overlap(mix,24,output,24)) return -1;
    double inv;
    int rc = stream_inv(streams,streams_elements,width,output,24,&inv);
    if (rc) return rc;
    float tmp[24];
    for (size_t j = 0; j < 24; ++j) tmp[j] = (float)(mix[j]*inv);
    if (!ck_checked_finite(tmp,24)) return -3;
    for (size_t j = 0; j < 24; ++j) output[j] = tmp[j];
    return 0;
}

int stream_readout4_checked_f32(
    const float *streams, size_t streams_elements, const float *mix, size_t mix_elements,
    const float *scale, size_t scale_elements, const float *base, size_t base_elements,
    float *output, size_t output_elements, size_t width)
{
    if (output_elements < width || mix_elements < 4 || scale_elements < 1 || base_elements < 4)
        return -2;
    double inv;
    int rc = stream_inv(streams,streams_elements,width,output,width,&inv);
    if (rc) return rc;
    const float *in[] = {mix,scale,base};
    size_t sizes[] = {4,1,4};
    for (size_t i = 0; i < 3; ++i) {
        if (!ck_checked_region(in[i],sizes[i]) || ck_checked_overlap(in[i],sizes[i],output,width)) return -1;
        if (!ck_checked_finite(in[i],sizes[i])) return -3;
    }
    double coeff[4];
    for (size_t i = 0; i < 4; ++i) {
        double z = mix[i]*inv*scale[0]+base[i];
        coeff[i] = 1.0/(1.0+exp(-z)) + 1e-6;
    }
    for (int publish = 0; publish < 2; ++publish) {
        for (size_t j = 0; j < width; ++j) {
            double sum = 0;
            for (size_t i = 0; i < 4; ++i) sum += coeff[i]*streams[i*width+j];
            if (!isfinite((float)sum)) return -3;
            if (publish) output[j] = (float)sum;
        }
    }
    return 0;
}
