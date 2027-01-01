#include "ck_audio_filterbank.h"
#include <stdint.h>

int audio_filterbank_project_f32(const float *samples, size_t bins,
                                const float *basis, size_t coefficients,
                                float *output, size_t rows) {
    if (!samples || !basis || !output || !bins || !rows ||
        coefficients > SIZE_MAX / sizeof(float) || rows > coefficients / bins)
        return -1;
    for (size_t r = 0; r < rows; ++r) {
        double sum = 0;
        for (size_t i = 0; i < bins; ++i)
            sum += (double)basis[r*bins + i] * samples[i];
        output[r] = (float)sum;
    }
    return 0;
}

int audio_overlap_add_f32(const float *tail, const float *head, float *output, size_t count) {
    if (!tail || !head || !output || !count || count > SIZE_MAX / sizeof(float)) return -1;
    for (size_t i = 0; i < count; ++i) output[i] = tail[i] + head[i];
    return 0;
}
