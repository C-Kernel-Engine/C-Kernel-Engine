#ifndef CK_AUDIO_FILTERBANK_H
#define CK_AUDIO_FILTERBANK_H
#include <stddef.h>

/* Disjoint, contiguous FP32 spans. Coefficients are row major.
 * Construct a windowed transform by folding the window into the basis. */
int audio_filterbank_project_f32(const float *samples, size_t bins,
                                const float *basis, size_t coefficients,
                                float *output, size_t rows);
/* Sum the previous tail and current head. Caller retains the next tail. */
int audio_overlap_add_f32(const float *tail, const float *head, float *output, size_t count);
#endif
