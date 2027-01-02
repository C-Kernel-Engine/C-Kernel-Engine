#ifndef CK_AUDIO_CODEC_H
#define CK_AUDIO_CODEC_H
#include <stddef.h>
#include <stdint.h>

/* Contiguous, disjoint spans. Zero indicates success. */
int audio_alaw_decode_f32(const uint8_t *codes, float *output, size_t count);
int audio_mulaw_decode_f32(const uint8_t *codes, float *output, size_t count);
int audio_pcm16le_encode_f32(const float *samples, uint8_t *pcm, size_t count, size_t bytes);
int audio_stereo_mean_f32(const float *left, const float *right, float *output, size_t count);
int audio_mid_side_f32(const float *mid, const float *side, float *left, float *right, size_t count);
int audio_power_four_thirds_f32(const int32_t *values, const int32_t *shifts, float *output, size_t count);
int audio_alias_butterfly_f32(const float *samples, float *output, size_t count);
int audio_polyphase_window_f32(const float *history, const int32_t *window, float *output, size_t history_count, size_t window_count, size_t channels);
int audio_hybrid_basis_f32(const int32_t *types, float *basis, float *synth, size_t blocks, size_t coefficients, size_t weights);
int audio_frequency_invert_f32(const float *samples, float *output, size_t count);
#endif
