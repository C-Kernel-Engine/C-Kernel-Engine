#include "ck_audio_codec.h"
#include <float.h>
#include <math.h>
#include <string.h>

int audio_alaw_decode_f32(const uint8_t *codes, float *output, size_t count) {
    if (!codes || !output || !count) return -1;
    for (size_t i = 0; i < count; ++i) {
        unsigned code = codes[i] ^ 0x55u;
        unsigned exponent = (code >> 4) & 7;
        int value = ((code & 15) << 4) + 8;
        if (exponent) value = (value + 256) << (exponent - 1);
        output[i] = (code & 128 ? value : -value) / 32768.0f;
    }
    return 0;
}

int audio_mulaw_decode_f32(const uint8_t *codes, float *output, size_t count) {
    if (!codes || !output || !count) return -1;
    for (size_t i = 0; i < count; ++i) {
        unsigned code = codes[i] ^ 0xffu;
        int value = ((((code & 15) << 3) + 132) << ((code >> 4) & 7)) - 132;
        output[i] = (code & 128 ? -value : value) / 32768.0f;
    }
    return 0;
}

int audio_pcm16le_encode_f32(const float *samples, uint8_t *pcm, size_t count, size_t bytes) {
    if (!samples || !pcm || !count || count > SIZE_MAX/2 || bytes < 2*count) return -1;
    for (size_t i = 0; i < count; ++i) {
        float v = samples[i];
        if (!isfinite(v)) return -1;
        int sample = v >= 1 ? 32767 : v <= -1 ? -32768 : (int)roundf(v * 32768.0f);
        uint16_t word = (uint16_t)(sample > 32767 ? 32767 : sample);
        pcm[2*i] = (uint8_t)word;
        pcm[2*i+1] = (uint8_t)(word >> 8);
    }
    return 0;
}

int audio_stereo_mean_f32(const float *left, const float *right, float *output, size_t count) {
    if (!left || !right || !output || !count) return -1;
    for (size_t i = 0; i < count; ++i) output[i] = .5f*(left[i]+right[i]);
    return 0;
}

int audio_mid_side_f32(const float *mid, const float *side, float *left, float *right, size_t count) {
    if (!mid || !side || !left || !right || !count) return -1;
    for (size_t i = 0; i < count; ++i) {
        left[i] = (mid[i]+side[i])*0.7071067811865475f;
        right[i] = (mid[i]-side[i])*0.7071067811865475f;
    }
    return 0;
}

int audio_power_four_thirds_f32(const int32_t *values, const int32_t *shifts, float *output, size_t count) {
    if (!values || !shifts || !output || !count) return -1;
    for (size_t i = 0; i < count; ++i) {
        double v = values[i];
        double y = v ? v*cbrt(fabs(v))*exp2(.25*shifts[i]) : 0;
        if (!isfinite(y) || fabs(y) > FLT_MAX) return -1;
        output[i] = (float)y;
    }
    return 0;
}

int audio_alias_butterfly_f32(const float *samples, float *output, size_t count) {
    static const double alias[] = {-.6,-.535,-.33,-.185,-.095,-.041,-.0142,-.0037};
    if (!samples || !output || !count || count > 576 || count % 18) return -1;
    memcpy(output, samples, count*sizeof(float));
    for (size_t i = 18; i < count; i += 18) {
        for (size_t j = 0; j < 8; ++j) {
            double v = alias[j], norm = sqrt(1+v*v);
            double a = samples[i-1-j], b = samples[i+j];
            output[i-1-j] = (float)((a-b*v)/norm);
            output[i+j] = (float)((b+a*v)/norm);
        }
    }
    return 0;
}

int audio_polyphase_window_f32(const float *history, const int32_t *window, float *output,
                               size_t history_count, size_t window_count, size_t channels) {
    if (!history || !window || !output || history_count != 1024 ||
        window_count != 512 || channels != 32) return -1;
    for (int i = 0; i < 32; ++i) {
        double sum = 0;
        for (int j = 0; j < 16; ++j)
            sum += (double)window[j*32+i] * history[j*64+(j%2)*32+i];
        output[i] = (float)(sum / 65536);
    }
    return 0;
}

int audio_hybrid_basis_f32(const int32_t *types, float *basis, float *synth, size_t blocks, size_t coefficients, size_t weights) {
    if (!types || !basis || !synth || blocks != 4 || coefficients != 2592 || weights != 2048) return -1;
    const double pi = acos(-1.);
    memset(basis, 0, coefficients * sizeof(float));
    for (int b = 0; b < 4; ++b) {
        int type = types[b];
        if (type < 0 || type > 3) return -1;
        int n = type == 2 ? 6 : 18;
        for (int i = 0; i < 2*n; ++i) {
            double window = sin(pi*(i+.5)/(2*n));
            if (type == 1 && i >= 18)
                window = i < 24 ? 1 : i < 30 ? sin(pi*(i-18+.5)/12) : 0;
            if (type == 3 && i < 18)
                window = i < 6 ? 0 : i < 12 ? sin(pi*(i-6+.5)/12) : 1;
            for (int j = 0; j < n; ++j)
                basis[b*648+i*n+j] = window*cos(pi/n*(i+.5+n/2)*(j+.5));
        }
    }
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 32; ++j)
            synth[i*32+j] = cos(pi/64*(i+16)*(2*j+1));
    return 0;
}

int audio_frequency_invert_f32(const float *samples, float *output, size_t count) {
    if (!samples || !output || count != 576) return -1;
    for (int t = 0; t < 18; ++t)
        for (int b = 0; b < 32; ++b)
            output[t*32+b] = ((b&t)&1) ? -samples[b*18+t] : samples[b*18+t];
    return 0;
}
