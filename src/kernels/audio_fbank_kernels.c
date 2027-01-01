/* Kaldi-compatible normalized mono PCM frontend, no dither, snip_edges=false. */
#include "ckernel_audio.h"
#include "checked_float_buffer.h"
#include <float.h>

enum {
    WINDOW = 400,
    HOP = 160,
    FFT = 512,
    HALF = FFT / 2,
    MELS = 80,
    WORK = WINDOW + 3 * FFT + 2 * HALF
};

static double mel(double hz) { return 1127.0 * log(1.0 + hz / 700.0); }

/* Pack the even/odd samples as a complex half-size transform, then
 * reconstruct paired real-spectrum bins before computing their power.
 * The ordering follows the scalar real FFT in dkaraush/tinyasr c2e03f26442a,
 * src/fbank.rs (Apache-2.0, third_party/tinyasr/LICENSE). */
static void power_spectrum(float *re, float *im, const float *cs, const float *sn) {
    for (int i = 0; i < HALF; i++) {
        im[i] = re[2 * i + 1];
        re[i] = re[2 * i];
    }
    for (unsigned i = 0, j = 0; i < HALF; ++i) {
        if (j > i) {
            float v = im[i];
            im[i] = im[j];
            im[j] = v;
            float tmp = re[i];
            re[i] = re[j];
            re[j] = tmp;
        }
        unsigned bit = HALF / 2;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
    }
    for (int stride = 1; stride < HALF; stride *= 2) {
        for (int start = 0; start < HALF; start += stride * 2) {
            for (int k = 0; k < stride; ++k) {
                int a = start + k, b = a + stride, w = k * (HALF / stride);
                float x = re[b] * cs[w] - im[b] * sn[w];
                float y = re[b] * sn[w] + im[b] * cs[w];
                re[b] = re[a] - x;
                im[b] = im[a] - y;
                re[a] += x;
                im[a] += y;
            }
        }
    }
    float dc = re[0] + im[0];
    re[0] = dc * dc;
    for (int i = 1; i < HALF / 2; i++) {
        int j = HALF - i;
        float er = 0.5f * (re[i] + re[j]), ei = 0.5f * (im[i] - im[j]);
        float odd_r = 0.5f * (im[i] + im[j]), odd_i = 0.5f * (re[j] - re[i]);
        float tr = cs[i] * odd_r - sn[i] * odd_i, ti = sn[i] * odd_r + cs[i] * odd_i;
        re[i] = (er + tr) * (er + tr) + (ei + ti) * (ei + ti);
        re[j] = (er - tr) * (er - tr) + (ti - ei) * (ti - ei);
    }
    int mid = HALF / 2;
    re[mid] = re[mid] * re[mid] + im[mid] * im[mid];
}

int audio_kaldi_fbank_16k_f32_checked(const float *pcm, size_t pcm_elements, float *output,
                                      size_t output_elements, float *work, size_t work_elements,
                                      size_t frames, size_t channels) {
    if (pcm_elements < HOP / 2 || pcm_elements > SIZE_MAX / sizeof(float) ||
        frames != (pcm_elements + HOP / 2) / HOP || channels != MELS ||
        output_elements != frames * MELS || work_elements < WORK ||
        !ck_checked_region(pcm, pcm_elements) || !ck_checked_region(output, output_elements) ||
        !ck_checked_region(work, WORK) ||
        ck_checked_overlap(pcm, pcm_elements, output, output_elements) ||
        ck_checked_overlap(work, WORK, pcm, pcm_elements) ||
        ck_checked_overlap(work, WORK, output, output_elements))
        return -1;
    for (size_t i = 0; i < pcm_elements; ++i)
        if (!(fabsf(pcm[i]) <= 1.0f))
            return -2;

    float *window = work, *re = window + WINDOW, *im = re + FFT;
    float *cs = im + FFT, *sn = cs + HALF, *left = sn + HALF, *right = left + HALF;
    const double tau = 6.28318530717958647693;
    for (int i = 0; i < WINDOW; ++i)
        window[i] = (float)pow(0.5 - 0.5 * cos(tau * i / (WINDOW - 1)), 0.85);
    /* Each FFT bin contributes to at most two adjacent mel triangles. */
    int band[HALF];
    double low = mel(20), step = (mel(7600) - low) / (MELS + 1);
    for (int k = 0; k < HALF; ++k) {
        cs[k] = (float)cos(tau * k / FFT);
        sn[k] = (float)-sin(tau * k / FFT);
        double pos = (mel(16000.0 * k / FFT) - low) / step;
        band[k] = (int)floor(pos);
        left[k] = (float)(band[k] + 1 - pos);
        right[k] = (float)(pos - band[k]);
    }
    for (size_t t = 0; t < frames; ++t) {
        float sum = 0;
        for (int j = 0; j < WINDOW; ++j) {
            ptrdiff_t p = (ptrdiff_t)(t * HOP) + j + HOP / 2 - WINDOW / 2;
            while (p < 0 || (size_t)p >= pcm_elements)
                p = p < 0 ? -1 - p : (ptrdiff_t)(2 * pcm_elements - 1) - p;
            re[j] = pcm[p];
            sum += re[j];
        }
        float mean = sum / WINDOW;
        float previous = re[0] - mean;
        for (int j = 0; j < WINDOW; ++j) {
            float current = re[j] - mean;
            re[j] = (current - 0.97f * previous) * window[j];
            previous = current;
        }
        for (int j = WINDOW; j < FFT; ++j)
            re[j] = 0;
        power_spectrum(re, im, cs, sn);
        float *row = output + t * MELS;
        for (int j = 0; j < MELS; ++j)
            row[j] = 0;
        for (int k = 0; k < HALF; ++k) {
            int b = band[k];
            if (b > 0 && b <= MELS)
                row[b - 1] += left[k] * re[k];
            if (b >= 0 && b < MELS)
                row[b] += right[k] * re[k];
        }
        for (int j = 0; j < MELS; ++j)
            row[j] = logf(fmaxf(row[j], FLT_EPSILON));
    }
    return 0;
}
