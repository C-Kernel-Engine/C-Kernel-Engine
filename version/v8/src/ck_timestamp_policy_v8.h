#ifndef CK_TIMESTAMP_POLICY_V8_H
#define CK_TIMESTAMP_POLICY_V8_H
#include <math.h>
#include <stdint.h>

/* Decoder timestamp grammar from run_whisper_v8.apply_timestamp_logits_contract.
 * Apply after the generated suppression lists. Compare aggregate timestamp
 * mass with the largest text logit, using max-shifted FP32 accumulation. */
static int ck_timestamp_mask(float *scores, int vocab, const int32_t *history, int n,
                             int disabled, int eos, int initial) {
    if (!scores || n < 0 || (n && !history) || eos < 0 || eos >= disabled ||
        disabled >= vocab - 1) return -1;
    int first = disabled + 1;
    scores[disabled] = -INFINITY;
    int last = n && history[n-1] >= first;
    int prev = n < 2 || history[n-2] >= first;
    if (last) {
        if (prev) {
            for (int i = first; i < vocab; ++i) scores[i] = -INFINITY;
        } else {
            for (int i = 0; i < eos; ++i) scores[i] = -INFINITY;
        }
    }
    if (!n) {
        for (int i = 0; i < first; ++i) scores[i] = -INFINITY;
        if (initial >= 0 && initial < vocab-first)
            for (int i = first+initial+1; i < vocab; ++i) scores[i] = -INFINITY;
        return 0;
    }
    for (int k = n-1; k >= 0; --k) {
        if (history[k] < first) continue;
        if (history[k] >= vocab) return -1;
        int end = history[k] + !(last && !prev);
        for (int i = first; i < end; ++i) scores[i] = -INFINITY;
        break;
    }
    float text = -INFINITY, peak = -INFINITY;
    for (int i = 0; i < first; ++i) if (scores[i] > text) text = scores[i];
    for (int i = first; i < vocab; ++i) if (scores[i] > peak) peak = scores[i];
    if (isfinite(peak) && isfinite(text)) {
        float mass = 0;
        for (int i = first; i < vocab; ++i) mass += expf(scores[i]-peak);
        if ((double)peak + logf(mass) > text)
            for (int i = 0; i < first; ++i) scores[i] = -INFINITY;
    }
    return 0;
}
#endif
