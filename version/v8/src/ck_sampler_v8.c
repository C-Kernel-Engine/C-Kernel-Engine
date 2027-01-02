#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "ck_sampler_v8.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    float probability;
    int32_t token_id;
} CKSampleCandidateV8;

static double ck_decoder_time_v8(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return -1.0;
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

int ck_timed_begin_v8(CKTimedDecoderV8 *timer, int rows) {
    if (!timer || timer->active || rows < 1 || timer->remaining < 0 ||
        (timer->remaining ? rows > timer->remaining : rows != 1)) return -1;
    timer->start = ck_decoder_time_v8();
    if (timer->start < 0) return -1;
    timer->active = rows;
    return 0;
}

int ck_timed_end_v8(CKTimedDecoderV8 *timer) {
    const double now = ck_decoder_time_v8();
    if (!timer || timer->active <= 0 || now < timer->start) return -1;
    const int decode = timer->remaining == 0;
    if (!decode) timer->remaining -= timer->active;
    timer->active = 0;
    timer->seconds = now - timer->start;
    return decode;
}

static int sample_argmax(const float *logits, int vocab_size) {
    int best = 0;
    float best_value = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_value) {
            best = i;
            best_value = logits[i];
        }
    }
    return best;
}

int ck_greedy_replay_v8(const float *seed, int vocab_size, int count,
                        ck_next_logits_v8 next, void *user,
                        const int *stops, int nstops, int *tokens) {
    if (!seed || vocab_size < 1 || count < 1 || !tokens || nstops < 0 ||
        (nstops && !stops) || (count > 1 && !next))
        return -1;
    const float *logits = seed;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < vocab_size; ++j)
            if (!isfinite(logits[j])) return -1;
        tokens[i] = sample_argmax(logits, vocab_size);
        for (int j = 0; j < nstops; ++j)
            if (tokens[i] == stops[j]) return i + 1;
        if (i + 1 < count) {
            logits = next(tokens[i], user);
            if (!logits) return -1;
        }
    }
    return count;
}

int ck_greedy_feed_v8(const float *logits, int vocab_size, int count,
                      const int *stops, int nstops, int *tokens, int *written) {
    if (!logits || vocab_size < 1 || !tokens || !written || *written < 0 ||
        *written >= count || nstops < 0 || (nstops && !stops)) return -1;
    for (int j = 0; j < nstops; ++j)
        if (*written && tokens[*written - 1] == stops[j]) return -1;
    int token;
    if (ck_greedy_replay_v8(logits, vocab_size, 1, NULL, NULL,
                            NULL, 0, &token) != 1) return -1;
    tokens[(*written)++] = token;
    for (int j = 0; j < nstops; ++j)
        if (token == stops[j]) return 0;
    return *written < count;
}

static int compare_candidates_descending(const void *left, const void *right) {
    const CKSampleCandidateV8 *a = (const CKSampleCandidateV8 *)left;
    const CKSampleCandidateV8 *b = (const CKSampleCandidateV8 *)right;
    if (a->probability > b->probability) return -1;
    if (a->probability < b->probability) return 1;
    if (a->token_id < b->token_id) return -1;
    if (a->token_id > b->token_id) return 1;
    return 0;
}

static int sample_in_token_order(
    const float *probabilities,
    int vocab_size,
    float random_value) {
    float total = 0.0f;
    int fallback = 0;
    for (int i = 0; i < vocab_size; ++i) {
        total += probabilities[i];
        if (probabilities[i] > 0.0f) fallback = i;
    }
    const float target = random_value * total;
    float cumulative = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        cumulative += probabilities[i];
        if (cumulative > target) return i;
    }
    return fallback;
}

int ck_sample_top_p_v8(
    float *logits,
    int vocab_size,
    float temperature,
    float top_p,
    float random_value) {
    if (!logits || vocab_size <= 0 || !isfinite(temperature) ||
        !isfinite(top_p) || !isfinite(random_value) ||
        random_value < 0.0f || random_value >= 1.0f) {
        return -1;
    }
    if (temperature <= 0.0f || top_p <= 0.0f) {
        return sample_argmax(logits, vocab_size);
    }

    float max_logit = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    if (!isfinite(max_logit)) return -1;

    float sum = 0.0f;
    for (int i = 0; i < vocab_size; ++i) {
        logits[i] = expf((logits[i] - max_logit) / temperature);
        sum += logits[i];
    }
    if (!(sum > 0.0f) || !isfinite(sum)) return -1;
    for (int i = 0; i < vocab_size; ++i) {
        logits[i] /= sum;
    }

    /* top_p=1 is ordinary categorical sampling and requires no ordering. */
    if (top_p >= 1.0f) {
        return sample_in_token_order(logits, vocab_size, random_value);
    }

    CKSampleCandidateV8 *candidates = (CKSampleCandidateV8 *)malloc(
        (size_t)vocab_size * sizeof(*candidates));
    if (!candidates) return sample_argmax(logits, vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        candidates[i].probability = logits[i];
        candidates[i].token_id = i;
    }
    qsort(
        candidates,
        (size_t)vocab_size,
        sizeof(*candidates),
        compare_candidates_descending);

    float nucleus_mass = 0.0f;
    int nucleus_size = 0;
    do {
        nucleus_mass += candidates[nucleus_size].probability;
        ++nucleus_size;
    } while (nucleus_size < vocab_size && nucleus_mass < top_p);

    const float target = random_value * nucleus_mass;
    float cumulative = 0.0f;
    int result = candidates[nucleus_size - 1].token_id;
    for (int i = 0; i < nucleus_size; ++i) {
        cumulative += candidates[i].probability;
        if (cumulative > target) {
            result = candidates[i].token_id;
            break;
        }
    }
    free(candidates);
    return result;
}
