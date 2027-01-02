#ifndef CK_SAMPLER_V8_H
#define CK_SAMPLER_V8_H

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Sample one token from mutable logits.
 *
 * random_value must be in [0, 1). The function uses an allocation-free O(V)
 * categorical path when top_p >= 1 and an exact O(V log V) nucleus path when
 * 0 < top_p < 1. Non-positive temperature or top_p selects greedy argmax.
 */
int ck_sample_top_p_v8(
    float *logits,
    int vocab_size,
    float temperature,
    float top_p,
    float random_value);

/* A caller-owned clock for one synchronous request. Initialize as
 * CKTimedDecoderV8 timer = { .remaining = prompt_tokens }. Start each
 * model call with begin, then end on success. Discard on model failure.
 * End returns 0 for prefill, 1 for decode and -1 on error. */
typedef struct {
    int remaining;
    int active;
    double start;
    double seconds;
} CKTimedDecoderV8;

int ck_timed_begin_v8(CKTimedDecoderV8 *timer, int rows);
int ck_timed_end_v8(CKTimedDecoderV8 *timer);

/* Resumable greedy diagnostics. Initialize written to zero. The caller
 * supplies count slots. Consume one vector and return 1 for another vector,
 * 0 after a stop or budget exhaustion, or -1 on invalid input. */
int ck_greedy_feed_v8(const float *logits, int vocab_size, int count,
                      const int *stops, int nstops, int *tokens, int *written);

/* Greedy diagnostic replay. The seed logits and callback output are
 * borrowed until the next synchronous callback. The callback consumes
 * the selected ID and supplies the next logits, or NULL on failure.
 * Write at most count IDs. Return the number written including the first stop
 * token, or -1 on failure. Never advance after the final token. */
typedef const float *(*ck_next_logits_v8)(int token, void *user);
int ck_greedy_replay_v8(const float *seed, int vocab_size, int count,
                        ck_next_logits_v8 next, void *user,
                        const int *stops, int nstops, int *tokens);

#ifdef __cplusplus
}
#endif

#endif
