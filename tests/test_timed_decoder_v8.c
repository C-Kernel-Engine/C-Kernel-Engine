/* Tiny generated-model ABI fixture for the native timed runner. */
#include "ck_sampler_v8.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static int pos, first;
static float scores[3];
static const int32_t stop = 2;

int ck_model_init(const char *unused) {
    (void)unused;
    CKTimedDecoderV8 timer = {.remaining = 1};
    assert(ck_timed_end_v8(&timer) == -1);
    assert(ck_timed_begin_v8(&timer, 2) == -1);
    assert(!ck_timed_begin_v8(&timer, 1));
    assert(ck_timed_begin_v8(&timer, 1) == -1);
    assert(ck_timed_end_v8(&timer) == 0 && timer.seconds >= 0);
    assert(ck_timed_begin_v8(&timer, 2) == -1);
    assert(!ck_timed_begin_v8(&timer, 1));
    assert(ck_timed_end_v8(&timer) == 1);
    return 0;
}
void ck_model_free(void) {}
int ck_model_get_context_window(void) { return 261; }
int ck_model_get_vocab_size(void) { return 3; }
int ck_model_get_num_stop_tokens(void) { return 1; }
const int32_t *ck_model_get_stop_tokens(void) { return &stop; }
int ck_model_get_active_tokens(void) { return pos; }
int ck_model_get_logits_stride(void) { return 0; }
float *ck_model_get_logits(void) { return scores; }
int ck_model_embed_tokens(const int32_t *ids, int n) {
    if (!pos) first = ids[0];
    pos += n;
    scores[1] = first == 0 ? NAN : 2;
    scores[2] = first == 2 ? 3 : 1;
    return 0;
}
int ck_model_decode(int32_t id, float *unused) {
    (void)unused;
    assert(id == 1);
    ++pos;
    scores[2] = 3;
    return 0;
}
int ck_model_decode_tokens(const int32_t *ids, int n, char *text, int size) {
    assert(size >= 3 && n == 2 && ids[0] == 1 && ids[1] == 2);
    memcpy(text, "ok", 3);
    return 2;
}
