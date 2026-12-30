#include "ck_http_batch_v8.h"
#include "ck_model_abi_v8.h"
#include "ck_sampler_v8.h"
#include <stdlib.h>
#include <json-c/json.h>
#include <time.h>
#include <string.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

int ck_http_batch_open(CKHTTPBatch *b, CKSessionV8 *session, size_t budget, size_t *required) {
    CKModelRuntimeDescriptorV8 d = {0};
    size_t needed = 0;
    if (ck_session_v8_get_model_descriptor(session, &d, sizeof d) ||
        !d.vocab_size || d.vocab_size > INT32_MAX ||
        d.vocab_size > SIZE_MAX / (2 * sizeof(float))) return -1;
    b->session = session;
    b->vocab = d.vocab_size;
    b->stop_count = ck_session_v8_get_stop_token_ids(session, b->stops, 64);
    size_t bytes = b->vocab * sizeof(float);
    if (b->schedule == CK_HTTP_PHASE && ck_session_v8_batch2_phase_capabilities(session) != 3) return -1;
    if (b->stop_count <= 0) return -1;
    size_t logits = 2 * bytes;
    int rc = ck_session_v8_batch2_enable(session, budget > logits ? budget - logits : 0, &needed);
    if (needed > SIZE_MAX - logits) return -1;
    if (needed) *required = needed + logits;
    if (rc || budget < logits) return -1;
    b->logits[0] = malloc(bytes);
    b->logits[1] = malloc(bytes);
    return b->logits[0] && b->logits[1] ? 0 : -1;
}

void ck_http_batch_close(CKHTTPBatch *b) {
    for (int i = 0; i < 32; ++i) json_object_put(b->recent[i]);
    for (int i = 0; i < 2; ++i) free(b->parked[i].ids);
    free(b->logits[0]);
    free(b->logits[1]);
    pthread_cond_destroy(&b->changed);
    pthread_mutex_destroy(&b->entry);
    pthread_mutex_destroy(&b->mu);
}

/* Every eligible native slot must have exactly one valid next token.
 * Retirement also drives this barrier so a lone waiter cannot get stuck. */
static void advance(CKHTTPBatch *b) {
    if (!b->failed && b->pending && b->pending == b->ready) {
        uint32_t mask = 0;
        unsigned staged = b->pending & b->staging;
        int mixed = staged && staged != b->pending;
        if (mixed) {
            unsigned slot = staged == 1 ? 0 : 1;
            int expected = b->consumed[slot] + 1;
            int (*step)(CKSessionV8 *, const int32_t *, const uint64_t *, uint32_t,
                        float *const *, uint32_t *, int32_t *) = b->schedule == CK_HTTP_REPLAY
                        ? ck_session_v8_batch2_mixed_step
                        : ck_session_v8_batch2_mixed_step_prefill_phase;
            if (step(b->session, b->next,
                    b->tickets, slot, b->logits, &mask, &b->consumed[slot]) ||
                    mask != 3 || b->consumed[slot] != expected) b->failed = 1;
        } else if (staged) {
            /* Two staged prompts are independent, never two decode rows. */
            for (unsigned i = 0; i < 2; ++i) {
                if (!(staged & (1u << i))) continue;
                int expected = b->consumed[i] + 1;
                int (*append)(CKSessionV8 *, uint32_t, uint64_t, const int32_t *, int32_t,
                              float *, int32_t *) = b->schedule == CK_HTTP_REPLAY
                              ? ck_session_v8_batch2_prefill_append
                              : ck_session_v8_batch2_prefill_append_phase;
                if (append(b->session, i,
                        b->tickets[i], &b->next[i], 1, b->logits[i], &b->consumed[i]) ||
                        b->consumed[i] != expected) {
                    b->failed = 1;
                    break;
                }
            }
        } else if (ck_session_v8_batch2_step(b->session, b->next, b->logits, &mask) ||
                   mask != b->pending) b->failed = 1;
        if (!b->failed && mask == 3) {
            ++b->total_shared;
            b->total_mixed += mixed;
            for (int i = 0; i < 2; ++i) {
                ++b->shared[i];
                b->mixed[i] += mixed;
                const char *peer = json_object_get_string(json_object_object_get(
                    b->active[1-i], "response_id"));
                for (int k = 0; k <= mixed; ++k) {
                    const char *key = k ? "mixed_with" : "shared_with";
                    json_object *counts = json_object_object_get(b->active[i], key);
                    json_object *value = json_object_object_get(counts, peer);
                    if (value) json_object_int_inc(value, 1);
                    else json_object_object_add(counts, peer, json_object_new_int(1));
                }
            }
        }
        b->pending = 0;
    }
    pthread_cond_broadcast(&b->changed);
}

/* HTTP admission lanes need not correspond to physical state slots.
 * Choose only idle arenas under mu, after formatting and exact encoding. */
static int reserve(CKHTTPBatch *b, CKBatchReplay *r, const int32_t *ids, int n) {
    int best = -1, victim = -1;
    int rewindable = b->schedule == CK_HTTP_REPLAY && ck_session_v8_can_rewind_prefix(b->session);
    for (int i = 0; i < 2; ++i) {
        if (b->active[i]) continue;
        History *h = &b->parked[i];
        if (victim < 0 || h->used < b->parked[victim].used) victim = i;
        int matched = reusable_prefix(h, &r->key, ids, n, rewindable);
        if (matched > r->reused || (matched && matched == r->reused &&
            matched == h->ticket.position && r->rewound)) {
            r->reused = matched;
            r->rewound = h->ticket.position - matched;
            best = i;
        }
    }
    return best < 0 ? victim : best;
}

static int admit(CKHTTPBatch *b, CKBatchReplay *r, const int32_t *ids, int count) {
    unsigned slot = r->slot;
    History old = b->parked[slot];
    b->parked[slot] = (History){0};
    free(old.ids);
    if (r->reused) {
        strcpy(r->previous, old.request_id);
        return ck_session_v8_batch2_resume_prefix(b->session, slot, old.ticket.generation,
                    old.ticket.position, r->reused, count, &b->tickets[slot]);
    }
    if (old.ticket.generation && ck_session_v8_batch2_reset_slot(b->session, slot))
        return -1;
    if (b->schedule != CK_HTTP_WHOLE)
        return ck_session_v8_batch2_prefill_begin(b->session, slot, count, &b->tickets[slot]);
    return ck_session_v8_batch2_prefill(b->session, slot, ids, count,
                                        b->logits[slot], &b->tickets[slot]);
}

int ck_http_batch_run(CKHTTPBatch *b, CKBatchReplay *replay, int32_t **buffer, int count,
    const char *id, const CKSessionGenerateRequestV8 *request, ck_session_token_callback_v8 emit, void *ctx, int (*cancelled)(void *),
    void *owner, CKSessionGenerateResultV8 *out, unsigned *shared) {

    int limit = request->max_tokens;
    int32_t *ids = *buffer;
    int rc = CK_SESSION_V8_ERROR_RUNTIME;
    ck_http_batch_lock(b);
    int chosen = reserve(b, replay, ids, count);
    if (chosen < 0) {
        pthread_mutex_unlock(&b->mu);
        return CK_SESSION_V8_ERROR_BUSY;
    }
    unsigned slot = replay->slot = (unsigned)chosen;
    unsigned bit = 1u << slot;
    /* Draws for a request are independent of the peer's retirement order. */
    unsigned seed = request->temperature > 0 ? (unsigned)rand() : 0;
    double start = now_ms();
    b->shared[slot] = b->mixed[slot] = 0;
    b->active[slot] = json_tokener_parse(
        "{\"schema\":\"cke.batch2_response_observation.v1\",\"shared_with\":{},\"mixed_with\":{}}");
    json_object_object_add(b->active[slot], "response_id", json_object_new_string(id));
    if (b->failed || admit(b, replay, ids, count)) {
        b->failed = 1;
        goto retire;
    }
    b->ready |= bit;
    if (b->schedule != CK_HTTP_WHOLE) {
        b->staging |= bit;
        b->consumed[slot] = replay->reused;
        for (int i = replay->reused; i < count; ++i) {
            if (cancelled(owner)) goto cancel;
            b->next[slot] = ids[i];
            b->pending |= bit;
            advance(b);
            while (!b->failed && (b->pending & bit))
                pthread_cond_wait(&b->changed, &b->mu);
            if (b->failed) goto retire;
            pthread_mutex_unlock(&b->mu);
            ck_http_batch_lock(b);
            if (b->failed) goto retire;
        }
        b->staging &= ~bit;
    }
    out->prompt_tokens = count;
    out->prefill_time_ms = now_ms() - start;
    start = now_ms();
    for (int index = 0; index < limit && !b->failed; ++index) {
        if (cancelled(owner)) goto cancel;
        float draw = request->temperature > 0 ?
            (float)((double)rand_r(&seed) / ((double)RAND_MAX + 1.0)) : 0;
        if (draw >= 1.0f) draw = 0x1.fffffep-1f;
        int32_t token = ck_sample_top_p_v8(b->logits[slot], b->vocab,
                                            request->temperature, request->top_p, draw);
        if (token < 0 || token >= b->vocab) break;
        for (int i = 0; i < b->stop_count; ++i) {
            if (token == b->stops[i]) {
                out->stop_reason = CK_SESSION_STOP_EOS;
                rc = 0;
                goto retire;
            }
        }
        char text[4096];
        int n = ck_session_v8_decode(b->session, &token, 1, text, sizeof text);
        if (n < 0 || (size_t)n >= sizeof text) break;
        pthread_mutex_unlock(&b->mu);
        int stop = emit(ctx, token, text, n, index);
        ck_http_batch_lock(b);
        if (cancelled(owner) || (stop && stop != CK_HTTP_PROTOCOL_STOP)) goto cancel;
        if (b->failed) break;
        out->generated_tokens = index + 1;
        if (stop == CK_HTTP_PROTOCOL_STOP) {
            out->stop_reason = CK_SESSION_STOP_CALLBACK;
            rc = 0;
            break;
        }
        if (index + 1 == limit) {
            out->stop_reason = CK_SESSION_STOP_TOKEN_LIMIT;
            rc = 0;
            break;
        }
        b->next[slot] = token;
        b->pending |= bit;
        advance(b);
        while (!b->failed && (b->pending & bit))
            pthread_cond_wait(&b->changed, &b->mu);
    }
    goto retire;
cancel:
    out->stop_reason = CK_SESSION_STOP_CANCELLED;
retire:
    out->decode_time_ms = now_ms() - start;
    *shared = b->shared[slot];
    unsigned index = b->cursor++ % 32;
    json_object_put(b->recent[index]);
    b->recent[index] = b->active[slot];
    b->active[slot] = NULL;
    b->staging &= ~bit;
    b->pending &= ~bit;
    b->ready &= ~bit;
    if (b->schedule == CK_HTTP_REPLAY && !b->failed && !rc && !cancelled(owner)) {
        /* A sampled limit or protocol-stop token has not been evaluated. EOS itself is
         * neither emitted nor evaluated. Verify with the generated position. */
        int pos = count + out->generated_tokens -
                  (out->stop_reason == CK_SESSION_STOP_TOKEN_LIMIT || out->stop_reason == CK_SESSION_STOP_CALLBACK);
        if (ck_session_v8_batch2_suspend(b->session, slot, b->tickets[slot], pos)) {
            b->failed = 1;
        } else {
            History *h = &b->parked[slot];
            h->ticket.generation = b->tickets[slot];
            h->ticket.position = replay->committed = pos;
            h->owner = replay->key;
            h->used = ++b->clock;
            strcpy(h->request_id, id);
            h->ids = *buffer;
            *buffer = NULL;
        }
    } else if (ck_session_v8_batch2_reset_slot(b->session, slot)) b->failed = 1;
    if (b->failed) {
        rc = CK_SESSION_V8_ERROR_RUNTIME;
        for (int i = 0; i < 2; ++i) {
            free(b->parked[i].ids);
            b->parked[i] = (History){0};
        }
        if (!b->ready && !ck_session_v8_batch2_reset_slot(b->session, 0) &&
            !ck_session_v8_batch2_reset_slot(b->session, 1)) b->failed = 0;
    }
    json_object_object_add(b->recent[index], "shared_steps", json_object_new_int(b->shared[slot]));
    json_object_object_add(b->recent[index], "mixed_steps", json_object_new_int(b->mixed[slot]));
    json_object_object_add(b->recent[index], "native_done", json_object_new_boolean(1));
    advance(b);
    pthread_mutex_unlock(&b->mu);
    return rc;
}
