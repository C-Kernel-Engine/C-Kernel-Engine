#include "ck_http_batch_v8.h"
#include "ck_model_abi_v8.h"
#include "ck_sampler_v8.h"
#include <stdlib.h>
#include <json-c/json.h>
#include <time.h>

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

int ck_http_batch_open(CKHTTPBatch *b, CKSessionV8 *session, size_t budget) {
    CKModelRuntimeDescriptorV8 d = {0};
    size_t needed = 0;
    if (ck_session_v8_get_model_descriptor(session, &d, sizeof d) ||
        !d.vocab_size || d.vocab_size > INT32_MAX ||
        d.vocab_size > budget / (2 * sizeof(float))) return -1;
    b->session = session;
    b->vocab = d.vocab_size;
    b->stop_count = ck_session_v8_get_stop_token_ids(session, b->stops, 64);
    size_t bytes = b->vocab * sizeof(float);
    if (b->phase && ck_session_v8_batch2_phase_capabilities(session) != 3) return -1;
    if (b->stop_count <= 0 || ck_session_v8_batch2_enable(session, budget - 2 * bytes, &needed))
        return -1;
    b->logits[0] = malloc(bytes);
    b->logits[1] = malloc(bytes);
    return b->logits[0] && b->logits[1] ? 0 : -1;
}

void ck_http_batch_close(CKHTTPBatch *b) {
    for (int i = 0; i < 32; ++i) json_object_put(b->recent[i]);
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
            if (ck_session_v8_batch2_mixed_step_prefill_phase(b->session, b->next,
                    b->tickets, slot, b->logits, &mask, &b->consumed[slot]) ||
                    mask != 3 || b->consumed[slot] != expected) b->failed = 1;
        } else if (staged) {
            /* Two staged prompts are independent, never two decode rows. */
            for (unsigned i = 0; i < 2; ++i) {
                if (!(staged & (1u << i))) continue;
                int expected = b->consumed[i] + 1;
                if (ck_session_v8_batch2_prefill_append_phase(b->session, i,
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

int ck_http_batch_run(CKHTTPBatch *b, unsigned slot, const int32_t *ids, int count,
    const char *id, const CKSessionGenerateRequestV8 *request, ck_session_token_callback_v8 emit, void *ctx, int (*cancelled)(void *),
    void *owner, CKSessionGenerateResultV8 *out, unsigned *shared) {

    int limit = request->max_tokens;
    unsigned bit = 1u << slot;
    int rc = CK_SESSION_V8_ERROR_RUNTIME;
    ck_http_batch_lock(b);
    /* Draws for a request are independent of the peer's retirement order. */
    unsigned seed = request->temperature > 0 ? (unsigned)rand() : 0;
    double start = now_ms();
    b->shared[slot] = b->mixed[slot] = 0;
    b->active[slot] = json_tokener_parse(
        "{\"schema\":\"cke.batch2_response_observation.v1\",\"shared_with\":{},\"mixed_with\":{}}");
    json_object_object_add(b->active[slot], "response_id", json_object_new_string(id));
    if (b->failed || (b->phase
            ? ck_session_v8_batch2_prefill_begin(b->session, slot, count, &b->tickets[slot])
            : ck_session_v8_batch2_prefill(b->session, slot, ids, count,
                                           b->logits[slot], &b->tickets[slot]))) {
        b->failed = 1;
        goto retire;
    }
    b->ready |= bit;
    if (b->phase) {
        b->staging |= bit;
        b->consumed[slot] = 0;
        for (int i = 0; i < count; ++i) {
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
        if (stop || cancelled(owner)) goto cancel;
        if (b->failed) break;
        out->generated_tokens = index + 1;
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
    if (ck_session_v8_batch2_reset_slot(b->session, slot)) b->failed = 1;
    if (b->failed) {
        rc = CK_SESSION_V8_ERROR_RUNTIME;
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
