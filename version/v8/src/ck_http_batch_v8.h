#ifndef CK_HTTP_BATCH_V8_H
#define CK_HTTP_BATCH_V8_H
#include "ck_session_v8.h"
#include <pthread.h>

/* Two HTTP producers rendezvous at decode boundaries. Only the owner of mu
 * may call session APIs, including tokenization. Network writes are outside
 * mu. A finished lane may be refilled while the other is still decoding. */
typedef struct {
    pthread_mutex_t entry, mu;
    pthread_cond_t changed;
    CKSessionV8 *session;
    float *logits[2];
    int32_t next[2], stops[64];
    int vocab, stop_count, failed;
    unsigned ready, pending, shared[2], staging, mixed[2];
    int phase;
    int32_t consumed[2];
    uint64_t tickets[2], total_shared, total_mixed;
    struct json_object *active[2], *recent[32];
    unsigned cursor;
} CKHTTPBatch;

/* An arriving prefill can queue at entry while a decode owns mu. Without
 * this turnstile a decode loop can reacquire mu for its entire generation. */
static inline void ck_http_batch_lock(CKHTTPBatch *b) {
    pthread_mutex_lock(&b->entry);
    pthread_mutex_lock(&b->mu);
    pthread_mutex_unlock(&b->entry);
}

int ck_http_batch_open(CKHTTPBatch *b, CKSessionV8 *session, size_t budget);
void ck_http_batch_close(CKHTTPBatch *b);
int ck_http_batch_run(CKHTTPBatch *b, unsigned slot, const int32_t *ids, int count,
    const char *id, const CKSessionGenerateRequestV8 *request, ck_session_token_callback_v8 emit, void *ctx, int (*cancelled)(void *),
    void *owner, CKSessionGenerateResultV8 *out, unsigned *shared);
#endif
