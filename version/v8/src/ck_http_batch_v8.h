#ifndef CK_HTTP_BATCH_V8_H
#define CK_HTTP_BATCH_V8_H
#include "ck_session_v8.h"
#include <pthread.h>
#include <string.h>

/* Continuous window batching for providers with one execution arena.
 * Admission bounds membership. Each ready request owns exactly one ticket.
 * Idle sessions own none. Only the current ticket can touch the arena.
 * Counters wrap safely because the bounded live set cannot span a full wrap. */
typedef struct CKWindowBatchV8 {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    uint64_t serving, issued;
} CKWindowBatchV8;

static inline int ck_window_batch_init(CKWindowBatchV8 *b) {
    b->serving = b->issued = 0;
    if (pthread_mutex_init(&b->lock, NULL)) return -1;
    if (!pthread_cond_init(&b->changed, NULL)) return 0;
    pthread_mutex_destroy(&b->lock);
    return -1;
}

static inline void ck_window_batch_destroy(CKWindowBatchV8 *b) {
    pthread_cond_destroy(&b->changed);
    pthread_mutex_destroy(&b->lock);
}

static inline void ck_window_batch_wait_locked(CKWindowBatchV8 *b) {
    uint64_t ticket = b->issued++;
    while (ticket != b->serving) pthread_cond_wait(&b->changed, &b->lock);
}

static inline void ck_window_batch_enter(CKWindowBatchV8 *b) {
    pthread_mutex_lock(&b->lock);
    ck_window_batch_wait_locked(b);
    pthread_mutex_unlock(&b->lock);
}

/* A ready peer cannot leave until it receives the arena, even on cancellation.
 * This lets the owner save state without holding the scheduling lock. */
static inline int ck_window_batch_has_peer(CKWindowBatchV8 *b) {
    pthread_mutex_lock(&b->lock);
    int ready = b->issued - b->serving > 1;
    pthread_mutex_unlock(&b->lock);
    return ready;
}

static inline void ck_window_batch_advance(CKWindowBatchV8 *b, int rejoin) {
    pthread_mutex_lock(&b->lock);
    ++b->serving;
    pthread_cond_broadcast(&b->changed);
    if (rejoin) ck_window_batch_wait_locked(b);
    pthread_mutex_unlock(&b->lock);
}

/* Keep identity components separate. User-controlled delimiters must not
 * collapse distinct cache keys. These labels never authorize retrieval. */
typedef struct {
    char user[129], conversation[257], cache[257], safety[257];
    char principal[33];
} PrefixOwner;

/* Single trusted loopback client. The user label partitions replay, it is
 * never authentication. The session owns the numerical arena and its ticket. */
typedef struct {
    CKSessionResidentV8 ticket;
    int32_t *ids;
    unsigned long long used;
    PrefixOwner owner;
    char request_id[64];
} History;

/* The cached last logits are not persistent. Leave one row to regenerate
 * them on identical or shortened requests. Incompatible state is a miss. */
static inline int reusable_prefix(const History *h, const PrefixOwner *owner,
                                  const int32_t *ids, int count, int rewindable) {
    if (!h->ids || memcmp(owner, &h->owner, sizeof *owner)) return 0;
    int matched = 0;
    while (matched < h->ticket.position && matched < count - 1 &&
           h->ids[matched] == ids[matched]) ++matched;
    return rewindable || matched == h->ticket.position ? matched : 0;
}

typedef struct {
    PrefixOwner key;
    unsigned slot;
    int reused, committed, rewound;
    char previous[64];
} CKBatchReplay;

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
    enum { CK_HTTP_WHOLE, CK_HTTP_PHASE, CK_HTTP_REPLAY } schedule;
    History parked[2];
    uint64_t clock;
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

int ck_http_batch_open(CKHTTPBatch *b, CKSessionV8 *session, size_t budget, size_t *required);
void ck_http_batch_close(CKHTTPBatch *b);
/* Internal HTTP callback result distinct from cancellation or failure. */
#define CK_HTTP_PROTOCOL_STOP 2
int ck_http_batch_run(CKHTTPBatch *b, CKBatchReplay *replay, int32_t **buffer, int count,
    const char *id, const CKSessionGenerateRequestV8 *request, ck_session_token_callback_v8 emit, void *ctx, int (*cancelled)(void *),
    void *owner, CKSessionGenerateResultV8 *out, unsigned *shared);
#endif
