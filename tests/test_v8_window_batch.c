/* Exercise the shared scheduler without weights or timing assumptions. */
#include "ck_http_batch_v8.h"
#include <assert.h>
#include <sched.h>

enum { LANES = 8, ROUNDS = 32 };
static CKWindowBatchV8 batch;
static unsigned sequence[LANES * ROUNDS], used;

static void *run_lane(void *arg) {
    unsigned lane = *(unsigned *)arg;
    ck_window_batch_enter(&batch);
    for (unsigned i = 0; i < ROUNDS; ++i) {
        sequence[used++] = lane;
        ck_window_batch_advance(&batch, i + 1 != ROUNDS);
    }
    return NULL;
}

int main(void) {
    pthread_t threads[LANES];
    unsigned ids[LANES];
    assert(!ck_window_batch_init(&batch));
    /* Own the arena until all lanes are ready. Cross the ticket wrap. */
    batch.issued = batch.serving = UINT64_MAX - 3;
    ck_window_batch_enter(&batch);
    assert(!ck_window_batch_has_peer(&batch));
    for (unsigned i = 0; i < LANES; ++i) {
        ids[i] = i;
        assert(!pthread_create(&threads[i], NULL, run_lane, ids + i));
        for (;;) {
            pthread_mutex_lock(&batch.lock);
            uint64_t pending = batch.issued - batch.serving;
            pthread_mutex_unlock(&batch.lock);
            if (pending == i + 2) break;
            sched_yield();
        }
    }
    assert(ck_window_batch_has_peer(&batch));
    ck_window_batch_advance(&batch, 0);
    for (unsigned i = 0; i < LANES; ++i) assert(!pthread_join(threads[i], NULL));
    assert(used == LANES * ROUNDS);
    for (unsigned i = 0; i < used; ++i) assert(sequence[i] == i % LANES);
    assert(batch.serving == batch.issued);
    ck_window_batch_destroy(&batch);
    return 0;
}
