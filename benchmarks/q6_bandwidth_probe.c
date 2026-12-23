/* Benchmark-only streaming read probe. Reuse CKE's workers. The caller owns
 * disjoint, initialized slices and validates every worker's checksum. */
#include "ck_threadpool.h"
#include <stdint.h>

typedef struct {
    const uint64_t *data;
    size_t words;
    int passes;
    uint64_t *sums;
} read_probe;

static void scan_slice(int ith, int nth, void *arg) {
    (void)nth;
    const read_probe *probe = arg;
    const uint64_t *p = probe->data + ith * probe->words;
    uint64_t sum = 0;
    for (int pass = 0; pass < probe->passes; ++pass) {
        /* Reload on every pass even for the cache-resident probe. */
        __asm__ volatile("" ::: "memory");
        for (size_t i = 0; i < probe->words; ++i) sum += p[i];
    }
    probe->sums[ith] = sum;
}

int ck_bench_scan(const uint64_t *data, size_t words, int passes,
                  int workers, uint64_t *sums) {
    ck_threadpool_t *pool = ck_threadpool_global();
    if (!pool || !data || !sums || !words || passes <= 0 || workers <= 0 ||
        ck_threadpool_n_threads(pool) != workers) return -1;
    read_probe probe = {data, words, passes, sums};
    ck_threadpool_dispatch_n(pool, workers, scan_slice, &probe);
    return 0;
}
