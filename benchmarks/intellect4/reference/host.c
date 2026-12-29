/* Single-request benchmark host. The generated checked entry owns all model arithmetic. */
#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include "request.h"

extern int ck_intellect4_decode(uint8_t *, size_t);

static double seconds(clockid_t clock)
{
    struct timespec t;
    clock_gettime(clock, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(void)
{
    uint8_t *arena = mmap(NULL, arena_size, PROT_NONE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return 1;
    for (size_t i = 0; i < sizeof(files)/sizeof(files[0]); ++i) {
        /* Replace pages inside our own reservation only. */
        if (files[i].start >= arena_size || files[i].bytes > arena_size-files[i].start ||
            mmap(arena+files[i].start, files[i].bytes, PROT_READ,
                 MAP_PRIVATE | MAP_FIXED, files[i].fd, 0) == MAP_FAILED) return 2;
    }
    if (mprotect(arena + writable, arena_size - writable, PROT_READ | PROT_WRITE)) return 2;
    int32_t *lookup = (int32_t *)(arena+lookup_offset);
    for (int i = 0; i < 256; ++i) lookup[i] = i;
    int32_t best = 0;
    const float *scores = (const float *)(arena+logits_offset);
    for (int32_t i = 0; i < steps; ++i) {
        struct rusage before, after;
        getrusage(RUSAGE_SELF, &before);
        double wall = seconds(CLOCK_MONOTONIC), cpu = seconds(CLOCK_PROCESS_CPUTIME_ID);
        int32_t token = (size_t)i < sizeof(prompt)/sizeof(prompt[0]) ? prompt[i] : best;
        memcpy(arena+tokens_offset, &token, sizeof(token));
        memcpy(arena+position_offset, &i, sizeof(i));
        int status = ck_intellect4_decode(arena, arena_size);
        if (status) {
            fprintf(stderr,"step %d failed (%d)\n", i,status);
            return 3;
        }
        for (size_t j = 0; j < sizeof(cache)/sizeof(cache[0]); ++j)
            memcpy(arena+cache[j].state, arena+cache[j].candidate, cache[j].bytes);
        best = 0;
        for (int j = 1; j < vocab; ++j)
            if (scores[j] > scores[best]) best = j;
        wall = seconds(CLOCK_MONOTONIC)-wall;
        cpu = seconds(CLOCK_PROCESS_CPUTIME_ID)-cpu;
        getrusage(RUSAGE_SELF, &after);
        if (fwrite(scores, sizeof(float), vocab, stdout) != (size_t)vocab) return 4;
        fprintf(stderr,"step %d %d %d %.9f %.9f %ld %ld\n", i,token,best,wall,cpu,
                after.ru_inblock-before.ru_inblock,after.ru_maxrss);
    }
    return fflush(stdout) != 0;
}
