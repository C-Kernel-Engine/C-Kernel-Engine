/* Shared primitives for generated mapped requests. The compiler supplies
 * stages, typed offsets, graph order, validated extents and state transfers. */
#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef unsigned char byte;
typedef int (*Entry)(void *, size_t);
typedef struct {
    Entry call;
    size_t size;
    byte tag[16];
    byte *arena;
} Stage;
typedef struct {
    double elapsed, mapped, kernels;
    size_t bytes, hits, expert_hits, evictions;
    double expert_seconds;
    long minor, major;
    int token, next, ids[DEPTH][TOP];
} Stats;
typedef struct {
    byte *base;
    size_t size, used;
} Bank;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void release(Bank b) {
    if (b.base)
        munmap(b.base, b.size);
}
/* Pin the entire current top-k before eviction. A later rank can still read
 * the previous expert's accumulation directly from its mapped arena. */
static void reserve_group(Bank *banks, size_t *resident, size_t limit, const int *ids, size_t step,
                          Stats *r) {
    for (int j = 0; j < TOP; j++) {
        Bank *b = banks + ids[j];
        b->used = step + 1;
        if (b->base)
            r->expert_hits++;
        else
            (*resident)++;
    }
    while (*resident > limit) {
        Bank *oldest = NULL;
        for (int j = 0; j < EXPERTS; j++) {
            Bank *b = banks + j;
            if (b->base && b->used < step + 1 && (!oldest || b->used < oldest->used))
                oldest = b;
        }
        /* limit >= TOP and the selected IDs are unique. */
        release(*oldest);
        *oldest = (Bank){0};
        (*resident)--;
        r->evictions++;
    }
}

static int file(int dir, const char *path, size_t bytes) {
    int fd = openat(dir, path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0)
        return -1;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || (uint64_t)st.st_size != bytes) {
        close(fd);
        return -1;
    }
    return fd;
}
static byte *bind_bank(Bank *b, Stage *s, int dir, const char *key, Stats *r) {
    if (b->base) {
        r->hits++;
        return b->base;
    }
    char path[48];
    snprintf(path, sizeof path, "%s.bin", key);
    double start = now();
    int fd = file(dir, path, s->size);
    if (fd < 0) {
        fprintf(stderr, "missing or invalid bank %s\n", path);
        return NULL;
    }
    byte *p = mmap(NULL, s->size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED)
        return NULL;
    if (memcmp(p, s->tag, 16) || strncmp((char *)p + 16, key, 16) || strlen(key) >= 16) {
        munmap(p, s->size);
        return NULL;
    }
    b->base = p;
    b->size = s->size;
    r->mapped += now() - start;
    r->bytes += s->size;
    return p;
}
static int invoke(Stage *s, byte *buf, Stats *r) {
    double start = now();
    int rc = s->call(buf, s->size);
    r->kernels += now() - start;
    return rc;
}

static int gather_row(int dir, int token, byte *table, size_t stride) {
    char key[48];
    snprintf(key, sizeof key, "token-%d.bin", token);
    int fd = file(dir, key, stride);
    if (fd < 0)
        return -1;
    ssize_t n = pread(fd, table + (size_t)token * stride, stride, 0);
    close(fd);
    return n == (ssize_t)stride ? 0 : -1;
}

static int order_group(const int *ids, int *order) {
    for (int j = 0; j < TOP; j++) {
        if (ids[j] < 0 || ids[j] >= EXPERTS)
            return -1;
        int k = j;
        while (k && ids[order[k - 1]] > ids[j]) {
            order[k] = order[k - 1];
            --k;
        }
        if (k && ids[order[k - 1]] == ids[j])
            return -1;
        order[k] = j;
    }
    return 0;
}
