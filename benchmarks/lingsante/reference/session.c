/* One isolated request. Each concrete weight bank owns a private COW arena.
 * Invocation order and all expert choices are driven by the checked entries.
 * No state or partial continuation escapes a failed request. */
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

enum { EMB, KDA, MLA, DENSE, ROUTER, SHARED, SC, EXPERT, EC, SUM, HEAD, COUNT };
enum { LAYERS = 72, V = 157184, D = 4096, K = 8, E = 512, F = D * 4 };
typedef unsigned char byte;
typedef int (*Entry)(void *, size_t);
typedef struct {
    Entry call;
    size_t size;
    byte tag[16];
    size_t offset[12];
} Stage;
typedef struct {
    double elapsed, mapped, kernels;
    size_t bytes, hits, expert_hits, evictions;
    double expert_seconds;
    long minor, major;
    int token, next, ids[LAYERS][K];
} Stats;
typedef struct {
    byte *base;
    size_t size, used;
} Bank;
typedef struct {
    size_t resident[LAYERS];
    Bank att[LAYERS], ffn[LAYERS], router[LAYERS], expert[LAYERS][E], head;
} Session;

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
    for (int j = 0; j < K; j++) {
        Bank *b = banks + ids[j];
        b->used = step + 1;
        if (b->base)
            r->expert_hits++;
        else
            (*resident)++;
    }
    while (*resident > limit) {
        Bank *oldest = NULL;
        for (int j = 0; j < E; j++) {
            Bank *b = banks + j;
            if (b->base && b->used < step + 1 && (!oldest || b->used < oldest->used))
                oldest = b;
        }
        /* limit >= K and the selected IDs are unique. */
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
    if (memcmp(p, s->tag, 16) || strncmp((char *)p + 16, key, 16)) {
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
static int valid(Stage *s, int kind, size_t capacity) {
    if (!s->call || s->size < 32 || s->size > PTRDIFF_MAX)
        return 0;
    /* Offsets are supplied from verified layouts. Check every host transfer. */
    size_t sizes[12] = {F};
    switch (kind) {
    case EMB:
        sizes[1] = 4;
        sizes[2] = V * D * 2;
        break;
    case MLA:
        sizes[1] = sizes[2] = F;
        sizes[3] = 4;
        sizes[4] = sizes[5] = capacity * 64 * 320 * 4;
        break;
    case KDA:
        sizes[1] = sizes[2] = F;
        for (int j = 3; j < 9; j++)
            sizes[j] = 3 * 8192 * 4;
        sizes[9] = sizes[10] = 64 * 128 * 128 * 4;
        break;
    case ROUTER:
        sizes[1] = sizes[2] = K * 4;
        break;
    case EXPERT:
    case EC:
        sizes[1] = sizes[2] = F;
        sizes[3] = 4;
        break;
    case SUM:
        sizes[1] = sizes[2] = F;
        break;
    case HEAD:
        sizes[1] = V * 4;
        sizes[2] = 4;
        break;
    default:
        sizes[1] = F;
    }
    for (int j = 0; j < 12; j++)
        if (sizes[j] &&
            (s->offset[j] > s->size || sizes[j] > s->size - s->offset[j] || s->offset[j] % 4))
            return 0;
    return 1;
}

int ck_stream_request_v2(Stage *st, size_t count, int dir, int experts, const int32_t *prompt,
                         size_t prompt_n, size_t steps, size_t capacity, size_t expert_limit,
                         const byte *limits, size_t limit_n, Stats *rows, size_t row_n,
                         float *logits, size_t elements, byte *embedding, size_t emb_size,
                         byte *sum, size_t sum_size) {
    if (!st || count != COUNT || !prompt || !prompt_n || prompt_n > steps || steps > capacity ||
        !capacity || capacity > 32768 || expert_limit < K || expert_limit > E || !limits ||
        limit_n != 2 * LAYERS || !rows || row_n != steps || !logits || elements != steps * V ||
        !embedding || !sum || emb_size != st[EMB].size || sum_size != st[SUM].size)
        return -1;
    for (int i = 0; i < COUNT; i++)
        if (!valid(st + i, i, capacity))
            return -1;
    Session *s = calloc(1, sizeof *s);
    if (!s)
        return -2;
    int rc = -3;
    for (size_t t = 0; t < steps; t++) {
        Stats *r = rows + t;
        memset(r, 0, sizeof *r);
        struct rusage start, end;
        getrusage(RUSAGE_SELF, &start);
        double begin = now();
        int32_t token = t < prompt_n ? prompt[t] : rows[t - 1].next;
        if (token < 0 || token >= V)
            goto done;
        r->token = token;
        char key[48];
        snprintf(key, sizeof key, "token-%d.bin", token);
        int fd = file(dir, key, D * 2);
        if (fd < 0) {
            fprintf(stderr, "missing embedding %d\n", token);
            goto done;
        }
        Stage *e = st + EMB;
        ssize_t n = pread(fd, embedding + e->offset[2] + (size_t)token * D * 2, D * 2, 0);
        close(fd);
        if (n != D * 2)
            goto done;
        memcpy(embedding + e->offset[1], &token, 4);
        if (invoke(e, embedding, r))
            goto done;
        byte *x = embedding + e->offset[0];
        for (int i = 0; i < LAYERS; i++) {
            rc = -100 - i;
            int mla = i % 8 == 7;
            Stage *a = st + (mla ? MLA : KDA);
            snprintf(key, sizeof key, "attention-%d", i);
            byte *att = bind_bank(s->att + i, a, dir, key, r);
            if (!att)
                goto done;
            memcpy(att + a->offset[0], x, F);
            if (mla) {
                int32_t position = t;
                memcpy(att + a->offset[3], &position, 4);
            }
            if (invoke(a, att, r))
                goto done;
            byte *z = att + a->offset[1];
            Stage *f = st + (i < 4 ? DENSE : limits[i] ? SC : SHARED);
            snprintf(key, sizeof key, "ffn-%d", i);
            byte *ff = bind_bank(s->ffn + i, f, dir, key, r);
            if (!ff)
                goto done;
            memcpy(ff + f->offset[0], z, F);
            if (invoke(f, ff, r))
                goto done;
            byte *y = ff + f->offset[1];
            if (i >= 4) {
                Stage *g = st + ROUTER;
                snprintf(key, sizeof key, "router-%d", i);
                byte *gate = bind_bank(s->router + i, g, dir, key, r);
                if (!gate)
                    goto done;
                memcpy(gate + g->offset[0], z, F);
                if (invoke(g, gate, r))
                    goto done;
                int *ids = r->ids[i], order[K];
                memcpy(ids, gate + g->offset[1], 4 * K);
                for (int j = 0; j < K; j++) {
                    if (ids[j] < 0 || ids[j] >= E)
                        goto done;
                    int k = j;
                    while (k && ids[order[k - 1]] > ids[j]) {
                        order[k] = order[k - 1];
                        k--;
                    }
                    if (k && ids[order[k - 1]] == ids[j])
                        goto done;
                    order[k] = j;
                }
                double expert_start = now();
                reserve_group(s->expert[i], &s->resident[i], expert_limit, ids, t, r);
                Stage *h = st + (limits[LAYERS + i] ? EC : EXPERT);
                for (int j = 0; j < K; j++) {
                    int rank = order[j], id = ids[rank];
                    snprintf(key, sizeof key, "%d-%d", i, id);
                    byte *ex = bind_bank(&s->expert[i][id], h, experts, key, r);
                    if (!ex)
                        goto done;
                    memcpy(ex + h->offset[0], z, F);
                    memcpy(ex + h->offset[1], y, F);
                    memcpy(ex + h->offset[3], gate + g->offset[2] + 4 * rank, 4);
                    if (invoke(h, ex, r))
                        goto done;
                    y = ex + h->offset[2];
                }
                r->expert_seconds += now() - expert_start;
            }
            Stage *u = st + SUM;
            memcpy(sum + u->offset[1], att + a->offset[2], F);
            memcpy(sum + u->offset[2], y, F);
            if (invoke(u, sum, r))
                goto done;
            x = sum + u->offset[0];
        }
        rc = -4;
        Stage *h = st + HEAD;
        byte *head = bind_bank(&s->head, h, dir, "head", r);
        if (!head)
            goto done;
        memcpy(head + h->offset[0], x, F);
        if (invoke(h, head, r))
            goto done;
        memcpy(&r->next, head + h->offset[2], 4);
        if (r->next < 0 || r->next >= V)
            goto done;
        memcpy(logits + t * V, head + h->offset[1], V * 4);
        if (t + 1 < steps)
            for (int i = 0; i < LAYERS; i++) {
                byte *p = s->att[i].base;
                int mla = i % 8 == 7;
                Stage *a = st + (mla ? MLA : KDA);
                if (mla) {
                    /* The checked step preserves the prefix and never reads the unused tail. */
                    const size_t row = 64 * 320 * 4;
                    memcpy(p + a->offset[4] + t * row, p + a->offset[5] + t * row, row);
                } else
                    for (int j = 3; j <= 9; j += 2)
                        memcpy(p + a->offset[j], p + a->offset[j + 1],
                               j == 9 ? 64 * 128 * 128 * 4 : 3 * 8192 * 4);
            }
        r->elapsed = now() - begin;
        getrusage(RUSAGE_SELF, &end);
        r->minor = end.ru_minflt - start.ru_minflt;
        r->major = end.ru_majflt - start.ru_majflt;
    }
    rc = 0;
done:
    for (int i = 0; i < LAYERS; i++) {
        release(s->att[i]);
        release(s->ffn[i]);
        release(s->router[i]);
        for (int j = 0; j < E; j++)
            release(s->expert[i][j]);
    }
    release(s->head);
    free(s);
    return rc;
}
