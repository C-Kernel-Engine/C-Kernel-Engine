/* Greedy fixed-count comparison over trusted, generated v8 model directories.
 * No tokenizer runs here. Inputs and outputs are token IDs. */
#define _POSIX_C_SOURCE 200809L
#include "ck_mtp_decode.h"
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *lib;
    int (*decode)(int32_t, float *);
    void (*reset)(void);
    void (*release)(void);
    float *(*logits)(void);
    int (*position)(void);
    const int32_t *(*offsets)(void);
    const uint8_t *(*strings)(void);
    int (*bytes)(void);
    int vocab, capacity;
    int32_t *history;
} model;

static int open_model(model *m, const char *dir, const model *target)
{
    char path[4096];
    if (strlen(dir) > sizeof(path)-32)
        return -1;
    snprintf(path, sizeof(path), "%s/libmodel.so", dir);
    m->lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!m->lib) {
        fprintf(stderr, "%s\n", dlerror());
        return -1;
    }
    if (target && m->lib == target->lib)
        return -1;
    int (*init)(const char *), (*vocab)(void), (*capacity)(void);
#define LOAD(field, symbol) do { \
    field = dlsym(m->lib, "ck_model_" #symbol); \
    if (!field) return -1; \
} while (0)
    LOAD(init, init);
    LOAD(vocab, get_vocab_size);
    LOAD(capacity, get_context_window);
    LOAD(m->decode, decode);
    LOAD(m->reset, kv_cache_reset);
    LOAD(m->position, get_active_tokens);
    LOAD(m->logits, get_logits);
    LOAD(m->bytes, get_vocab_strings_size);
    LOAD(m->offsets, get_vocab_offsets);
    LOAD(m->strings, get_vocab_strings);
    LOAD(m->release, free);
#undef LOAD
    snprintf(path, sizeof(path), "%s/weights.bump", dir);
    if (init(path))
        return -1;
    m->vocab = vocab();
    m->capacity = capacity();
    if (m->vocab <= 0 || m->capacity <= 0)
        return -1;
    if (target && (m->vocab != target->vocab || m->bytes() <= 0 || m->bytes() != target->bytes() ||
        !m->offsets() || !target->offsets() || !m->strings() || !target->strings() ||
        memcmp(m->offsets(), target->offsets(), (size_t)m->vocab * sizeof(int32_t)) ||
        memcmp(m->strings(), target->strings(), (size_t)m->bytes()))) {
        fprintf(stderr, "Missing or incompatible token ID tables\n");
        return -1;
    }
    m->reset();
    m->history = calloc((size_t)m->capacity, sizeof(int32_t));
    return m->history ? 0 : -1;
}

static int step(void *context, size_t pos, int32_t token, const float *previous,
                int32_t *next, const float **feedback)
{
    model *m = context;
    if (previous || pos >= (size_t)m->capacity)
        return -1;
    /* A legacy decoder may expose only reset, not a KV rewind operation.
     * Replay the authoritative prefix on a rejected speculative suffix. */
    int n = m->position();
    if (n < 0 || pos > (size_t)n)
        return -1;
    if (pos < (size_t)n) {
        m->reset();
        for (size_t i = 0; i < pos; ++i)
            if (m->decode(m->history[i], NULL))
                return -1;
    }
    if (m->decode(token, NULL) || m->position() != (int)pos+1)
        return -1;
    m->history[pos] = token;
    const float *scores = m->logits();
    if (!scores)
        return -1;
    *next = 0;
    for (int i = 0; i < m->vocab; ++i) {
        if (!isfinite(scores[i]))
            return -1;
        if (scores[i] > scores[*next])
            *next = i;
    }
    *feedback = scores; /* Unused for an independent draft. */
    return 0;
}

/* Longest recent token suffix, bounded to 8 tokens and 512 history rows.
 * No match falls back to repeating the current token. */
static int lookup(void *context, size_t pos, int32_t token, const float *previous,
                  int32_t *next, const float **feedback)
{
    static const float unused = 0;
    int32_t *ids = context;
    if (previous)
        return -1;
    ids[pos] = *next = token;
    *feedback = &unused;
    for (size_t width = pos < 8 ? pos : 8; width; --width)
        for (size_t end = pos; end >= width && pos-end < 512; --end)
            if (!memcmp(ids+end-width, ids+pos+1-width, width*sizeof(*ids))) {
                *next = ids[end];
                return 0;
            }
    return 0;
}

static int parse(const char *s)
{
    if (!*s || strspn(s, "0123456789") != strlen(s))
        return -1;
    errno = 0;
    long value = strtol(s, NULL, 10);
    return errno || value > INT_MAX ? -1 : (int)value;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "Usage: %s TARGET_DIR lookup|DRAFT_DIR DEPTH COUNT TOKEN...\n", argv[0]);
        return 2;
    }
    model target = {0}, draft = {0};
    int depth = parse(argv[3]), count = parse(argv[4]), length = argc-5;
    if (depth < 0 || count <= 0 || open_model(&target, argv[1], NULL) ||
        length > target.capacity || count-1 > target.capacity-length)
        return 1;
    ck_mtp_decoder t = {step, &target, target.capacity, target.vocab, 1};
    ck_mtp_decoder d = {lookup, NULL, t.capacity, t.vocab, 1};
    if (depth && strcmp(argv[2], "lookup")) {
        if (open_model(&draft, argv[2], &target))
            return 1;
        d = (ck_mtp_decoder){step, &draft, draft.capacity, draft.vocab, 1};
    } else {
        draft.history = calloc(t.capacity, sizeof(int32_t));
        d.context = draft.history;
    }
    int32_t *ids = calloc(length, sizeof(*ids)), *out = calloc(count, sizeof(*out));
    if (!ids || !out || !draft.history)
        return 1;
    for (int i = 0; i < length; ++i)
        ids[i] = parse(argv[5+i]);
    ck_mtp_stats stats;
    int rc = ck_mtp_decode(&t, &d, 0, depth, ids, length, out, count, &stats);
    if (!rc) {
        printf("{\"proposed\":%zu,\"accepted\":%zu,\"corrections\":%zu,\"bonuses\":%zu,\"tokens\":[",
               stats.proposed, stats.accepted, stats.corrections, stats.bonuses);
        for (int i = 0; i < count; ++i)
            printf("%s%d", i ? "," : "", out[i]);
        puts("]}");
    }
    if (draft.release)
        draft.release();
    target.release();
    free(target.history);
    free(draft.history);
    free(ids);
    free(out);
    return rc ? 1 : 0;
}
