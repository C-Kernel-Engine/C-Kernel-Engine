/* Greedy fixed-count comparison over trusted, generated v8 model directories.
 * No tokenizer runs here. Inputs and outputs are token IDs. */
#define _POSIX_C_SOURCE 200809L
#include "ck_mtp_decode.h"
#include "ck_token_decoder_v8.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    CKTokenDecoderV8 api;
    int32_t *history;
} model;

static int open_model(model *m, const char *dir, const model *target)
{
    char library[4096], weights[4096];
    if (strlen(dir) > sizeof(library)-32)
        return -1;
    snprintf(library, sizeof(library), "%s/libmodel.so", dir);
    snprintf(weights, sizeof(weights), "%s/weights.bump", dir);
    if (ck_token_decoder_open_v8(&m->api, library, weights, target ? &target->api : NULL))
        return -1;
    if (target && (m->api.vocab != target->api.vocab || m->api.bytes() <= 0 || m->api.bytes() != target->api.bytes() ||
        !m->api.offsets() || !target->api.offsets() || !m->api.strings() || !target->api.strings() ||
        memcmp(m->api.offsets(), target->api.offsets(), (size_t)m->api.vocab * sizeof(int32_t)) ||
        memcmp(m->api.strings(), target->api.strings(), (size_t)m->api.bytes()))) {
        fprintf(stderr, "Missing or incompatible token ID tables\n");
        return -1;
    }
    m->api.reset();
    m->history = calloc((size_t)m->api.capacity, sizeof(int32_t));
    return m->history ? 0 : -1;
}

static int step(void *context, size_t pos, int32_t token, const float *previous,
                int32_t *next, const float **feedback)
{
    model *m = context;
    if (previous || pos >= (size_t)m->api.capacity)
        return -1;
    /* A legacy decoder may expose only reset, not a KV rewind operation.
     * Replay the authoritative prefix on a rejected speculative suffix. */
    int n = m->api.position();
    if (n < 0 || pos > (size_t)n)
        return -1;
    if (pos < (size_t)n) {
        m->api.reset();
        for (size_t i = 0; i < pos; ++i)
            if (m->api.decode(m->history[i], NULL))
                return -1;
    }
    if (m->api.decode(token, NULL) || m->api.position() != (int)pos+1)
        return -1;
    m->history[pos] = token;
    const float *scores = m->api.logits();
    if (!scores)
        return -1;
    *next = 0;
    for (int i = 0; i < m->api.vocab; ++i) {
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
    int rc = -1;
    int32_t *ids = NULL, *out = NULL;
    model target = {0}, draft = {0};
    int depth = parse(argv[3]), count = parse(argv[4]), length = argc-5;
    if (depth < 0 || count <= 0 || open_model(&target, argv[1], NULL) ||
        length > target.api.capacity || count-1 > target.api.capacity-length)
        goto cleanup;
    ck_mtp_decoder t = {step, &target, target.api.capacity, target.api.vocab, 1};
    ck_mtp_decoder d = {lookup, NULL, t.capacity, t.vocab, 1};
    if (depth && strcmp(argv[2], "lookup")) {
        if (open_model(&draft, argv[2], &target))
            goto cleanup;
        d = (ck_mtp_decoder){step, &draft, draft.api.capacity, draft.api.vocab, 1};
    } else {
        draft.history = calloc(t.capacity, sizeof(int32_t));
        d.context = draft.history;
    }
    ids = calloc(length, sizeof(*ids));
    out = calloc(count, sizeof(*out));
    if (!ids || !out || !draft.history)
        goto cleanup;
    for (int i = 0; i < length; ++i)
        ids[i] = parse(argv[5+i]);
    ck_mtp_stats stats;
    rc = ck_mtp_decode(&t, &d, 0, depth, ids, length, out, count, &stats);
    if (!rc) {
        printf("{\"proposed\":%zu,\"accepted\":%zu,\"corrections\":%zu,\"bonuses\":%zu,\"tokens\":[",
               stats.proposed, stats.accepted, stats.corrections, stats.bonuses);
        for (int i = 0; i < count; ++i)
            printf("%s%d", i ? "," : "", out[i]);
        puts("]}");
    }
cleanup:
    ck_token_decoder_close_v8(&draft.api);
    ck_token_decoder_close_v8(&target.api);
    free(target.history);
    free(draft.history);
    free(ids);
    free(out);
    return rc ? 1 : 0;
}
