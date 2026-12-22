/* Standalone greedy CLI and line-based harness for checked single-row bundles.
 * The generated header owns all state addresses. Only the target commits tokens. */
#define _DEFAULT_SOURCE
#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
typedef struct {
    size_t current, proposed, bytes;
} Transition;
typedef struct {
    int (*run)(uint8_t *, size_t);
    size_t stored_size, size, start, token, position, hidden, previous, logits, embeddings;
    const Transition *transitions;
    size_t count, capacity;
    uint8_t *arena;
} Model;
#include "entries.h"
extern int argmax_f32(const float *, int);
extern void speculative_verify_greedy_f32(const float *, int, int, int *, int *);
static void die(const char *reason) {
    fprintf(stderr, "%s\n", reason);
    exit(2);
}
static void load(Model *m, const char *path) {
    int fd = open(path, O_RDONLY);
    struct stat st;
    size_t stored = m->stored_size ? m->stored_size : m->size;
    if (fd < 0 || fstat(fd, &st) || st.st_size != (off_t)stored ||
        stored < m->start || m->start > m->size)
        die("invalid arena");
    m->arena = mmap(NULL, m->size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->arena == MAP_FAILED)
        die("arena mapping failed");
    if (stored < m->size) {
        /* Only a verified shared weight file may have a shorter activation
         * tail. Replace whole pages inside our private reservation before
         * touching them. The partial page is zeroed by the session reset. */
        long page = sysconf(_SC_PAGESIZE);
        if (page <= 0 || !m->start || m->start > SIZE_MAX - (size_t)page)
            die("invalid activation boundary");
        size_t offset = (m->start + page - 1) / page * page;
        if (offset < m->size &&
            mmap(m->arena + offset, m->size - offset, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS, -1, 0) == MAP_FAILED)
            die("activation mapping failed");
    }
}
static float *step(Model *m, int id, size_t pos) {
    if (pos >= m->capacity || id < 0 || id >= VOCAB)
        die("token or context out of range");
    int32_t tok = id, p = (int32_t)pos;
    memcpy(m->arena + m->token, &tok, sizeof tok);
    memcpy(m->arena + m->position, &p, sizeof p);
    if (m->run(m->arena, m->size))
        die("generated entry rejected input");
    float *logits = (float *)(m->arena + m->logits);
    for (int j = 0; j < VOCAB; j++)
        if (!isfinite(logits[j]))
            die("nonfinite logits");
    for (size_t i = 0; i < m->count; i++) {
        const Transition *t = m->transitions + i;
        memcpy(m->arena + t->current, m->arena + t->proposed, t->bytes);
    }
    return logits;
}
#include "bf16_utils.h"
#include "ck_rank_bpe.h"
#if defined(CK_O200K) || defined(CK_CHATML) || defined(CK_ISOLATED_BPE)
#define CK_SINGLE_TEXT
#ifdef CK_O200K
#include "checked_harmony.h"
#else
#include "checked_chatml.h"
#endif
static void generate(const char *line, int limit, int mtp, int harness, int raw) {
    int ids[4097];
    int n = raw ? ck_rank_encode(line, ids, base.capacity) : chat_prompt(line, ids, base.capacity);
    if (mtp || n <= 0 || (size_t)(n + limit - 1) > base.capacity)
        die("invalid prompt, mode or context length");
    memset(base.arena + base.start, 0, base.size - base.start);
    if (harness)
        printf("{\"prompt_tokens\":%d,\"tokens\":[", n);
#ifdef CK_O200K
    int visible = raw;
#else
    int visible = 1;
#endif
    for (int i = 0; i < n + limit - 1; ++i) {
        float *scores = step(&base, ids[i], i);
        if (i + 1 < n)
            continue;
        int next = ids[i + 1] = argmax_f32(scores, VOCAB);
        if (!ck_rank_length(next))
            die("unassigned token");
        if (harness)
            printf("%s%d", i + 1 == n ? "" : ",", next);
#ifdef CK_O200K
        else if (next >= 199998) {
            visible = next == MESSAGE && i >= n + 1 && ids[i - 1] == CHANNEL && ids[i] == FINAL;
        }
#endif
        else if (visible && !stopped(next))
            ck_rank_print(next);
        fflush(stdout);
        if (stopped(next))
            break;
    }
    if (harness)
        printf("]}");
    puts("");
    fflush(stdout);
}

enum { SESSION_MAX_CONTEXT = 4096, DEFAULT_LIMIT = 128 };
#else
enum { DEFAULT_LIMIT = 8 };
static int stopped(int token) { return token == 2; }
static int has_image;
static void read_rgb(const char *path, int mtp) {
    FILE *f = fopen(path, "rb");
    if (!f)
        die("cannot open RGB file");
    load(&vision, "vision/arena.bin");
    float *input = (float *)(vision.arena + vision.token);
    for (int i = 0; i < 28 * 28 * 3; i++) {
        int v = fgetc(f);
        if (v == EOF)
            die("expected 28x28 RGB8");
        input[i] = (float)v;
    }
    if (fgetc(f) != EOF)
        die("unexpected trailing pixels");
    fclose(f);
    if (vision.run(vision.arena, vision.size))
        die("image encoding failed");
    float *row = (float *)(vision.arena + vision.hidden);
    // Private mappings keep the checkpoint unchanged and isolate each process.
    for (int i = 0; i < WIDTH; i++) {
        if (!isfinite(row[i]))
            die("invalid image features");
        uint16_t value = float_to_bf16(row[i]);
        ((uint16_t *)(base.arena + base.embeddings))[10 * WIDTH + i] = value;
        if (mtp)
            ((uint16_t *)(draft.arena + draft.embeddings))[10 * WIDTH + i] = value;
    }
    has_image = 1;
}
enum { SESSION_MAX_CONTEXT = 65536 };
static void generate(const char *line, int limit, int mtp, int harness, int raw) {
    static int tokens[SESSION_MAX_CONTEXT + 1];
    int n = 0;
    if (!raw) {
        tokens[n++] = 1;
        tokens[n++] = 3;
    }
    if (has_image) {
        tokens[n++] = 10;
        tokens[n++] = 13;
    }
    if (base.capacity <= (size_t)(n + !raw))
        die("prompt markers exceed context");
    int count = ck_rank_encode(line, tokens + n, (int)base.capacity - n - !raw);
    if (count <= 0)
        die("expected nonempty UTF-8 prompt within context");
    n += count;
    if (!raw)
        tokens[n++] = 4;
    if ((size_t)(n + limit - 1) > base.capacity)
        die("prompt and generation exceed context");
    memset(base.arena + base.start, 0, base.size - base.start);
    if (mtp)
        memset(draft.arena + draft.start, 0, draft.size - draft.start);
    int accepted = 0, proposed = 0, prev = -1;
    if (harness)
        printf("{\"prompt_tokens\":%d,\"tokens\":[", n);
    for (int i = 0; i < n + limit - 1; i++) {
        int candidate = -1;
        if (mtp && i) {
            memcpy(draft.arena + draft.previous, base.arena + base.hidden, WIDTH * sizeof(float));
            candidate = argmax_f32(step(&draft, tokens[i], i - 1), VOCAB);
        }
        float *scores = step(&base, tokens[i], i);
        if (i + 1 < n)
            continue;
        int ok, next;
        speculative_verify_greedy_f32(scores, VOCAB, candidate, &ok, &next);
        if (candidate >= 0) {
            accepted += ok;
            proposed++;
        }
        if (harness)
            printf("%s%d", prev < 0 ? "" : ",", next);
        else if (next != 2)
            ck_rank_print(next);
        fflush(stdout);
        if (next == 2)
            break;
        tokens[i + 1] = prev = next;
    }
    if (harness)
        printf("],\"accepted\":%d,\"proposed\":%d}", accepted, proposed);
    puts("");
    fflush(stdout);
}
#endif
/* Private, single-client transport. Binary text frames preserve UTF-8 fragments
 * and newlines. Only identical, already evaluated prefixes can reuse state. */
static void worker(void) {
    static int history[SESSION_MAX_CONTEXT], ids[SESSION_MAX_CONTEXT];
    size_t evaluated = 0;
    char line[64];
    printf("%zu\n", base.capacity);
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        unsigned n, limit;
        if (sscanf(line, "E %u", &n) == 1
#ifdef CK_SINGLE_TEXT
            || sscanf(line, "P %u", &n) == 1
#endif
        ) {
            if (n > 1048576)
                die("oversized input");
            char *text = malloc((size_t)n + 1);
            if (!text || fread(text, 1, n, stdin) != n)
                die("invalid input");
            text[n] = 0;
            int count = -1;
            if (!memchr(text, 0, n)) {
#ifdef CK_SINGLE_TEXT
                if (line[0] == 'P')
                    count = chat_prompt(text, ids, base.capacity);
                else
#endif
                    count = ck_rank_encode(text, ids, (int)base.capacity);
            }
            free(text);
            printf("%d", count);
            for (int i = 0; i < count; i++)
                printf(" %d", ids[i]);
            puts("");
        } else if (sscanf(line, "G %u %u", &n, &limit) == 2) {
            if (!n || n > base.capacity || !limit || limit > base.capacity - n + 1 ||
                fread(ids, sizeof(int), n, stdin) != n)
                die("invalid generation request");
            size_t pos = evaluated;
            if (!pos || pos >= n || memcmp(history, ids, pos * sizeof(int))) {
                memset(base.arena + base.start, 0, base.size - base.start);
                pos = 0;
            }
            printf("%zu\n", pos);
            fflush(stdout);
            memcpy(history, ids, n * sizeof(int));
            for (; pos < n + limit - 1; pos++) {
                float *scores = step(&base, history[pos], pos);
                evaluated = pos + 1;
                if (evaluated < n)
                    continue;
                int next = argmax_f32(scores, VOCAB);
                printf("%d %zu\n", next, ck_rank_length(next));
                ck_rank_print(next);
                fflush(stdout);
                if (!ck_rank_length(next)) die("unassigned token");
                if (stopped(next) || evaluated == n + limit - 1)
                    break;
                history[evaluated] = next;
            }
        } else
            die("unknown session operation");
        fflush(stdout);
    }
}
int main(int argc, char **argv) {
#ifndef CK_SINGLE_TEXT
    if (draft.capacity != base.capacity)
        die("draft capacity mismatch");
#endif
    if (base.capacity > SESSION_MAX_CONTEXT || !base.capacity)
        die("unsupported capacity");
    if (argc == 2 && !strcmp(argv[1], "--worker")) {
        ck_rank_load("tokens.bin");
        load(&base, "base/arena.bin");
        worker();
        return 0;
    }
    int limit = DEFAULT_LIMIT, mtp = 0, harness = 0, raw = 0;
    const char *prompt = NULL, *image = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mtp"))
            mtp = 1;
        else if (!strcmp(argv[i], "--harness"))
            harness = 1;
        else if (!strcmp(argv[i], "--rgb") && i + 1 < argc)
            image = argv[++i];
        else if (!strcmp(argv[i], "--raw"))
            raw = 1;
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) {
            char *end;
            long v = strtol(argv[++i], &end, 10);
            if (*end || v < 1 || v > (long)base.capacity)
                die("bad token limit");
            limit = (int)v;
        } else if (!prompt && argv[i][0] != '-')
            prompt = argv[i];
        else
            die("usage: ck-chat [--tokens N] [--mtp] [--raw] [--rgb file] [--harness] [prompt]");
    }
    ck_rank_load("tokens.bin");
    load(&base, "base/arena.bin");
#ifdef CK_SINGLE_TEXT
    if (mtp || image) die("unsupported mode");
#else
    if (mtp)
        load(&draft, "draft/arena.bin");
    if (image)
        read_rgb(image, mtp);
#endif
    if (prompt)
        generate(prompt, limit, mtp, harness, raw);
    else {
        char *line = NULL;
        size_t cap = 0;
        while (1) {
            if (!harness && isatty(0)) {
                printf("> ");
                fflush(stdout);
            }
            if (getline(&line, &cap, stdin) < 0)
                break;
            line[strcspn(line, "\r\n")] = 0;
            if (!strcmp(line, "/exit"))
                break;
            if (*line)
                generate(line, limit, mtp, harness, raw);
        }
        free(line);
    }
    return 0;
}
