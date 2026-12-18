/* Standalone greedy CLI and line-based harness for checked single-row bundles.
 * The generated header owns all state addresses. Only the target commits tokens. */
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
    size_t size, start, token, position, hidden, previous, logits, embeddings;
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
    if (fd < 0 || fstat(fd, &st) || st.st_size != (off_t)m->size)
        die("invalid arena");
    m->arena = mmap(NULL, m->size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->arena == MAP_FAILED)
        die("arena mapping failed");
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
static void generate(const char *line, int limit, int mtp, int harness, int raw) {
    int tokens[2049], n = 0;
    if (!raw) {
        tokens[n++] = 1;
        tokens[n++] = 3;
    }
    if (has_image) {
        tokens[n++] = 10;
        tokens[n++] = 13;
    }
    int count = ck_rank_encode(line, tokens + n, 2048 - n - 1);
    if (count <= 0)
        die("expected nonempty ASCII prompt within context");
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
int main(int argc, char **argv) {
    int limit = 8, mtp = 0, harness = 0, raw = 0;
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
            if (*end || v < 1 || v > 2048)
                die("bad token limit");
            limit = (int)v;
        } else if (!prompt && argv[i][0] != '-')
            prompt = argv[i];
        else
            die("usage: nano [--tokens N] [--mtp] [--raw] [--rgb file] [--harness] [prompt]");
    }
    ck_rank_load("tokens.bin");
    load(&base, "base/arena.bin");
    if (mtp)
        load(&draft, "draft/arena.bin");
    if (image)
        read_rgb(image, mtp);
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
