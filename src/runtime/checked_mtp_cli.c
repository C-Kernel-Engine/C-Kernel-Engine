/* Standalone fixed-token replay. Build with the generated pair_layout.h. */
#define _POSIX_C_SOURCE 200809L
#include "ck_mtp_decode.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    int (*entry)(uint8_t *, size_t, size_t);
    size_t bytes, anchor, previous, feedback, candidate, width;
    uint8_t *arena;
} binding;

#include "pair_layout.h"

static int bind_arena(binding *b, const char *file)
{
    int fd = open(file, O_RDONLY);
    if (fd < 0)
        return -1;
    struct stat info;
    if (fstat(fd, &info) || !S_ISREG(info.st_mode) || (uintmax_t)info.st_size != b->bytes) {
        close(fd);
        return -1;
    }
    void *base = mmap(NULL, b->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED)
        return -1;
    b->arena = base;
    return 0;
}

static int step(void *opaque, size_t position, int32_t token, const float *previous,
                int32_t *next, const float **hidden)
{
    binding *b = opaque;
    memcpy(b->arena + b->anchor, &token, sizeof(token));
    if (previous)
        memmove(b->arena + b->previous, previous, b->width * sizeof(float));
    if (b->entry(b->arena, b->bytes, position))
        return -1;
    memcpy(next, b->arena + b->candidate, sizeof(*next));
    *hidden = (const float *)(b->arena + b->feedback);
    return 0;
}

int ck_verify_packet(uint8_t *, size_t, size_t, int32_t, const int32_t *, size_t, int32_t *, float *);

static int verify(void *opaque, size_t position, int32_t anchor, const int32_t *packet,
                  size_t rows, int32_t *ids, float *states)
{
    binding *b = opaque;
    return ck_verify_packet(b->arena, b->bytes, position, anchor, packet, rows, ids, states);
}

static int number(const char *s, size_t max, size_t *value)
{
    if (!*s || strspn(s, "0123456789") != strlen(s))
        return -1;
    errno = 0;
    uintmax_t n = strtoumax(s, NULL, 10);
    if (errno || n > max)
        return -1;
    *value = n;
    return 0;
}

int main(int argc, char **argv)
{
    int batch = argc > 1 && !strcmp(argv[1], "--batch");
    if (batch) {
        ++argv;
        --argc;
    }
    size_t depth, count;
    if (argc < 4 || number(argv[1], CAPACITY, &depth) ||
        number(argv[2], CAPACITY, &count) || !count || (size_t)(argc - 3) > CAPACITY) {
        fprintf(stderr, "Usage from bundle directory: ./decode [--batch] DEPTH COUNT TOKEN...\n");
        return 2;
    }
    size_t length = (size_t)(argc - 3);
    int32_t *prompt = calloc(length, sizeof(*prompt)), *out = calloc(count, sizeof(*out));
    int status = 1;
    if (!prompt || !out)
        goto done;
    for (size_t i = 0; i < length; i++) {
        size_t token;
        if (number(argv[i+3], VOCAB - 1, &token))
            goto done;
        prompt[i] = (int32_t)token;
    }
    if (bind_arena(&target, "target.bin") || (depth && bind_arena(&draft, "draft.bin")))
        goto done;
    ck_mtp_decoder t = {step, &target, CAPACITY, VOCAB, target.width};
    ck_mtp_decoder d = {step, &draft, CAPACITY, VOCAB, draft.width};
    ck_mtp_stats stats;
    if (ck_mtp_decode_batch(&t, &d, CONDITIONED, depth, prompt, length, out, count, &stats,
                            batch ? verify : NULL))
        goto done;
    printf("{\"proposed\":%zu,\"accepted\":%zu,\"corrections\":%zu,\"bonuses\":%zu,\"tokens\":[",
           stats.proposed, stats.accepted, stats.corrections, stats.bonuses);
    for (size_t i = 0; i < count; i++)
        printf("%s%d", i ? "," : "", out[i]);
    puts("]}");
    status = 0;
done:
    if (target.arena)
        munmap(target.arena, target.bytes);
    if (draft.arena)
        munmap(draft.arena, draft.bytes);
    free(prompt);
    free(out);
    if (status)
        fprintf(stderr, "Invalid token, arena, capacity or decoder failure\n");
    return status;
}
