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
#include <time.h>

typedef struct {
    int (*entry)(uint8_t *, size_t, size_t);
    size_t bytes, anchor, previous, feedback, candidate, width;
    uint8_t *arena;
} binding;

#include "pair_layout.h"

/* Single-process replay telemetry. The final prompt token anchors decoding. */
static int profile;
static size_t prompt_rows;
typedef struct {
    uint64_t ns;
    size_t rows, calls;
} measurement;
static measurement prefix, scoring, proposing;

/* Optional single-process telemetry indexed by target call IR order. */
static int profile_ops;
static uint64_t packet_ns[2][CK_PACKET_OPS];
uint64_t *ck_packet_times;

uint64_t ck_packet_now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) abort();
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + ts.tv_nsec;
}

static void record(binding *b, size_t position, size_t rows, uint64_t start)
{
    size_t offset = b == &draft ? CONDITIONED : 0;
    measurement *m = position + offset < prompt_rows ? &prefix : b == &draft ? &proposing : &scoring;
    m->ns += ck_packet_now() - start;
    m->rows += rows;
    m->calls++;
}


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
    uint64_t start = profile ? ck_packet_now() : 0;
    memcpy(b->arena + b->anchor, &token, sizeof(token));
    if (previous)
        memmove(b->arena + b->previous, previous, b->width * sizeof(float));
    if (b->entry(b->arena, b->bytes, position))
        return -1;
    memcpy(next, b->arena + b->candidate, sizeof(*next));
    *hidden = (const float *)(b->arena + b->feedback);
    if (profile) record(b, position, 1, start);
    return 0;
}

int ck_verify_packet(uint8_t *, size_t, size_t, int32_t, const int32_t *, size_t, int32_t *, float *);

static int verify(void *opaque, size_t position, int32_t anchor, const int32_t *packet,
                  size_t rows, int32_t *ids, float *states)
{
    binding *b = opaque;
    uint64_t start = profile ? ck_packet_now() : 0;
    if (profile_ops) ck_packet_times = packet_ns[position >= prompt_rows];
    int rc = ck_verify_packet(b->arena, b->bytes, position, anchor, packet, rows, ids, states);
    if (profile) record(b, position, rows, start);
    return rc;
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
    profile_ops = argc > 1 && !strcmp(argv[1], "--profile-ops");
    profile = profile_ops || (argc > 1 && !strcmp(argv[1], "--profile"));
    if (profile) {
        ++argv;
        --argc;
    }
    int batch = argc > 1 && !strcmp(argv[1], "--batch");
    if (batch) {
        ++argv;
        --argc;
    }
    if (profile_ops && !batch) return 2;
    size_t budget = 0, stop_count = 0;
    int32_t stops[32];
    while (argc > 2 && (!strcmp(argv[1], "--eos") || !strcmp(argv[1], "--budget-ns"))) {
        if (!strcmp(argv[1], "--eos")) {
            size_t id;
            if (stop_count == 32 || number(argv[2], VOCAB - 1, &id)) return 2;
            stops[stop_count++] = (int32_t)id;
        } else if (!profile || !batch || budget || number(argv[2], SIZE_MAX, &budget) || !budget)
            return 2;
        argc -= 2;
        argv += 2;
    }
    size_t depth, count;
    if (argc < 4 || number(argv[1], CAPACITY, &depth) ||
        number(argv[2], CAPACITY, &count) || !count || (size_t)(argc - 3) > CAPACITY) {
        fprintf(stderr, "Usage from bundle directory: ./decode [--profile|--profile-ops] [--batch] [--eos ID]... [--budget-ns N] DEPTH COUNT TOKEN...\n");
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
    prompt_rows = length - 1;
    ck_mtp_control control = {
        .stop_ids = stops, .stop_count = stop_count,
        .target_ns_per_token = budget, .clock_ns = ck_packet_now,
    };
    if (ck_mtp_decode_controlled(&t, &d, CONDITIONED, depth, prompt, length, out, count,
                                 &stats, batch ? verify : NULL, &control))
        goto done;
    count = control.emitted;
    printf("{\"proposed\":%zu,\"accepted\":%zu,\"corrections\":%zu,\"bonuses\":%zu,\"tokens\":[",
           stats.proposed, stats.accepted, stats.corrections, stats.bonuses);
    for (size_t i = 0; i < count; i++)
        printf("%s%d", i ? "," : "", out[i]);
    if (profile) {
        printf("],\"profile\":{\"prefix_ns\":%" PRIu64 ",\"target_ns\":%" PRIu64
               ",\"draft_ns\":%" PRIu64 ",\"target_rows\":%zu,\"target_calls\":%zu,"
               "\"draft_rows\":%zu", prefix.ns, scoring.ns, proposing.ns,
               scoring.rows, scoring.calls, proposing.rows);
        if (budget)
            printf(",\"budget_ns\":%zu,\"final_depth\":%zu,\"fallback_tokens\":%zu",
                   budget, control.final_depth, control.fallback_tokens);
        if (profile_ops) {
            for (int phase = 0; phase < 2; ++phase) {
                printf(",\"%s_packet_op_ns\":[", phase ? "target" : "prefix");
                for (size_t i = 0; i < CK_PACKET_OPS; ++i)
                    printf("%s%" PRIu64, i ? "," : "", packet_ns[phase][i]);
                putchar(']');
            }
        }
        puts("}}");
    } else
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
