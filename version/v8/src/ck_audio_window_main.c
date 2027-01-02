#define _GNU_SOURCE
/* One checked, file-backed audio request. The compiler supplies layout data,
 * registered WAV decoder and generated entry in the binding header. */
#include "ckernel_audio.h"
#include "ck_tzf3.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "audio_bindings.h"

static uint8_t *read_file(const char *path, long limit, size_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    uint8_t *data = NULL;
    if (fseek(f, 0, SEEK_END))
        goto done;
    long n = ftell(f);
    if (n <= 0 || n > limit || fseek(f, 0, SEEK_SET))
        goto done;
    data = malloc((size_t)n);
    if (!data)
        goto done;
    if (fread(data, 1, n, f) != (size_t)n || fgetc(f) != EOF || ferror(f)) {
        free(data);
        data = NULL;
    } else {
        *size = n;
    }
done:
    fclose(f);
    return data;
}

#ifndef CK_STREAM
static int decode(const char *path, int offset, uint8_t *arena) {
    size_t size;
    uint8_t *wav = read_file(path, 128L << 20, &size);
    if (!wav)
        return -1;
    CKAudioWavInfo info;
    int n = CK_DECODE(wav, size, offset, (float *)(arena + PCM_OFFSET), SAMPLES, &info);
    free(wav);
    return n == SAMPLES && info.sample_rate == RATE && info.channels == 1 ? 0 : -1;
}

#endif

struct stream_progress {
    size_t used;
    int first, more;
};
struct text_cursor {
    struct stream_progress *progress;
    FILE *output;
    void (*event)(void *, int, size_t);
    int (*cancelled)(void *);
    int (*checkpoint)(void *, uint8_t *, size_t);
    void *context;
    size_t position;
    int started;
    size_t space;
};
static int render(const float *tokens, const struct ck_tzf_piece *pieces,
                  struct text_cursor *cursor) {
    for (size_t i = 0; i < TOKEN_COUNT; ++i) {
        float x = tokens[i];
        if (!isfinite(x) || x < 0 || x >= VOCAB || x != (int)x)
            return -1;
        if ((int)x == BLANK)
            continue;
        if (cursor->event) cursor->event(cursor->context, (int)x, cursor->position + i);
        struct ck_tzf_piece piece = pieces[(int)x];
        for (size_t j = 0; j < piece.size; ++j) {
            if (piece.size - j >= 3 && !memcmp(piece.data + j, "\xe2\x96\x81", 3)) {
                if (cursor->started)
                    ++cursor->space;
                j += 2;
                continue;
            }
            while (cursor->space > 0) {
                fputc(' ', cursor->output);
                --cursor->space;
            }
            fputc(piece.data[j], cursor->output);
            cursor->started = 1;
        }
    }

    cursor->position += TOKEN_COUNT;
    return fflush(cursor->output) || ferror(cursor->output) ? -1 : 0;
}

static int publish(uint8_t *arena, const struct ck_tzf_piece *pieces, FILE *dump,
                   struct text_cursor *cursor) {
    if (dump) {
        for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); i++)
            if (fwrite(arena + outputs[i].offset, outputs[i].bytes, 1, dump) != 1)
                return -1;
    }
    return render((float *)(arena + TOKEN_OFFSET), pieces, cursor);
}

#ifdef CK_STREAM
/* Reads only as far as the next inference boundary. A pipe may split a sample
 * across writes. EOF is the sole flush signal; never reset at a packet edge. */
static int stream(uint8_t *arena, const struct ck_tzf_piece *pieces, const char *source,
                  const char *lang, FILE *dump, FILE *input, struct text_cursor *cursor) {
    size_t i = 0;
    while (i < sizeof(languages) / sizeof(*languages) && strcmp(lang, languages[i].code))
        i++;
    if (i == sizeof(languages) / sizeof(*languages)) {
        fprintf(stderr, "unknown language\n");
        return -1;
    }
    memcpy(arena + LANGUAGE_OFFSET, &languages[i].index, sizeof(float));
    memcpy(arena + IDS_OFFSET, languages[i].ids, sizeof(languages[i].ids));
    float *pcm = (float *)(arena + PCM_OFFSET);
    size_t used = REFLECT, remaining = PADDING, frame = 0;
    int first = 1, eof = 0, status = -1;
    if (cursor->progress && cursor->progress->used) {
        used = cursor->progress->used;
        first = cursor->progress->first;
    }
    uint8_t *wav = NULL;
    size_t bytes = 0;
    CKAudioWavInfo info;
    if (strcmp(source, "-")) {
        wav = read_file(source, 128L << 20, &bytes);
        if (!wav || CK_PARSE_WAV(wav, bytes, &info) || info.sample_rate != RATE ||
            info.channels != 1)
            goto done;
    }
    for (;;) {
        if (!eof) {
            size_t want = SAMPLES - used, got;
            if (wav) {
                int n = CK_DECODE(wav, bytes, (int)frame, pcm + used, (int)want, &info);
                if (n <= 0)
                    goto done;
                got = (size_t)n;
                frame += got;
                eof = frame == (size_t)info.frames;
            } else {
                uint8_t raw[4096];
                int16_t samples[2048];
                size_t count = want < 2048 ? want : 2048;
                size_t n = fread(raw, 1, count * 2, input);
                if ((n & 1) || ferror(input))
                    goto done;
                got = n / 2;
                for (size_t j = 0; j < got; j++)
                    samples[j] = (int16_t)(raw[2 * j] | (unsigned)raw[2 * j + 1] << 8);
                if (got && CK_PCM(samples, (int)got, 1, pcm + used))
                    goto done;
                eof = feof(input);
            }
            used += got;
        }
        /* Only a final chunk can introduce right padding. */
        if (eof && cursor->progress && cursor->progress->more) {
            cursor->progress->used = used;
            cursor->progress->first = first;
            break;
        }
        if (eof && used < SAMPLES) {
            if (SAMPLES - used > remaining)
                break;
            remaining -= SAMPLES - used;
            memset(pcm + used, 0, (SAMPLES - used) * sizeof(float));
            used = SAMPLES;
        }
        if (used != SAMPLES)
            continue;
        if (first) {
            for (size_t j = 0; j < REFLECT; j++)
                pcm[j] = pcm[2 * REFLECT - 1 - j];
            first = 0;
        }
        if (cursor->cancelled && cursor->cancelled(cursor->context)) goto done;
        if (CK_ENTRY(arena, ARENA_BYTES) || publish(arena, pieces, dump, cursor))
            goto done;
        /* All state sources and destinations are distinct preserved activations. */
        for (size_t j = 0; j < sizeof(updates) / sizeof(*updates); j++)
            memcpy(arena + updates[j].dst, arena + updates[j].src, updates[j].bytes);
        float *steps = (float *)(arena + STEPS_OFFSET);
        if (*steps < 32768)
            ++*steps;
        used = SAMPLES - HOP;
        memmove(pcm, pcm + HOP, used * sizeof(float));
        if (cursor->checkpoint) {
            int resumed = cursor->checkpoint(cursor->context, arena, used);
            if (resumed < 0) goto done;
            if (resumed) {
                memcpy(arena + LANGUAGE_OFFSET, &languages[i].index, sizeof(float));
                memcpy(arena + IDS_OFFSET, languages[i].ids, sizeof(languages[i].ids));
            }
        }
    }
    status = 0;
done:
    free(wav);
    return status;
}
#endif

#ifdef CK_WINDOW_WORKER
#include "ck_audio_window_worker.h"
#else
int main(int argc, char **argv) {
#ifdef CK_STREAM
    if (argc < 4 || argc > 5) {
        fprintf(stderr, "usage: %s ARCHIVE WAV_OR_DASH LANGUAGE [OUTPUT_F32]\n", argv[0]);
        return 2;
    }
#else
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s ARCHIVE WAV [START_FRAME [OUTPUT_F32]]\n", argv[0]);
        return 2;
    }
    long offset = 0;
    if (argc >= 4) {
        char *end;
        errno = 0;
        offset = strtol(argv[3], &end, 10);
        if (errno || end == argv[3] || *end || offset < 0 || offset > INT_MAX)
            return 2;
    }
#endif
    FILE *dump = NULL;
    int status = 1;
    size_t size;
    uint8_t *archive = read_file(argv[1], 128L << 20, &size);
    uint8_t *arena = NULL;
    struct ck_tzf_piece *pieces = NULL;
    unsigned char hash[32];
    if (!archive || !EVP_Digest(archive, size, hash, NULL, EVP_sha256(), NULL) ||
        memcmp(hash, expected_sha256, sizeof(hash))) {
        fprintf(stderr, "missing archive or checkpoint digest mismatch\n");
        goto done;
    }
    arena = aligned_alloc(64, (ARENA_BYTES + 63u) & ~(size_t)63);
    pieces = calloc(VOCAB, sizeof(*pieces));
    if (!arena || !pieces)
        goto done;
    memset(arena, 0, ARENA_BYTES);
    if (ck_tzf3_bind(archive, size, bindings, sizeof(bindings) / sizeof(*bindings), arena,
                     ARENA_BYTES, pieces, VOCAB)) {
        fprintf(stderr, "invalid archive or tensor binding\n");
        goto done;
    }
    if (argc == 5 && !(dump = fopen(argv[4], "wb")))
        goto done;
#ifdef CK_STREAM
    struct text_cursor cursor = {.output = stdout};
    if (stream(arena, pieces, argv[2], argv[3], dump, stdin, &cursor)) {
        fprintf(stderr, "stream input or request failed\n");
        goto done;
    }
#else
    struct text_cursor cursor = {.output = stdout};
    if (decode(argv[2], (int)offset, arena) || CK_ENTRY(arena, ARENA_BYTES) ||
        publish(arena, pieces, dump, &cursor)) {
        fprintf(stderr, "invalid window or request failed\n");
        goto done;
    }
#endif
    status = putchar('\n') == EOF || fflush(stdout);
done:
    if (dump && fclose(dump))
        status = 1;
    free(pieces);
    free(arena);
    free(archive);
    return status;
}
#endif
