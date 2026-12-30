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
    if (!f) return NULL;
    uint8_t *data = NULL;
    if (fseek(f, 0, SEEK_END)) goto done;
    long n = ftell(f);
    if (n <= 0 || n > limit || fseek(f, 0, SEEK_SET)) goto done;
    data = malloc((size_t)n);
    if (!data) goto done;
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

static int decode(const char *path, int offset, uint8_t *arena) {
    size_t size;
    uint8_t *wav = read_file(path, 128L << 20, &size);
    if (!wav) return -1;
    CKAudioWavInfo info;
    int n = CK_DECODE(wav, size, offset, (float *)(arena + PCM_OFFSET), SAMPLES, &info);
    free(wav);
    return n == SAMPLES && info.sample_rate == RATE && info.channels == 1 ? 0 : -1;
}

static int render(const float *tokens, const struct ck_tzf_piece *pieces) {
    int started = 0;
    size_t space = 0;
    for (size_t i = 0; i < TOKEN_COUNT; ++i) {
        float x = tokens[i];
        if (!isfinite(x) || x < 0 || x >= VOCAB || x != (int)x) return -1;
        if ((int)x == BLANK) continue;
        struct ck_tzf_piece piece = pieces[(int)x];
        for (size_t j = 0; j < piece.size; ++j) {
            if (piece.size - j >= 3 && !memcmp(piece.data + j, "\xe2\x96\x81", 3)) {
                if (started) ++space;
                j += 2;
                continue;
            }
            while (space > 0) { putchar(' '); --space; }
            putchar(piece.data[j]);
            started = 1;
        }
    }
    putchar('\n');
    return fflush(stdout) ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s ARCHIVE WAV [START_FRAME [OUTPUT_F32]]\n", argv[0]);
        return 2;
    }
    long offset = 0;
    if (argc >= 4) {
        char *end;
        errno = 0;
        offset = strtol(argv[3], &end, 10);
        if (errno || end == argv[3] || *end || offset < 0 || offset > INT_MAX) return 2;
    }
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
    if (!arena || !pieces) goto done;
    memset(arena, 0, ARENA_BYTES);
    if (ck_tzf3_bind(archive, size, bindings, sizeof(bindings) / sizeof(*bindings),
                     arena, ARENA_BYTES, pieces, VOCAB)) {
        fprintf(stderr, "invalid archive or tensor binding\n");
        goto done;
    }
    if (decode(argv[2], (int)offset, arena)) {
        fprintf(stderr, "invalid PCM16 mono WAV or incomplete window\n");
        goto done;
    }
    if (CK_ENTRY(arena, ARENA_BYTES)) {
        fprintf(stderr, "generated request rejected input\n");
        goto done;
    }
    if (argc == 5) {
        FILE *f = fopen(argv[4], "wb");
        if (!f) goto done;
        for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); ++i) {
            if (fwrite(arena + outputs[i].offset, outputs[i].bytes, 1, f) != 1) {
                fclose(f);
                goto done;
            }
        }
        if (fclose(f)) goto done;
    }
    status = render((float *)(arena + TOKEN_OFFSET), pieces) != 0;
done:
    free(pieces);
    free(arena);
    free(archive);
    return status;
}
