/* Linux host for an exported default-voice Phonon bundle. All neural
 * operations are the six checked C entries compiled from its circuits. */
#define _GNU_SOURCE
#include <ctype.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "native_wav_pcm16.h"
#include "tokenizer/tokenizer.h"
#include "bindings.h"

typedef struct {
    uint8_t *prefix, *prefill, *decode, *feedback, *flow, *codec;
} session;

static uint8_t *load_stage(int root, const char *path, size_t size) {
    int fd = openat(root, path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat info;
    void *arena = MAP_FAILED;
    if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_size == (off_t)size)
        arena = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    return arena == MAP_FAILED ? NULL : arena;
}

static int prepare_text(const char *raw, char text[514], int *words) {
    size_t n = 0;
    int gap = 0;
    *words = 0;
    for (const unsigned char *s = (const unsigned char *)raw; *s; ++s) {
        if (isspace(*s)) { gap = n != 0; continue; }
        if (*s < 32 || *s > 126 || n + gap + 1 > 512) return 0;
        if (gap) text[n++] = ' ';
        if (!n || gap) ++*words;
        text[n++] = (char)*s;
        gap = 0;
    }
    if (!n) return 0;
    text[0] = (char)toupper((unsigned char)text[0]);
    if (isalnum((unsigned char)text[n-1])) text[n++] = '.';
    text[n] = 0;
    return 1;
}

static void seed_cache(uint8_t *dst, const uint8_t *src, int rows) {
    /* Prefill exposes token-major positions; decode owns head-major history. */
    const size_t capacity = VOICE_ROWS + MAX_TOKENS + MAX_FRAMES;
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < 8; ++h)
            memcpy(dst + (h * capacity + t) * 64 * sizeof(float),
                   src + (t * WIDTH + h * 64) * sizeof(float), 64 * sizeof(float));
}

static int synthesize(session *s, CKTokenizer *tok, const char *raw, size_t *count) {
    char text[514];
    int words;
    if (!prepare_text(raw, text, &words)) {
        fprintf(stderr, "expected a short printable ASCII English sentence\n");
        return 0;
    }
    int32_t ids[516];
    int n = ck_tokenizer_encode(tok, text, -1, ids, 516);
    if (n < 1 || n > MAX_TOKENS) {
        fprintf(stderr, "text exceeds the bundle token contract\n");
        return 0;
    }
    int32_t *input = (int32_t *)(s->prefix + PREFIX_IDS);
    for (int i = 0; i < n; ++i) {
        if (ids[i] <= 0 || (size_t)ids[i] >= sizeof(scores)/sizeof(scores[0])) return 0;
        input[i] = ids[i];
    }
    for (int i = n; i < MAX_TOKENS; ++i) input[i] = 1;
    if (RUN_PREFIX(s->prefix, PREFIX_SIZE)) return 0;
    memcpy(s->prefill + PREFILL_INPUT, s->prefix + PREFIX_OUTPUT,
           (VOICE_ROWS + MAX_TOKENS) * WIDTH * sizeof(float));
    if (RUN_PREFILL(s->prefill, PREFILL_SIZE)) return 0;
    int start = VOICE_ROWS + n;
    for (int i = 0; i < 6; ++i) {
        seed_cache(s->decode + decode_cache_k[i], s->prefill + prefill_rotated_k[i], start);
        seed_cache(s->decode + decode_cache_v[i], s->prefill + prefill_v[i], start);
    }

    const float *latent = bos;
    int tail = -1;
    float *latents = (float *)(s->codec + CODEC_LATENTS);
    for (int i = 0; i < MAX_FRAMES; ++i) {
        int pos = start + i;
        memcpy(s->feedback + FEEDBACK_LATENT, latent, LATENT * sizeof(float));
        if (RUN_FEEDBACK(s->feedback, FEEDBACK_SIZE)) return 0;
        memcpy(s->decode + DECODE_INPUT, s->feedback + FEEDBACK_OUTPUT, WIDTH * sizeof(float));
        *(int32_t *)(s->decode + DECODE_SLOT) = pos;
        memcpy(s->decode + DECODE_COSINE, cosines + pos * 32, 32 * sizeof(float));
        memcpy(s->decode + DECODE_SINE, sines + pos * 32, 32 * sizeof(float));
        if (RUN_DECODE(s->decode, DECODE_SIZE)) return 0;
        memcpy(s->flow + FLOW_CONDITION, s->decode + DECODE_CONDITION, WIDTH * sizeof(float));
        memcpy(s->flow + FLOW_NOISE, noise + i * LATENT, LATENT * sizeof(float));
        if (RUN_FLOW(s->flow, FLOW_SIZE)) return 0;
        latent = (float *)(s->flow + FLOW_OUTPUT);
        memcpy(latents + i * LATENT, latent, LATENT * sizeof(float));
        if (tail < 0 && *(float *)(s->decode + DECODE_EOS) > 4.f) tail = words <= 4 ? 3 : 1;
        if (tail == 0) {
            size_t frames = (size_t)i + 1;
            memset(latents + frames * LATENT, 0, (MAX_FRAMES - frames) * LATENT * sizeof(float));
            if (RUN_CODEC(s->codec, CODEC_SIZE)) return 0;
            *count = frames * 1920;
            fprintf(stderr, "EOS at %zu frames (%zu samples)\n", frames, frames * 1920);
            return 1;
        }
        if (tail > 0) --tail;
    }
    fprintf(stderr, "frame budget exhausted before end of speech\n");
    return 0;
}

/* Publish only after every nonblank input line reaches EOS. Linking the
 * completed temporary file also preserves an existing destination. */
static int read_lines(session *s, CKTokenizer *tok, const char *src, const char *dst) {
    FILE *in = fopen(src, "rb");
    if (!in) return 0;
    char *tmp = NULL;
    int fd = -1;
    FILE *out = NULL;
    size_t samples = 0, used = 0;
    char line[514];
    int ok = asprintf(&tmp, "%s.XXXXXX", dst) >= 0 && (fd = mkstemp(tmp)) >= 0;
    if (ok) {
        out = fdopen(fd, "w+b");
        ok = out && write_wav_header(out, 0);
    }
    while (ok) {
        int c = fgetc(in);
        if (c == EOF && ferror(in)) { ok = 0; break; }
        if (c != EOF && c != '\n') {
            if (!c || used >= sizeof(line)-1) { ok = 0; break; }
            line[used++] = (char)c;
            continue;
        }
        line[used] = 0;
        if (line[strspn(line, " \t\r\v\f")]) {
            size_t count = 0;
            ok = synthesize(s, tok, line, &count) &&
                count <= (UINT32_MAX - 36u) / 2u - samples &&
                append_pcm(out, (float *)(s->codec + CODEC_PCM), count);
            if (ok) samples += count;
        }
        used = 0;
        if (c == EOF) break;
    }
    fclose(in);
    if (out) {
        ok = ok && samples && fseek(out, 0, SEEK_SET) == 0 && write_wav_header(out, samples);
        if (fclose(out) != 0) ok = 0;
    } else if (fd >= 0) close(fd);
    if (ok) ok = link(tmp, dst) == 0;
    if (fd >= 0) unlink(tmp);
    free(tmp);
    return ok;
}

int main(int argc, char **argv) {
    int document = argc == 4 && strcmp(argv[1], "--lines") == 0;
    if (!document && (argc < 3 || argc % 2 != 1)) {
        fprintf(stderr, "usage: speak 'text' new.wav ['text' new.wav ...] or speak --lines input.txt new.wav\n");
        return 2;
    }
    char exe[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", exe, sizeof(exe));
    if (len <= 0 || (size_t)len == sizeof(exe)) return 1;
    exe[len] = 0;
    char *slash = strrchr(exe, '/');
    if (!slash) return 1;
    *slash = 0;
    int dir = open(exe, O_RDONLY | O_DIRECTORY);
    if (dir < 0) return 1;
    session s = {
        .prefix = load_stage(dir, "prefix/arena.bin", PREFIX_SIZE),
        .prefill = load_stage(dir, "prefill/arena.bin", PREFILL_SIZE),
        .decode = load_stage(dir, "decode/arena.bin", DECODE_SIZE),
        .feedback = load_stage(dir, "feedback/arena.bin", FEEDBACK_SIZE),
        .flow = load_stage(dir, "flow/arena.bin", FLOW_SIZE),
        .codec = load_stage(dir, "codec/arena.bin", CODEC_SIZE),
    };
    close(dir);
    if (!s.prefix || !s.prefill || !s.decode || !s.feedback || !s.flow || !s.codec) {
        fprintf(stderr, "could not load the six bundle arenas\n");
        return 1;
    }
    CKTokenizer *tok = ck_tokenizer_create_spm();
    if (!tok || ck_tokenizer_load_binary_with_scores(tok, sizeof(scores)/sizeof(scores[0]),
        offsets, (const char *)pieces, scores, types, 0, NULL)) return 1;
    ck_tokenizer_set_special_ids(tok, 0, 1, 2, 3, -1);
    ck_tokenizer_set_add_bos_eos(tok, false, false);
    ck_tokenizer_set_add_space_prefix(tok, true);
    int ok = 1;
    if (document) ok = read_lines(&s, tok, argv[2], argv[3]);
    else for (int i = 1; ok && i < argc; i += 2) {
        size_t count = 0;
        ok = synthesize(&s, tok, argv[i], &count) &&
            write_wav(argv[i+1], (float *)(s.codec + CODEC_PCM), count);
    }
    if (!ok) fprintf(stderr, "could not complete the requested WAV\n");
    ck_tokenizer_free(tok);
    return ok ? 0 : 1;
}
