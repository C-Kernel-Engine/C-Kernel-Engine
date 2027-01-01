/* Bounded, serialized ASR providers. Model identity and kernel symbols are
 * resolved at packaging time. Only the selected entry survives section GC. */
#define _POSIX_C_SOURCE 200809L
#include "ck_http_v8.h"
#include "ck_worker_audio_input_v8.h"
#include "ck_audio_component_v8.h"
#include <stdio.h>
#include <json-c/json.h>

typedef struct Sequence Sequence;
typedef int Infer(Sequence *, const uint8_t *, size_t, int, char **);
struct Sequence {
    const CKWorkerPlanV8 *plan;
    void *encoder, *decoder;
    CKResampleV8 resample;
    int (*argmax)(const float *, int, int *);
    Infer *infer;
};

#define LOAD(handle, type, name, ...) \
    type (*name)(__VA_ARGS__) = ck_symbol(handle, "ck_model_" #name); \
    if (!name) { fprintf(stderr, "Missing generated ABI %s\n", #name); return -1; }

static int render(void *model, int32_t *ids, int count, char **out) {
    LOAD(model, int, decode_tokens, const int32_t *, int, char *, int)
    if (count < 0 || count > (INT_MAX - 2) / 64) return -1;
    int size = count * 64 + 2;
    *out = calloc(size, 1);
    if (!*out) return -1;
    if (!count) return 0;
    int n = decode_tokens(ids, count, *out, size);
    return n <= 0 || n >= size-1 ? -1 : 0;
}

static int transduce(Sequence *s, const uint8_t *wav, size_t n, int frames, char **text) {
    (void)frames;
    void *m = s->encoder;
    LOAD(m, int, audio_transcription_output_capacity, const uint8_t *, size_t)
    LOAD(m, size_t, audio_transcription_workspace_bytes, const uint8_t *, size_t, int)
    LOAD(m, int, transcribe_audio_wav, const uint8_t *, size_t, int32_t *, int32_t *, int, int *, void *, size_t)
    LOAD(m, int, audio_blank_token_id, void)
    LOAD(m, int, audio_pad_token_id, void)
    int cap = audio_transcription_output_capacity(wav, n);
    if (cap <= 0) return -1;
    size_t bytes = audio_transcription_workspace_bytes(wav, n, cap);
    void *work = bytes ? malloc(bytes) : NULL;
    int32_t *ids = calloc(cap, 2 * sizeof(int32_t));
    int count = 0, rc = -1;
    if (work && ids && !transcribe_audio_wav(wav, n, ids, ids + cap, cap, &count, work, bytes)
        && count >= 0 && count <= cap) {
        int kept = 0;
        for (int i = 0; i < count; i++)
            if (ids[i] != audio_blank_token_id() && ids[i] != audio_pad_token_id())
                ids[kept++] = ids[i];
        rc = render(m, ids, kept, text);
    }
    free(ids);
    free(work);
    return rc;
}

typedef int Decode(Sequence *, const float *, int, int, char **);

static int encode(Sequence *s, const uint8_t *wav, size_t n, int frames, Decode *decode, char **text) {
    void *m = s->encoder;
    LOAD(m, int, audio_hop_length, void)
    LOAD(m, int, audio_feature_channels, void)
    LOAD(m, int, audio_encoder_frame_capacity, void)
    LOAD(m, int, audio_encoder_output_dim, void)
    LOAD(m, int, audio_max_source_frames, void)
    LOAD(m, int, prepare_audio_wav_features, const uint8_t *, size_t, float *, int, int *, CKAudioWavInfo *)
    LOAD(m, size_t, audio_encoder_workspace_bytes, int, int)
    LOAD(m, int, run_audio_encoder, const float *, int, int, float *, int, int *, void *, size_t)
    int hop = audio_hop_length(), channels = audio_feature_channels();
    int cap = audio_encoder_frame_capacity(), dim = audio_encoder_output_dim();
    if (hop <= 0 || frames < hop || cap <= 0 || channels <= 0 || dim <= 0 ||
        frames > audio_max_source_frames()) return -1;
    int fc = audio_max_source_frames()/hop + 1, nf = 0, ne = 0;
    size_t bytes = audio_encoder_workspace_bytes(fc, cap);
    void *work = bytes ? malloc(bytes) : NULL;
    float *features = calloc((size_t)fc * channels, sizeof(float));
    float *memory = calloc((size_t)cap * dim, sizeof(float));
    int rc = -1;
    if (features && memory && work &&
        !prepare_audio_wav_features(wav, n, features, fc, &nf, NULL) && nf > 0 && nf <= fc &&
        !run_audio_encoder(features, nf, frames/hop, memory, cap, &ne, work, bytes) &&
        ne > 0 && ne <= cap)
        rc = decode(s, memory, ne, dim, text);
    free(work);
    free(memory);
    free(features);
    return rc;
}

static int cached(Sequence *s, const float *memory, int frames, int dim, char **text) {
    (void)dim;
    void *m = s->encoder;
    LOAD(m, int, audio_decoder_token_capacity, void)
    LOAD(m, int, audio_decoder_vocab_size, void)
    LOAD(m, size_t, audio_decoder_workspace_bytes, int, int)
    LOAD(m, size_t, audio_decoder_cache_bytes, void)
    LOAD(m, int, audio_decoder_cached_prefill, void *, size_t, const int32_t *, int, const float *, int, float *, void *, size_t)
    LOAD(m, int, audio_decoder_cached_step, void *, size_t, int32_t, float *, void *, size_t)
    LOAD(m, int, is_stop_token, int32_t)
    int cap = audio_decoder_token_capacity(), vocab = audio_decoder_vocab_size();
    int prefix = s->plan->prompt_count;
    if (prefix <= 0 || prefix >= cap || vocab <= 0) return -1;
    size_t cb = audio_decoder_cache_bytes(), wb = audio_decoder_workspace_bytes(cap, frames);
    void *cache = cb ? calloc(1, cb) : NULL, *work = wb ? malloc(wb) : NULL;
    int32_t *ids = calloc(cap, sizeof(int32_t));
    float *logits = calloc(vocab, sizeof(float));
    int rc = -1;
    if (!cache || !work || !ids || !logits ||
        audio_decoder_cached_prefill(cache, cb, s->plan->prompt, prefix, memory, frames, logits, work, wb)) goto done;
    for (int i = 0; i < cap-prefix; i++) {
        int token;
        if (s->argmax(logits, vocab, &token)) break;
        if (is_stop_token(token)) { rc = render(m, ids, i, text); break; }
        ids[i] = token;
        if (audio_decoder_cached_step(cache, cb, token, logits, work, wb)) break;
    }
done:
    free(logits); free(ids); free(cache); free(work);
    return rc;
}

static int cross(Sequence *s, const float *memory, int frames, int dim, char **text) {
    void *m = s->decoder;
    LOAD(m, int, audio_prompt_token_count, void)
    LOAD(m, int32_t, audio_prompt_token_id, int)
    LOAD(m, int, get_vocab_size, void)
    LOAD(m, void, kv_cache_reset, void)
    LOAD(m, int, set_encoder_memory, const float *, int, int)
    LOAD(m, int, embed_tokens, const int32_t *, int)
    LOAD(m, int, forward, float *)
    LOAD(m, int, decode, int32_t, float *)
    LOAD(m, int, is_stop_token, int32_t)
    int32_t prompt[64], ids[256];
    int count = audio_prompt_token_count(), vocab = get_vocab_size();
    if (count <= 0 || count > 64 || vocab <= 0) return -1;
    for (int i = 0; i < count; i++)
        if ((prompt[i] = audio_prompt_token_id(i)) < 0 || prompt[i] >= vocab) return -1;
    kv_cache_reset();
    if (set_encoder_memory(memory, frames, dim) || embed_tokens(prompt, count)) return -1;
    float *logits = calloc(vocab, sizeof(float));
    int rc = -1;
    if (logits && !forward(logits)) {
        for (int i = 0; i < 256; i++) {
            int token;
            if (s->argmax(logits, vocab, &token)) break;
            if (is_stop_token(token)) { rc = render(m, ids, i, text); break; }
            ids[i] = token;
            if (decode(token, logits)) break;
        }
    }
    free(logits);
    return rc;
}

static int infer_cached(Sequence *s, const uint8_t *wav, size_t n, int frames, char **text) {
    return encode(s, wav, n, frames, cached, text);
}
static int infer_cross(Sequence *s, const uint8_t *wav, size_t n, int frames, char **text) {
    return encode(s, wav, n, frames, cross, text);
}

static int run(Sequence *s, const uint8_t *data, size_t n, int encoded, char **text) {
    const CKWorkerRouteV8 *r = &s->plan->route;
    uint8_t *owned = NULL;
    int rc = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!n || n > r->max_bytes || encoded == CK_AUDIO_PCM16 || (encoded && !r->decode_mono) ||
        ck_prepare_audio(r, s->resample, data, &n, 0, encoded, &owned)) return rc;
    if (owned) data = owned;
    CKAudioWavInfo info;
    if (!ck_wave_parse(data, n, &info, 0) && info.channels == 1 && info.bits_per_sample == 16 &&
        info.sample_rate == (int)r->sample_rate && info.frames > 0 && (unsigned)info.frames <= r->max_frames)
        rc = s->infer(s, data, n, info.frames, text) ? CK_SESSION_V8_ERROR_RUNTIME : 0;
    free(owned);
    return rc;
}

static int upload(void *ctx, CKASRTrace *trace, const uint8_t *data, size_t n, const char *hint,
                  int *used, int full, int encoded, ck_session_token_callback_v8 emit, void *user,
                  CKSessionGenerateResultV8 *result) {
    *used = 0;
    if (full || (hint && *hint) || trace->more || trace->state) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    char *text = NULL;
    int rc = run(ctx, data, n, encoded, &text);
    if (!rc) {
        result->stop_reason = CK_SESSION_STOP_EOS;
        rc = emit(user, 0, text, strlen(text), 0);
    }
    free(text);
    return rc;
}

static int file(Sequence *s, const char *path) {
    FILE *in = fopen(path, "rb");
    if (!in) return 1;
    size_t cap = s->plan->route.max_bytes + 1;
    uint8_t *data = malloc(cap);
    size_t n = data ? fread(data, 1, cap, in) : 0;
    char *text = NULL;
    int rc = !n || ferror(in) || run(s, data, n, n < 4 || memcmp(data, "RIFF", 4), &text);
    fclose(in);
    if (!rc) {
        json_object *obj = json_object_new_object();
        json_object_object_add(obj, "text", json_object_new_string(text));
        rc = puts(json_object_to_json_string(obj)) == EOF || fflush(stdout);
        json_object_put(obj);
    }
    free(text); free(data);
    return rc;
}

static int open_model(CKComponent *component, const char *root, const char *lib, const char *weights, const char *manifest) {
    char a[PATH_MAX], b[PATH_MAX], c[PATH_MAX];
    if (snprintf(a, sizeof a, "%s/%s", root, lib) >= PATH_MAX ||
        snprintf(b, sizeof b, "%s/%s", root, weights) >= PATH_MAX ||
        snprintf(c, sizeof c, "%s/%s", root, manifest) >= PATH_MAX) return -1;
    return ck_open_component(component, a, b, c);
}

/* Reject missing execution providers during the loader probe, before HTTP
 * readiness. Some CPU builds export stub ABIs with zero scratch capacity. */
static int probe_encoder(void *m) {
    LOAD(m, size_t, audio_encoder_workspace_bytes, int, int)
    return audio_encoder_workspace_bytes(160, 20) ? 0 : -1;
}

static int serve(const CKWorkerPlanV8 *p, const char *root, int port, int argc, char **argv, Infer *infer) {
    Sequence s = {.plan = p, .infer = infer};
    CKComponent encoder = {0}, decoder = {0};
    if (open_model(&encoder, root, p->encoder_lib, p->encoder_weights, p->encoder_manifest)) return 1;
    s.encoder = encoder.handle;
    int rc = 1;
    if (p->decoder_lib) {
        if (open_model(&decoder, root, p->decoder_lib, p->decoder_weights, p->decoder_manifest)) goto done;
        s.decoder = decoder.handle;
    }
    s.resample = ck_symbol(s.encoder, p->audio_resample);
    if (p->audio_argmax) s.argmax = ck_symbol(s.encoder, p->audio_argmax);
    if (!s.resample || (p->audio_argmax && !s.argmax)) goto done;
    if (s.argmax && probe_encoder(s.encoder)) {
        fprintf(stderr, "No encoder workspace available for this backend\n");
        goto done;
    }
    if (port) rc = ck_http_asr_route_v8(&s, 0, upload, port, &p->route);
    else if (argc == 2 && !strcmp(argv[0], "--audio")) rc = file(&s, argv[1]);
    else if (argc == 1 && !strcmp(argv[0], "--repl")) {
        char path[PATH_MAX];
        rc = 0;
        while (fgets(path, sizeof path, stdin)) {
            path[strcspn(path, "\r\n")] = 0;
            if (!strcmp(path, "/exit") || !strcmp(path, "/quit")) break;
            if (*path && file(&s, path)) { rc = 1; break; }
        }
    }
done:
    ck_close_component(&decoder); ck_close_component(&encoder);
    return rc;
}
#define ENTRY(name, infer) \
    int name(const CKWorkerPlanV8 *p, const char *root, int port, int argc, char **argv) { \
        return serve(p, root, port, argc, argv, infer); \
    }
ENTRY(ck_worker_audio_transducer, transduce)
ENTRY(ck_worker_audio_cross, infer_cross)
int ck_worker_audio_cached(const CKWorkerPlanV8 *p, const char *root, int port, int argc, char **argv) {
#if defined(__x86_64__)
    if (p->requires_avx2) {
        if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
            !__builtin_cpu_supports("f16c")) return 1;
    } else if (!p->portable_bf16 &&
               (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bf16"))) return 1;
#elif defined(__aarch64__)
    if (!p->portable_bf16 || p->requires_avx2) return 1;
#else
    return 1;
#endif
    /* The compiler binds the existing backend into the engine's ELF scope.
     * Refuse host overrides of any compiled numerical library. */
    extern char **environ;
    for (char **v = environ; *v; ++v) {
        const char *eq = strchr(*v, '=');
        if (eq && eq - *v >= 11 && !strncmp(*v, "CK_", 3) &&
            !memcmp(eq - 8, "_LIBRARY", 8)) return 1;
    }
    if (!p->portable_bf16 && setenv("MKL_THREADING_LAYER", "GNU", 1)) return 1;
    return serve(p, root, port, argc, argv, infer_cached);
}
