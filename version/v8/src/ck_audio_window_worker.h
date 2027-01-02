/* Bound window adapter. The compiler supplies the entry, immutable archive
 * digest, language inventory, carried state slots and frame geometry. */
#include "ck_http_v8.h"
#include "ck_http_batch_v8.h"
#include "ck_worker_audio_input_v8.h"
#include <json-c/json.h>

typedef struct {
    uint8_t *arena;
    struct ck_tzf_piece *pieces;
    const CKWorkerRouteV8 *route;
} WindowWorker;

static int window_cancelled(void *ctx) {
    return atomic_load(&((CKASRTrace *)ctx)->cancel);
}

static void token_event(void *ctx, int id, size_t position) {
    CKASRTrace *trace = ctx;
    if (trace->count < 0) return;
    if ((size_t)trace->count >= sizeof trace->ids / sizeof trace->ids[0]) {
        trace->count = -1;
        return;
    }
    trace->ids[trace->count] = id;
    trace->frames[trace->count++] = (int)(position / SYMBOLS_PER_FRAME);
}

static int window_language(const char *lang) {
    for (size_t i = 0; i < sizeof languages / sizeof languages[0]; ++i)
        if (!strcmp(lang, languages[i].code)) return 1;
    return 0;
}

static int window_checkpoint(void *, uint8_t *, size_t);

static int window_run(WindowWorker *w, CKASRTrace *trace, const uint8_t *data,
                      size_t bytes, int encoded, char **text, size_t *length) {
    const CKWorkerRouteV8 *r = w->route;
    uint8_t *owned = NULL;
    int status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!trace->language || !bytes || bytes > r->max_bytes) return status;
    if (encoded == CK_AUDIO_PCM16) {
        if (bytes % 2 || bytes / 2 > r->max_frames) return status;
    } else {
        if (ck_prepare_audio(r, CK_RESAMPLE, data, &bytes, 0, encoded, &owned))
            return status;
        if (owned) data = owned;
        CKAudioWavInfo info;
        if (ck_wave_parse(data, bytes, &info, 0) || info.channels != 1 ||
            info.sample_rate != RATE || info.frames <= 0 || (unsigned)info.frames > r->max_frames)
            goto done;
        data += info.data_offset;
        bytes = (size_t)info.frames * 2;
    }
    if (!window_language(trace->language)) goto done;
    status = CK_SESSION_V8_ERROR_RUNTIME;
    FILE *in = fmemopen((void *)data, bytes, "rb");
    if (!in) goto done;
    FILE *out = open_memstream(text, length);
    if (out) {
        struct text_cursor cursor = {.output = out, .event = token_event, .context = trace,
                                     .cancelled = window_cancelled, .checkpoint = window_checkpoint};
        /* Reset only declared temporal inputs. The packed weights stay bound. */
        for (size_t j = 0; j < sizeof updates / sizeof updates[0]; ++j)
            memset(w->arena + updates[j].dst, 0, updates[j].bytes);
        memset(w->arena + STEPS_OFFSET, 0, sizeof(float));
        status = stream(w->arena, w->pieces, "-", trace->language, NULL, in, &cursor);
        if (fclose(out) || status || trace->count < 0) status = CK_SESSION_V8_ERROR_RUNTIME;
    }
    fclose(in);
done:
    free(owned);
    return status;
}

/* A session retains only declared temporal inputs and unfinished frontend data.
 * The arena, including immutable weights and execution scratch, stays shared. */
typedef struct {
    struct stream_progress progress;
    struct text_cursor cursor;
    size_t length;
    char *text;
    int odd;
    uint8_t pending;
    float steps, pcm[SAMPLES];
    uint8_t state[];
} WindowSession;

static void release_window(void *ptr) {
    WindowSession *s = ptr;
    if (s->cursor.output) fclose(s->cursor.output);
    free(s->text);
    free(s);
}

static void transfer_window(WindowSession *s, uint8_t *arena, int save) {
    size_t offset = 0;
    for (size_t j = 0; j < sizeof updates / sizeof updates[0]; ++j) {
        uint8_t *live = arena + updates[j].dst;
        uint8_t *saved = s->state + offset;
        memcpy(save ? saved : live, save ? live : saved, updates[j].bytes);
        offset += updates[j].bytes;
    }
    size_t bytes = s->progress.used * sizeof(float);
    if (save) {
        memcpy(&s->steps, arena + STEPS_OFFSET, sizeof(float));
        memcpy(s->pcm, arena + PCM_OFFSET, bytes);
    } else {
        memcpy(arena + STEPS_OFFSET, &s->steps, sizeof(float));
        memcpy(arena + PCM_OFFSET, s->pcm, bytes);
    }
}

static WindowSession *allocate_window(CKASRTrace *trace) {
    WindowSession *s;
    size_t size = sizeof *s;
    for (size_t j = 0; j < sizeof updates / sizeof updates[0]; ++j) {
        if (updates[j].bytes > SIZE_MAX - size) return NULL;
        size += updates[j].bytes;
    }
    s = calloc(1, size);
    if (!s) return NULL;
    trace->state = s;
    trace->release = release_window;
    return s;
}

/* Called after state updates and PCM overlap have been committed. A lone
 * complete upload never allocates a snapshot or copies the state tensors. */
static int window_checkpoint(void *ctx, uint8_t *arena, size_t used) {
    CKASRTrace *trace = ctx;
    ++trace->windows;
    if (window_cancelled(ctx)) return -1;
    if (!trace->batch || !ck_window_batch_has_peer(trace->batch)) return 0;
    WindowSession *s = trace->state ? trace->state : allocate_window(trace);
    if (!s) return -1;
    s->progress.used = used;
    transfer_window(s, arena, 1);
    ++trace->handoffs;
    ck_window_batch_advance(trace->batch, 1);
    if (window_cancelled(ctx)) return -1;
    transfer_window(s, arena, 0);
    return 1;
}

static int window_chunk(WindowWorker *w, CKASRTrace *trace, const uint8_t *data, size_t bytes,
                        ck_session_token_callback_v8 callback, void *user) {
    WindowSession *s = trace->state;
    if (!s) {
        s = allocate_window(trace);
        if (!s) return CK_SESSION_V8_ERROR_RUNTIME;
        s->cursor = (struct text_cursor){.output = open_memstream(&s->text, &s->length),
            .event = token_event, .context = trace, .cancelled = window_cancelled,
            .checkpoint = window_checkpoint, .progress = &s->progress};
        if (!s->cursor.output) return CK_SESSION_V8_ERROR_RUNTIME;
    }
    uint8_t *joined = NULL;
    if (s->odd) {
        joined = malloc(bytes + 1);
        if (!joined) return CK_SESSION_V8_ERROR_RUNTIME;
        joined[0] = s->pending;
        memcpy(joined + 1, data, bytes);
        data = joined;
        ++bytes;
    }
    s->odd = bytes % 2;
    if (s->odd) s->pending = data[--bytes];
    s->progress.more = trace->more;
    FILE *in = fmemopen((void *)data, bytes, "rb");
    int rc = CK_SESSION_V8_ERROR_RUNTIME;
    if (in) {
        transfer_window(s, w->arena, 0);
        if (!stream(w->arena, w->pieces, "-", trace->language, NULL, in, &s->cursor)
            && trace->count >= 0 && !fflush(s->cursor.output)) {
            if (trace->more) transfer_window(s, w->arena, 1);
            rc = callback(user, 0, s->text ? s->text : "", s->length, 0);
        }
        fclose(in);
    }
    free(joined);
    return rc;
}

static int window_upload(void *ctx, CKASRTrace *trace, const uint8_t *data, size_t bytes,
                         const char *hint, int *used, int full, int encoded,
                         ck_session_token_callback_v8 callback, void *user,
                         CKSessionGenerateResultV8 *result) {
    if (full || *hint) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *used = 0;
    if (trace->more || trace->state) {
        if (encoded != CK_AUDIO_PCM16 || !trace->language || !window_language(trace->language))
            return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
        int rc = window_chunk(ctx, trace, data, bytes, callback, user);
        result->generated_tokens = trace->count;
        result->stop_reason = CK_SESSION_STOP_EOS;
        return rc;
    }
    char *text = NULL;
    size_t length = 0;
    int rc = window_run(ctx, trace, data, bytes, encoded, &text, &length);
    if (!rc) {
        result->generated_tokens = trace->count;
        result->stop_reason = CK_SESSION_STOP_EOS;
        rc = callback(user, 0, text, length, 0);
    }
    free(text);
    return rc;
}

static int window_file(WindowWorker *w, const char *path, const char *lang, int raw) {
    size_t bytes, length = 0;
    uint8_t *data = read_file(path, w->route->max_bytes, &bytes);
    if (!data) return 1;
    CKASRTrace trace = {.language = lang};
    char *text = NULL;
    int rc = window_run(w, &trace, data, bytes, raw ? CK_AUDIO_PCM16 : (bytes < 4 || memcmp(data, "RIFF", 4)),
                        &text, &length);
    if (!rc) {
        json_object *obj = json_object_new_object();
        ck_asr_trace_json(obj, &trace, w->route->frame_ms);
        json_object_object_add(obj, "text", json_object_new_string_len(text, (int)length));
        rc = puts(json_object_to_json_string(obj)) == EOF || fflush(stdout);
        json_object_put(obj);
    }
    free(text);
    free(data);
    return rc != 0;
}

int ck_worker_audio_window(const CKWorkerPlanV8 *plan, const char *root,
                           int port, int argc, char **argv) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof path, "%s/%s", root, plan->archive) >= (int)sizeof path ||
        plan->route.sample_rate != RATE || plan->route.frame_ms != FRAME_MS) return 1;
    size_t bytes;
    uint8_t *archive = read_file(path, 128L << 20, &bytes);
    unsigned char hash[32];
    WindowWorker w = {.route = &plan->route};
    int rc = 1;
    if (!archive || !EVP_Digest(archive, bytes, hash, NULL, EVP_sha256(), NULL) ||
        memcmp(hash, expected_sha256, sizeof hash)) goto done;
    w.arena = aligned_alloc(64, (ARENA_BYTES + 63u) & ~(size_t)63);
    w.pieces = calloc(VOCAB, sizeof *w.pieces);
    if (!w.arena || !w.pieces) goto done;
    memset(w.arena, 0, ARENA_BYTES);
    if (ck_tzf3_bind(archive, bytes, bindings, sizeof bindings / sizeof bindings[0],
                     w.arena, ARENA_BYTES, w.pieces, VOCAB)) goto done;
    if (port) rc = ck_http_asr_route_v8(&w, 0, window_upload, port, w.route);
    else if (argc == 4) rc = window_file(&w, argv[1], argv[3], !strcmp(argv[0], "--pcm"));
    else if (argc == 3) {
        rc = 0;
        while (fgets(path, sizeof path, stdin)) {
            path[strcspn(path, "\r\n")] = 0;
            if (!strcmp(path, "/exit")) break;
            if (!strcmp(path, "/reset")) continue;
            if (window_file(&w, path, argv[2], 0)) { rc = 1; break; }
        }
    }
done:
    free(w.pieces);
    free(w.arena);
    free(archive);
    return rc;
}
