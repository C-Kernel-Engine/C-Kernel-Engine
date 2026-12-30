/* Bound window adapter. The compiler supplies the entry, immutable archive
 * digest, language inventory, carried state slots and frame geometry. */
#include "ck_http_v8.h"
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

static int window_run(WindowWorker *w, CKASRTrace *trace, const uint8_t *data,
                      size_t bytes, int encoded, char **text, size_t *length) {
    const CKWorkerRouteV8 *r = w->route;
    uint8_t *owned = NULL;
    int status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!trace->language || !bytes || bytes > r->max_bytes) return status;
    if (encoded == CK_AUDIO_PCM16) {
        if (bytes % 2 || bytes / 2 > r->max_frames) return status;
    } else {
        if (ck_prepare_audio(r, audio_resample_windowed_sinc_f32, data, &bytes, 0, encoded, &owned))
            return status;
        if (owned) data = owned;
        CKAudioWavInfo info;
        if (ck_wave_parse(data, bytes, &info, 0) || info.channels != 1 ||
            info.sample_rate != RATE || info.frames <= 0 || (unsigned)info.frames > r->max_frames)
            goto done;
        data += info.data_offset;
        bytes = (size_t)info.frames * 2;
    }
    size_t i = 0;
    while (i < sizeof languages / sizeof languages[0] && strcmp(trace->language, languages[i].code)) ++i;
    if (i == sizeof languages / sizeof languages[0]) goto done;
    status = CK_SESSION_V8_ERROR_RUNTIME;
    FILE *in = fmemopen((void *)data, bytes, "rb");
    if (!in) goto done;
    FILE *out = open_memstream(text, length);
    if (out) {
        struct text_cursor cursor = {.output = out, .event = token_event, .context = trace,
                                     .cancelled = window_cancelled};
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

static int window_upload(void *ctx, CKASRTrace *trace, const uint8_t *data, size_t bytes,
                         const char *hint, int *used, int full, int encoded,
                         ck_session_token_callback_v8 callback, void *user,
                         CKSessionGenerateResultV8 *result) {
    if (full || *hint) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *used = 0;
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
