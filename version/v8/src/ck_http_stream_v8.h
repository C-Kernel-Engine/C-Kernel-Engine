/* One producer per native package. The MHD response owns the lease until
 * delivery finishes or the client disconnects. Cancellation never owns it. */
static int begin_speech(Host *h, struct SpeechStream *stream) {
    pthread_mutex_lock(&h->speech_lock);
    int ok = !h->speaking;
    if (ok) {
        h->speaking = 1;
        h->stream = stream;
    }
    pthread_mutex_unlock(&h->speech_lock);
    return ok;
}

static void finish_speech(Host *h) {
    pthread_mutex_lock(&h->speech_lock);
    h->stream = NULL;
    h->speaking = 0;
    pthread_mutex_unlock(&h->speech_lock);
}

#ifdef CK_NATIVE_AUTH
#include <openssl/evp.h>
#include <openssl/rand.h>

typedef struct SpeechStream {
    Host *host;
    Principal owner;
    atomic_int cancel;
    char id[65], digest[65];
    char *text, *record;
    size_t cursor, sent, length;
    int source_end;
    uint64_t seed, samples, position;
    int started, done, index;
} SpeechStream;

static void free_speech(void *ptr) {
    SpeechStream *s = ptr;
    finish_speech(s->host);
    free(s->text);
    free(s->record);
    free(s);
}

static enum MHD_Result cancel_speech(Host *h, struct MHD_Connection *c,
                                     const char *tail, Principal owner) {
    char response[128];
    pthread_mutex_lock(&h->speech_lock);
    SpeechStream *s = h->stream;
    const char *slash = strchr(tail, '/');
    int ok = s && slash && !strcmp(slash, "/cancel") && same_principal(s->owner, owner)
        && (size_t)(slash-tail) == strlen(s->id) && !strncmp(tail, s->id, slash-tail);
    if (ok) {
        atomic_store(&s->cancel, 1);
        snprintf(response, sizeof response, "{\"id\":\"%s\",\"status\":\"cancelling\"}", s->id);
    }
    pthread_mutex_unlock(&h->speech_lock);
    return ok ? reply(c, 200, response) : reply(c, 404, "{\"error\":\"inactive request\"}");
}

static void speech_hex(const unsigned char *bytes, size_t n, char *out) {
    for (size_t i = 0; i < n; ++i) snprintf(out + i*2, 3, "%02x", bytes[i]);
}

static uint32_t speech_le32(const unsigned char *p) {
    return p[0] | p[1]<<8 | p[2]<<16 | (uint32_t)p[3]<<24;
}

static int speech_chunk(SpeechStream *s, json_object *event, size_t start, size_t end) {
    char text[1025], hash[65];
    unsigned char digest[32];
    memcpy(text, s->text+start, end-start);
    text[end-start] = 0;
    size_t n = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int fd = render_wav(s->host, text, s->seed+s->index, &s->cancel, &n);
    if (fd < 0) return 0;
    unsigned char *raw = n <= 8*1024*1024 ? malloc(n) : NULL;
    size_t used = 0;
    while (raw && used < n) {
        ssize_t nr = read(fd, raw+used, n-used);
        if (nr < 0 && errno == EINTR) continue;
        if (nr <= 0) break;
        used += nr;
    }
    close(fd);
    if (!raw || used != n || n <= 44 || n%2 || memcmp(raw, "RIFF", 4) ||
        speech_le32(raw+4) != n-8 || memcmp(raw+8, "WAVEfmt ", 8) ||
        speech_le32(raw+16) != 16 || speech_le32(raw+20) != 65537 ||
        speech_le32(raw+24) != s->host->rate || speech_le32(raw+28) != 2*s->host->rate ||
        speech_le32(raw+32) != 1048578 || memcmp(raw+36, "data", 4) ||
        speech_le32(raw+40) != n-44 || !SHA256(raw, n, digest)) {
        free(raw);
        return 0;
    }
    speech_hex(digest, 32, hash);
    unsigned char *encoded = malloc(4*((n+2)/3)+1);
    if (!encoded) { free(raw); return 0; }
    EVP_EncodeBlock(encoded, raw, (int)n);
    free(raw);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    json_object_object_add(event, "wav_base64", json_object_new_string((char *)encoded));
    free(encoded);
    json_object_object_add(event, "wav_sha256", json_object_new_string(hash));
    json_object_object_add(event, "index", json_object_new_int(s->index++));
    json_object_object_add(event, "source_text", json_object_new_string(text));
    /* Include skipped separators in the caption interval, but keep them out of synthesis. */
    json_object_object_add(event, "source_start", json_object_new_int(s->source_end));
    s->source_end = ck_utf8_count_chars(s->text, end);
    json_object_object_add(event, "source_end", json_object_new_int(s->source_end));
    json_object_object_add(event, "sample_rate_hz", json_object_new_int(s->host->rate));
    json_object_object_add(event, "samples", json_object_new_int((n-44)/2));
    json_object_object_add(event, "audio_start_sample", json_object_new_uint64(s->samples));
    s->samples += (n-44)/2;
    json_object_object_add(event, "audio_end_sample", json_object_new_uint64(s->samples));
    json_object_object_add(event, "synthesis_seconds", json_object_new_double(
        (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)*1e-9));
    return 1;
}

/* Split only at whitespace or sentence boundaries. Never split UTF-8. */
static size_t speech_end(const char *text, size_t start, size_t limit) {
    size_t boundary = start;
    for (size_t i = start; i <= start+limit; ++i) {
        if (!text[i]) return i;
        if (strchr(" \t\r\n", text[i])) {
            if (text[i] == '\n' || (i > start && strchr(".!?", text[i-1]))) return i;
            boundary = i;
        }
    }
    return boundary;
}

static ssize_t next_speech(void *ptr, uint64_t pos, char *buf, size_t max) {
    SpeechStream *s = ptr;
    if (pos != s->position) return MHD_CONTENT_READER_END_WITH_ERROR;
    if (s->sent == s->length) {
        if (s->done) return MHD_CONTENT_READER_END_OF_STREAM;
        free(s->record);
        s->record = NULL;
        json_object *event = json_object_new_object();
        const char *type;
        s->cursor += strspn(s->text+s->cursor, " \t\r\n");
        if (!s->started) {
            type = "started";
            s->started = 1;
            json_object_object_add(event, "queue_seconds", json_object_new_double(0));
        } else if (atomic_load(&s->cancel)) {
            type = "cancelled";
            s->done = 1;
        } else if (!s->text[s->cursor]) {
            type = "complete";
            s->done = 1;
            json_object_object_add(event, "total_chunks", json_object_new_int(s->index));
            json_object_object_add(event, "samples", json_object_new_uint64(s->samples));
            json_object_object_add(event, "bundle_identity_sha256", json_object_new_string(s->host->speech_identity));
        } else {
            size_t end = speech_end(s->text, s->cursor, s->host->route->max_text_bytes);
            type = "chunk";
            if (!speech_chunk(s, event, s->cursor, end)) {
                type = atomic_load(&s->cancel) ? "cancelled" : "error";
                s->done = 1;
            }
            s->cursor = end;
        }
        json_object_object_add(event, "service_instance_id", json_object_new_string(s->host->instance));
        json_object_object_add(event, "type", json_object_new_string(type));
        json_object_object_add(event, "id", json_object_new_string(s->id));
        json_object_object_add(event, "source_sha256", json_object_new_string(s->digest));
        int n = asprintf(&s->record, "%s\n", json_object_to_json_string_ext(event, JSON_C_TO_STRING_PLAIN));
        json_object_put(event);
        if (n < 0) { s->record = NULL; return MHD_CONTENT_READER_END_WITH_ERROR; }
        s->length = n;
        s->sent = 0;
    }
    size_t n = s->length - s->sent;
    if (n > max) n = max;
    memcpy(buf, s->record+s->sent, n);
    s->sent += n;
    s->position += n;
    return n;
}
#endif

static enum MHD_Result stream_speech(Host *h, struct MHD_Connection *c,
                                     json_object *obj, Principal owner) {
#ifdef CK_NATIVE_AUTH
    if (!h->speech_identity) return reply(c, 503, "{\"error\":\"missing bundle identity\"}");
    if (!json_object_is_type(obj, json_type_object)) goto invalid;
    uint64_t seed = 7;
    json_object_object_foreach(obj, key, value) {
        if (!strcmp(key, "text")) continue;
        if (!strcmp(key, "seed") && json_object_is_type(value, json_type_int) &&
            json_object_get_int64(value) >= 0 && json_object_get_uint64(value) <= UINT64_MAX-512) {
            seed = json_object_get_uint64(value);
            continue;
        }
        if (!strcmp(key, "technical_mode") && string_field(obj, key) &&
            !strcmp(string_field(obj, key), "natural")) continue;
        goto invalid;
    }
    const char *text = string_field(obj, "text");
    const char *id = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "X-CKE-Request-ID");
    if (!text || strlen(text) > h->route->stream_bytes || (id && (!*id || strlen(id) > 64 ||
        id[strspn(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")]))) goto invalid;
    unsigned chunks = 0;
    for (size_t i = 0; text[i];) {
        i += strspn(text+i, " \t\r\n");
        if (!text[i]) break;
        size_t end = speech_end(text, i, h->route->max_text_bytes);
        if (end == i || ++chunks > 512) goto invalid;
        i = end;
    }
    if (!chunks) goto invalid;
    unsigned char digest[32], nonce[16];
    if (!SHA256((const unsigned char *)text, strlen(text), digest) ||
        (!id && RAND_bytes(nonce, sizeof nonce) != 1)) return MHD_NO;
    SpeechStream *s = calloc(1, sizeof *s);
    if (!s || !(s->text = strdup(text))) { free(s); return MHD_NO; }
    if (id) strcpy(s->id, id);
    else speech_hex(nonce, sizeof nonce, s->id);
    speech_hex(digest, sizeof digest, s->digest);
    s->seed = seed;
    s->host = h;
    s->owner = owner;
    atomic_init(&s->cancel, 0);
    if (!begin_speech(h, s)) {
        free(s->text);
        free(s);
        return reply(c, 429, "{\"error\":\"speech busy\"}");
    }
    struct MHD_Response *r = MHD_create_response_from_callback(MHD_SIZE_UNKNOWN, 16384,
                                                               next_speech, s, free_speech);
    if (!r) { free_speech(s); return MHD_NO; }
    MHD_add_response_header(r, "X-CKE-Request-ID", s->id);
    MHD_add_response_header(r, "Content-Type", "application/x-ndjson");
    MHD_add_response_header(r, "Cache-Control", "no-store");
    enum MHD_Result ok = MHD_queue_response(c, 200, r);
    MHD_destroy_response(r);
    return ok;
invalid:
    return reply(c, 400, "{\"error\":\"expected natural speech with bounded text, seed and request ID\"}");
#else
    (void)h; (void)obj; (void)owner;
    return reply(c, 501, "{\"error\":\"streaming requires libcrypto\"}");
#endif
}
