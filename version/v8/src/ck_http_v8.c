/* Optional loopback host. Keep tokenization, chat formatting, sampling and
 * model lifecycle in the existing v8 session. One request runs at a time. */
#include "ck_http_v8.h"
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <json-c/json.h>
#include <microhttpd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define BODY_LIMIT 65536
#define OUTPUT_LIMIT (256 * 1024)
typedef struct {
    size_t size;
    int oversized;
    char body[];
} Upload;
typedef struct {
    char text[OUTPUT_LIMIT + 1];
    size_t size;
    int overflow;
} Output;

static int collect(void *data, int32_t id, const char *text, size_t n, int32_t index) {
    (void)id;
    (void)index;
    Output *out = data;
    if (n > OUTPUT_LIMIT - out->size || (n && !text)) return out->overflow = 1;
    if (n) memcpy(out->text + out->size, text, n);
    out->size += n;
    return 0;
}

static enum MHD_Result reply(struct MHD_Connection *c, unsigned status, const char *body) {
    struct MHD_Response *response = MHD_create_response_from_buffer(
        strlen(body), (void *)body, MHD_RESPMEM_MUST_COPY);
    if (!response) return MHD_NO;
    MHD_add_response_header(response, "Content-Type", "application/json");
    enum MHD_Result result = MHD_queue_response(c, status, response);
    MHD_destroy_response(response);
    return result;
}

static const char *string_field(json_object *obj, const char *key) {
    json_object *value = json_object_object_get(obj, key);
    if (!json_object_is_type(value, json_type_string)) return NULL;
    const char *s = json_object_get_string(value);
    return strlen(s) == (size_t)json_object_get_string_len(value) ? s : NULL;
}

static enum MHD_Result chat(CKSessionV8 *session, struct MHD_Connection *c, json_object *obj) {
    const char *user = NULL, *system = NULL;
    int limit = 64;
    if (!json_object_is_type(obj, json_type_object)) goto invalid;
    json_object_object_foreach(obj, key, value) {
        if (!strcmp(key, "model")) {
            const char *name = string_field(obj, key);
            if (!name || strcmp(name, "local")) goto invalid;
        } else if (!strcmp(key, "max_tokens")) {
            if (!json_object_is_type(value, json_type_int)) goto invalid;
            limit = json_object_get_int(value);
            if (limit < 1 || limit > 1024) goto invalid;
        } else if (!strcmp(key, "stream")) {
            if (!json_object_is_type(value, json_type_boolean) || json_object_get_boolean(value)) goto invalid;
        } else if (!strcmp(key, "temperature")) {
            if ((!json_object_is_type(value, json_type_int) && !json_object_is_type(value, json_type_double))
                    || json_object_get_double(value) != 0) goto invalid;
        } else if (!strcmp(key, "messages")) {
            if (!json_object_is_type(value, json_type_array)) goto invalid;
            size_t count = json_object_array_length(value);
            if (count != 1 && count != 2) goto invalid;
            for (size_t i = 0; i < count; i++) {
                json_object *m = json_object_array_get_idx(value, i);
                if (!json_object_is_type(m, json_type_object) || json_object_object_length(m) != 2) goto invalid;
                const char *role = string_field(m, "role"), *text = string_field(m, "content");
                if (!role || !text || !*text) goto invalid;
                if (i + 1 == count && !strcmp(role, "user")) user = text;
                else if (i == 0 && !strcmp(role, "system")) system = text;
                else goto invalid;
            }
        } else goto invalid;
    }
    if (!user) goto invalid;
    CKSessionGenerateRequestV8 request = {
        .struct_size = sizeof(request), .abi_version = CK_SESSION_ABI_V8_VERSION,
        .user_text = user, .system_text = system, .max_tokens = limit,
        .flags = CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION
    };
    CKSessionGenerateResultV8 result = {
        .struct_size = sizeof(result), .abi_version = CK_SESSION_ABI_V8_VERSION
    };
    Output *out = calloc(1, sizeof(*out));
    if (!out) return MHD_NO;
    int rc = ck_session_v8_generate(session, &request, collect, out, &result);
    if (rc || out->overflow || (result.stop_reason != CK_SESSION_STOP_EOS &&
                                result.stop_reason != CK_SESSION_STOP_TOKEN_LIMIT)) {
        free(out);
        if (rc == CK_SESSION_V8_ERROR_INVALID_ARGUMENT) goto invalid;
        return reply(c, 500, "{\"error\":\"generation failed\"}");
    }
    json_object *response = json_tokener_parse(
        "{\"object\":\"chat.completion\",\"model\":\"local\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"}}],\"usage\":{}}");
    json_object *choice = json_object_array_get_idx(json_object_object_get(response, "choices"), 0);
    json_object_object_add(json_object_object_get(choice, "message"), "content",
                           json_object_new_string_len(out->text, (int)out->size));
    free(out);
    json_object_object_add(choice, "finish_reason", json_object_new_string(
        result.stop_reason == CK_SESSION_STOP_EOS ? "stop" : "length"));
    json_object *usage = json_object_object_get(response, "usage");
    json_object_object_add(usage, "prompt_tokens", json_object_new_int(result.prompt_tokens));
    json_object_object_add(usage, "completion_tokens", json_object_new_int(result.generated_tokens));
    json_object_object_add(usage, "total_tokens", json_object_new_int(result.prompt_tokens + result.generated_tokens));
    enum MHD_Result ok = reply(c, 200, json_object_to_json_string(response));
    json_object_put(response);
    return ok;
invalid:
    return reply(c, 400, "{\"error\":\"invalid or unsupported chat request\"}");
}

static void done(void *cls, struct MHD_Connection *c, void **state,
                 enum MHD_RequestTerminationCode why) {
    (void)cls; (void)c; (void)why;
    free(*state);
    *state = NULL;
}

typedef struct {
    CKSessionV8 *session;
    ck_read_image_v8 read_image;
    void *provider;
    ck_transcribe_v8 transcribe;
    ck_synthesize_v8 synthesize;
    ck_score_v8 score;
} Host;

static enum MHD_Result transcribe(Host *host, struct MHD_Connection *c, const Upload *u) {
    Output *out = calloc(1, sizeof(*out));
    if (!out) return MHD_NO;
    CKSessionGenerateResultV8 result = {
        .struct_size = sizeof(result), .abi_version = CK_SESSION_ABI_V8_VERSION
    };
    int rc = host->transcribe(host->provider, (const uint8_t *)u->body, u->size, collect, out, &result);
    if (rc || out->overflow || (result.stop_reason != CK_SESSION_STOP_EOS &&
                                result.stop_reason != CK_SESSION_STOP_TOKEN_LIMIT)) {
        free(out);
        if (rc == CK_SESSION_V8_ERROR_INVALID_ARGUMENT)
            return reply(c, 400, "{\"error\":\"expected up to 28 seconds of mono 16 kHz PCM16 WAV\"}");
        return reply(c, 500, "{\"error\":\"transcription failed\"}");
    }
    json_object *response = json_object_new_object();
    json_object_object_add(response, "text", json_object_new_string_len(out->text, (int)out->size));
    json_object_object_add(response, "generated_tokens", json_object_new_int(result.generated_tokens));
    json_object_object_add(response, "finish_reason", json_object_new_string(
        result.stop_reason == CK_SESSION_STOP_EOS ? "stop" : "length"));
    free(out);
    enum MHD_Result ok = reply(c, 200, json_object_to_json_string(response));
    json_object_put(response);
    return ok;
}

static enum MHD_Result speech(Host *host, struct MHD_Connection *c, json_object *obj) {
    if (!json_object_is_type(obj, json_type_object) || json_object_object_length(obj) != 1)
        return reply(c, 400, "{\"error\":\"expected input only\"}");
    const char *input = string_field(obj, "input");
    if (!input || !*input || strlen(input) > 1024)
        return reply(c, 400, "{\"error\":\"invalid input\"}");
    char dir[] = "/tmp/cke-speech-XXXXXX";
    if (!mkdtemp(dir)) return MHD_NO;
    char path[sizeof(dir) + 16];
    snprintf(path, sizeof(path), "%s/output.wav", dir);
    int rc = host->synthesize(host->provider, input, path);
    int fd = rc ? -1 : open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    unlink(path);
    rmdir(dir);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size <= 44) {
        if (fd >= 0) close(fd);
        return reply(c, rc == 2 ? 400 : 500, "{\"error\":\"speech synthesis failed\"}");
    }
    struct MHD_Response *response = MHD_create_response_from_fd64(info.st_size, fd);
    if (!response) {
        close(fd);
        return MHD_NO;
    }
    MHD_add_response_header(response, "Content-Type", "audio/wav");
    enum MHD_Result ok = MHD_queue_response(c, 200, response);
    MHD_destroy_response(response);
    return ok;
}

static enum MHD_Result serve(void *cls, struct MHD_Connection *c, const char *path,
                             const char *method, const char *version, const char *data,
                             size_t *n, void **state) {
    (void)version;
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/models"))
        return reply(c, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}");
    Host *host = cls;
    size_t limit = host->read_image ? 8u * 1024 * 1024 : host->transcribe ? 1024 * 1024 : BODY_LIMIT;
    int audio_path = !strcmp(path, "/audio/transcriptions") || !strcmp(path, "/v1/audio/transcriptions");
    const char *route = host->read_image ? "/v1/images/read" : host->score ? "/v1/decisions" : host->synthesize ? "/v1/audio/speech" : "/v1/chat/completions";
    if (strcmp(method, "POST") || (host->transcribe ? !audio_path : strcmp(path, route)))
        return reply(c, 404, "{\"error\":\"unsupported endpoint\"}");
    if (!*state) {
        if (host->read_image || host->score || host->synthesize || host->transcribe) {
            const char *type = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Content-Type");
            const char *expected = host->read_image ? "image/x-portable-pixmap" : host->transcribe ? "audio/wav" : "application/json";
            if (!type || strcmp(type, expected))
                return reply(c, 415, "{\"error\":\"unsupported request media type\"}");
            if (MHD_get_connection_values(c, MHD_GET_ARGUMENT_KIND, NULL, NULL))
                return reply(c, 400, "{\"error\":\"unsupported request options\"}");
        }
        *state = calloc(1, sizeof(Upload) + limit + 1);
        return *state ? MHD_YES : MHD_NO;
    }
    Upload *u = *state;
    if (*n) {
        if (*n > limit - u->size) u->oversized = 1;
        else {
            memcpy(u->body + u->size, data, *n);
            u->size += *n;
        }
        *n = 0;
        return MHD_YES;
    }
    if (u->oversized) return reply(c, 413, "{\"error\":\"request too large\"}");
    if (host->read_image) {
        char *json = NULL;
        int status = host->read_image(host->provider, (const uint8_t *)u->body, u->size, &json);
        enum MHD_Result result;
        if (status == 200 && json) result = reply(c, 200, json);
        else if (status == 400) result = reply(c, 400, "{\"error\":\"invalid PPM\"}");
        else result = reply(c, 500, "{\"error\":\"image reader failed\"}");
        free(json);
        return result;
    }
    if (host->transcribe) return transcribe(host, c, u);
    struct json_tokener *tok = json_tokener_new();
    if (!tok) return MHD_NO;
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    json_object *obj = json_tokener_parse_ex(tok, u->body, (int)u->size);
    int valid = json_tokener_get_error(tok) == json_tokener_success &&
                json_tokener_get_parse_end(tok) == u->size;
    json_tokener_free(tok);
    if (host->score) {
        json_object *response = NULL;
        int status = valid ? host->score(host->provider, obj, &response) : 400;
        enum MHD_Result result = reply(c, status, response ? json_object_to_json_string(response)
                                                          : "{\"error\":\"decision request failed\"}");
        json_object_put(response);
        json_object_put(obj);
        return result;
    }
    enum MHD_Result result = host->synthesize ? speech(host, c, valid ? obj : NULL)
                                              : chat(host->session, c, valid ? obj : NULL);
    json_object_put(obj);
    return result;
}

static volatile sig_atomic_t stopping;
static void stop_server(int sig) { (void)sig; stopping = 1; }

static int run_server(Host *host, int port) {
    struct sockaddr_in local = {
        .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = htons(port)
    };
    signal(SIGTERM, stop_server);
    signal(SIGINT, stop_server);
    struct MHD_Daemon *daemon = MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD, port,
        NULL, NULL, serve, host, MHD_OPTION_SOCK_ADDR, &local,
        MHD_OPTION_CONNECTION_LIMIT, 8u, MHD_OPTION_CONNECTION_TIMEOUT, 120u,
        MHD_OPTION_NOTIFY_COMPLETED, done, NULL, MHD_OPTION_END);
    if (daemon) {
        fprintf(stderr, "CKE native %s server http://127.0.0.1:%d\n", host->read_image ? "image" : host->score ? "decision" : host->transcribe ? "ASR" : host->synthesize ? "TTS" : "text", port);
        while (!stopping) sleep(1);
        MHD_stop_daemon(daemon);
    } else fprintf(stderr, "Cannot bind loopback server\n");
    return daemon ? 0 : 1;
}

int ck_http_v8(const CKSessionConfigV8 *config, int port) {
    CKSessionV8 *session = NULL;
    if (ck_session_v8_open(config, &session)) {
        fprintf(stderr, "Cannot open generated v8 session\n");
        return 1;
    }
    Host host = { .session = session };
    int rc = run_server(&host, port);
    ck_session_v8_close(session);
    return rc;
}

int ck_http_asr_v8(void *pair, ck_transcribe_v8 callback, int port) {
    Host host = { .provider = pair, .transcribe = callback };
    return run_server(&host, port);
}

int ck_http_tts_v8(void *package, ck_synthesize_v8 callback, int port) {
    Host host = { .provider = package, .synthesize = callback };
    return run_server(&host, port);
}

int ck_http_decision_v8(void *package, ck_score_v8 score, int port) {
    Host host = { .provider = package, .score = score };
    return run_server(&host, port);
}

int ck_http_reader_v8(void *reader, ck_read_image_v8 callback, int port) {
    Host host = { .provider = reader, .read_image = callback };
    return run_server(&host, port);
}
