/* Optional loopback text host. Keep tokenization, chat formatting, sampling and
 * model lifecycle in the existing v8 session. One request runs at a time. */
#include "ck_session_v8.h"
#include <arpa/inet.h>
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
    char body[BODY_LIMIT + 1];
    size_t size;
    int oversized;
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

static enum MHD_Result serve(void *cls, struct MHD_Connection *c, const char *path,
                             const char *method, const char *version, const char *data,
                             size_t *n, void **state) {
    (void)version;
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/models"))
        return reply(c, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}");
    if (strcmp(method, "POST") || strcmp(path, "/v1/chat/completions"))
        return reply(c, 404, "{\"error\":\"unsupported endpoint\"}");
    if (!*state) {
        *state = calloc(1, sizeof(Upload));
        return *state ? MHD_YES : MHD_NO;
    }
    Upload *u = *state;
    if (*n) {
        if (*n > BODY_LIMIT - u->size) u->oversized = 1;
        else {
            memcpy(u->body + u->size, data, *n);
            u->size += *n;
        }
        *n = 0;
        return MHD_YES;
    }
    if (u->oversized) return reply(c, 413, "{\"error\":\"request too large\"}");
    struct json_tokener *tok = json_tokener_new();
    if (!tok) return MHD_NO;
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    json_object *obj = json_tokener_parse_ex(tok, u->body, (int)u->size);
    int valid = json_tokener_get_error(tok) == json_tokener_success &&
                json_tokener_get_parse_end(tok) == u->size;
    json_tokener_free(tok);
    enum MHD_Result result = chat(cls, c, valid ? obj : NULL);
    json_object_put(obj);
    return result;
}

static volatile sig_atomic_t stopping;
static void stop_server(int sig) { (void)sig; stopping = 1; }

int ck_http_v8(const CKSessionConfigV8 *config, int port) {
    CKSessionV8 *session = NULL;
    if (ck_session_v8_open(config, &session)) {
        fprintf(stderr, "Cannot open generated v8 session\n");
        return 1;
    }
    struct sockaddr_in local = {
        .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = htons(port)
    };
    signal(SIGTERM, stop_server);
    signal(SIGINT, stop_server);
    struct MHD_Daemon *daemon = MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD, port,
        NULL, NULL, serve, session, MHD_OPTION_SOCK_ADDR, &local,
        MHD_OPTION_CONNECTION_LIMIT, 8u, MHD_OPTION_CONNECTION_TIMEOUT, 120u,
        MHD_OPTION_NOTIFY_COMPLETED, done, NULL, MHD_OPTION_END);
    if (daemon) {
        fprintf(stderr, "CKE native text server http://127.0.0.1:%d\n", port);
        while (!stopping) sleep(1);
        MHD_stop_daemon(daemon);
    } else fprintf(stderr, "Cannot bind loopback server\n");
    ck_session_v8_close(session);
    return daemon ? 0 : 1;
}
