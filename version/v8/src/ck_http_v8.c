/* Optional loopback host. Keep tokenization, chat formatting, sampling and
 * model lifecycle in the existing v8 session. Each lane admits one active request. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <poll.h>
#include <limits.h>
#include "ck_http_v8.h"
#include "tokenizer/utf8.h"
#include "ck_http_batch_v8.h"
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <json-c/json.h>
#include <microhttpd.h>
#include <signal.h>
#include <errno.h>
#include <time.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include "ck_http_auth_v8.h"

#define BODY_LIMIT 65536
#define OUTPUT_LIMIT (256 * 1024)
typedef struct {
    size_t size;
    Principal principal;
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

static enum MHD_Result reply_id(struct MHD_Connection *c, unsigned status, const char *body,
                                const char *id) {
    struct MHD_Response *response = MHD_create_response_from_buffer(
        strlen(body), (void *)body, MHD_RESPMEM_MUST_COPY);
    if (!response) return MHD_NO;
    MHD_add_response_header(response, "Content-Type", "application/json");
    MHD_add_response_header(response, "Cache-Control", "no-store");
    if (id) MHD_add_response_header(response, "X-CKE-Request-ID", id);
    if (status == 401) MHD_add_response_header(response, "WWW-Authenticate", "Bearer");
    enum MHD_Result result = MHD_queue_response(c, status, response);
    MHD_destroy_response(response);
    return result;
}

static enum MHD_Result reply(struct MHD_Connection *c, unsigned status, const char *body) {
    return reply_id(c, status, body, NULL);
}

/* Same opaque ID shape as the Python host. Never recycle PIDs as keys
 * across restarts. These identifiers still require trusted loopback. */
static int new_id(char *out, const char *prefix) {
    unsigned char bytes[12];
    if (getentropy(bytes, sizeof bytes)) return -1;
    memcpy(out, prefix, 5);
    for (size_t i = 0; i < sizeof bytes; ++i)
        snprintf(out + 5 + 2*i, 3, "%02x", bytes[i]);
    return 0;
}

#include "ck_http_tools_v8.h"

static int has_owner(const PrefixOwner *key) {
    return key->user[0] || key->conversation[0] || key->cache[0] || key->safety[0];
}

static int set_label(char *dest, size_t capacity, const char *value) {
    if (!value || !*value || strlen(value) >= capacity) return 0;
    strcpy(dest, value);
    return 1;
}

static void owner_fields(json_object *body, const PrefixOwner *key) {
    if (key->conversation[0]) {
        json_object *ref = json_object_new_object();
        json_object_object_add(ref, "id", json_object_new_string(key->conversation));
        json_object_object_add(body, "conversation", ref);
    }
    if (key->user[0]) json_object_object_add(body, "user", json_object_new_string(key->user));
    if (key->cache[0]) json_object_object_add(body, "prompt_cache_key", json_object_new_string(key->cache));
    if (key->safety[0]) json_object_object_add(body, "safety_identifier", json_object_new_string(key->safety));
}

static void forget(History *history) {
    free(history->ids);
    *history = (History){0};
}

/* Limit generation waiters to four of eight HTTP connections.
 * Control requests bypass admission. A waiter owns only its connection and parsed body, never a lane. */
#define WAIT_LIMIT 4
static volatile sig_atomic_t stopping;
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    struct MHD_Connection *waiting[WAIT_LIMIT];
    unsigned count, capacity;
} Admission;

typedef struct TextHost {
    Admission *admission;
    CKSessionV8 *session;
    struct TextHost *store_host;
    CKHTTPBatch *batch;
    History history[3], checkpoint;
    void *snapshot;
    size_t snapshot_bytes;
    int slots, resident;
    int raw, busy, cancelled;
    pthread_mutex_t lock;
    unsigned long long sequence;
    Principal principal, stored_by[16], created_by[16];
    char active[64];
    char *stored[16];
    json_object *turns[16];
    char keys[16][64];
    json_object *conversations[16];
    unsigned long long created;
    unsigned next;
} TextHost;

/* The HTTP connection owns a stream until MHD releases the response.
 * The producer never touches the connection. A bounded socket pair carries
 * events and backpressure, and closing the reader interrupts a blocked send. */
typedef struct {
    TextHost *host;
    int client_fd;
    int fd[2], started, event, chat, include_usage, defer;
    pthread_t thread;
    char id[64];
    size_t sent;
    void *job;
} Stream;

static int stream_write(Stream *s, const char *data) {
    size_t n = strlen(data);
    while (n) {
        ssize_t written = send(s->fd[1], data, n, MSG_NOSIGNAL);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return -1;
        data += written;
        n -= (size_t)written;
    }
    return 0;
}

static int event(Stream *s, const char *name, json_object *data) {
    int rc = 0;
    if (!s->chat) {
        json_object_object_add(data, "type", json_object_new_string(name));
        json_object_object_add(data, "sequence_number", json_object_new_int(s->event++));
        rc = stream_write(s, "event: ") || stream_write(s, name) || stream_write(s, "\n");
    }
    rc = rc || stream_write(s, "data: ") ||
         stream_write(s, json_object_to_json_string_ext(data, JSON_C_TO_STRING_PLAIN)) ||
         stream_write(s, "\n\n");
    json_object_put(data);
    return rc;
}

static int response_event(Stream *s, const char *type, json_object *body) {
    json_object *data = json_object_new_object();
    json_object_object_add(data, "response", json_object_get(body));
    return event(s, type, data);
}

static int chunk(Stream *s, const char *bytes, int n, const char *finish) {
    json_object *data = json_tokener_parse(
        "{\"object\":\"chat.completion.chunk\",\"model\":\"local\","
        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}]}");
    json_object_object_add(data, "id", json_object_new_string(s->id));
    json_object_object_add(data, "created", json_object_new_int64(time(NULL)));
    json_object *choice = json_object_array_get_idx(json_object_object_get(data, "choices"), 0);
    json_object *delta = json_object_object_get(choice, "delta");
    if (finish) json_object_object_add(choice, "finish_reason", json_object_new_string(finish));
    else if (bytes) json_object_object_add(delta, "content", json_object_new_string_len(bytes, n));
    else json_object_object_add(delta, "role", json_object_new_string("assistant"));
    return event(s, NULL, data);
}

static json_object *indexed(Stream *s) {
    json_object *data = json_object_new_object();
    json_object_object_add(data, "item_id", json_object_new_string(s->id + 5));
    json_object_object_add(data, "content_index", json_object_new_int(0));
    json_object_object_add(data, "output_index", json_object_new_int(0));
    return data;
}

static int begin_events(Stream *s) {
    if (s->chat) return chunk(s, NULL, 0, NULL);
    json_object *body = json_tokener_parse(
        "{\"object\":\"response\",\"model\":\"local\",\"status\":\"in_progress\",\"output\":[]}");
    json_object_object_add(body, "id", json_object_new_string(s->id));
    json_object_object_add(body, "created_at", json_object_new_int64(time(NULL)));
    int failed = response_event(s, "response.created", body) ||
                 response_event(s, "response.in_progress", body);
    json_object_put(body);
    if (failed || s->defer) return failed;
    json_object *data = json_tokener_parse(
        "{\"output_index\":0,\"item\":{\"type\":\"message\",\"role\":\"assistant\","
        "\"status\":\"in_progress\",\"content\":[]}}");
    json_object_object_add(json_object_object_get(data, "item"), "id", json_object_new_string(s->id + 5));
    if (event(s, "response.output_item.added", data)) return 1;
    data = indexed(s);
    json_object_object_add(data, "part", json_tokener_parse(
        "{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}"));
    return event(s, "response.content_part.added", data);
}

static int send_delta(Stream *s, const Output *out) {
    const unsigned char *bytes = (const unsigned char *)out->text;
    size_t end = s->sent;
    /* A token can end in the middle of a UTF-8 code point. */
    while (end < out->size) {
        unsigned char lead = bytes[end];
        size_t width = lead < 128 ? 1 : lead < 194 ? 0 : lead < 224 ? 2 :
                       lead < 240 ? 3 : lead <= 244 ? 4 : 0;
        if (!width) return 1;
        if (out->size - end < width) break;
        for (size_t i = 1; i < width; ++i)
            if ((bytes[end+i] & 192) != 128) return 1;
        if ((lead == 224 && bytes[end+1] < 160) || (lead == 237 && bytes[end+1] >= 160) ||
            (lead == 240 && bytes[end+1] < 144) || (lead == 244 && bytes[end+1] >= 144)) return 1;
        end += width;
    }
    if (end == s->sent) return 0;
    const char *delta = out->text + s->sent;
    int count = (int)(end - s->sent);
    s->sent = end;
    if (s->chat) return chunk(s, delta, count, NULL);
    json_object *data = indexed(s);
    json_object_object_add(data, "delta", json_object_new_string_len(delta, count));
    return event(s, "response.output_text.delta", data);
}

static json_object *chat_usage(json_object *usage) {
    json_object *counts = json_object_new_object();
    json_object_object_add(counts, "prompt_tokens", json_object_get(json_object_object_get(usage, "input_tokens")));
    json_object_object_add(counts, "completion_tokens", json_object_get(json_object_object_get(usage, "output_tokens")));
    json_object_object_add(counts, "total_tokens", json_object_get(json_object_object_get(usage, "total_tokens")));
    json_object_object_add(counts, "prompt_tokens_details",
                           json_object_get(json_object_object_get(usage, "input_tokens_details")));
    return counts;
}

static void finish_events(Stream *s, json_object *body, json_object *message,
                          json_object *content, const char *status) {
    if (s->chat) {
        chunk(s, NULL, 0, !content ? "tool_calls" : !strcmp(status, "completed") ? "stop" : "length");
        if (s->include_usage) {
            json_object *tail = json_tokener_parse(
                "{\"object\":\"chat.completion.chunk\",\"model\":\"local\",\"choices\":[]}");
            json_object_object_add(tail, "id", json_object_new_string(s->id));
            json_object_object_add(tail, "created", json_object_new_int64(time(NULL)));
            json_object_object_add(tail, "usage", chat_usage(json_object_object_get(body, "usage")));
            event(s, NULL, tail);
        }
        stream_write(s, "data: [DONE]\n\n");
        return;
    }
    json_object *data = indexed(s);
    json_object_object_add(data, "text", json_object_get(json_object_object_get(content, "text")));
    event(s, "response.output_text.done", data);
    data = indexed(s);
    json_object_object_add(data, "part", json_object_get(content));
    event(s, "response.content_part.done", data);
    data = json_object_new_object();
    json_object_object_add(data, "output_index", json_object_new_int(0));
    json_object_object_add(data, "item", json_object_get(message));
    event(s, "response.output_item.done", data);
    response_event(s, !strcmp(status, "completed") ? "response.completed" : "response.incomplete", body);
}

/* Withhold model text until the whole call is validated. One argument delta
 * keeps clients from acting on partial, cancelled or truncated JSON. */
static void tool_events(Stream *s, json_object *body, json_object *item, json_object *calls) {
    if (s->chat) {
        json_object *data =
            json_tokener_parse("{\"object\":\"chat.completion.chunk\",\"model\":\"local\","
                               "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}]}");
        json_object_object_add(data, "id", json_object_new_string(s->id));
        json_object_object_add(data, "created", json_object_new_int64(time(NULL)));
        json_object *choice = json_object_array_get_idx(json_object_object_get(data, "choices"), 0);
        for (size_t i = 0; i < json_object_array_length(calls); i++)
            json_object_object_add(json_object_array_get_idx(calls, i), "index",
                                   json_object_new_int((int)i));
        json_object_object_add(json_object_object_get(choice, "delta"), "tool_calls",
                               json_object_get(calls));
        event(s, NULL, data);
        finish_events(s, body, item, NULL, "completed");
        return;
    }
    json_object *start = NULL;
    if (json_object_deep_copy(item, &start, NULL)) return;
    json_object_object_add(start, "arguments", json_object_new_string(""));
    json_object_object_add(start, "status", json_object_new_string("in_progress"));
    json_object *data = json_object_new_object();
    json_object_object_add(data, "item", start);
    json_object_object_add(data, "output_index", json_object_new_int(0));
    event(s, "response.output_item.added", data);
    for (int done = 0; done < 2; done++) {
        data = indexed(s);
        json_object_object_del(data, "content_index");
        json_object_object_add(data, done ? "arguments" : "delta",
                               json_object_get(json_object_object_get(item, "arguments")));
        event(s, done ? "response.function_call_arguments.done" : "response.function_call_arguments.delta",
              data);
    }
    data = json_object_new_object();
    json_object_object_add(data, "output_index", json_object_new_int(0));
    json_object_object_add(data, "item", json_object_get(item));
    event(s, "response.output_item.done", data);
    response_event(s, "response.completed", body);
}

static ssize_t read_events(void *cls, uint64_t pos, char *buf, size_t max) {
    (void)pos;
    Stream *s = cls;
    /* Waiting only for the next model event hides client disconnects
     * throughout long prefills. Observe closure without consuming HTTP data. */
    if (s->client_fd >= 0) {
        struct pollfd fds[] = {{.fd=s->fd[0], .events=POLLIN},
                               {.fd=s->client_fd, .events=0}};
#ifdef POLLRDHUP
        fds[1].events = POLLRDHUP;
#endif
        int rc;
        do { rc = poll(fds, 2, -1); } while (rc < 0 && errno == EINTR);
        if (rc < 0 || fds[1].revents) return MHD_CONTENT_READER_END_WITH_ERROR;
    }
    ssize_t n;
    do { n = recv(s->fd[0], buf, max, 0); } while (n < 0 && errno == EINTR);
    return n > 0 ? n : MHD_CONTENT_READER_END_OF_STREAM;
}

static void abort_active(TextHost *host) {
    host->cancelled = 1;
    if (!host->batch) ck_session_v8_cancel(host->session);
}

static void free_stream(void *cls) {
    Stream *s = cls;
    shutdown(s->fd[0], SHUT_RDWR);
    if (s->started) {
        pthread_mutex_lock(&s->host->lock);
        if (!strcmp(s->host->active, s->id)) abort_active(s->host);
        pthread_mutex_unlock(&s->host->lock);
        pthread_join(s->thread, NULL);
    }
    close(s->fd[0]);
    close(s->fd[1]);
    free(s);
}

static void release_text(TextHost *host) {
    pthread_mutex_lock(&host->lock);
    host->active[0] = 0;
    pthread_mutex_unlock(&host->lock);
    Admission *a = host->admission;
    pthread_mutex_lock(&a->lock);
    host->busy = 0;
    pthread_cond_broadcast(&a->changed);
    pthread_mutex_unlock(&a->lock);
}

typedef struct {
    Stream *stream;
    Output output;
    int32_t *tokens;
    int count, capacity, protocol_stop;
    const char *stop_after;
} Completion;

static int capture_token(void *data, int32_t id, const char *text, size_t n, int32_t index) {
    Completion *completion = data;
    if (completion->count >= completion->capacity ||
        collect(&completion->output, id, text, n, index)) return 1;
    if (completion->tokens) completion->tokens[completion->count] = id;
    completion->count++;
    if (completion->stop_after) {
        size_t len = strlen(completion->stop_after);
        Output *o = &completion->output;
        if (o->size >= len && !memcmp(o->text + o->size - len, completion->stop_after, len)) {
            completion->protocol_stop = 1;
            return CK_HTTP_PROTOCOL_STOP;
        }
    }
    if (!completion->stream) return 0;
    TextHost *host = completion->stream->host;
    pthread_mutex_lock(&host->lock);
    int cancelled = host->cancelled;
    pthread_mutex_unlock(&host->lock);
    return cancelled || (!completion->stream->defer && send_delta(completion->stream, &completion->output));
}

typedef struct {
    TextHost *host;
    CKSessionGenerateRequestV8 request;
    CKSessionResidentV8 ticket;
    Completion completion;
    ToolChoice choice;
    int raw, total, reused, store, chat, include_usage, multiple, private_prefix, restore;
    json_object *turns, *defs;
    void (*visible_text)(char *, size_t *);
    int32_t *ids;
    PrefixOwner owner;
    char previous[64], id[64];
    char *input, *instructions;
} Job;

static void free_job(Job *job) {
    json_object_put(job->defs);
    json_object_put(job->turns);
    free(job->input);
    free(job->instructions);
    free(job->ids);
    free(job);
}

static void store_result(Job *job, json_object *body) {
    if (job->store) {
        TextHost *host = job->host;
        const char *id = job->id;
        const char *json = json_object_to_json_string(body);
        json_object *text = json_object_object_get(body, "output_text");
        TextHost *storage = host->store_host;
        pthread_mutex_lock(&storage->lock);
        unsigned index = storage->next++ % 16;
        free(storage->stored[index]);
        storage->stored[index] = strdup(json);
        json_object_put(storage->turns[index]);
        storage->turns[index] = NULL;
        if (storage->stored[index] && job->turns && string_field(body, "output_text")) {
            /* Transfer exclusive ownership before the peer can evict this
             * entry. No json-c refcount is shared with the SSE producer. */
            json_object *items = json_object_object_get(body, "output");
            json_object *first = json_object_array_get_idx(items, 0);
            if (first && string_field(first, "call_id")) {
                json_object *record = NULL;
                if (json_object_deep_copy(first, &record, NULL)) {
                    pthread_mutex_unlock(&storage->lock);
                    return;
                }
                json_object_array_add(job->turns, record);
            } else
                json_object_array_add(job->turns,
                                      json_object_new_string_len(json_object_get_string(text),
                                                                 json_object_get_string_len(text)));
            storage->turns[index] = job->turns;
            job->turns = NULL;
        }
        storage->stored_by[index] = host->principal;
        strcpy(storage->keys[index], id);
        pthread_mutex_unlock(&storage->lock);
    }
}

static int is_cancelled(void *arg) {
    TextHost *host = arg;
    pthread_mutex_lock(&host->lock);
    int stop = host->cancelled;
    pthread_mutex_unlock(&host->lock);
    return stop;
}

static void failure_fields(json_object *failure, const char *id, int cancelled) {
    json_object_object_add(failure, "created_at", json_object_new_int64(time(NULL)));
    json_object_object_add(failure, "model", json_object_new_string("local"));
    json_object_object_add(failure, "id", json_object_new_string(id));
    json_object_object_add(failure, "status", json_object_new_string(cancelled ? "cancelled" : "failed"));
    json_object_object_add(failure, "object", json_object_new_string("response"));
    json_object_object_add(failure, "output", json_object_new_array());
}

static enum MHD_Result execute(Job *job, struct MHD_Connection *c) {
    TextHost *host = job->host;
    History *history = &host->history[job->ticket.slot];
    CKSessionV8 *session = host->session;
    CKSessionGenerateRequestV8 request = job->request;
    CKSessionResidentV8 ticket = job->ticket;
    CKSessionGenerateResultV8 result = {
        .struct_size = sizeof(result), .abi_version = CK_SESSION_ABI_V8_VERSION
    };
    int raw = job->raw, total = job->total, reused = job->reused;
    int32_t *ids = job->ids;
    const char *previous = job->previous, *id = job->id;
    Completion *out = &job->completion;
    Stream *stream = out->stream;
    const CKServingV1 *adapter = job->defs ? ck_session_v8_serving(host->session) : NULL;
    if (adapter) out->stop_after = adapter->stop_after;
    if (stream && !stream->defer && begin_events(stream)) return MHD_NO;
    forget(history);
    unsigned shared = 0;
    if (job->restore && ck_session_v8_checkpoint_resume(session, host->snapshot,
            host->snapshot_bytes, reused, &ticket)) {
        /* Never reinterpret a failed restore as a cursor-only rewind.
         * Replay all IDs and leave the damaged checkpoint unavailable. */
        forget(&host->checkpoint);
        job->restore = 0;
        reused = 0;
        request.flags &= ~CK_SESSION_REQUEST_CONTINUE_STATE;
        ticket = (CKSessionResidentV8){0};
    }
    CKBatchReplay replay = {.key = job->owner};
    int rewound = raw && reused ? ticket.position - reused : 0;
    int rc = host->batch ? ck_http_batch_run(host->batch, &replay, &job->ids, total,
                    id, &request, capture_token, out, is_cancelled, host, &result, &shared)
                 : rewound ? ck_session_v8_generate_prefix_ids(session, &request, reused,
                    ids + reused, total - reused, capture_token, out, &result, &ticket)
                 : raw ? ck_session_v8_generate_resident_ids(session, &request, ids + reused,
                    total - reused, capture_token, out, &result, &ticket)
                 : ck_session_v8_generate(session, &request, capture_token, out, &result);
    if (result.stop_reason == CK_SESSION_STOP_CALLBACK && out->protocol_stop)
        result.stop_reason = CK_SESSION_STOP_EOS;
    if (!raw) total = result.prompt_tokens;
    if (host->batch && host->batch->schedule == CK_HTTP_REPLAY) {
        reused = replay.reused;
        rewound = replay.rewound;
        previous = replay.previous;
        ticket.position = replay.committed;
        ticket.decode_rows = total - reused;
    }
    pthread_mutex_lock(&host->lock);
    int cancelled = host->cancelled || result.stop_reason == CK_SESSION_STOP_CANCELLED;
    host->active[0] = 0;
    pthread_mutex_unlock(&host->lock);
    if (cancelled || rc || out->output.overflow ||
        (stream && !stream->defer && stream->sent != out->output.size) ||
        (result.stop_reason != CK_SESSION_STOP_EOS && result.stop_reason != CK_SESSION_STOP_TOKEN_LIMIT) ||
        (raw && (ticket.position < total || ticket.position - total > out->count))) {
        if (stream) {
            json_object *failure = json_object_new_object();
            failure_fields(failure, id, cancelled);
            store_result(job, failure);
            response_event(stream, cancelled ? "response.cancelled" : "response.failed", failure);
            json_object_put(failure);
            return MHD_NO;
        }
        return reply(c, rc == CK_SESSION_V8_ERROR_INVALID_ARGUMENT ? 400 : 500,
                     "{\"error\":\"generation failed\"}");
    }
    json_object *calls = NULL;
    if (job->visible_text)
        job->visible_text(out->output.text, &out->output.size);
    if (adapter) {
        json_object *parsed = adapter->finish(job->defs, out->output.text, &out->output.size,
                                              job->private_prefix, result.stop_reason == CK_SESSION_STOP_EOS,
                                              job->multiple);
        if (!satisfies_choice(&job->choice, parsed)) {
            json_object_put(parsed);
            const char *error = "{\"error\":{\"type\":\"server_error\",\"code\":\"server_error\","
                                "\"message\":\"Model did not produce the required tool call\"}}";
            if (job->chat) {
                if (!stream) return reply(c, 500, error);
                event(stream, NULL, json_tokener_parse(error));
                stream_write(stream, "data: [DONE]\n\n");
                return MHD_YES;
            }
            json_object *failure = json_tokener_parse(error);
            failure_fields(failure, id, 0);
            store_result(job, failure);
            enum MHD_Result sent = MHD_YES;
            if (stream) {
                if (!begin_events(stream)) response_event(stream, "response.failed", failure);
            } else sent = reply(c, 200, json_object_to_json_string(failure));
            json_object_put(failure);
            return sent;
        }
        if (job->choice.suppress) json_object_put(parsed);
        else calls = public_calls(parsed, id);
    }
    json_object *body = json_tokener_parse(
        "{\"object\":\"response\",\"model\":\"local\",\"output\":[{\"type\":\"message\","
        "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"annotations\":[]}]}],"
        "\"usage\":{\"input_tokens_details\":{}},\"performance\":{}}");
    json_object *message = json_object_array_get_idx(json_object_object_get(body, "output"), 0);
    json_object *content = json_object_array_get_idx(json_object_object_get(message, "content"), 0);
    json_object *text = json_object_new_string_len(out->output.text, (int)out->output.size);
    json_object_object_add(message, "id", json_object_new_string(id + 5));
    const char *status = result.stop_reason == CK_SESSION_STOP_EOS ? "completed" : "incomplete";
    json_object_object_add(body, "id", json_object_new_string(id));
    json_object_object_add(body, "created_at", json_object_new_int64(time(NULL)));
    json_object_object_add(body, "status", json_object_new_string(status));
    if (result.stop_reason == CK_SESSION_STOP_TOKEN_LIMIT)
        json_object_object_add(body, "incomplete_details", json_tokener_parse("{\"reason\":\"max_output_tokens\"}"));
    json_object_object_add(message, "status", json_object_new_string(status));
    json_object_object_add(content, "text", json_object_get(text));
    json_object_object_add(body, "output_text", text);
    json_object *usage = json_object_object_get(body, "usage");
    json_object_object_add(usage, "output_tokens_details", json_tokener_parse("{\"reasoning_tokens\":0}"));
    json_object_object_add(usage, "input_tokens", json_object_new_int(total));
    json_object_object_add(usage, "output_tokens", json_object_new_int(result.generated_tokens));
    json_object_object_add(usage, "total_tokens", json_object_new_int(total + result.generated_tokens));
    json_object_object_add(json_object_object_get(usage, "input_tokens_details"), "cached_tokens",
                           json_object_new_int(reused));
    json_object *perf = json_object_object_get(body, "performance");
    json_object_object_add(perf, "prefill_ms", json_object_new_double(result.prefill_time_ms));
    json_object_object_add(perf, "decode_ms", json_object_new_double(result.decode_time_ms));
    json_object_object_add(perf, "stop_reason", json_object_new_string(
        result.stop_reason == CK_SESSION_STOP_EOS ? "eos" : "token_limit"));
    if (host->batch && !host->principal.id[0]) {
        json_object_object_add(perf, "batch_slot", json_object_new_int(replay.slot));
        json_object_object_add(perf, "shared_decode_steps", json_object_new_int(shared));
    }
    if (raw || (host->batch && host->batch->schedule == CK_HTTP_REPLAY)) {
        json_object *state = json_object_new_object();
        json_object_object_add(state, "request_id", json_object_new_string(id));
        json_object_object_add(state, "previous_request_id", reused ? json_object_new_string(previous) : NULL);
        json_object_object_add(state, "reused_tokens", json_object_new_int(reused));
        json_object_object_add(state, "rewound_tokens", json_object_new_int(rewound));
        if (host->snapshot) {
            json_object_object_add(state, "checkpoint_restored", json_object_new_boolean(job->restore));
            json_object_object_add(state, "checkpoint_bytes", json_object_new_uint64(host->snapshot_bytes));
        }
        json_object_object_add(state, "suffix_tokens", json_object_new_int(total - reused));
        json_object_object_add(state, "decode_prompt_rows", json_object_new_int(ticket.decode_rows));
        json_object_object_add(state, "committed_tokens", json_object_new_int(ticket.position));
        json_object_object_add(state, "committed_generated_tokens", json_object_new_int(ticket.position - total));
        json_object_object_add(perf, "prefix_cache", state);
    }
    owner_fields(body, &job->owner);
    json_object_object_add(body, "temperature", json_object_new_double(request.temperature));
    json_object_object_add(body, "top_p", json_object_new_double(request.top_p));
    if (stream && stream->defer) {
        stream->defer = calls != NULL;
        if (begin_events(stream) ||
            (!calls && (send_delta(stream, &out->output) || stream->sent != out->output.size))) {
            json_object_put(calls);
            json_object_put(body);
            return MHD_NO;
        }
    }
    if (calls && !job->chat) {
        json_object *call = json_object_object_get(json_object_array_get_idx(calls, 0), "function");
        json_object *args = json_object_object_get(call, "arguments");
        json_object_object_del(message, "content");
        json_object_object_del(message, "role");
        json_object_object_add(message, "type", json_object_new_string("function_call"));
        const char *name = string_field(call, "name");
        const char *ns = string_field(json_object_object_get(job->defs, name), "_namespace");
        if (ns) {
            json_object_object_add(message, "namespace", json_object_new_string(ns));
            name += strlen(ns) + 1;
        }
        json_object_object_add(message, "name", json_object_new_string(name));
        json_object_object_add(message, "arguments", json_object_get(args));
        json_object_object_add(message, "call_id", json_object_new_string(id));
        json_object_object_add(body, "output_text", json_object_new_string(""));
    }
    const char *json = json_object_to_json_string(body);
    store_result(job, body);
    if (stream && calls)
        tool_events(stream, body, message, calls);
    else if (stream)
        finish_events(stream, body, message, content, status);
    if (job->chat && !stream) {
        json_object *data = json_tokener_parse(
            "{\"object\":\"chat.completion\",\"model\":\"local\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\"}}],\"usage\":{}}");
        json_object_object_add(data, "id", json_object_new_string(id));
        json_object_object_add(data, "created", json_object_new_int64(time(NULL)));
        json_object *choice = json_object_array_get_idx(json_object_object_get(data, "choices"), 0);
        if (calls)
            json_object_object_add(json_object_object_get(choice, "message"), "tool_calls",
                                   json_object_get(calls));
        json_object_object_add(json_object_object_get(choice, "message"), "content",
                               calls ? NULL : json_object_get(text));
        json_object_object_add(choice, "finish_reason",
                               json_object_new_string(calls ? "tool_calls"
                                                      : result.stop_reason == CK_SESSION_STOP_EOS
                                                          ? "stop"
                                                          : "length"));
        json_object_object_add(data, "usage", chat_usage(usage));
        json_object_put(body);
        body = data;
        json = json_object_to_json_string(body);
    }
    json_object_put(calls);
    enum MHD_Result ok = stream ? MHD_YES : reply(c, 200, json);
    json_object_put(body);
    if (ok == MHD_YES && raw && (host->resident || has_owner(&job->owner))) {
        history->used = host->sequence;
        history->ids = ids;
        job->ids = NULL;
        history->ticket = ticket;
        history->owner = job->owner;
        strcpy(history->request_id, id);
        /* One immutable branch point for the first committed request of a
         * conversation. Do not recopy the arena on append or on rollback. */
        History *anchor = &host->checkpoint;
        if (host->snapshot && (!anchor->ids || memcmp(&anchor->owner, &history->owner, sizeof anchor->owner))) {
            forget(anchor);
            size_t bytes = (size_t)ticket.position * sizeof(*ids);
            int32_t *copy = malloc(bytes);
            if (copy && !ck_session_v8_checkpoint_save(session, host->snapshot, host->snapshot_bytes)) {
                memcpy(copy, ids, bytes);
                *anchor = *history;
                anchor->ids = copy;
                anchor->ticket.generation = 0;
            } else free(copy);
        }
    }
    return ok;
}

static void *produce(void *arg) {
    Stream *s = arg;
    execute(s->job, NULL);
    free_job(s->job);
    release_text(s->host);
    shutdown(s->fd[1], SHUT_WR);
    return NULL;
}

static enum MHD_Result start_stream(Job *job, struct MHD_Connection *c, int chat_mode, int *async) {
    Stream *s = calloc(1, sizeof(*s));
    if (!s || socketpair(AF_UNIX, SOCK_STREAM, 0, s->fd)) {
        free(s);
        free_job(job);
        return MHD_NO;
    }
    struct timeval timeout = {.tv_sec = 10};
    setsockopt(s->fd[1], SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
    const union MHD_ConnectionInfo *info =
        MHD_get_connection_info(c, MHD_CONNECTION_INFO_CONNECTION_FD);
    s->client_fd = info ? info->connect_fd : -1;
    s->host = job->host;
    s->job = job;
    s->defer = job->defs != NULL || job->visible_text != NULL;
    s->chat = chat_mode;
    s->include_usage = job->include_usage;
    strcpy(s->id, job->id);
    job->completion.stream = s;
    struct MHD_Response *response = MHD_create_response_from_callback(
        MHD_SIZE_UNKNOWN, 4096, read_events, s, free_stream);
    if (!response || pthread_create(&s->thread, NULL, produce, s)) {
        if (response) MHD_destroy_response(response);
        else free_stream(s);
        free_job(job);
        return MHD_NO;
    }
    s->started = 1;
    *async = 1; /* Only the producer can release this generation lease. */
    MHD_add_response_header(response, "Content-Type", "text/event-stream");
    MHD_add_response_header(response, "Cache-Control", "no-cache");
    enum MHD_Result rc = MHD_queue_response(c, 200, response);
    MHD_destroy_response(response);
    return rc;
}

static enum MHD_Result responses(TextHost *host, struct MHD_Connection *c, json_object *obj, int chat_mode,
                                 int *async, int rendered, json_object *turns, json_object *defs,
                                 int multiple, int private_prefix, ToolChoice choice) {
    CKSessionV8 *session = host->session;
    History *history = host->history;
    int raw = host->raw && !chat_mode, streaming = 0, store = 0, include_usage = 0;
    PrefixOwner owner = {0};
    strcpy(owner.principal, host->principal.id);
    const char *input = NULL, *instructions = NULL;
    int budget = 64;
    float temperature = 0, top_p = 1;
    if (!json_object_is_type(obj, json_type_object)) goto invalid;
    json_object_object_foreach(obj, key, value) {
        if (!strcmp(key, "model")) {
            const char *name = string_field(obj, key);
            if (!name || strcmp(name, "local")) goto invalid;
        } else if (!strcmp(key, "input")) {
            input = string_field(obj, key);
        } else if (!strcmp(key, "instructions") && !raw) {
            if (!(instructions = string_field(obj, key))) goto invalid;
        } else if (!strcmp(key, "user")) {
            if (!set_label(owner.user, sizeof owner.user, string_field(obj, key))) goto invalid;
        } else if (!strcmp(key, "conversation")) {
            const char *id = string_field(obj, key);
            if (!id && json_object_is_type(value, json_type_object) && json_object_object_length(value) == 1)
                id = string_field(value, "id");
            if (!set_label(owner.conversation, sizeof owner.conversation, id)) goto invalid;
        } else if (!strcmp(key, "prompt_cache_key")) {
            if (!set_label(owner.cache, sizeof owner.cache, string_field(obj, key))) goto invalid;
        } else if (!strcmp(key, "safety_identifier")) {
            if (!set_label(owner.safety, sizeof owner.safety, string_field(obj, key))) goto invalid;
        } else if (!strcmp(key, "max_output_tokens")) {
            if (!json_object_is_type(value, json_type_int)) goto invalid;
            budget = json_object_get_int(value);
            if (budget < 1 || budget > 8192) goto invalid;
        } else if (!strcmp(key, "stream") || !strcmp(key, "store")) {
            if (!json_object_is_type(value, json_type_boolean)) goto invalid;
            if (!strcmp(key, "stream")) streaming = json_object_get_boolean(value);
            else store = json_object_get_boolean(value);
        } else if (chat_mode && !strcmp(key, "stream_options")) {
            if (!json_object_is_type(value, json_type_object)) goto invalid;
            json_object_object_foreach(value, option, flag) {
                if (strcmp(option, "include_usage") || !json_object_is_type(flag, json_type_boolean))
                    goto invalid;
                include_usage = json_object_get_boolean(flag);
            }
        } else if (!strcmp(key, "temperature") || !strcmp(key, "top_p")) {
            if (!json_object_is_type(value, json_type_int) && !json_object_is_type(value, json_type_double))
                goto invalid;
            double v = json_object_get_double(value);
            if (!isfinite(v) || v < 0 || v > FLT_MAX || (v > 0 && v < FLT_MIN)) goto invalid;
            if (!strcmp(key, "temperature")) temperature = (float)v;
            else if (v > 0 && v <= 1) top_p = (float)v;
            else goto invalid;
        } else goto invalid;
    }
    if (!input || !*input || (include_usage && !streaming)) goto invalid;

    CKSessionGenerateRequestV8 request = {
        .struct_size = sizeof(request), .abi_version = CK_SESSION_ABI_V8_VERSION,
        .user_text = raw ? "" : input, .system_text = instructions,
        .max_tokens = budget, .temperature = temperature, .top_p = top_p,
        .flags = CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION
    };
    CKSessionResidentV8 ticket = {0};
    int32_t *ids = NULL;
    int total = 0, reused = 0, restore = 0;
    char previous[64] = {0};
    /* When enabled, templated requests use the exact same ID path as raw
     * requests. The generated formatter ran before taking this branch. */
    raw |= host->resident;
    if (raw || host->batch) {
        CKModelRuntimeDescriptorV8 descriptor = {0};
        if (ck_session_v8_get_model_descriptor(session, &descriptor, sizeof(descriptor)) ||
            descriptor.context_length <= 0) return reply(c, 501, "{\"error\":\"missing context descriptor\"}");
        /* Bound scratch independently of an artifact's maximum context. */
        int capacity = descriptor.context_length < 1048576 ? descriptor.context_length : 1048576;
        ids = malloc((size_t)capacity * sizeof(*ids));
        if (!ids) return MHD_NO;
        if (host->batch) ck_http_batch_lock(host->batch);
        total = ck_session_v8_encode_prompt_ids(session, input, ids, capacity);
        if (total == CK_SESSION_V8_ERROR_CAPABILITY && capacity > budget)
            total = ck_session_v8_encode_counted(session, input, ids, capacity - budget);
        if (host->batch) pthread_mutex_unlock(&host->batch->mu);
        if (total <= 0 || total > capacity - budget) {
            free(ids);
            if (total == CK_SESSION_V8_ERROR_CAPABILITY)
                return reply(c, 501, "{\"error\":\"exact prompt encoding unavailable\"}");
            goto invalid;
        }
        request.flags |= CK_SESSION_REQUEST_RAW_PROMPT;
        /* Compare token IDs only within the authenticated owner. Leave one
         * row to regenerate logits on a repeated or shortened request. */
        int rewindable = host->resident && !host->batch && ck_session_v8_can_rewind_prefix(session);
        int best = -1, victim = 0;
        for (int i = 0; i < host->slots; ++i) {
            History *h = &host->history[i];
            if (h->used < host->history[victim].used) victim = i;
            if (!has_owner(&owner) && !host->resident) continue;
            int matched = reusable_prefix(h, &owner, ids, total, rewindable);
            if (matched > reused || (matched && matched == reused &&
                matched == h->ticket.position && host->history[best].ticket.position > reused)) {
                best = i;
                reused = matched;
            }
        }
        if (host->snapshot && reusable_prefix(&host->checkpoint, &owner, ids, total, 0) > reused) {
            restore = 1;
            best = -1;
            reused = host->checkpoint.ticket.position;
            memcpy(previous, host->checkpoint.request_id, sizeof previous);
            request.flags |= CK_SESSION_REQUEST_CONTINUE_STATE;
        }
        ticket.slot = best < 0 ? victim : best;
        history = &host->history[ticket.slot];
        if (best >= 0) {
            ticket = history->ticket;
            memcpy(previous, history->request_id, sizeof(previous));
            request.flags |= CK_SESSION_REQUEST_CONTINUE_STATE;
        }
    }
    Job *job = calloc(1, sizeof(*job));
    if (!job) { free(ids); return MHD_NO; }
    if (defs && json_object_deep_copy(defs, &job->defs, NULL)) {
        free(ids);
        free_job(job);
        return MHD_NO;
    }
    if (!raw && !defs) {
        const CKServingV1 *api = ck_session_v8_serving(session);
        if (api && api->size >= sizeof(*api)) job->visible_text = api->visible_text;
    }
    job->host = host;
    job->raw = raw && !host->batch;
    job->store = store;
    job->chat = chat_mode;
    job->multiple = multiple;
    job->choice = choice;
    job->private_prefix = private_prefix;
    job->include_usage = include_usage;
    if (rendered) request.flags |= CK_SESSION_REQUEST_RAW_PROMPT;
    /* Give the producer independent ownership before starting its thread. */
    if (store && turns && json_object_deep_copy(turns, &job->turns, NULL)) {
        free(ids);
        free_job(job);
        return MHD_NO;
    }
    job->ids = ids;
    job->ticket = ticket;
    job->total = total;
    job->reused = reused;
    job->restore = restore;
    job->request = request;
    job->completion.tokens = ids ? ids + total : NULL;
    job->completion.capacity = budget;
    job->owner = owner;
    strcpy(job->previous, previous);
    job->request.user_text = job->input = strdup(request.user_text);
    if (instructions) job->request.system_text = job->instructions = strdup(instructions);
    if (!job->input || (instructions && !job->instructions)) {
        free_job(job);
        return MHD_NO;
    }
    if (new_id(job->id, "resp_")) {
        free_job(job);
        return MHD_NO;
    }
    pthread_mutex_lock(&host->lock);
    ++host->sequence;
    strcpy(host->active, job->id);
    pthread_mutex_unlock(&host->lock);
    if (streaming) {
        return start_stream(job, c, chat_mode, async);
    }
    enum MHD_Result rc = execute(job, c);
    free_job(job);
    return rc;
invalid:
    return reply(c, 400, chat_mode ? "{\"error\":\"invalid or unsupported Chat Completions request\"}"
                                   : "{\"error\":\"invalid or unsupported Responses request\"}");
}

/* Use the same descriptor for discovery, routing and upload limits. Each
 * package supplies one callback. Image readers can also serve document/SVG. */
typedef struct {
    const char *path, *input, *output, *format;
    size_t limit;
} MediaRoute;

typedef struct {
    Principal owner;
    char id[65], language[32];
    unsigned next;
    size_t bytes;
    time_t last;
    int busy;
    CKASRTrace trace;
} ASRSlot;

typedef struct {
    CKSessionV8 *session;
    MediaRoute audio;
    unsigned rate;
    Admission admission;
    TextHost text, second;
    ck_read_image_v8 read_image;
    void *provider;
    ck_transcribe_v8 transcribe;
    const CKASREntry *asr;
    size_t asr_count;
    int catalog;
    char instance[30];
    ck_synthesize_v8 synthesize;
    const char *speech_identity;
    pthread_mutex_t speech_lock;
    int speaking;
    struct SpeechStream *stream;
    ASRSlot *slots;
    CKWindowBatchV8 window_batch;
    ck_score_v8 score;
    const CKWorkerRouteV8 *route;
    char identity[2048];
} Host;

#include "ck_http_identity_v8.h"
#include "ck_image_input_v8.h"

static const MediaRoute *media_route(const Host *host) {
    static const MediaRoute reader = { "/v1/images/read", "image/x-portable-pixmap", "application/json",
                                       "P6 RGB, maxval 255, one image", 8 * 1024 * 1024 };
    if (host->transcribe) return &host->audio;
    if (host->synthesize) return &host->audio;
    if (host->read_image && !host->session) return &reader;
    return NULL;
}

static json_object *media_info(Host *host, const MediaRoute *route, const char *name) {
    json_object *model = json_object_new_object(), *media = json_object_new_object();
    json_object_object_add(model, "id", json_object_new_string(name));
    json_object_object_add(model, "object", json_object_new_string("model"));
    json_object_object_add(model, "cke_media", media);
    json_object_object_add(media, "endpoint", json_object_new_string(route->path));
    json_object_object_add(media, "content_type", json_object_new_string(route->input));
    json_object_object_add(media, "response_type", json_object_new_string(route->output));
    json_object_object_add(media, "format", json_object_new_string(route->format));
    json_object_object_add(media, "max_body_bytes", json_object_new_int64(route->limit));
#ifdef CK_NATIVE_AUTH
    if (host->synthesize && host->speech_identity)
        json_object_object_add(media, "stream_endpoint", json_object_new_string(host->route->stream));
#else
    (void)host;
#endif
#ifdef CK_HTTP_CODECS
    if (!strcmp(route->input, "image/x-portable-pixmap"))
        json_object_object_add(media, "input_types", json_tokener_parse(
            "[\"image/x-portable-pixmap\",\"image/png\",\"image/jpeg\"]"));
#endif
    if (host->asr) {
        for (size_t i = 0; i < host->asr_count; ++i) {
            if (strcmp(host->asr[i].name, name)) continue;
            json_object_object_add(media, "query", json_tokener_parse(host->asr[i].hints ?
                                   "[\"model\",\"vocabulary_hint\"]" : "[\"model\"]"));
            break;
        }
    }
    return model;
}

static const CKASREntry *find_asr(Host *host, const char *name) {
    if (!name) return host->asr;
    for (size_t i = 0; i < host->asr_count; ++i)
        if (!strcmp(host->asr[i].name, name)) return host->asr + i;
    return NULL;
}

static enum MHD_Result media_model(struct MHD_Connection *c, Host *host, const MediaRoute *route, const char *name) {
    json_object *model;
    if (!name) {
        json_object *array = json_object_new_array();
        if (host->asr) {
            for (size_t i = 0; i < host->asr_count; ++i)
                json_object_array_add(array, media_info(host, route, host->asr[i].name));
        } else json_object_array_add(array, media_info(host, route, "local"));
        model = json_object_new_object();
        json_object_object_add(model, "object", json_object_new_string("list"));
        json_object_object_add(model, "data", array);
    } else {
        if (host->asr ? !find_asr(host, name) : strcmp(name, "local"))
            return reply(c, 404, "{\"error\":\"unknown model\"}");
        model = media_info(host, route, name);
    }
    enum MHD_Result rc = reply(c, 200, json_object_to_json_string(model));
    json_object_put(model);
    return rc;
}

static int media_type_matches(const char *type, const MediaRoute *media) {
    if (!type) return 0;
    if (!strcasecmp(type, media->input)) return 1;
#ifdef CK_HTTP_CODECS
    if (!strcmp(media->input, "image/x-portable-pixmap") &&
        (!strcasecmp(type, "image/png") || !strcasecmp(type, "image/jpeg"))) return 1;
#endif
    if (strcmp(media->input, "application/json") || strncasecmp(type, "application/json;", 17)) return 0;
    type += 17;
    type += strspn(type, " \t");
    return !strcasecmp(type, "charset=utf-8") || !strcasecmp(type, "charset=\"utf-8\"");
}

/* Require a canonical encoding even for the scalar at offset zero. */
static int wire_scalar(const char **p, const char *end, int32_t *cp) {
    int n = ck_utf8_char_length((unsigned char)**p);
    if (n < 2 || end - *p < n) return 0;
    const char *start = *p;
    int width;
    *cp = ck_utf8_next_char(p, &width);
    char canonical[5];
    return *cp >= 0 && *cp <= 0x10ffff && (*cp < 0xd800 || *cp > 0xdfff) &&
           width == n && ck_utf8_from_cp(*cp, canonical) == n && !memcmp(start, canonical, n);
}

static int wire_valid(const char *p, size_t n) {
    const char *end = p+n;
    while (p < end) {
        int32_t cp;
        if ((unsigned char)*p < 128) ++p;
        else if (!wire_scalar(&p, end, &cp)) return 0;
    }
    return 1;
}

typedef struct { const char *model, *hint, *language, *chunk, *final; int invalid; } ASRQuery;

/* Never let header order decide which request or worker a client meant. */
static enum MHD_Result speech_headers(void *ctx, enum MHD_ValueKind kind,
                                      const char *key, const char *value) {
    (void)kind;
    (void)value;
    unsigned *seen = ctx;
    static const char *const singleton[] = {
        "X-CKE-Request-ID", "X-CKE-Service-Instance-ID", "Content-Type"
    };
    for (size_t i = 0; key && i < sizeof singleton / sizeof singleton[0]; ++i) {
        if (strcasecmp(key, singleton[i])) continue;
        if (*seen & (1u << i)) {
            *seen = ~0u;
            return MHD_NO;
        }
        *seen |= 1u << i;
    }
    return MHD_YES;
}

static enum MHD_Result asr_option(void *ctx, enum MHD_ValueKind kind, const char *key,
                                  size_t k, const char *value, size_t n) {
    (void)kind;
    ASRQuery *q = ctx;
    if (!key || !value || strlen(key) != k || strlen(value) != n ||
        !wire_valid(value, n)) q->invalid = 1;
    else if (!strcmp(key, "model") && !q->model) q->model = value;
    else if (!strcmp(key, "chunk") && !q->chunk) q->chunk = value;
    else if (!strcmp(key, "final") && !q->final) q->final = value;
    else if (!strcmp(key, "language") && !q->language) q->language = value;
    else if (!strcmp(key, "vocabulary_hint") && !q->hint) q->hint = value;
    else q->invalid = 1;
    return q->invalid ? MHD_NO : MHD_YES;
}

/* Publish the exact compiled HTTP contract alongside the live process identity.
 * A restart changes the instance even when the release is unchanged. */
static void speech_identity(Host *h, json_object *obj) {
    json_object_object_add(obj, "service_instance_id", json_object_new_string(h->instance));
    if (h->route->release)
        json_object_object_add(obj, "manifest_sha256", json_object_new_string(h->route->release));
    if (h->route->http)
        json_object_object_add(obj, "http", json_tokener_parse(h->route->http));
}

static enum MHD_Result speech_health(Host *h, struct MHD_Connection *c) {
    json_object *body = json_tokener_parse(
        "{\"status\":\"ok\",\"mode\":\"live\",\"inference\":true,\"ready\":true,"
        "\"model\":\"local\",\"capabilities\":{"
        "\"active_capacity\":1,\"queue_capacity\":0,\"training\":false,\"checkpoint\":false,\"resume\":false}}");
    json_object *caps = json_object_object_get(body, "capabilities");
    json_object_object_add(caps, "schema", json_object_new_string(h->route->schema));
    json_object_object_add(body, "model_family", json_object_new_string(h->route->family));
    int stream = h->speech_identity && h->route->stream;
    json_object_object_add(caps, "streaming", json_object_new_boolean(stream));
    json_object_object_add(caps, "cancellation", json_object_new_boolean(stream));
    speech_identity(h, body);
    enum MHD_Result rc = reply(c, 200, json_object_to_json_string(body));
    json_object_put(body);
    return rc;
}

static enum MHD_Result audio_status(Host *h, struct MHD_Connection *c, int discovery) {
    json_object *body;
    if (discovery) {
        body = json_tokener_parse("{\"schema\":\"cke.speech.discovery.v1\",\"http_scope\":\"this_service\"}");
        json_object *list = json_object_new_array();
        json_object_object_add(body, "http_endpoints", list);
        for (size_t i = 0; i < h->asr_count; ++i) {
            json_object *item = json_tokener_parse(
                "{\"method\":\"POST\","
                "\"health_path\":\"/health\",\"ready\":true,\"long_audio\":false,"
                "\"word_alignment\":false,\"segment_timestamps\":false}");
            json_object_object_add(item, "path", json_object_new_string(h->route->path));
            if (h->route->alias) json_object_object_add(item, "alias", json_object_new_string(h->route->alias));
            json_object_object_add(item, "model_family", json_object_new_string(h->route->family));
            json_object_object_add(item, "model", json_object_new_string(h->asr[i].name));
            json_object_object_add(item, "default", json_object_new_boolean(i == 0));
            json_object_object_add(item, "vocabulary_hint", json_object_new_boolean(h->asr[i].hints));
            speech_identity(h, item);
            json_object_array_add(list, item);
        }
    } else {
        body = json_tokener_parse(
            "{\"status\":\"ok\",\"mode\":\"live\",\"inference\":true,\"ready\":true,"
            "\"capabilities\":{\"resident\":true,"
            "\"audio\":{\"format\":\"wav_pcm16\",\"channels\":1},"
            "\"vocabulary_hint\":{},"
            "\"speech_discovery_path\":\"/audio/discovery\",\"long_audio\":false,"
            "\"word_alignment\":false,\"segment_timestamps\":false,\"request_deadlines\":false,"
            "\"cancellation\":false}}");
        json_object *caps = json_object_object_get(body, "capabilities");
        json_object_object_add(caps, "schema", json_object_new_string(h->route->schema));
        unsigned sessions = h->route->pcm_sessions;
        json_object_object_add(caps, "active_capacity", json_object_new_int(sessions ? sessions : 1));
        if (sessions > 1)
            json_object_object_add(caps, "scheduling", json_object_new_string("window_round_robin"));
        json_object_object_add(caps, "cancellation", json_object_new_boolean(h->route->cancellable));
        json_object_object_add(caps, "pcm_sessions", json_object_new_int(h->route->pcm_sessions));
        json_object_object_add(caps, "queue_capacity", json_object_new_int(0));
        json_object_object_add(caps, "timestamp_seek", json_object_new_boolean(h->route->full_file != NULL));
        json_object_object_add(body, "model_family", json_object_new_string(h->route->family));
        json_object *audio = json_object_object_get(caps, "audio");
        json_object *hint = json_object_object_get(caps, "vocabulary_hint");
        json_object_object_add(audio, "sample_rate_hz", json_object_new_int(h->route->sample_rate));
        json_object_object_add(audio, "max_seconds", json_object_new_int(h->route->max_frames / h->route->sample_rate));
        json_object_object_add(hint, "max_utf8_bytes", json_object_new_int(h->asr[0].hints ? h->route->hint_bytes : 0));
        json_object_object_add(hint, "max_tokens", json_object_new_int(h->asr[0].hints ? h->route->hint_tokens : 0));
        json_object_object_add(json_object_object_get(caps, "audio"), "max_upload_bytes",
                               json_object_new_uint64(h->route->max_bytes));
        json_object_object_add(json_object_object_get(caps, "vocabulary_hint"), "supported",
                               json_object_new_boolean(h->asr[0].hints));
        speech_identity(h, body);
        json_object_object_add(body, "model", json_object_new_string(h->asr[0].name));
        json_object *models = json_object_new_array();
        for (size_t i = 0; i < h->asr_count; ++i)
            json_object_array_add(models, json_object_new_string(h->asr[i].name));
        json_object_object_add(body, "models", models);
    }
    enum MHD_Result rc = reply(c, 200, json_object_to_json_string(body));
    json_object_put(body);
    return rc;
}

void ck_asr_trace_json(json_object *obj, const CKASRTrace *trace, unsigned frame_ms) {
    json_object *ids = json_object_new_array(), *frames = json_object_new_array();
    for (int i = 0; i < trace->count; ++i) {
        json_object_array_add(ids, json_object_new_int(trace->ids[i]));
        json_object_array_add(frames, json_object_new_int(trace->frames[i]));
    }
    json_object_object_add(obj, "language", json_object_new_string(trace->language));
    json_object_object_add(obj, "token_ids", ids);
    json_object_object_add(obj, "frames", frames);
    json_object_object_add(obj, "frame_ms", json_object_new_int(frame_ms));
}

static void asr_clear(ASRSlot *s) {
    if (s->trace.state) s->trace.release(s->trace.state);
    memset(s, 0, sizeof *s);
}

/* Called under speech_lock. No inference or network I/O holds this lock. */
static int asr_admit(Host *h, const Upload *u, const char *id, const char *language,
                     int chunk, int more, ASRSlot **selected) {
    ASRSlot *slot = NULL;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (!*language || strlen(language) >= sizeof h->slots[0].language) return 400;
    for (unsigned i = 0; i < h->route->pcm_sessions; ++i) {
        ASRSlot *s = &h->slots[i];
        if (*s->id && !s->busy && now.tv_sec - s->last >= h->route->idle_seconds)
            asr_clear(s);
        if (!*s->id) {
            if (!slot) slot = s;
        } else if (!strcmp(id, s->id) && same_principal(s->owner, u->principal)) {
            if (s->busy || chunk < 1 || (unsigned)chunk != s->next ||
                strcmp(language, s->language)) return 409;
            slot = s;
            break;
        }
    }
    if (chunk > 0 && (!slot || !*slot->id)) return 404;
    if (!slot) return 429;
    if (chunk >= 0) {
        size_t limit = (size_t)h->route->max_frames * 2;
        if (limit > h->route->max_bytes) limit = h->route->max_bytes;
        if (u->size > limit - slot->bytes) return 413;
        if ((more && !u->size) || (!more && (!(slot->bytes + u->size) ||
            (slot->bytes + u->size) % 2))) return 400;
    }
    if (!*slot->id) {
        strcpy(slot->id, id);
        strcpy(slot->language, language);
        slot->trace.language = slot->language;
        slot->owner = u->principal;
        atomic_init(&slot->trace.cancel, 0);
    }
    slot->trace.more = more;
    slot->bytes += u->size;
    slot->busy = 1;
    *selected = slot;
    return 0;
}

static enum MHD_Result cancel_asr(Host *h, struct MHD_Connection *c, const char *tail,
                                  Principal owner) {
    const char *slash = strchr(tail, '/');
    pthread_mutex_lock(&h->speech_lock);
    int ok = 0;
    for (unsigned i = 0; i < h->route->pcm_sessions; ++i) {
        ASRSlot *s = &h->slots[i];
        if (*s->id && slash && !strcmp(slash, "/cancel") && same_principal(s->owner, owner) &&
            (size_t)(slash - tail) == strlen(s->id) && !strncmp(tail, s->id, slash - tail)) {
            if (s->busy) atomic_store(&s->trace.cancel, 1);
            else asr_clear(s);
            ok = 1;
            break;
        }
    }
    pthread_mutex_unlock(&h->speech_lock);
    return ok ? reply(c, 200, "{\"status\":\"cancelling\"}")
              : reply(c, 404, "{\"error\":\"inactive request\"}");
}

static enum MHD_Result transcribe(Host *host, struct MHD_Connection *c, const Upload *u, int full) {
    ASRQuery query = {0};
    MHD_get_connection_values_n(c, MHD_GET_ARGUMENT_KIND, asr_option, &query);
    if (!!query.language != !!host->route->language_required)
        return reply(c, 400, "{\"error\":\"language option does not match service contract\"}");
    if (query.invalid) return reply(c, 400, "{\"error\":\"unsupported or duplicate ASR option\"}");
    const CKASREntry *entry = find_asr(host, query.model);
    if (!entry) return reply(c, 404, "{\"error\":\"unknown ASR model\"}");
    const char *id = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "X-CKE-Request-ID");
    char generated[30];
    if (!id) {
        if (new_id(generated, "asr__")) return MHD_NO;
        id = generated;
    }
    if (!*id || strlen(id) > 64 ||
        id[strspn(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")])
        return reply(c, 400, "{\"error\":\"invalid request ID\"}");
    if (query.hint && *query.hint && !entry->hints)
        return reply(c, 501, "{\"error\":\"vocabulary prompting unavailable\"}");
    if (query.hint && strlen(query.hint) > host->route->hint_bytes)
        return reply(c, 400, "{\"error\":\"vocabulary hint exceeds provider byte limit\"}");
    int hint_count = 0;
    Output *out = calloc(1, sizeof(*out));
    if (!out) return MHD_NO;
    CKSessionGenerateResultV8 result = {
        .struct_size = sizeof(result), .abi_version = CK_SESSION_ABI_V8_VERSION
    };
    struct timespec start, finish;
    clock_gettime(CLOCK_MONOTONIC, &start);
    const char *media = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Content-Type");
    int encoded = host->route->encoded_media && media && !strcmp(media, host->route->encoded_media);
    CKASRTrace trace = {.language = query.language};
    if (host->route->pcm_media && media && !strcmp(media, host->route->pcm_media)) encoded = CK_AUDIO_PCM16;
    int chunk = -1, more = 0;
    if (query.chunk || query.final) {
        if (!host->route->pcm_sessions || !query.language || !query.chunk || !query.final ||
            !MHD_lookup_connection_value(c, MHD_HEADER_KIND, "X-CKE-Request-ID") ||
            encoded != CK_AUDIO_PCM16 || !*query.chunk || strlen(query.chunk) > 9 ||
            (query.chunk[0] == '0' && query.chunk[1]) ||
            query.chunk[strspn(query.chunk, "0123456789")] ||
            (strcmp(query.final, "0") && strcmp(query.final, "1"))) {
            free(out);
            return reply(c, 400, "{\"error\":\"invalid PCM sequence\"}");
        }
        chunk = atoi(query.chunk);
        more = query.final[0] == '0';
    }
    /* A final PCM frame may flush bytes retained by an admitted session. */
    if (!u->size && (chunk < 1 || more)) {
        free(out);
        return reply(c, 400, "{\"error\":\"empty request\"}");
    }
    ASRSlot *slot = NULL;
    if (query.language) {
        pthread_mutex_lock(&host->speech_lock);
        int status = asr_admit(host, u, id, query.language, chunk, more, &slot);
        pthread_mutex_unlock(&host->speech_lock);
        if (status) {
            free(out);
            return reply_id(c, status, "{\"error\":\"PCM session not admitted\"}", id);
        }
        slot->trace.batch = &host->window_batch;
        slot->trace.windows = slot->trace.handoffs = 0;
        ck_window_batch_enter(slot->trace.batch);
    }
    CKASRTrace *current = slot ? &slot->trace : &trace;
    int rc = atomic_load(&current->cancel) ? CK_SESSION_V8_ERROR_RUNTIME :
        host->transcribe(entry->pair, current, (const uint8_t *)u->body, u->size,
                         query.hint ? query.hint : "", &hint_count, full, encoded, collect, out, &result);
    if (slot) {
        ck_window_batch_advance(current->batch, 0);
        trace.windows = current->windows;
        trace.handoffs = current->handoffs;
        pthread_mutex_lock(&host->speech_lock);
        int cancelled = atomic_load(&current->cancel);
        trace.count = current->count;
        memcpy(trace.ids, current->ids, sizeof trace.ids);
        memcpy(trace.frames, current->frames, sizeof trace.frames);
        if (!more || cancelled || rc || out->overflow || result.stop_reason != CK_SESSION_STOP_EOS)
            asr_clear(slot);
        else {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            slot->last = now.tv_sec;
            ++slot->next;
            slot->busy = 0;
        }
        pthread_mutex_unlock(&host->speech_lock);
        if (cancelled) {
            free(out);
            return reply_id(c, 409, "{\"status\":\"cancelled\"}", id);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &finish);
    if (rc || out->overflow || (result.stop_reason != CK_SESSION_STOP_EOS &&
                                result.stop_reason != CK_SESSION_STOP_TOKEN_LIMIT)) {
        free(out);
        if (rc == CK_SESSION_V8_ERROR_INVALID_ARGUMENT)
            return reply(c, 400, "{\"error\":\"invalid vocabulary hint or audio input\"}");
        return reply(c, 500, "{\"error\":\"transcription failed\"}");
    }
    json_object *response = json_object_new_object();
    json_object_object_add(response, "id", json_object_new_string(id));
    json_object_object_add(response, "service_instance_id", json_object_new_string(host->instance));
    if (query.language) {
        ck_asr_trace_json(response, &trace, host->route->frame_ms);
        json_object *stats = json_object_new_object();
        json_object_object_add(stats, "windows", json_object_new_int64(trace.windows));
        json_object_object_add(stats, "handoffs", json_object_new_int64(trace.handoffs));
        json_object_object_add(response, "window_batch", stats);
    }
    json_object_object_add(response, "full_file", json_object_new_boolean(full));
    json_object_object_add(response, "inference_seconds", json_object_new_double(
        (finish.tv_sec-start.tv_sec)+(finish.tv_nsec-start.tv_nsec)*1e-9));
    if (chunk >= 0) json_object_object_add(response, "chunk", json_object_new_int(chunk));
    int complete = !more && result.stop_reason == CK_SESSION_STOP_EOS;
    json_object_object_add(response, "complete", json_object_new_boolean(complete));
    json_object_object_add(response, "stop", json_object_new_string(more ? "partial" : complete ? "eos" : "max_tokens"));
    json_object_object_add(response, "model", json_object_new_string(entry->name));
    json_object_object_add(response, "vocabulary_hint_applied", json_object_new_boolean(hint_count > 0));
    json_object_object_add(response, "vocabulary_hint_token_count", json_object_new_int(hint_count));
    json_object_object_add(response, "text", json_object_new_string_len(out->text, (int)out->size));
    json_object_object_add(response, "generated_tokens", json_object_new_int(result.generated_tokens));
    json_object_object_add(response, "finish_reason", json_object_new_string(
        more ? "partial" : result.stop_reason == CK_SESSION_STOP_EOS ? "stop" : "length"));
    free(out);
    enum MHD_Result ok = reply_id(c, 200, json_object_to_json_string(response), id);
    json_object_put(response);
    return ok;
}

static int render_wav(Host *host, const char *input, uint64_t seed,
                      const atomic_int *cancel, size_t *bytes) {
    char dir[] = "/tmp/cke-speech-XXXXXX";
    if (!mkdtemp(dir)) return -1;
    char path[sizeof(dir) + 16];
    snprintf(path, sizeof(path), "%s/output.wav", dir);
    int rc = host->synthesize(host->provider, input, path, seed, cancel);
    int fd = rc ? -1 : open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    unlink(path);
    rmdir(dir);
    struct stat info;
    if (fd < 0 || fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size <= 44) {
        if (fd >= 0) close(fd);
        return rc == 2 ? -2 : -1;
    }
    *bytes = info.st_size;
    return fd;
}

#include "ck_http_stream_v8.h"

static enum MHD_Result speech(Host *host, struct MHD_Connection *c, json_object *obj) {
    if (!json_object_is_type(obj, json_type_object))
        return reply(c, 400, "{\"error\":\"expected speech request object\"}");
    json_object_object_foreach(obj, key, value) {
        (void)value;
        const char *s = string_field(obj, key);
        if (!s) return reply(c, 400, "{\"error\":\"invalid speech field\"}");
        if (!strcmp(key, "input")) continue;
        if (!strcmp(key, "model")) {
            if (strcmp(s, "local")) return reply(c, 404, "{\"error\":\"unknown speech model\"}");
            continue;
        }
        if (!strcmp(key, "voice") && !strcmp(s, "default")) continue;
        if (!strcmp(key, "response_format") && !strcmp(s, "wav")) continue;
        return reply(c, 400, "{\"error\":\"only default voice and wav output are supported\"}");
    }
    const char *id = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "X-CKE-Request-ID");
    if (id && (!*id || strlen(id) > 64 ||
        id[strspn(id, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")]))
        return reply(c, 400, "{\"error\":\"invalid request ID\"}");
    const char *input = string_field(obj, "input");
    if (!input || !input[strspn(input, " \t\r\n\v\f")] || strlen(input) > host->route->max_text_bytes)
        return reply(c, 400, "{\"error\":\"expected nonblank input within the text limit\"}");
    if (!begin_speech(host, NULL)) return reply(c, 429, "{\"error\":\"speech busy\"}");
    size_t bytes;
    int fd = render_wav(host, input, 42, NULL, &bytes);
    finish_speech(host);
    if (fd < 0) return reply(c, fd == -2 ? 400 : 500, "{\"error\":\"speech synthesis failed\"}");
    struct MHD_Response *response = MHD_create_response_from_fd64(bytes, fd);
    if (!response) {
        close(fd);
        return MHD_NO;
    }
    MHD_add_response_header(response, "Content-Type", "audio/wav");
    if (id) MHD_add_response_header(response, "X-CKE-Request-ID", id);
    MHD_add_response_header(response, "Cache-Control", "no-store");
    enum MHD_Result ok = MHD_queue_response(c, 200, response);
    MHD_destroy_response(response);
    return ok;
}

/* Build a bounded text transcript. The generated model owns turn markers,
 * BOS placement, system policy and the final generation prefix. */
static int read_turns(json_object *input, json_object *turns, const char **system, json_object *defs) {
    if (json_object_is_type(input, json_type_string)) {
        const char *text = json_object_get_string(input);
        if (!*text || strlen(text) != (size_t)json_object_get_string_len(input)) return 0;
        json_object_array_add(turns, json_object_new_string(text));
        return 1;
    }
    if (!json_object_is_type(input, json_type_array) || !json_object_array_length(input) ||
        json_object_array_length(input) > 256) return 0;
    size_t start = json_object_array_length(turns);
    for (size_t i = 0; i < json_object_array_length(input); ++i) {
        json_object *message = json_object_array_get_idx(input, i);
        if (!json_object_is_type(message, json_type_object)) return 0;
        const char *role = string_field(message, "role");
        const char *type = string_field(message, "type");
        json_object *calls = json_object_object_get(message, "tool_calls");
        if (defs && (calls || (type && !strcmp(type, "function_call")))) {
            if (!(json_object_array_length(turns) & 1) || ++i >= json_object_array_length(input)) return 0;
            json_object *fn = message;
            const char *id = string_field(message, "call_id");
            if (calls) {
                json_object *prose = json_object_object_get(message, "content");
                if (prose && (!string_field(message, "content") || *string_field(message, "content")))
                    return 0;
                if (!role || strcmp(role, "assistant") || !json_object_is_type(calls, json_type_array) ||
                    !chat_group(turns, defs, calls, input, i))
                    return 0;
                i += json_object_array_length(calls) - 1;
                continue;
            }
            if (!tool_history(turns, defs, fn, id, json_object_array_get_idx(input, i), 0)) return 0;
            continue;
        }
        if (!role || (type && strcmp(type, "message")) ||
            json_object_object_length(message) != (type ? 3 : 2)) return 0;
        const char *text = string_field(message, "content");
        if (!text) {
            json_object *parts = json_object_object_get(message, "content");
            if (json_object_is_type(parts, json_type_array) &&
                json_object_array_length(parts) > 1 && !strcmp(role, "user") &&
                !(json_object_array_length(turns) & 1)) {
                size_t len = 0;
                char *joined = NULL;
                FILE *file = open_memstream(&joined, &len);
                if (!file) return 0;
                int valid = 1;
                for (size_t j = 0; j < json_object_array_length(parts); j++) {
                    json_object *part = json_object_array_get_idx(parts, j);
                    const char *kind = string_field(part, "type"), *value = string_field(part, "text");
                    if (!kind || (strcmp(kind, "input_text") && strcmp(kind, "text")) || !value ||
                        json_object_object_length(part) != 2) {
                        valid = 0;
                        break;
                    }
                    fprintf(file, "%s%s", j ? "\n" : "", value);
                }
                if (fclose(file) || !valid || !len) {
                    free(joined);
                    return 0;
                }
                json_object_array_add(turns, json_object_new_string(joined));
                free(joined);
                continue;
            }
            if (!json_object_is_type(parts, json_type_array) || json_object_array_length(parts) != 1) return 0;
            json_object *part = json_object_array_get_idx(parts, 0);
            if (!json_object_is_type(part, json_type_object) || json_object_object_length(part) != 2) return 0;
            const char *kind = string_field(part, "type");
            if (!kind || (strcmp(kind, "text") && strcmp(kind,
                    !strcmp(role, "assistant") ? "output_text" : "input_text"))) return 0;
            text = string_field(part, "text");
        }
        if (!text || !*text) return 0;
        if (!i && !*system && !strcmp(role, "system")) {
            *system = text;
            continue;
        }
        if (strcmp(role, json_object_array_length(turns) % 2 ? "assistant" : "user")) return 0;
        json_object_array_add(turns, json_object_new_string(text));
    }
    return json_object_array_length(turns) > start;
}

static enum MHD_Result dialogue(TextHost *host, struct MHD_Connection *c,
                                json_object *obj, int chat_mode, int *async) {
    if (!json_object_is_type(obj, json_type_object))
        return reply(c, 400, "{\"error\":\"expected object\"}");
    int raw = host->raw && !chat_mode;
    json_object *args = json_object_new_object();
    json_object *turns = json_object_new_array();
    json_object *input = NULL;
    const CKServingV1 *adapter = ck_session_v8_serving(host->session);
    char *rendered = NULL;
    json_object *defs = NULL;
    const char *system = NULL, *previous = NULL;
    enum MHD_Result rc;
    json_object_object_foreach(obj, key, value) {
        if (chat_mode && !value && (!strcmp(key, "tools") || !strcmp(key, "parallel_tool_calls") ||
            !strcmp(key, "temperature") || !strcmp(key, "top_p") || !strcmp(key, "user") ||
            !strcmp(key, "stream_options"))) continue;
        if (!strcmp(key, chat_mode ? "messages" : "input")) input = value;
        else if (!raw && !strcmp(key, "tools")) {
            defs = tool_definitions(value, chat_mode, adapter && adapter->namespaces);
            if (!defs) goto bad;
        } else if (!raw && !strcmp(key, "tool_choice")) {
            /* Validate after all definitions, independent of JSON key order. */
            continue;
        } else if (!raw && !strcmp(key, "parallel_tool_calls")) {
            if (!json_object_is_type(value, json_type_boolean) || !json_object_object_get(obj, "tools"))
                goto bad;
        } else if (!strcmp(key, "instructions") && !chat_mode && !raw) {
            if (!(system = string_field(obj, key))) goto bad;
        } else if (!strcmp(key, "previous_response_id") && !chat_mode && !raw) {
            if (!(previous = string_field(obj, key)) || !*previous) goto bad;
        } else if (chat_mode && (!strcmp(key, "max_tokens") || !strcmp(key, "max_completion_tokens"))) {
            if (!value) continue;
            int64_t limit = json_object_get_int64(value);
            json_object *prior = json_object_object_get(args, "max_output_tokens");
            if (!json_object_is_type(value, json_type_int) || limit < 1 || limit > 8192 ||
                (prior && json_object_get_int64(prior) != limit)) goto unsupported;
            json_object_object_add(args, "max_output_tokens", json_object_get(value));
        } else if (chat_mode && !strcmp(key, "n")) {
            if (!json_object_is_type(value, json_type_int) || json_object_get_int64(value) != 1)
                goto unsupported;
        } else if (chat_mode && (!strcmp(key, "stop") || !strcmp(key, "response_format") ||
                   !strcmp(key, "frequency_penalty") || !strcmp(key, "presence_penalty") ||
                   !strcmp(key, "logprobs") || !strcmp(key, "top_logprobs") || !strcmp(key, "seed"))) {
            if (value) goto unsupported;
        } else if (!strcmp(key, "model") || !strcmp(key, "stream") || !strcmp(key, "temperature") ||
                   !strcmp(key, "top_p") || (chat_mode && !strcmp(key, "stream_options")) ||
                   !strcmp(key, "user") ||
                   (!chat_mode && (!strcmp(key, "conversation") || !strcmp(key, "prompt_cache_key") ||
                                   !strcmp(key, "safety_identifier") || !strcmp(key, "max_output_tokens") ||
                                   !strcmp(key, "store"))))
            json_object_object_add(args, key, json_object_get(value));
        else goto bad;
    }
    ToolChoice choice = {0};
    if (!read_choice(obj, defs, &choice)) goto bad;
    if (defs && !adapter) {
        rc = reply(c, 501, "{\"error\":\"no generated tool protocol\"}");
        goto cleanup;
    }
    if (previous) {
        TextHost *storage = host->store_host;
        pthread_mutex_lock(&storage->lock);
        size_t index = 0;
        while (index < 16 && strcmp(previous, storage->keys[index])) ++index;
        json_object *saved = NULL;
        if (index < 16 && storage->turns[index] && same_principal(storage->stored_by[index], host->principal))
            json_object_deep_copy(storage->turns[index], &saved, NULL);
        pthread_mutex_unlock(&storage->lock);
        if (!saved) {
            rc = reply(c, 404, "{\"error\":\"text history unavailable\"}");
            goto cleanup;
        }
        json_object_put(turns);
        turns = saved;
    }
    size_t saved_count = json_object_array_length(turns);
    json_object *pending = saved_count ? json_object_array_get_idx(turns, saved_count - 1) : NULL;
    if (json_object_is_type(pending, json_type_object)) {
        if (!defs || !json_object_is_type(input, json_type_array) || json_object_array_length(input) != 1 ||
            !tool_history(turns, defs, pending, string_field(pending, "call_id"),
                          json_object_array_get_idx(input, 0), 0))
            goto bad;
        json_object_array_del_idx(turns, saved_count - 1, 1);
    } else if ((raw && !json_object_is_type(input, json_type_string)) ||
               (chat_mode && !json_object_is_type(input, json_type_array)) ||
               !read_turns(input, turns, &system, defs))
        goto bad;
    size_t count = json_object_array_length(turns);
    if (count > 255 || !(count & 1)) goto bad;
    int format = count > 1 || ((host->resident || host->batch) && !raw);
    int private_prefix = 0;
    if (defs) {
        rendered = adapter->render(defs, chat_mode ? json_object_object_get(obj, "tools") : NULL,
                               system, turns, &private_prefix);
        if (!rendered) goto bad;
        format = 1;
        json_object_object_add(args, "input", json_object_new_string(rendered));
    } else if (format) {
        const char *texts[255];
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!json_object_is_type(json_object_array_get_idx(turns, i), json_type_string)) goto bad;
            texts[i] = json_object_get_string(json_object_array_get_idx(turns, i));
            bytes += strlen(texts[i]);
            if (bytes > 4 * 1024 * 1024) goto bad;
        }
        if (host->batch) ck_http_batch_lock(host->batch);
        int size = count == 1 ? ck_session_v8_format_chat(host->session, system, texts[0], NULL, 0) :
                   ck_session_v8_format_turns(host->session, system, texts, (int)count, NULL, 0);
        if (host->batch) pthread_mutex_unlock(&host->batch->mu);
        if (size <= 0) {
            rc = reply(c, 501, "{\"error\":\"regenerate with a multi-turn chat contract\"}");
            goto cleanup;
        }
        if (size > 4 * 1024 * 1024) goto bad;
        rendered = malloc((size_t)size + 1);
        if (!rendered) { rc = MHD_NO; goto cleanup; }
        if (host->batch) ck_http_batch_lock(host->batch);
        int written = count == 1 ? ck_session_v8_format_chat(host->session, system, texts[0], rendered, size+1) :
                      ck_session_v8_format_turns(host->session, system, texts, (int)count, rendered, size+1);
        if (host->batch) pthread_mutex_unlock(&host->batch->mu);
        if (written != size)
            goto bad;
        json_object_object_add(args, "input", json_object_new_string(rendered));
    } else {
        json_object_object_add(args, "input", json_object_get(json_object_array_get_idx(turns, 0)));
        if (system) json_object_object_add(args, "instructions", json_object_new_string(system));
    }
    json_object *parallel = json_object_object_get(obj, "parallel_tool_calls");
    rc = responses(host, c, args, chat_mode, async, format, raw ? NULL : turns, defs,
                   chat_mode && (!parallel || json_object_get_boolean(parallel)), private_prefix, choice);
    goto cleanup;
unsupported:
    rc = reply(c, 422, "{\"error\":\"invalid or unsupported Chat Completions option\"}");
    goto cleanup;
bad:
    rc = reply(c, 400, "{\"error\":\"invalid or unsupported text request\"}");
cleanup:
    json_object_put(defs);
    free(rendered);
    json_object_put(args);
    json_object_put(turns);
    return rc;
}

static void done(void *cls, struct MHD_Connection *c, void **state,
                 enum MHD_RequestTerminationCode why) {
    (void)cls; (void)c; (void)why;
    free(*state);
    *state = NULL;
}

static enum MHD_Result lookup(TextHost *host, struct MHD_Connection *c, const char *method,
                              const char *key, Principal principal) {
    const char *slash = strchr(key, '/');
    int cancel = slash && !strcmp(slash, "/cancel") && !strcmp(method, "POST");
    if ((!cancel && (slash || strcmp(method, "GET"))) || !*key)
        return reply(c, 404, "{\"error\":\"unknown response\"}");
    size_t len = cancel ? (size_t)(slash - key) : strlen(key);
    pthread_mutex_lock(&host->lock);
    unsigned status = 404;
    const char *body = "{\"error\":\"unknown response\"}";
    if (same_principal(principal, host->principal) && len && strlen(host->active) == len && !memcmp(key, host->active, len)) {
        if (cancel) abort_active(host);
        status = 200;
        body = cancel ? "{\"status\":\"cancelling\"}" : "{\"status\":\"in_progress\"}";
    } else if (host != host->store_host) {
        pthread_mutex_unlock(&host->lock);
        return lookup(host->store_host, c, method, key, principal);
    } else for (int i = 0; i < 16; ++i) {
        if (same_principal(principal, host->stored_by[i]) && host->stored[i] && strlen(host->keys[i]) == len && !memcmp(key, host->keys[i], len)) {
            status = cancel ? 409 : 200;
            body = cancel ? "{\"error\":\"response already finished\"}" : host->stored[i];
            break;
        }
    }
    enum MHD_Result rc = reply(c, status, body);
    pthread_mutex_unlock(&host->lock);
    return rc;
}

/* Python's conversation routes are an in-process item store. They do
 * not splice items into model inputs. Bound both retained objects and
 * serialized bytes. Copy on append keeps failed writes atomic. */
static enum MHD_Result conversation(TextHost *host, struct MHD_Connection *c,
                                    const char *path, json_object *body, int post, Principal principal) {
    int create = !*path;
    const char *key = create ? "" : path + 1;
    size_t len = strcspn(key, "/");
    if ((create && !post) || (!create && (*path != '/' || !len ||
            strcmp(key+len, post ? "/items" : ""))))
        return reply(c, 404, "{\"error\":\"unknown conversation route\"}");
    if (post && !json_object_is_type(body, json_type_object))
        return reply(c, 422, "{\"error\":\"expected conversation object\"}");
    json_object *items = body ? json_object_object_get(body, "items") : NULL;
    if (post && (!json_object_is_type(body, json_type_object) ||
        ((!create || items) && !json_object_is_type(items, json_type_array))))
        return reply(c, 422, "{\"error\":\"invalid items\"}");
    pthread_mutex_lock(&host->lock);
    unsigned index = 0, status = 200;
    const char *result = NULL;
    json_object *candidate = NULL;
    if (create) {
        index = host->created % 16;
        char id[64];
        if (new_id(id, "conv_")) {
            pthread_mutex_unlock(&host->lock);
            return MHD_NO;
        }
        candidate = json_tokener_parse("{\"object\":\"conversation\",\"items\":[]}");
        json_object_object_add(candidate, "id", json_object_new_string(id));
        json_object_object_add(candidate, "created_at", json_object_new_int64(time(NULL)));
    } else {
        for (; index < 16; ++index) {
            if (!host->conversations[index] || !same_principal(principal, host->created_by[index])) continue;
            const char *id = string_field(host->conversations[index], "id");
            if (strlen(id) == len && !memcmp(id, key, len)) break;
        }
        if (index == 16) {
            status = 404;
            result = "{\"error\":\"unknown conversation\"}";
        } else if (post && json_object_deep_copy(host->conversations[index], &candidate, NULL)) {
            status = 500;
            result = "{\"error\":\"conversation copy failed\"}";
        }
    }
    if (status == 200 && post) {
        json_object *dest = json_object_object_get(candidate, "items");
        size_t n = items ? json_object_array_length(items) : 0;
        if (n <= 1024 - json_object_array_length(dest)) {
            for (size_t i = 0; i < n; ++i)
                json_object_array_add(dest, json_object_get(json_object_array_get_idx(items, i)));
        } else status = 413;
        if (status == 413 || strlen(json_object_to_json_string(candidate)) > BODY_LIMIT) {
            status = 413;
            result = "{\"error\":\"conversation capacity exceeded\"}";
        } else {
            json_object_put(host->conversations[index]);
            host->conversations[index] = candidate;
            candidate = NULL;
            if (create) {
                host->created_by[index] = principal;
                ++host->created;
            }
        }
    }
    json_object_put(candidate);
    if (!result) result = json_object_to_json_string(host->conversations[index]);
    enum MHD_Result rc = reply(c, status, result);
    pthread_mutex_unlock(&host->lock);
    return rc;
}

/* Only admission owns busy. Never hold its lock during generation, I/O
 * or acquisition of the per-lane mutex. Only the FIFO head can claim. */
static TextHost *idle_lane(Host *root) {
    if (!root->text.busy) return &root->text;
    if (root->text.batch && !root->second.busy) return &root->second;
    return NULL;
}

static TextHost *admit_text(Host *root, struct MHD_Connection *c) {
    Admission *a = &root->admission;
    pthread_mutex_lock(&a->lock);
    TextHost *lane = (a->count || stopping) ? NULL : idle_lane(root);
    if (!lane && !stopping && a->count < a->capacity) {
        const union MHD_ConnectionInfo *info =
            MHD_get_connection_info(c, MHD_CONNECTION_INFO_CONNECTION_FD);
        struct pollfd fd = {.fd = info ? info->connect_fd : -1, .events = 0};
#ifdef POLLRDHUP
        fd.events = POLLRDHUP;
#endif
        a->waiting[a->count++] = c;
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        struct timespec deadline = now;
        deadline.tv_sec += 30;
        while (!stopping && (now.tv_sec < deadline.tv_sec ||
               (now.tv_sec == deadline.tv_sec && now.tv_nsec < deadline.tv_nsec))) {
            int ready = poll(&fd, 1, 0);
            if (ready > 0 || (ready < 0 && errno != EINTR)) break;
            if (a->waiting[0] == c && (lane = idle_lane(root))) break;
            /* Periodically notice disconnects even during a long prefill. */
            struct timespec wake;
            clock_gettime(CLOCK_REALTIME, &wake);
            wake.tv_nsec += 25000000;
            if (wake.tv_nsec >= 1000000000) {
                ++wake.tv_sec;
                wake.tv_nsec -= 1000000000;
            }
            int rc = pthread_cond_timedwait(&a->changed, &a->lock, &wake);
            if (rc && rc != ETIMEDOUT) break;
            clock_gettime(CLOCK_MONOTONIC, &now);
        }
        unsigned i = 0;
        while (a->waiting[i] != c) ++i;
        --a->count;
        memmove(a->waiting + i, a->waiting + i + 1, (a->count - i) * sizeof(c));
        a->waiting[a->count] = NULL;
        pthread_cond_broadcast(&a->changed);
    }
    if (lane) lane->busy = 1;
    pthread_mutex_unlock(&a->lock);
    return lane;
}

#include "ck_http_document_v8.h"

static enum MHD_Result text_request(Host *root, struct MHD_Connection *c,
                                    json_object *obj, int is_response, Principal principal) {
    TextHost *host = admit_text(root, c);
    if (!host) return reply(c, 429, "{\"error\":\"generation busy\"}");
    pthread_mutex_lock(&host->lock);
    host->principal = principal;
    host->cancelled = 0;
    pthread_mutex_unlock(&host->lock);
#if defined(CK_NATIVE_AUTH) && defined(CK_HTTP_CODECS)
    if (root->read_image && !is_response) {
        int status = document_turn(root, obj);
        if (status != 200) {
            release_text(host);
            return reply(c, status, "{\"error\":\"invalid document turn or reader failure\"}");
        }
    }
#endif
    int async = 0;
    enum MHD_Result result = dialogue(host, c, obj, !is_response, &async);
    if (!async) release_text(host);
    return result;
}

/* Some json-c builds reject literal multibyte text in strict mode. Encode
 * validated Unicode scalars as equivalent JSON escapes, retaining strict
 * syntax and UTF-8 checks. The HTTP body limit bounds expansion to 3x. */
static int json_wire(Upload *u, char **escaped, size_t *length) {
    *escaped = NULL;
    *length = u->size;
    const char *s = u->body, *end = s + u->size;
    while (s < end && (unsigned char)*s < 128) ++s;
    if (s == end) return 1;
    char *out = *escaped = malloc(3 * u->size + 1);
    if (!out) return -1;
    int slash = 0;
    s = u->body;
    while (s < end) {
        if ((unsigned char)*s < 128) {
            slash = *s == '\\' && !slash;
            *out++ = *s++;
            continue;
        }
        /* An unpaired backslash before a literal scalar is invalid JSON. */
        int32_t cp;
        if (slash || !wire_scalar(&s, end, &cp)) return 0;
        if (cp > 0xffff) {
            cp -= 0x10000;
            snprintf(out, 7, "\\u%04x", 0xd800u + (((unsigned)cp >> 10) & 1023u));
            out += 6;
            cp = 0xdc00 + (cp & 1023);
        }
        snprintf(out, 7, "\\u%04x", (unsigned)cp);
        out += 6;
    }
    *length = (size_t)(out - *escaped);
    return 1;
}

static enum MHD_Result serve(void *cls, struct MHD_Connection *c, const char *path,
                             const char *method, const char *version, const char *data,
                             size_t *n, void **state) {
    (void)version;
    Principal principal = {0};
    const char *keys = getenv("CK_NATIVE_KEYS_FILE");
    if (*state) principal = ((Upload *)*state)->principal;
    else if (keys && !authorize(c, keys, &principal))
        return reply(c, 401, "{\"error\":\"authentication required\"}");
    if (keys && !strncmp(path, "/v1/cke/", 8))
        return reply(c, 404, "{\"error\":\"unsupported endpoint\"}");
    Host *host = cls;
    const MediaRoute *media = media_route(host);
    int document = host->read_image && host->session && !strcmp(path, "/v1/chat/completions");
    if (!*state && (host->transcribe || host->synthesize)) {
        unsigned seen = 0;
        MHD_get_connection_values(c, MHD_HEADER_KIND, speech_headers, &seen);
        if (seen == ~0u)
            return reply(c, 400, "{\"error\":\"duplicate speech header\"}");
    }
    const char *expected_instance = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "X-CKE-Service-Instance-ID");
    if (host->instance[0] && expected_instance && strcmp(expected_instance, host->instance))
        return reply(c, 409, "{\"error\":\"service instance changed\"}");
    /* Expose the verified serving contract without listing private bundle files. */
    if (host->route && host->route->release && host->route->http &&
        !strcmp(method, "GET") && !strcmp(path, "/v1/capabilities")) {
        json_object *body = json_object_new_object();
        if (!body) return reply(c, 500, "{}");
        speech_identity(host, body);
        enum MHD_Result rc = reply(c, 200, json_object_to_json_string(body));
        json_object_put(body);
        return rc;
    }
    if (host->read_image && host->session && !strcmp(method, "GET") && !strcmp(path, "/v1/models"))
        return reply(c, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\",\"cke_input\":\"ocr_grounded_chat\"}]}");
    if (host->read_image && host->session && !strcmp(method, "GET") && !strcmp(path, "/v1/models/local"))
        return reply(c, 200, "{\"id\":\"local\",\"object\":\"model\",\"cke_input\":\"ocr_grounded_chat\"}");
    if (media && !strcmp(method, "GET") && (!strcmp(path, "/v1/models") || !strncmp(path, "/v1/models/", 11)))
        return media_model(c, host, media, path[10] ? path + 11 : NULL);
    if (host->synthesize && !strcmp(method, "GET") &&
        (!strcmp(path, "/health") || !strcmp(path, "/v1/health")))
        return speech_health(host, c);
    if (host->transcribe && !strcmp(method, "GET") && !strcmp(path, "/audio/discovery"))
        return audio_status(host, c, 1);
    if (host->transcribe && !strcmp(method, "GET") &&
        (!strcmp(path, "/health") || !strcmp(path, "/v1/health")))
        return audio_status(host, c, 0);
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/models"))
        return reply(c, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"local\",\"object\":\"model\"}]}");
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/cke/loaded-identity"))
        return host->identity[0] ? reply(c, 200, host->identity) :
            reply(c, 404, "{\"error\":\"identity unavailable\"}");
    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/v1/health")))
        return reply(c, 200, "{\"status\":\"ok\",\"mode\":\"live\",\"inference\":true,\"ready\":true}");
    if (!strcmp(method, "GET") && !strcmp(path, "/v1/models/local"))
        return reply(c, 200, "{\"id\":\"local\",\"object\":\"model\"}");
    if (host->session && !strncmp(path, "/v1/responses/", 14))
        return lookup(host->text.batch ? &host->second : &host->text, c, method, path + 14, principal);
    static const char observe[] = "/v1/cke/batch-observation";
    if (host->text.batch && !strcmp(method, "GET") &&
        !strncmp(path, observe, sizeof observe - 1)) {
        const char *key = path + sizeof observe - 1;
        CKHTTPBatch *b = host->text.batch;
        pthread_mutex_lock(&host->admission.lock);
        unsigned waiting = host->admission.count;
        pthread_mutex_unlock(&host->admission.lock);
        ck_http_batch_lock(b);
        json_object *info = NULL;
        if (!*key) {
            info = json_tokener_parse("{\"schema\":\"cke.batch2_observation.v1\"}");
            json_object_object_add(info, "pending_requests", json_object_new_int(waiting));
            json_object_object_add(info, "active_slots", json_object_new_int(
                !!b->active[0] + !!b->active[1]));
            json_object_object_add(info, "shared_steps", json_object_new_uint64(b->total_shared));
            json_object_object_add(info, "mixed_steps", json_object_new_uint64(b->total_mixed));
            json_object_object_add(info, "poisoned", json_object_new_boolean(b->failed));
        } else if (*key == '/') {
            for (int i = 0; i < 34; ++i) {
                json_object *record = i < 2 ? b->active[i] : b->recent[i-2];
                if (!record || strcmp(key+1, string_field(record, "response_id"))) continue;
                json_object_deep_copy(record, &info, NULL);
                if (info && i < 2) {
                    json_object_object_add(info, "shared_steps", json_object_new_int(b->shared[i]));
                    json_object_object_add(info, "mixed_steps", json_object_new_int(b->mixed[i]));
                    json_object_object_add(info, "native_done", json_object_new_boolean(0));
                }
                break;
            }
        }
        pthread_mutex_unlock(&b->mu);
        if (!info) return reply(c, 404, "{\"error\":\"batch request unavailable\"}");
        char instance[64];
        snprintf(instance, sizeof instance, "native_%ld", (long)getpid());
        json_object_object_add(info, "server_instance_id", json_object_new_string(instance));
        enum MHD_Result rc = reply(c, 200, json_object_to_json_string(info));
        json_object_put(info);
        return rc;
    }
    if (host->session && !strcmp(method, "GET") && !strcmp(path, "/v1/cke/native-progress")) {
        CKSessionProgressV8 progress = { .struct_size = sizeof(progress),
                                         .abi_version = CK_SESSION_ABI_V8_VERSION };
        if (ck_session_v8_get_progress(host->session, &progress))
            return reply(c, 500, "{\"error\":\"progress unavailable\"}");
        const char *phases[] = {"idle", "prefill", "decode", "complete"};
        pthread_mutex_lock(&host->admission.lock);
        unsigned queued = host->admission.count;
        pthread_mutex_unlock(&host->admission.lock);
        char data[512];
        snprintf(data, sizeof(data), "{\"queued_requests\":%u,\"schema\":\"cke.native_progress.v1\",\"model\":\"local\","
                 "\"server_instance_id\":\"native_%ld\",\"request_serial\":%llu,\"phase\":\"%s\","
                 "\"completed_layers\":%d,\"total_layers\":%d,\"chunk_tokens\":%d,\"chunk_start_position\":%d}",
                 queued, (long)getpid(), (unsigned long long)progress.request_serial,
                 (unsigned)progress.phase < 4 ? phases[progress.phase] : "unknown",
                 progress.completed_layers, progress.total_layers, progress.chunk_tokens,
                 progress.chunk_start_position);
        return reply(c, 200, data);
    }
    static const char prefix[] = "/v1/conversations";
    int conv = host->session && !strncmp(path, prefix, sizeof prefix - 1);
    if (conv && !strcmp(method, "GET"))
        return conversation(&host->text, c, path + sizeof prefix - 1, NULL, 0, principal);
    int is_response = host->session && !strcmp(path, "/v1/responses");
    const CKWorkerRouteV8 *route = host->route;
    if (host->transcribe && route->cancellable && !strcmp(method, "POST")) {
        size_t len = strlen(route->path);
        if (!strncmp(path, route->path, len) && path[len] == '/')
            return cancel_asr(host, c, path + len + 1, principal);
    }
    int full = host->transcribe && route->full_file && !strcmp(path, route->full_file);
    int stream = host->speech_identity && route->stream && !strcmp(path, route->stream);
#ifdef CK_NATIVE_AUTH
    if (host->speech_identity && route->stream && !strcmp(method, "POST")) {
        size_t len = strlen(route->stream);
        if (!strncmp(path, route->stream, len) && path[len] == '/')
            return cancel_speech(host, c, path + len + 1, principal);
    }
#endif
    size_t limit = document ? 12u*1024*1024 : is_response ? 4u * 1024 * 1024 : full ? route->file_bytes : route->max_bytes;
    if (strcmp(method, "POST") || (!is_response && !conv && !stream && !full && strcmp(path, route->path) &&
                                    (!route->alias || strcmp(path, route->alias))))
        return reply(c, 404, "{\"error\":\"unsupported endpoint\"}");
    if (!*state) {
        if (document || conv || is_response || route->media) {
            const char *type = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Content-Type");
            const char *expected = route->media ? route->media : "application/json";
            if (!type || (strcmp(type, expected) && !(media && media_type_matches(type, media)) &&
                          !(host->transcribe && route->pcm_media && !strcmp(type, route->pcm_media)) &&
                          !(host->transcribe && route->encoded_media && !strcmp(type, route->encoded_media))))
                return reply(c, 415, "{\"error\":\"unsupported request media type\"}");
            const char *encoding = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Content-Encoding");
            if ((media || document) && encoding && strcasecmp(encoding, "identity"))
                return reply(c, 415, "{\"error\":\"compressed uploads are unsupported\"}");
            if (!host->transcribe && MHD_get_connection_values(c, MHD_GET_ARGUMENT_KIND, NULL, NULL))
                return reply(c, 400, "{\"error\":\"unsupported request options\"}");
        }
        *state = calloc(1, sizeof(Upload) + limit + 1);
        if (*state) ((Upload *)*state)->principal = principal;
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
    if (media && !host->transcribe && !u->size) return reply(c, 400, "{\"error\":\"empty request\"}");
    if (host->read_image && !host->session) {
        char *json = NULL;
        const char *type = MHD_lookup_connection_value(c, MHD_HEADER_KIND, "Content-Type");
        int status = ck_reader_submit_image_v8(host->provider, host->read_image, type, (const uint8_t *)u->body, u->size, &json);
        enum MHD_Result result;
        if (status == 200 && json) result = reply(c, 200, json);
        else if (status == 400) result = reply(c, 400, "{\"error\":\"invalid or oversized image\"}");
        else result = reply(c, 500, "{\"error\":\"image reader failed\"}");
        free(json);
        return result;
    }
    if (host->transcribe) return transcribe(host, c, u, full);
    char *escaped;
    size_t length;
    int wire = json_wire(u, &escaped, &length);
    if (wire <= 0) {
        free(escaped);
        return wire < 0 ? MHD_NO : reply(c, 400, "{\"error\":\"invalid UTF-8\"}");
    }
    struct json_tokener *tok = json_tokener_new();
    if (!tok) { free(escaped); return MHD_NO; }
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
    json_object *obj = json_tokener_parse_ex(tok, escaped ? escaped : u->body, (int)length);
    free(escaped);
    int valid = json_tokener_get_error(tok) == json_tokener_success &&
                json_tokener_get_parse_end(tok) == length;
    json_tokener_free(tok);
    if (host->session) {
        enum MHD_Result result = conv
            ? conversation(&host->text, c, path + sizeof prefix - 1, valid ? obj : NULL, 1, principal)
            : text_request(host, c, valid ? obj : NULL, is_response, principal);
        json_object_put(obj);
        return result;
    }

    if (host->score) {
        json_object *response = NULL;
        int status = valid ? host->score(host->provider, obj, &response) : 400;
        enum MHD_Result result = reply(c, status, response ? json_object_to_json_string(response)
                                                          : "{\"error\":\"JSON request failed\"}");
        json_object_put(response);
        json_object_put(obj);
        return result;
    }
    enum MHD_Result result = stream ? stream_speech(host, c, valid ? obj : NULL, principal)
                                    : speech(host, c, valid ? obj : NULL);
    json_object_put(obj);
    return result;
}

static void stop_server(int sig) { (void)sig; stopping = 1; }

static int run_server(Host *host, int port) {
#ifndef CK_NATIVE_AUTH
    if (getenv("CK_NATIVE_KEYS_FILE")) {
        fprintf(stderr, "Authenticated serving requires a libcrypto build\n");
        return 1;
    }
#endif
    struct sockaddr_in local = {
        .sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = htons(port)
    };
    signal(SIGTERM, stop_server);
    signal(SIGINT, stop_server);
    struct MHD_Daemon *daemon = MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD |
        ((host->session || host->synthesize || (host->transcribe && host->route->cancellable)) ? MHD_USE_THREAD_PER_CONNECTION : 0), port,
        NULL, NULL, serve, host, MHD_OPTION_SOCK_ADDR, &local,
        MHD_OPTION_CONNECTION_LIMIT, 8u, MHD_OPTION_CONNECTION_TIMEOUT, 120u,
        MHD_OPTION_NOTIFY_COMPLETED, done, NULL, MHD_OPTION_END);
    if (daemon) {
        fprintf(stderr, "CKE native %s server http://127.0.0.1:%d\n", host->route->path, port);
        while (!stopping) sleep(1);
        MHD_stop_daemon(daemon);
    } else fprintf(stderr, "Cannot bind loopback server\n");
    return daemon ? 0 : 1;
}

static int serve_text(const CKSessionConfigV8 *config, int port, void *reader,
                      ck_read_image_v8 callback) {
    NativeFiles files;
    const char *verify = getenv("CK_NATIVE_MEASURE_IDENTITY");
    int measure = verify && strcmp(verify, "0");
    if (measure && (strcmp(verify, "1") || !snapshot_files(&files, config))) {
        fprintf(stderr, "Native identity requires a complete Linux bundle and libcrypto\n");
        return 1;
    }
    CKSessionV8 *session = NULL;
    if (ck_session_v8_open(config, &session)) {
        fprintf(stderr, "Cannot open generated v8 session\n");
        return 1;
    }
    const char *raw = getenv("CK_NATIVE_RAW_RESPONSES");
    CKHTTPBatch batch = {.entry = PTHREAD_MUTEX_INITIALIZER, .mu = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER};
    static const CKWorkerRouteV8 chat = {"/v1/chat/completions", NULL, NULL, BODY_LIMIT, 0, 0, 0};
    Host host = { .route = &chat, .session = session, .provider = reader, .read_image = callback,
        .admission = {.lock = PTHREAD_MUTEX_INITIALIZER, .changed = PTHREAD_COND_INITIALIZER},
        .second = {
        .session = session, .slots = 1, .lock = PTHREAD_MUTEX_INITIALIZER }, .text = {
        .session = session, .raw = raw && !strcmp(raw, "1"), .lock = PTHREAD_MUTEX_INITIALIZER } };
    host.text.admission = host.second.admission = &host.admission;
    const char *queue = getenv("CK_NATIVE_QUEUE_DEPTH");
    if (queue) {
        if (strlen(queue) != 1 || *queue < '0' || *queue > '0' + WAIT_LIMIT) goto bad_config;
        host.admission.capacity = *queue - '0';
    }
    /* Single trusted client. Explicitly opt in because suffix execution
     * can select a different arithmetic schedule than cold prefill. */
    const char *slots = getenv("CK_NATIVE_RESIDENT_SLOTS");
    const char *budget = getenv("CK_NATIVE_STATE_BYTES");
    host.text.slots = 1;
    if (slots) {
        if (strlen(slots) != 1 || *slots < '1' || *slots > '3') goto bad_config;
        host.text.resident = 1;
        host.text.slots = *slots - '0';
    }
    const char *batch_mode = getenv("CK_NATIVE_BATCH2");
    host.text.store_host = host.second.store_host = &host.text;
    if (batch_mode && slots) {
        /* Never replay cached decoder rows as prefill-phase activations. */
        if (strcmp(batch_mode, "replay") || host.text.slots != 2) goto bad_config;
        batch.schedule = CK_HTTP_REPLAY;
        host.text.slots = 1;
        host.text.resident = 0;
    } else if (batch_mode && !strcmp(batch_mode, "phase")) {
        batch.schedule = CK_HTTP_PHASE;
    } else if (batch_mode && strcmp(batch_mode, "1")) goto bad_config;
    if (host.text.slots > 1 || batch_mode) {
        if (!budget || !*budget || strspn(budget, "0123456789") != strlen(budget)) goto bad_config;
        errno = 0;
        unsigned long long limit = strtoull(budget, NULL, 10);
        size_t needed = 0;
        if (errno || !limit || limit > SIZE_MAX ||
            (batch_mode ? ck_http_batch_open(&batch, session, limit, &needed) :
             ck_session_v8_enable_resident_slots(session, host.text.slots, limit, &needed))) {
            fprintf(stderr, "Resident state unavailable, required extra bytes %zu\n", needed);
            goto bad_config;
        }
    }
    if (batch_mode) {
        host.text.batch = host.second.batch = &batch;
        host.second.raw = host.text.raw;
    }
    const char *require_tools = getenv("CK_NATIVE_REQUIRE_TOOLS");
    const char *require_turns = getenv("CK_NATIVE_REQUIRE_TURNS");
    if (require_tools && strcmp(require_tools, "0")) {
        if (strcmp(require_tools, "1") || !ck_session_v8_serving(session)) {
            fprintf(stderr, "Missing generated tool protocol. Check publisher template and regenerate.\n");
            goto bad_config;
        }
        require_turns = "1";
    }
    if (require_turns && strcmp(require_turns, "0")) {
        const char *probe[] = {"first", "answer", "next"};
        if (strcmp(require_turns, "1") || host.text.raw ||
            ck_session_v8_format_turns(session, NULL, probe, 3, NULL, 0) <= 0) {
            fprintf(stderr, "Multi-turn formatting unavailable. Regenerate IR and model library.\n");
            goto bad_config;
        }
    }
    if (measure && !measure_native(&files, &host, config)) {
        fprintf(stderr, "Native loaded asset verification failed\n");
        goto bad_config;
    }
    const char *rollback = getenv("CK_NATIVE_ROLLBACK_BYTES");
    if (rollback) {
        size_t alignment = 0, bytes = 0;
        if (!host.text.resident || host.text.slots != 1 || batch_mode ||
            !*rollback || strspn(rollback, "0123456789") != strlen(rollback)) goto bad_config;
        errno = 0;
        unsigned long long limit = strtoull(rollback, NULL, 10);
        if (errno || !limit || limit > SIZE_MAX ||
            ck_session_v8_checkpoint_requirements(session, &bytes, &alignment) || bytes > limit ||
            posix_memalign(&host.text.snapshot, alignment, bytes)) goto bad_config;
        host.text.snapshot_bytes = bytes;
    }
    int rc = run_server(&host, port);
    forget(&host.text.checkpoint);
    free(host.text.snapshot);
    for (int i = 0; i < host.text.slots; ++i) forget(&host.text.history[i]);
    for (int i = 0; i < 16; ++i) {
        json_object_put(host.text.conversations[i]);
        free(host.text.stored[i]);
        json_object_put(host.text.turns[i]);
    }
    ck_http_batch_close(&batch);
    pthread_cond_destroy(&host.admission.changed);
    pthread_mutex_destroy(&host.admission.lock);
    pthread_mutex_destroy(&host.second.lock);
    pthread_mutex_destroy(&host.text.lock);
    ck_session_v8_close(session);
    return rc;
bad_config:
    fprintf(stderr, "Invalid or unsupported native state configuration\n");
    ck_http_batch_close(&batch);
    pthread_cond_destroy(&host.admission.changed);
    pthread_mutex_destroy(&host.admission.lock);
    pthread_mutex_destroy(&host.second.lock);
    pthread_mutex_destroy(&host.text.lock);
    ck_session_v8_close(session);
    return 1;
}

int ck_http_asr_route_v8(void *pair, int hints, ck_transcribe_v8 callback, int port, const CKWorkerRouteV8 *route) {
    if (!route || !route->path || !route->media || !callback || !route->max_bytes ||
        route->max_bytes > 1024 * 1024) return 1;
    CKASREntry local = {"local", pair, hints};
    return ck_http_catalog_v8(route, &local, 1, callback, port);
}

int ck_http_catalog_v8(const CKWorkerRouteV8 *route, const CKASREntry *models, size_t count, ck_transcribe_v8 callback, int port) {
    if (!models || !count || !callback || !route || !route->path || !route->media ||
        !route->max_bytes || route->max_bytes > 1024 * 1024 || (count > 1 && route->cancellable)) return 1;
    Host host = { .route = route, .asr = models, .asr_count = count,
                  .audio = {route->path, route->media, "application/json", "see /health for limits", route->max_bytes}, .transcribe = callback };
    if (!route->sample_rate || !route->family || !route->schema || new_id(host.instance, "inst_")) return 1;
    if (pthread_mutex_init(&host.speech_lock, NULL)) return 1;
    int rc = 1;
    if (route->pcm_sessions > 8 || !!route->language_required != !!route->pcm_sessions ||
        (route->pcm_sessions && (!route->idle_seconds || !route->pcm_media))) goto done;
    if (ck_window_batch_init(&host.window_batch)) goto done;
    if (!route->pcm_sessions || (host.slots = calloc(route->pcm_sessions, sizeof *host.slots))) {
        rc = run_server(&host, port);
        for (unsigned i = 0; i < route->pcm_sessions; ++i) asr_clear(&host.slots[i]);
        free(host.slots);
    }
    ck_window_batch_destroy(&host.window_batch);
done:
    pthread_mutex_destroy(&host.speech_lock);
    return rc;
}

int ck_http_tts_route_v8(void *package, ck_synthesize_v8 callback, int port, const CKWorkerRouteV8 *route) {
    if (!route || !route->path || !route->media || !callback || !route->max_bytes ||
        !route->family || !route->schema || route->max_bytes > BODY_LIMIT || !route->max_text_bytes || route->max_text_bytes > 1024) return 1;
    Host host = { .route = route, .provider = package, .synthesize = callback,
                  .speech_lock = PTHREAD_MUTEX_INITIALIZER, .rate = route->output_rate,
                  .audio = {route->path, route->media, "audio/wav", "see /health for limits", route->max_bytes},
                  .speech_identity = route->bundle_identity };
    if (route->stream && (!route->bundle_identity || !route->output_rate)) return 1;
    if (new_id(host.instance, "inst_")) return 1;
    int rc = run_server(&host, port);
    pthread_mutex_destroy(&host.speech_lock);
    return rc;
}

int ck_http_decision_v8(void *package, ck_score_v8 score, int port) {
    static const CKWorkerRouteV8 route = {"/v1/decisions", NULL, "application/json", BODY_LIMIT, 0, 0, 0};
    return ck_http_json_route_v8(package, score, port, &route);
}

int ck_http_json_route_v8(void *package, ck_score_v8 score, int port, const CKWorkerRouteV8 *route) {
    if (!package || !score || !route || !route->path || !route->media ||
        strcmp(route->media, "application/json") || !route->max_bytes || route->max_bytes > BODY_LIMIT)
        return 1;
    Host host = { .route = route, .provider = package, .score = score };
    return run_server(&host, port);
}

int ck_http_v8(const CKSessionConfigV8 *config, int port) {
    return serve_text(config, port, NULL, NULL);
}

int ck_http_reader_v8(void *reader, ck_read_image_v8 callback, int port) {
    const char *root = getenv("CK_NATIVE_READER_CHAT_BUNDLE");
    if (root) {
#if defined(CK_NATIVE_AUTH) && defined(CK_HTTP_CODECS)
        char lib[4096], weights[4096], manifest[4096];
        if (!*root || getenv("CK_NATIVE_BATCH2") || getenv("CK_NATIVE_MEASURE_IDENTITY") ||
            snprintf(lib, sizeof lib, "%s/libmodel.so", root) >= (int)sizeof lib ||
            snprintf(weights, sizeof weights, "%s/weights.bump", root) >= (int)sizeof weights ||
            snprintf(manifest, sizeof manifest, "%s/weights_manifest.map", root) >= (int)sizeof manifest)
            return 1;
        CKSessionConfigV8 config = {
            .struct_size = sizeof(config), .abi_version = CK_SESSION_ABI_V8_VERSION,
            .model_library_path = lib, .weights_path = weights, .manifest_path = manifest,
            .required_capabilities = CK_MODEL_CAP_CHAT_FORMAT | CK_MODEL_CAP_STOP_TOKENS
        };
        return serve_text(&config, port, reader, callback);
#else
        fprintf(stderr, "Document chat requires libcrypto and PNG/JPEG codecs\\n");
        return 1;
#endif
    }
    static const CKWorkerRouteV8 route = {"/v1/images/read", NULL, "image/x-portable-pixmap", 8u * 1024 * 1024, 0, 0, 0};
    Host host = { .route = &route, .provider = reader, .read_image = callback };
    return run_server(&host, port);
}
