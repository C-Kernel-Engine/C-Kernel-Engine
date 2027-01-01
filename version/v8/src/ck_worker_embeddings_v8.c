/* Native request adapter. The generated graph owns encoding, masking, pooling and normalization. */
#include "ck_http_v8.h"
#include "tokenizer/wordpiece.h"
#include <fcntl.h>
#include <json-c/json.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    int (*entry)(uint8_t *, size_t);
    size_t size, word_ids, type_ids, mask, vectors;
    int tokens, width, batch;
} EmbeddingPorts;
#include "embedding_ports.h"

typedef struct {
    CKWordPiece *tokenizer;
    uint8_t *arena;
} Encoder;

static const char *string_value(json_object *value) {
    if (!json_object_is_type(value, json_type_string)) return NULL;
    const char *s = json_object_get_string(value);
    return strlen(s) == (size_t)json_object_get_string_len(value) ? s : NULL;
}

/* The shared JSON host serializes callbacks. Unused rows duplicate the first
 * valid row so every mask satisfies the provider's nonempty-prefix contract. */
static int embed(void *context, json_object *request, json_object **response) {
    Encoder *encoder = context;
    if (!json_object_is_type(request, json_type_object)) return 400;
    json_object_object_foreach(request, key, value) {
        if (!strcmp(key, "input")) continue;
        const char *s = string_value(value);
        if (!s || !((!strcmp(key, "model") && !strcmp(s, "local")) ||
                    (!strcmp(key, "encoding_format") && !strcmp(s, "float")))) return 400;
    }
    json_object *input = json_object_object_get(request, "input");
    int many = json_object_is_type(input, json_type_array);
    size_t count = many ? json_object_array_length(input) : 1;
    if (!count || count > (size_t)ports.batch) return 400;
    int32_t *words = (int32_t *)(encoder->arena + ports.word_ids);
    int32_t *mask = (int32_t *)(encoder->arena + ports.mask);
    size_t row_bytes = (size_t)ports.tokens * sizeof(*words);
    memset(encoder->arena + ports.type_ids, 0, row_bytes * ports.batch);
    memset(words, 0, row_bytes * ports.batch);
    int usage = 0;
    for (int i = 0; i < ports.batch; ++i) {
        int start = i * ports.tokens;
        if ((size_t)i >= count) {
            memcpy(words + start, words, row_bytes);
            memcpy(mask + start, mask, row_bytes);
            continue;
        }
        const char *text = string_value(many ? json_object_array_get_idx(input, i) : input);
        if (!text) return 400;
        int n = ck_wordpiece_encode(encoder->tokenizer, text, words + start, ports.tokens);
        if (n < 2 || n > ports.tokens) return 400;
        for (int j = 0; j < ports.tokens; ++j) mask[start + j] = j < n;
        usage += n;
    }
    if (ports.entry(encoder->arena, ports.size)) return 500;
    const float *vectors = (const float *)(encoder->arena + ports.vectors);
    for (size_t i = 0; i < count * ports.width; ++i)
        if (!isfinite(vectors[i])) return 500;
    json_object *out = json_object_new_object(), *data = json_object_new_array();
    json_object_object_add(out, "object", json_object_new_string("list"));
    json_object_object_add(out, "model", json_object_new_string("local"));
    json_object_object_add(out, "data", data);
    for (size_t i = 0; i < count; ++i) {
        json_object *row = json_object_new_object(), *values = json_object_new_array_ext(ports.width);
        json_object_object_add(row, "index", json_object_new_int((int)i));
        json_object_object_add(row, "object", json_object_new_string("embedding"));
        json_object_object_add(row, "embedding", values);
        for (int j = 0; j < ports.width; ++j)
            json_object_array_add(values, json_object_new_double(vectors[i * ports.width + j]));
        json_object_array_add(data, row);
    }
    json_object *stats = json_object_new_object();
    json_object_object_add(stats, "prompt_tokens", json_object_new_int(usage));
    json_object_object_add(stats, "total_tokens", json_object_new_int(usage));
    json_object_object_add(out, "usage", stats);
    *response = out;
    return 200;
}

static int join(char *path, const char *dir, const char *file) {
    int n = snprintf(path, PATH_MAX, "%s/%s", dir, file);
    return n > 0 && n < PATH_MAX;
}

int ck_worker_embeddings(const CKWorkerPlanV8 *plan, const char *dir, int port, int argc, char **argv) {
    char path[PATH_MAX];
    if (!join(path, dir, plan->encoder_weights)) return 1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 1;
    struct stat st;
    Encoder e = { .arena = MAP_FAILED };
    if (!fstat(fd, &st) && (size_t)st.st_size == ports.size)
        e.arena = mmap(NULL, ports.size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (e.arena == MAP_FAILED) return 1;
    int rc = 1;
    if (join(path, dir, plan->lexicon)) e.tokenizer = ck_wordpiece_load(path);
    if (e.tokenizer && port) rc = ck_http_json_route_v8(&e, embed, port, &plan->route);
    else if (e.tokenizer && argc == 1 && !strcmp(argv[0], "--probe")) {
        json_object *request = json_object_new_object(), *response = NULL;
        json_object_object_add(request, "input", json_object_new_string(""));
        rc = embed(&e, request, &response) != 200;
        json_object_put(request);
        json_object_put(response);
    }
    ck_wordpiece_free(e.tokenizer);
    munmap(e.arena, ports.size);
    return rc;
}
