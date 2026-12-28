/* Bounded ChatML JSON protocol. The generated model opts in.
 * The host never invokes a tool. Execution and authorization belong to the client. */
#include <ctype.h>

static int tool_name(const char *s) {
    return s && *s && strlen(s) <= 64 &&
           strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == strlen(s);
}

static json_object *tool_definitions(json_object *input, int chat) {
    if (!json_object_is_type(input, json_type_array) || !json_object_array_length(input) ||
        json_object_array_length(input) > 128)
        return NULL;
    json_object *defs = json_object_new_object();
    for (size_t i = 0; i < json_object_array_length(input); i++) {
        json_object *entry = json_object_array_get_idx(input, i);
        const char *type = string_field(entry, "type");
        if (!type || strcmp(type, "function")) goto bad;
        json_object *fn = chat ? json_object_object_get(entry, "function") : entry;
        const char *name = string_field(fn, "name");
        json_object *params = json_object_object_get(fn, "parameters");
        const char *shape = string_field(params, "type");
        json_object *required = json_object_object_get(params, "required");
        json_object *properties = json_object_object_get(params, "properties");
        if (properties && !json_object_is_type(properties, json_type_object)) goto bad;
        if (required) {
            if (!json_object_is_type(required, json_type_array)) goto bad;
            for (size_t j = 0; j < json_object_array_length(required); j++) {
                json_object *field = json_object_array_get_idx(required, j);
                if (!json_object_is_type(field, json_type_string) || !properties ||
                    !json_object_object_get(properties, json_object_get_string(field)))
                    goto bad;
            }
        }
        if (!tool_name(name) || json_object_object_get(defs, name) || !shape || strcmp(shape, "object") ||
            (chat && json_object_object_length(entry) != 2))
            goto bad;
        json_object_object_foreach(fn, key, val) {
            if (!strcmp(key, "description") && string_field(fn, key)) continue;
            if (!strcmp(key, "strict") && json_object_is_type(val, json_type_boolean) &&
                !json_object_get_boolean(val))
                continue;
            if (strcmp(key, "parameters") && strcmp(key, "name") && (chat || strcmp(key, "type"))) goto bad;
        }
        json_object *copy = NULL;
        if (json_object_deep_copy(fn, &copy, NULL)) goto bad;
        json_object_object_del(copy, "type");
        json_object_object_add(defs, name, copy);
    }
    return defs;
bad:
    json_object_put(defs);
    return NULL;
}

/* Match the publisher renderer's tojson separators without changing
 * punctuation, quotes or escapes inside strings. json-c owns escaping. */
static void tool_schema_json(FILE *f, json_object *fn) {
    const char *s = json_object_to_json_string_ext(fn,
        JSON_C_TO_STRING_PLAIN | JSON_C_TO_STRING_NOSLASHESCAPE);
    int quoted = 0;
    for (; *s; ++s) {
        fputc(*s, f);
        if (quoted && *s == '\\' && s[1]) fputc(*++s, f);
        else if (*s == '"') quoted = !quoted;
        else if (!quoted && (*s == ',' || *s == ':')) fputc(' ', f);
    }
}

static char *tool_system(json_object *defs, json_object *chat_tools, const char *system) {
    char *buf = NULL;
    size_t size = 0;
    FILE *f = open_memstream(&buf, &size);
    if (!f) return NULL;
    if (system) fprintf(f, "%s\n\n", system);
    fputs("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
          f);
    if (chat_tools) {
        /* Keep the original key order of validated Chat definitions. */
        for (size_t i = 0; i < json_object_array_length(chat_tools); i++) {
            fputc('\n', f);
            tool_schema_json(f, json_object_array_get_idx(chat_tools, i));
        }
    } else {
        json_object_object_foreach(defs, name, fn) {
            (void)name;
            fputs("\n{\"type\": \"function\", \"function\": ", f);
            tool_schema_json(f, fn);
            fputc('}', f);
        }
    }
    fputs("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
          "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
          "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
          f);
    if (fclose(f)) {
        free(buf);
        return NULL;
    }
    return buf;
}

/* Parse one complete JSON value before recognizing the closing delimiter.
 * Source code in a string argument may itself contain </tool_call>. */
static json_object *tool_json(const char *s, size_t n, const char **after) {
    struct json_tokener *t = json_tokener_new();
    if (!t) return NULL;
    json_tokener_set_flags(t, JSON_TOKENER_STRICT | (after ? JSON_TOKENER_ALLOW_TRAILING_CHARS : 0));
    json_object *value = json_tokener_parse_ex(t, s, (int)n);
    if (!json_object_is_type(value, json_type_object) || (!after && json_tokener_get_parse_end(t) != n)) {
        json_object_put(value);
        value = NULL;
    }
    if (after && value) *after = s + json_tokener_get_parse_end(t);
    json_tokener_free(t);
    return value;
}

static const char *tool_space(const char *s) {
    while (isspace((unsigned char)*s))
        s++;
    return s;
}

/* Reject missing required fields and closed-schema extras. Non-strict
 * function definitions remain hints. Clients must validate argument values. */
static int tool_fields(json_object *defs, const char *name, json_object *args) {
    json_object *fn = name ? json_object_object_get(defs, name) : NULL;
    if (!fn || !json_object_is_type(args, json_type_object)) return 0;
    json_object *params = json_object_object_get(fn, "parameters");
    json_object *required = json_object_object_get(params, "required");
    for (size_t i = 0; required && i < json_object_array_length(required); i++) {
        const char *key = json_object_get_string(json_object_array_get_idx(required, i));
        if (!json_object_object_get_ex(args, key, NULL)) return 0;
    }
    json_object *extra = json_object_object_get(params, "additionalProperties");
    if (json_object_is_type(extra, json_type_boolean) && !json_object_get_boolean(extra)) {
        json_object *properties = json_object_object_get(params, "properties");
        json_object_object_foreach(args, key, val) {
            (void)val;
            if (!properties || !json_object_object_get_ex(properties, key, NULL)) return 0;
        }
    }
    return 1;
}

/* Only a complete, declared call after an optional closed reasoning span
 * may cause a structured event. Never promote a substring of prose. */
#define CK_CHAT_MAX_CALLS 8
static json_object *tool_parse(json_object *defs, const char *text, const char *id, int multiple) {
    const char *p = tool_space(text);
    if (!strncmp(p, "<think>", 7)) {
        p = strstr(p + 7, "</think>");
        if (!p) return NULL;
        p = tool_space(p + 8);
    }
    json_object *calls = json_object_new_array();
    do {
        size_t i = json_object_array_length(calls);
        if (i >= CK_CHAT_MAX_CALLS || (i && !multiple) || strncmp(p, "<tool_call>", 11)) goto bad;
        p += 11;
        const char *end = NULL;
        json_object *call = tool_json(p, strlen(p), &end);
        if (!call) goto bad;
        end = tool_space(end);
        if (strncmp(end, "</tool_call>", 12)) {
            json_object_put(call);
            goto bad;
        }
        const char *name = string_field(call, "name");
        if (!name || !json_object_object_get(defs, name) || json_object_object_length(call) != 2 ||
            !tool_fields(defs, name, json_object_object_get(call, "arguments"))) {
            json_object_put(call);
            goto bad;
        }
        json_object *args = json_object_new_string(json_object_to_json_string_ext(
            json_object_object_get(call, "arguments"), JSON_C_TO_STRING_PLAIN));
        json_object_object_add(call, "arguments", args);
        json_object *entry = json_object_new_object();
        char key[96];
        if (i) snprintf(key, sizeof(key), "%s_%zu", id, i);
        json_object_object_add(entry, "id", json_object_new_string(i ? key : id));
        json_object_object_add(entry, "type", json_object_new_string("function"));
        json_object_object_add(entry, "function", call);
        json_object_array_add(calls, entry);
        p = tool_space(end + 12);
    } while (*p);
    return calls;
bad:
    json_object_put(calls);
    return NULL;
}

static int tool_history(json_object *turns, json_object *defs, json_object *fn, const char *id,
                        json_object *result, int chat) {
    const char *name = string_field(fn, "name"), *args = string_field(fn, "arguments");
    const char *match = string_field(result, chat ? "tool_call_id" : "call_id");
    const char *kind = string_field(result, chat ? "role" : "type");
    const char *out = string_field(result, chat ? "content" : "output");
    if (!name || !json_object_object_get(defs, name) || !args || !id || !*id || !match ||
        strcmp(id, match) || !kind || strcmp(kind, chat ? "tool" : "function_call_output") || !out)
        return 0;
    json_object *params = tool_json(args, strlen(args), NULL);
    if (!tool_fields(defs, name, params)) {
        json_object_put(params);
        return 0;
    }
    char *a = NULL, *b = NULL;
    int ok = asprintf(&a, "<tool_call>\n{\"name\": \"%s\", \"arguments\": %s}\n</tool_call>", name,
                      args) >= 0 &&
             asprintf(&b, "<tool_response>\n%s\n</tool_response>", out) >= 0;
    if (ok) {
        json_object_array_add(turns, json_object_new_string(a));
        json_object_array_add(turns, json_object_new_string(b));
    }
    free(a);
    free(b);
    json_object_put(params);
    return ok;
}

/* The publisher groups consecutive results into a single user turn.
 * Pair each returned result by ID even if the client finished out of order. */
static int chat_group(json_object *turns, json_object *defs, json_object *calls, json_object *input,
                      size_t start) {
    size_t n = json_object_array_length(calls);
    if (!n || n > CK_CHAT_MAX_CALLS || start + n > json_object_array_length(input)) return 0;
    json_object *pair = json_object_new_array();
    unsigned matched = 0;
    int ok = 0;
    for (size_t j = 0; j < n; j++) {
        json_object *entry = json_object_array_get_idx(calls, j);
        const char *kind = string_field(entry, "type"), *id = string_field(entry, "id");
        if (!kind || strcmp(kind, "function") || !id) goto done;
        size_t k = 0;
        for (; k < n; k++) {
            const char *result_id =
                string_field(json_object_array_get_idx(input, start + k), "tool_call_id");
            if (result_id && !strcmp(id, result_id)) break;
        }
        if (k == n || (matched & (1u << k))) goto done;
        matched |= 1u << k;
        if (!tool_history(pair, defs, json_object_object_get(entry, "function"), id,
                          json_object_array_get_idx(input, start + k), 1))
            goto done;
    }
    for (size_t offset = 0; offset < 2; offset++) {
        char *buf = NULL;
        size_t size = 0;
        FILE *file = open_memstream(&buf, &size);
        if (!file) goto done;
        for (size_t j = 0; j < n; j++)
            fprintf(file, "%s%s", j ? "\n" : "",
                    json_object_get_string(json_object_array_get_idx(pair, 2 * j + offset)));
        if (fclose(file)) {
            free(buf);
            goto done;
        }
        json_object_array_add(turns, json_object_new_string(buf));
        free(buf);
    }
    ok = 1;
done:
    json_object_put(pair);
    return ok;
}
