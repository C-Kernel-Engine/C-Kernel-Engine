/* Bounded function calling protocols. The generated model opts in.
 * The host never invokes a tool. Execution and authorization belong to the client. */
#include <ctype.h>

static int tool_name(const char *s) {
    return s && *s && strlen(s) <= 64 &&
           strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == strlen(s);
}

static json_object *flat_definitions(json_object *input, int chat, int dotted) {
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
        int qualified = dotted && name && *name && strlen(name) <= 64 &&
            name[0] != '.' && name[strlen(name)-1] != '.' && !strstr(name, "..") &&
            strspn(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-") == strlen(name);
        if ((!tool_name(name) && !qualified) || json_object_object_get(defs, name) || !shape || strcmp(shape, "object") ||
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
/* Keep the public namespace separate from literal dotted function names.
 * Only the model sees a single qualified recipient. */
static json_object *tool_definitions(json_object *input, int chat, int dotted) {
    if (chat || !dotted || !json_object_is_type(input, json_type_array))
        return flat_definitions(input, chat, dotted);
    json_object *flat = json_object_new_array(), *spaces = json_object_new_object();
    json_object *defs = NULL;
    for (size_t i = 0; i < json_object_array_length(input); ++i) {
        json_object *entry = json_object_array_get_idx(input, i);
        const char *type = string_field(entry, "type");
        if (!type) goto done;
        if (strcmp(type, "namespace")) {
            json_object_array_add(flat, json_object_get(entry));
            if (json_object_array_length(flat) > 128) goto done;
            continue;
        }
        const char *ns = string_field(entry, "name");
        const char *description = string_field(entry, "description");
        json_object *members = json_object_object_get(entry, "tools");
        if (!tool_name(ns) || json_object_object_get(spaces, ns) ||
            json_object_object_length(entry) != (description ? 4 : 3) ||
            !json_object_is_type(members, json_type_array) || !json_object_array_length(members) ||
            json_object_array_length(members) > 128 - json_object_array_length(flat)) goto done;
        json_object_object_add(spaces, ns, json_object_get(entry));
        for (size_t j = 0; j < json_object_array_length(members); ++j) {
            json_object *member = json_object_array_get_idx(members, j), *copy = NULL;
            const char *name = string_field(member, "name");
            char qualified[65];
            if (!tool_name(name) || snprintf(qualified, sizeof qualified, "%s.%s", ns, name) > 64 ||
                json_object_deep_copy(member, &copy, NULL)) goto done;
            json_object_object_add(copy, "name", json_object_new_string(qualified));
            json_object_array_add(flat, copy);
        }
    }
    defs = flat_definitions(flat, 0, 1);
    if (!defs) goto done;
    json_object_object_foreach(spaces, ns, entry) {
        json_object *members = json_object_object_get(entry, "tools");
        const char *description = string_field(entry, "description");
        for (size_t j = 0; j < json_object_array_length(members); ++j) {
            char qualified[65];
            snprintf(qualified, sizeof qualified, "%s.%s", ns,
                     string_field(json_object_array_get_idx(members, j), "name"));
            json_object *fn = json_object_object_get(defs, qualified);
            json_object_object_add(fn, "_namespace", json_object_new_string(ns));
            json_object_object_add(fn, "_description", json_object_new_string(description ? description : ""));
        }
    }
done:
    json_object_put(spaces);
    json_object_put(flat);
    return defs;
}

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

/* json-c keeps only the last duplicate. In valid JSON every unquoted
 * colon corresponds to exactly one object member, including nested values.
 * Reject lost members, non-finite numbers and embedded string terminators. */
static int count_fields(json_object *value, size_t *count) {
    if (json_object_is_type(value, json_type_object)) {
        json_object_object_foreach(value, key, child) {
            (void)key;
            ++*count;
            if (!count_fields(child, count)) return 0;
        }
    } else if (json_object_is_type(value, json_type_array)) {
        for (size_t i = 0; i < json_object_array_length(value); ++i)
            if (!count_fields(json_object_array_get_idx(value, i), count)) return 0;
    } else if (json_object_is_type(value, json_type_double)) {
        return isfinite(json_object_get_double(value));
    } else if (json_object_is_type(value, json_type_string)) {
        return strlen(json_object_get_string(value)) == (size_t)json_object_get_string_len(value);
    }
    return 1;
}

static int intact_json(const char *s, size_t n, json_object *v) {
    size_t fields = 0, expected = 0;
    int quoted = 0;
    for (size_t i = 0; i < n; ++i) {
        if (quoted && s[i] == '\\') {
            if (n-i >= 6 && !memcmp(s+i, "\\u0000", 6)) return 0;
            ++i;
        } else if (s[i] == '"') quoted = !quoted;
        else if (!quoted && s[i] == ':') ++expected;
    }
    return count_fields(v, &fields) && fields == expected;
}

/* Parse one complete JSON value before recognizing the closing delimiter.
 * Source code in a string argument may itself contain </tool_call>. */
static json_object *tool_json(const char *s, size_t n, const char **after) {
    struct json_tokener *t = json_tokener_new();
    if (!t) return NULL;
    json_tokener_set_flags(t, JSON_TOKENER_STRICT | (after ? JSON_TOKENER_ALLOW_TRAILING_CHARS : 0));
    json_object *value = json_tokener_parse_ex(t, s, (int)n);
    if (!json_object_is_type(value, json_type_object) ||
        !intact_json(s, json_tokener_get_parse_end(t), value) || (!after && json_tokener_get_parse_end(t) != n)) {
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
#include "ck_http_wire_v8.h"

static json_object *tool_parse(ToolWire wire, json_object *defs, const char *text, const char *id, int multiple) {
    const char *p = tool_space(text);
    if (!strncmp(p, "<think>", 7)) {
        p = strstr(p + 7, "</think>");
        if (!p) return NULL;
        p = tool_space(p + 8);
    }
    if (wire == MUSE_ATEM) {
        const char *start = p;
        consume(&start, "<|start|>assistant");
        start = tool_space(start);
        if (consume(&start, "to=self<|message|>")) {
            const char *end = strstr(start, "<|eom|>");
            if (!end || strstr(start, "<|start|>") != end + 7) return NULL;
            p = end + 7;
        }
    }
    json_object *batch = NULL;
    if (wire == NEMOTRON_ARRAY && !(batch = array_calls(p))) return NULL;
    json_object *calls = json_object_new_array();
    do {
        size_t i = json_object_array_length(calls);
        if (i >= CK_CHAT_MAX_CALLS || (i && !multiple)) goto bad;
        json_object *call;
        if (batch) {
            call = json_object_get(json_object_array_get_idx(batch, i));
        } else if (wire == CHATML_JSON) {
            if (!consume(&p, "<tool_call>")) goto bad;
            call = tool_json(p, strlen(p), &p);
            if (!call) goto bad;
            p = tool_space(p);
            if (!consume(&p, "</tool_call>")) {
                json_object_put(call);
                goto bad;
            }
            p = tool_space(p);
        } else {
            call = wire == GEMMA_DSL ? gemma_call(defs, &p) : tagged_call(wire, defs, &p);
            if (!call) goto bad;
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
    } while (batch ? json_object_array_length(calls) < json_object_array_length(batch) : *p);
    json_object_put(batch);
    return calls;
bad:
    json_object_put(batch);
    json_object_put(calls);
    return NULL;
}

static int tool_history(ToolWire wire, json_object *turns, json_object *defs, json_object *fn, const char *id,
                        json_object *result, int chat) {
    const char *name = string_field(fn, "name"), *args = string_field(fn, "arguments");
    char qualified[65];
    const char *ns = string_field(fn, "namespace");
    if (json_object_object_get_ex(fn, "namespace", NULL)) {
        if (chat || !tool_name(ns) || !tool_name(name) ||
            snprintf(qualified, sizeof qualified, "%s.%s", ns, name) > 64) return 0;
        name = qualified;
    }
    if (name && !!ns != !!string_field(json_object_object_get(defs, name), "_namespace")) return 0;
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
    if (wire != CHATML_JSON) {
        json_object *call = json_object_new_object();
        json_object_object_add(call, "name", json_object_new_string(name));
        json_object_object_add(call, "arguments", params);
        if (chat) {
            json_object_array_add(turns, call);
            json_object_array_add(turns, json_object_new_string(out));
        } else {
            json_object *calls = json_object_new_array(), *results = json_object_new_array();
            json_object_array_add(calls, call);
            json_object_array_add(results, json_object_new_string(out));
            json_object_array_add(turns, calls);
            json_object_array_add(turns, results);
        }
        return 1;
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
static int chat_group(ToolWire wire, json_object *turns, json_object *defs, json_object *calls, json_object *input,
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
        if (!tool_history(wire, pair, defs, json_object_object_get(entry, "function"), id,
                          json_object_array_get_idx(input, start + k), 1))
            goto done;
    }
    for (size_t offset = 0; offset < 2; offset++) {
        if (wire != CHATML_JSON) {
            json_object *group = json_object_new_array();
            for (size_t j = 0; j < n; j++)
                json_object_array_add(group, json_object_get(json_object_array_get_idx(pair, 2*j+offset)));
            json_object_array_add(turns, group);
            continue;
        }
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
