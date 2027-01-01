/* Shared by the model codec and the API normalizer. */
#pragma once
#include <json-c/json.h>
#include <math.h>
#include <string.h>
#define CK_CHAT_MAX_CALLS 8

static const char *string_field(json_object *obj, const char *key) {
    json_object *value = json_object_object_get(obj, key);
    if (!json_object_is_type(value, json_type_string)) return NULL;
    const char *s = json_object_get_string(value);
    return strlen(s) == (size_t)json_object_get_string_len(value) ? s : NULL;
}

static int tool_name(const char *s) {
    return s && *s && strlen(s) <= 64 &&
           strspn(s, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == strlen(s);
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
 * Source code in a string argument may itself contain a closing delimiter. */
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
