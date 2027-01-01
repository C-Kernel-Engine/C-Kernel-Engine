/* OpenAI schema validation and normalized transcript construction. */
#include "serving/validation.h"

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

static int tool_history(json_object *turns, json_object *defs, json_object *fn, const char *id,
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
    if (chat && json_object_object_get_ex(result, "name", NULL)) {
        const char *actual = string_field(result, "name");
        if (!actual || strcmp(actual, name)) return 0;
    }
    json_object *params = tool_json(args, strlen(args), NULL);
    if (!tool_fields(defs, name, params)) {
        json_object_put(params);
        return 0;
    }
    json_object *call = json_object_new_object();
    json_object_object_add(call, "name", json_object_new_string(name));
    json_object_object_add(call, "arguments", params);
    json_object_object_add(call, "raw_arguments", json_object_new_string(args));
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
        json_object *group = json_object_new_array();
        for (size_t j = 0; j < n; j++)
            json_object_array_add(group, json_object_get(json_object_array_get_idx(pair, 2*j+offset)));
        json_object_array_add(turns, group);
    }
    ok = 1;
done:
    json_object_put(pair);
    return ok;
}

/* Public IDs and API event shapes never enter a model provider. */
static json_object *public_calls(json_object *parsed, const char *id) {
    if (!parsed) return NULL;
    json_object *calls = json_object_new_array();
    for (size_t i = 0; i < json_object_array_length(parsed); ++i) {
        json_object *call = json_object_get(json_object_array_get_idx(parsed, i));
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
    }
    json_object_put(parsed);
    return calls;
}

/* Choice is an API constraint shared by all generated grammars. */
typedef struct {
    int required, suppress;
    char name[65];
} ToolChoice;

static int read_choice(json_object *body, json_object *defs, ToolChoice *choice) {
    json_object *value = json_object_object_get(body, "tool_choice");
    if (!value) return 1;
    const char *mode = string_field(body, "tool_choice");
    if (mode) {
        if (!strcmp(mode, "auto")) return 1;
        if (!strcmp(mode, "none")) { choice->suppress = 1; return 1; }
        if (strcmp(mode, "required") || !defs) return 0;
        choice->required = 1;
        return 1;
    }
    const char *type = string_field(value, "type");
    if (!defs || !type || strcmp(type, "function")) return 0;
    json_object *fn = json_object_object_get(value, "function");
    if (fn && json_object_object_length(value) != 2) return 0;
    json_object *selector = fn ? fn : value;
    const char *name = string_field(selector, "name");
    const char *ns = string_field(selector, "namespace");
    if (!name || !*name || json_object_object_length(selector) != (fn ? 1 : 2) + !!ns) return 0;
    if (ns) {
        if (!tool_name(ns) || !tool_name(name) ||
            snprintf(choice->name, sizeof choice->name, "%s.%s", ns, name) > 64) return 0;
    } else {
        if (strlen(name) > 64) return 0;
        strcpy(choice->name, name);
    }
    choice->required = 1;
    return json_object_object_get(defs, choice->name) != NULL;
}

static int satisfies_choice(const ToolChoice *choice, json_object *calls) {
    if (!choice->required) return 1;
    if (!calls || !json_object_array_length(calls)) return 0;
    if (!choice->name[0]) return 1;
    for (size_t i = 0; i < json_object_array_length(calls); i++) {
        const char *name = string_field(json_object_array_get_idx(calls, i), "name");
        if (!name || strcmp(choice->name, name)) return 0;
    }
    return 1;
}
