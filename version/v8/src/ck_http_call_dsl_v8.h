/* Suppressed-thinking call DSL wire. Names and delimited values have
 * distinct grammars. Do not scan prose or quoted examples for actions. */
#define GQUOTE "<|\"|>"
static int call_dsl_label(const char *name) {
    return tool_name(name) && (isalpha((unsigned char)*name) || *name == '_');
}

static int call_dsl_string(FILE *f, const char *s) {
    if (!s || strstr(s, GQUOTE)) return 0;
    fprintf(f, GQUOTE "%s" GQUOTE, s);
    return 1;
}

/* Jinja dictsort uses a stable, case-insensitive ordering. */
static int call_dsl_fields(FILE *f, json_object *obj, int schema) {
    const char *keys[128];
    int n = 0;
    if (!json_object_is_type(obj, json_type_object)) return 0;
    json_object_object_foreach(obj, name, val) {
        (void)val;
        if (!call_dsl_label(name) || n == 128) return 0;
        int i = n++;
        while (i && strcasecmp(keys[i-1], name) > 0) {
            keys[i] = keys[i-1];
            --i;
        }
        keys[i] = name;
    }
    fputc('{', f);
    for (int i = 0; i < n; ++i) {
        json_object *v = json_object_object_get(obj, keys[i]);
        fprintf(f, "%s%s:", i ? "," : "", keys[i]);
        if (schema) {
            const char *type = string_field(v, "type"), *desc = string_field(v, "description");
            if (!type || (strcmp(type, "integer") && strcmp(type, "number") &&
                          strcmp(type, "boolean") && strcmp(type, "string")) ||
                json_object_object_length(v) != (desc ? 2 : 1)) return 0;
            fputc('{', f);
            if (desc && *desc) {
                fputs("description:", f);
                if (!call_dsl_string(f, desc)) return 0;
                fputc(',', f);
            }
            fputs("type:" GQUOTE, f);
            for (; *type; ++type) fputc(toupper((unsigned char)*type), f);
            fputs(GQUOTE "}", f);
        } else if (json_object_is_type(v, json_type_string)) {
            if (!call_dsl_string(f, string_field(obj, keys[i]))) return 0;
        } else if (json_object_is_type(v, json_type_array) || json_object_is_type(v, json_type_object))
            return 0;
        else tool_schema_json(f, v);
    }
    fputc('}', f);
    return 1;
}

static int call_dsl_prompt(FILE *f, json_object *defs, const char *system, json_object *turns) {
    /* The bound tokenizer adds BOS. */
    fputs("<|turn>system\n", f);
    if (system) wire_text(f, system, 0);
    json_object_object_foreach(defs, name, fn) {
        if (!call_dsl_label(name)) return 0;
        fprintf(f, "<|tool>declaration:%s{description:", name);
        const char *desc = string_field(fn, "description");
        if (!call_dsl_string(f, desc ? desc : "")) return 0;
        fputs(",parameters:{", f);
        json_object *params = json_object_object_get(fn, "parameters");
        json_object *props = json_object_object_get(params, "properties");
        json_object *required = json_object_object_get(params, "required");
        if (props && json_object_object_length(props)) {
            fputs("properties:", f);
            if (!call_dsl_fields(f, props, 1)) return 0;
            fputc(',', f);
        }
        if (required && json_object_array_length(required)) {
            fputs("required:[", f);
            for (size_t i = 0; i < json_object_array_length(required); ++i) {
                if (i) fputc(',', f);
                if (!call_dsl_string(f, json_object_get_string(json_object_array_get_idx(required, i)))) return 0;
            }
            fputs("],", f);
        }
        fputs("type:" GQUOTE "OBJECT" GQUOTE "}}<tool|>", f);
    }
    fputs("<turn|>\n", f);
    int continued = 0;
    for (size_t i = 0; i < json_object_array_length(turns); ++i) {
        json_object *v = json_object_array_get_idx(turns, i);
        if (!continued) fputs((i & 1) ? "<|turn>model\n" : "<|turn>user\n", f);
        if (json_object_is_type(v, json_type_array)) {
            if (!(i & 1) || json_object_array_length(v) != 1) return 0;
            json_object *call = json_object_array_get_idx(v, 0);
            json_object *results = json_object_array_get_idx(turns, ++i);
            if (!json_object_is_type(results, json_type_array) || json_object_array_length(results) != 1)
                return 0;
            const char *recipient = string_field(call, "name");
            if (!call_dsl_label(recipient)) return 0;
            fprintf(f, "<|tool_call>call:%s", recipient);
            if (!call_dsl_fields(f, json_object_object_get(call, "arguments"), 0)) return 0;
            fprintf(f, "<tool_call|><|tool_response>response:%s{value:", recipient);
            if (!call_dsl_string(f, json_object_get_string(json_object_array_get_idx(results, 0)))) return 0;
            fputs("}<tool_response|>", f);
            continued = 1;
        } else {
            const char *text = json_object_get_string(v);
            if (!text || ((i & 1) && strstr(text, "<|channel>"))) return 0;
            wire_text(f, text, 0);
            fputs("<turn|>\n", f);
            continued = 0;
        }
    }
    if (!continued) fputs("<|turn>model\n", f);
    return 1;
}

static json_object *call_dsl_call(json_object *defs, const char **cursor) {
    char name[65], key[65];
    const char *p = *cursor;
    if (!consume(&p, "<|tool_call>call:") || !read_label(&p, name, "{") || !call_dsl_label(name))
        return NULL;
    json_object *fn = json_object_object_get(defs, name);
    if (!fn) return NULL;
    json_object *args = json_object_new_object();
    p = tool_space(p);
    while (*p != '}') {
        if (!read_label(&p, key, ":") || !call_dsl_label(key) || json_object_object_get_ex(args, key, NULL))
            goto bad;
        p = tool_space(p);
        if (consume(&p, GQUOTE)) {
            const char *end = strstr(p, GQUOTE);
            if (!end) goto bad;
            json_object_object_add(args, key, json_object_new_string_len(p, (int)(end - p)));
            p = end + sizeof(GQUOTE) - 1;
        } else {
            size_t n = strcspn(p, ",} \t\r\n");
            if (!n || n > 128 || !parameter(fn, args, key, p, n) ||
                json_object_is_type(json_object_object_get(args, key), json_type_string)) goto bad;
            p += n;
        }
        p = tool_space(p);
        if (*p == '}') break;
        if (!consume(&p, ",")) goto bad;
        p = tool_space(p);
        if (*p == '}') goto bad;
    }
    if (!consume(&p, "}<tool_call|>")) goto bad;
    p = tool_space(p);
    consume(&p, "<|tool_response>");
    if (*tool_space(p)) goto bad;
    json_object *call = json_object_new_object();
    json_object_object_add(call, "name", json_object_new_string(name));
    json_object_object_add(call, "arguments", args);
    *cursor = tool_space(p);
    return call;
bad:
    json_object_put(args);
    return NULL;
}
#undef GQUOTE
