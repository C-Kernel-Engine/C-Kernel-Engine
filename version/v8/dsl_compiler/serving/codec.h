/* Compiled in the generated model translation unit only. */
#include "ck_serving_v8.h"
#include "serving/validation.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <time.h>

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
    fputs(ck_tools_before, f);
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
    fputs(ck_tools_after, f);
    if (fclose(f)) {
        free(buf);
        return NULL;
    }
    return buf;
}

static const char *tool_space(const char *s) {
    while (isspace((unsigned char)*s))
        s++;
    return s;
}

#include "grammar.h"

/* Only a complete, declared call after an optional closed reasoning span
 * may cause a structured event. Never promote a substring of prose. */
static json_object *tool_parse(ToolWire wire, json_object *defs, const char *text, int multiple) {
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
            if (!consume(&p, ck_call_open)) goto bad;
            call = tool_json(p, strlen(p), &p);
            if (!call) goto bad;
            p = tool_space(p);
            if (!consume(&p, ck_call_close)) {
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
        json_object_array_add(calls, call);
    } while (batch ? json_object_array_length(calls) < json_object_array_length(batch) : *p);
    json_object_put(batch);
    return calls;
bad:
    json_object_put(batch);
    json_object_put(calls);
    return NULL;
}

/* Rebuild alternating text turns only for codecs using the generated chat
 * formatter. Keep the exact argument bytes the client supplied for replay. */
static char *render_tagged(json_object *defs, json_object *ordered, const char *system,
                           json_object *turns) {
    size_t count = json_object_array_length(turns);
    if (!count || count > 255 || !(count & 1)) return NULL;
    char *owned[255] = {0}, *result = NULL;
    const char *texts[255];
    char *instructions = tool_system(defs, ordered, system);
    if (!instructions) return NULL;
    size_t bytes = strlen(instructions);
    for (size_t i = 0; i < count; i++) {
        json_object *turn = json_object_array_get_idx(turns, i);
        if (json_object_is_type(turn, json_type_array)) {
            size_t size = 0;
            FILE *f = open_memstream(&owned[i], &size);
            if (!f) goto done;
            for (size_t j = 0; j < json_object_array_length(turn); j++) {
                json_object *entry = json_object_array_get_idx(turn, j);
                if (j) fputc('\n', f);
                if (i & 1)
                    fprintf(f, "%s\n{\"name\": \"%s\", \"arguments\": %s}\n%s",
                            ck_call_open, string_field(entry, "name"),
                            string_field(entry, "raw_arguments"), ck_call_close);
                else
                    fprintf(f, "%s\n%s\n%s", ck_result_open, json_object_get_string(entry), ck_result_close);
            }
            int failed = ferror(f);
            if (fclose(f) || failed) goto done;
            texts[i] = owned[i];
        } else {
            if (!json_object_is_type(turn, json_type_string)) goto done;
            texts[i] = json_object_get_string(turn);
        }
        bytes += strlen(texts[i]);
        if (bytes > 4 * 1024 * 1024) goto done;
    }
    int size = ck_model_format_turns(instructions, texts, (int)count, NULL, 0);
    if (size <= 0 || size > 4 * 1024 * 1024) goto done;
    result = malloc((size_t)size + 1);
    if (result && ck_model_format_turns(instructions, texts, (int)count, result, size+1) != size) {
        free(result);
        result = NULL;
    }
done:
    free(instructions);
    for (size_t i = 0; i < count; i++) free(owned[i]);
    return result;
}

static char *ck_render_tools(json_object *defs, json_object *ordered, const char *system,
                             json_object *turns, int *private_prefix) {
    *private_prefix = 0;
    if (CK_SELECTED_CODEC == CHATML_JSON) return render_tagged(defs, ordered, system, turns);
    return wire_prompt(CK_SELECTED_CODEC, defs, ordered, system, turns, private_prefix);
}

static json_object *ck_finish_tools(json_object *defs, char *text, size_t *length,
                                    int private_prefix, int complete, int multiple) {
    if (strlen(text) != *length) {
        text[0] = 0;
        *length = 0;
        return NULL;
    }
    if (private_prefix) {
        const char *end = strstr(text, "</think>");
        const char *visible = end ? tool_space(end + 8) : NULL;
        *length = visible ? strlen(visible) : 0;
        if (*length) memmove(text, visible, *length);
        text[*length] = 0;
    }
    json_object *calls = complete ? tool_parse(CK_SELECTED_CODEC, defs, text, multiple) : NULL;
    if (!calls && CK_SELECTED_CODEC == MUSE_ATEM) muse_visible_text(text, length);
    return calls;
}
