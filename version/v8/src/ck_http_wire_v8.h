/* Native wire adapters selected only by a generated protocol declaration. */
#include "ck_http_tool_templates_v8.h"

typedef enum { WIRE_NONE, CHATML_JSON, QWEN_XML, CODE_RAW, CODE_XML, NEMOTRON_ARRAY, MUSE_ATEM, GEMMA_DSL } ToolWire;

static ToolWire tool_wire(CKSessionV8 *session) {
    const char *id = ck_session_v8_tool_protocol(session);
    if (!id) return WIRE_NONE;
    if (!strcmp(id, "gemma4_dsl_v1")) return GEMMA_DSL;
    if (!strcmp(id, "chatml_json_v1")) return CHATML_JSON;
    if (!strcmp(id, qwen_code_xml_id)) return CODE_XML;
    if (!strcmp(id, qwen_code_xml_raw_v2_id)) return CODE_RAW;
    if (!strcmp(id, qwen_xml_id)) return QWEN_XML;
    if (!strcmp(id, nemotron_toolcall_v1_id)) return NEMOTRON_ARRAY;
    if (!strcmp(id, muse_atem_v1_id)) return MUSE_ATEM;
    return WIRE_NONE;
}

static int consume(const char **p, const char *literal) {
    size_t n = strlen(literal);
    if (strncmp(*p, literal, n)) return 0;
    *p += n;
    return 1;
}

static int read_label(const char **p, char label[65], const char *end) {
    size_t n = strspn(*p, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-");
    if (!n || n > 64) return 0;
    memcpy(label, *p, n);
    label[n] = 0;
    *p += n;
    return consume(p, end);
}

/* A numeric-looking path or identifier remains a string. Only a declared
 * non-string parameter permits decoding JSON scalars or containers. */
static int parameter(json_object *fn, json_object *args, const char *key,
                     const char *value, size_t size) {
    if (json_object_object_get_ex(args, key, NULL)) return 0;
    json_object *params = json_object_object_get(fn, "parameters");
    json_object *props = json_object_object_get(params, "properties");
    const char *type = string_field(json_object_object_get(props, key), "type");
    if (!type || !strcmp(type, "string")) {
        json_object_object_add(args, key, json_object_new_string_len(value, (int)size));
        return 1;
    }
    char *raw = strndup(value, size);
    if (!raw) return 0;
    struct json_tokener *tok = json_tokener_new();
    if (!tok) { free(raw); return 0; }
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT);
    json_object *v = json_tokener_parse_ex(tok, raw, (int)size + 1);
    int ok = json_tokener_get_error(tok) == json_tokener_success && intact_json(raw, size, v) &&
        ((!strcmp(type, "integer") && json_object_is_type(v, json_type_int)) ||
         (!strcmp(type, "number") && (json_object_is_type(v, json_type_int) ||
                                      json_object_is_type(v, json_type_double)) &&
          isfinite(json_object_get_double(v))) ||
         (!strcmp(type, "boolean") && json_object_is_type(v, json_type_boolean)) ||
         (!strcmp(type, "array") && json_object_is_type(v, json_type_array)) ||
         (!strcmp(type, "object") && json_object_is_type(v, json_type_object)) ||
         (!strcmp(type, "null") && !v));
    json_tokener_free(tok);
    free(raw);
    if (ok) json_object_object_add(args, key, v);
    else json_object_put(v);
    return ok;
}

static int code_wire(ToolWire wire) {
    return wire == CODE_RAW || wire == CODE_XML;
}

/* Legacy envelopes use XML character data. Keep this bounded to the
 * predefined entities, with no DTD, nested markup or external resources. */
static int xml_parameter(json_object *fn, json_object *args, const char *key,
                         const char *p, const char *end) {
    char *decoded = malloc((size_t)(end - p) + 1);
    if (!decoded) return 0;
    size_t n = 0;
    while (p < end) {
        if (*p == '<' || (end - p >= 3 && !memcmp(p, "]]>", 3))) goto bad;
        if (*p == '\r') {
            if (++p < end && *p == '\n') ++p;
            decoded[n++] = '\n';
        } else if (*p != '&') decoded[n++] = *p++;
        else if (consume(&p, "&amp;")) decoded[n++] = '&';
        else if (consume(&p, "&lt;")) decoded[n++] = '<';
        else if (consume(&p, "&gt;")) decoded[n++] = '>';
        else if (consume(&p, "&quot;")) decoded[n++] = '"';
        else if (consume(&p, "&apos;")) decoded[n++] = 39;
        else goto bad;
    }
    decoded[n] = 0;
    int ok = parameter(fn, args, key, decoded, n);
    free(decoded);
    return ok;
bad:
    free(decoded);
    return 0;
}

static json_object *tagged_call(ToolWire wire, json_object *defs, const char **cursor) {
    const char *p = *cursor;
    char name[65], recipient[65], key[65];
    int atem = wire == MUSE_ATEM;
    int code = code_wire(wire);
    if (code) {
        if (wire == CODE_RAW && strncmp(p, "<function_calls>", 16)) {
            const char *start = strstr(p, "<function_calls>");
            if (!start || start - p < 2 || start - p > 1024 ||
                memcmp(start - 2, "\n\n", 2) || strcspn(p, "<>`") != (size_t)(start - p) ||
                strstr(start + 1, "<function_calls")) return NULL;
            p = start;
        }
        if (!consume(&p, "<function_calls>")) return NULL;
        p = tool_space(p);
        if (!consume(&p, "<invoke name=\"") || !read_label(&p, name, "\">")) return NULL;
    } else if (atem) {
        consume(&p, "<|start|>assistant");
        p = tool_space(p);
        if (!consume(&p, "to=") || !read_label(&p, recipient, "<|message|>") ||
            !consume(&p, "<atem:function_calls>")) return NULL;
        p = tool_space(p);
        if (!consume(&p, "<atem:invoke name=\"") || !read_label(&p, name, "\">") ||
            strcmp(name, recipient)) return NULL;
    } else {
        if (!consume(&p, "<tool_call>")) return NULL;
        p = tool_space(p);
        if (!consume(&p, "<function=") || !read_label(&p, name, ">")) return NULL;
    }
    if (code && !isalpha((unsigned char)name[0]) && name[0] != '_') return NULL;
    json_object *fn = json_object_object_get(defs, name);
    if (!fn) return NULL;
    json_object *args = json_object_new_object();
    for (;;) {
        p = tool_space(p);
        if (!consume(&p, atem ? "<atem:parameter name=\"" : code ? "<parameter name=\"" : "<parameter=")) break;
        if (!read_label(&p, key, atem || code ? "\">" : ">")) goto bad;
        if (code && !isalpha((unsigned char)key[0]) && key[0] != '_') goto bad;
        const char *close = atem ? "</atem:parameter>" : "</parameter>";
        const char *end = strstr(p, close);
        if (!end) goto bad;
        if (wire == CODE_XML) {
            if (!xml_parameter(fn, args, key, p, end)) goto bad;
            p = end + strlen(close);
            continue;
        }
        if (code) {
            const char *markers[] = {"<parameter ", "</invoke>", "</function_calls>", "<invoke ", "<function_calls>"};
            for (size_t i = 0; i < sizeof markers / sizeof markers[0]; ++i) {
                const char *nested = strstr(p, markers[i]);
                if (nested && nested < end) goto bad;
            }
        }
        if (!atem && !code && p < end && *p == '\n') p++;
        size_t n = end - p;
        if (!atem && !code && n && p[n-1] == '\n') n--;
        if (!parameter(fn, args, key, p, n)) goto bad;
        p = end + strlen(close);
    }
    if (!consume(&p, atem ? "</atem:invoke>" : code ? "</invoke>" : "</function>")) goto bad;
    p = tool_space(p);
    if (!consume(&p, atem ? "</atem:function_calls>" : code ? "</function_calls>" : "</tool_call>")) goto bad;
    if (code && *tool_space(p)) goto bad;
    if (atem) {
        if (consume(&p, "<|eom|>")) {
            if (strncmp(p, "<|start|>assistant ", sizeof("<|start|>assistant ") - 1)) goto bad;
        } else {
            if (!consume(&p, "<|eot|>")) consume(&p, "<|end_of_text|>");
            if (*tool_space(p)) goto bad;
        }
    }
    json_object *call = json_object_new_object();
    json_object_object_add(call, "name", json_object_new_string(name));
    json_object_object_add(call, "arguments", args);
    *cursor = tool_space(p);
    return call;
bad:
    json_object_put(args);
    return NULL;
}

static json_object *array_calls(const char *p) {
    if (!consume(&p, "<TOOLCALL>")) return NULL;
    struct json_tokener *tok = json_tokener_new();
    if (!tok) return NULL;
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT | JSON_TOKENER_ALLOW_TRAILING_CHARS);
    json_object *a = json_tokener_parse_ex(tok, p, (int)strlen(p));
    int intact = intact_json(p, json_tokener_get_parse_end(tok), a);
    p = tool_space(p + json_tokener_get_parse_end(tok));
    json_tokener_free(tok);
    if (!intact || !json_object_is_type(a, json_type_array) || !json_object_array_length(a) ||
        json_object_array_length(a) > CK_CHAT_MAX_CALLS ||
        !consume(&p, "</TOOLCALL>") || *tool_space(p)) goto bad;
    for (size_t i = 0; i < json_object_array_length(a); ++i) {
        json_object *fn = json_object_array_get_idx(a, i);
        if (!json_object_is_type(fn, json_type_object)) goto bad;
        const char *s = string_field(fn, "arguments");
        if (s) {
            json_object *v = tool_json(s, strlen(s), NULL);
            if (!v) goto bad;
            json_object_object_add(fn, "arguments", v);
        }
    }
    return a;
bad:
    json_object_put(a);
    return NULL;
}

/* Match the Python Responses FunctionTool field order and default values. */
static void wire_schema(FILE *f, const char *name, json_object *fn, int atem) {
    json_object *obj = json_object_new_object();
    json_object_object_add(obj, "name", json_object_new_string(name));
    if (atem) json_object_object_add(obj, "description", json_object_get(json_object_object_get(fn, "description")));
    json_object_object_add(obj, "parameters", json_object_get(json_object_object_get(fn, "parameters")));
    if (!atem) {
        json_object_object_add(obj, "strict", json_object_new_boolean(0));
        json_object_object_add(obj, "type", json_object_new_string("function"));
        json_object_object_add(obj, "allowed_callers", NULL);
        json_object_object_add(obj, "defer_loading", NULL);
        json_object_object_add(obj, "description", json_object_get(json_object_object_get(fn, "description")));
        json_object_object_add(obj, "output_schema", NULL);
    }
    tool_schema_json(f, obj);
    json_object_put(obj);
}

static void wire_text(FILE *f, const char *s, int strip_markers) {
    /* Stream once, dropping leading and trailing whitespace after markers. */
    int started = 0;
    const char *pending = NULL;
    while (*s) {
        if (strip_markers && (!strncmp(s, "/think", 6) || !strncmp(s, "/no_think", 9))) {
            s += s[1] == 'n' ? 9 : 6;
            continue;
        }
        if (isspace((unsigned char)*s)) {
            if (started && !pending) pending = s;
        } else {
            if (pending) {
                for (; pending < s; ++pending)
                    if (isspace((unsigned char)*pending)) fputc(*pending, f);
                pending = NULL;
            }
            started = 1;
            fputc(*s, f);
        }
        ++s;
    }
}

static int wire_system(FILE *f, ToolWire wire, json_object *defs, json_object *chat, const char *system) {
    if (wire == QWEN_XML || code_wire(wire)) {
        fputs(code_wire(wire) ? code_xml_before : qwen_xml_before, f);
        size_t i = 0;
        json_object_object_foreach(defs, name, fn) {
            if (i) fputc('\n', f);
            if (chat) tool_schema_json(f, json_object_array_get_idx(chat, i));
            else wire_schema(f, name, fn, 0);
            ++i;
        }
        if (code_wire(wire)) {
            fputs(code_xml_after, f);
            if (system) fprintf(f, "<|im_start|>system\n%s<|im_end|>\n", system);
            return 1;
        }
        fputs(qwen_xml_after, f);
        if (system && *tool_space(system)) { fputs("\n\n", f); wire_text(f, system, 0); }
        fputs("<|im_end|>\n", f);
    } else if (wire == NEMOTRON_ARRAY) {
        fputs("<SPECIAL_10>System\n", f);
        long start = ftell(f);
        if (system) wire_text(f, system, 1);
        if (ftell(f) > start) fputs("\n\n", f);
        fputs(nemotron_toolcall_v1_before, f);
        int i = 0;
        json_object_object_foreach(defs, name, fn) {
            if (i++) fputs(", ", f);
            wire_schema(f, name, fn, 0);
        }
        fputs(nemotron_toolcall_v1_after, f);
    } else {
        fputs("<|begin_of_text|><|start|>system<|message|>", f);
        if (system) {
            if (strcasestr(system, "reasoning effort")) return 0;
            fputs(system, f);
        } else {
            time_t now = time(NULL);
            struct tm tm;
            char date[16];
            if (!localtime_r(&now, &tm) || !strftime(date, sizeof date, "%Y-%m-%d", &tm)) return 0;
            fprintf(f, "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\nCurrent date: %s.", date);
        }
        if (!system || !strcasestr(system, "reasoning strength"))
            fputs("\n\nReasoning strength: high.", f);
        fprintf(f, "\n\n%s// Tool metadata\n", muse_atem_v1_before);
        json_object *names = json_object_new_object();
        json_object_object_foreach(defs, key, value) {
            (void)value;
            char ns[65];
            size_t n = strcspn(key, ".");
            memcpy(ns, key, n);
            ns[n] = 0;
            if (!json_object_object_get_ex(names, ns, NULL)) {
                json_object_object_add(names, ns, NULL);
                fprintf(f, "{\"name\": \"%s\", \"description\": ", ns);
                json_object *desc = json_object_object_get(value, "_description");
                if (desc) tool_schema_json(f, desc);
                else fputs("\"\"", f);
                fputs("}\n", f);
            }
        }
        fputs("// Function schemas", f);
        json_object_object_foreach(defs, name, fn) {
            fputc('\n', f);
            wire_schema(f, name, fn, 1);
        }
        fprintf(f, "%s# Valid recipients: \"self\", ", muse_atem_v1_after);
        json_object_object_foreach(names, recipient, ignored) {
            (void)ignored;
            fprintf(f, "\"%s.*\", ", recipient);
        }
        json_object_put(names);
        fputs("\"user\".<|eot|>", f);
    }
    return 1;
}

static int wire_exchange(FILE *f, ToolWire wire, json_object *calls, json_object *results) {
    size_t count = json_object_array_length(calls);
    if (code_wire(wire)) {
        if (count != 1) return 0;
        json_object *call = json_object_array_get_idx(calls, 0);
        fprintf(f, "<|im_start|>assistant\n{\"name\":\"%s\",\"arguments\":", string_field(call, "name"));
        tool_schema_json(f, json_object_object_get(call, "arguments"));
        fprintf(f, "}<|im_end|>\n<|im_start|>user\nTool result: %s<|im_end|>\n",
                json_object_get_string(json_object_array_get_idx(results, 0)));
        return 1;
    }
    int atem = wire == MUSE_ATEM, array = wire == NEMOTRON_ARRAY;
    if (array) fputs("<SPECIAL_11>Assistant\n<TOOLCALL>[", f);
    else if (!atem) fputs("<|im_start|>assistant\n<think>\n\n</think>\n\n", f);
    for (size_t i = 0; i < count; ++i) {
        json_object *call = json_object_array_get_idx(calls, i);
        const char *name = string_field(call, "name");
        json_object *args = json_object_object_get(call, "arguments");
        if (array) {
            fprintf(f, "%s{\"name\": \"%s\", \"arguments\": ", i ? ", " : "", name);
            tool_schema_json(f, args);
            fputc('}', f);
            continue;
        }
        if (atem)
            fprintf(f, "<|start|>assistant to=%s<|message|><atem:function_calls>\n<atem:invoke name=\"%s\">\n", name, name);
        else fprintf(f, "%s<tool_call>\n<function=%s>\n", i ? "\n" : "", name);
        json_object_object_foreach(args, key, val) {
            if (!tool_name(key)) return 0;
            fprintf(f, atem ? "<atem:parameter name=\"%s\">" : "<parameter=%s>\n", key);
            if (json_object_is_type(val, json_type_string)) {
                const char *text = string_field(args, key);
                if (!text || strstr(text, atem ? "</atem:parameter>" : "</parameter>")) return 0;
                fputs(text, f);
            } else tool_schema_json(f, val);
            fputs(atem ? "</atem:parameter>\n" : "\n</parameter>\n", f);
        }
        if (atem) fprintf(f, "</atem:invoke>\n</atem:function_calls>%s", i+1<count ? "<|eom|>" : "<|eot|>");
        else fputs("</function>\n</tool_call>", f);
    }
    if (array) fputs("]</TOOLCALL>\n<SPECIAL_12>\n<SPECIAL_11>User\n<TOOL_RESPONSE>[", f);
    else if (!atem) fputs("<|im_end|>\n<|im_start|>user", f);
    for (size_t i = 0; i < count; ++i) {
        const char *text = json_object_get_string(json_object_array_get_idx(results, i));
        if (atem) {
            const char *name = string_field(json_object_array_get_idx(calls, i), "name");
            fprintf(f, "<|start|>tool %s<|message|><tool_output name=\"%s\">\n%s\n</tool_output><|eot|>", name, name, text);
        } else if (array) fprintf(f, "%s%s", i ? ", " : "", text);
        else fprintf(f, "\n<tool_response>\n%s\n</tool_response>", text);
    }
    if (array) fputs("]</TOOL_RESPONSE>\n", f);
    else if (!atem) fputs("<|im_end|>\n", f);
    return 1;
}

#include "ck_http_gemma_v8.h"

static char *wire_prompt(ToolWire wire, json_object *defs, json_object *chat,
                         const char *system, json_object *turns, int *open_think) {
    size_t size = 0;
    char *buf = NULL;
    FILE *f = open_memstream(&buf, &size);
    if (!f) return NULL;
    if (wire == GEMMA_DSL) {
        int ok = gemma_prompt(f, defs, system, turns) && !ferror(f);
        if (fclose(f) || !ok || size > 4*1024*1024) { free(buf); return NULL; }
        return buf;
    }
    int ok = wire_system(f, wire, defs, chat, system);
    int thinking = !system || strstr(system, "/think") || !strstr(system, "/no_think");
    for (size_t i = 0; ok && i < json_object_array_length(turns); ++i) {
        json_object *v = json_object_array_get_idx(turns, i);
        if (json_object_is_type(v, json_type_array)) {
            json_object *results = json_object_array_get_idx(turns, ++i);
            ok = json_object_is_type(results, json_type_array) &&
                 json_object_array_length(results) == json_object_array_length(v) &&
                 wire_exchange(f, wire, v, results);
            continue;
        }
        const char *s = json_object_get_string(v);
        int user = !(i & 1);
        if (wire == NEMOTRON_ARRAY) {
            if (user && strstr(s, "/think")) thinking = 1;
            else if (user && strstr(s, "/no_think")) thinking = 0;
            if (!user && strstr(s, "</think>")) s = strstr(s, "</think>") + 8;
            fputs(user ? "<SPECIAL_11>User\n" : "<SPECIAL_11>Assistant\n", f);
            wire_text(f, s, user);
            fputs(user ? "\n" : "\n<SPECIAL_12>\n", f);
        } else if (code_wire(wire)) {
            fprintf(f, "<|im_start|>%s\n%s<|im_end|>\n", user ? "user" : "assistant", s);
        } else if (wire == QWEN_XML) {
            fputs(user ? "<|im_start|>user\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n", f);
            wire_text(f, s, 0);
            fputs("<|im_end|>\n", f);
        } else fprintf(f, "<|start|>%s<|message|>%s<|eot|>", user ? "user" : "assistant to=user", s);
    }
    if (wire == QWEN_XML || code_wire(wire)) fputs("<|im_start|>assistant\n<think>\n\n</think>\n\n", f);
    else if (wire == NEMOTRON_ARRAY) fprintf(f, "<SPECIAL_11>Assistant\n<think>%s", thinking ? "\n" : "</think>");
    else fputs("<|start|>assistant", f);
    *open_think = wire == NEMOTRON_ARRAY && thinking;
    if (ferror(f)) ok = 0;
    if (fclose(f) || !ok || size > 4*1024*1024) { free(buf); return NULL; }
    return buf;
}

/* The model can emit internal recipient channels. Only expose a user
 * channel as ordinary text. Never reparse its contents as a tool call. */
static void muse_visible_text(Output *out) {
    const char *p = tool_space(out->text);
    if (strncmp(p, "to=", 3) && strncmp(p, "<|start|>", 9)) return;
    size_t n = 0;
    while (*p) {
        consume(&p, "<|start|>assistant");
        p = tool_space(p);
        if (consume(&p, "to=self<|message|>")) {
            const char *end = strstr(p, "<|eom|>");
            if (!end || strstr(p, "<|start|>") != end + 7) break;
            p = end + 7;
            continue;
        }
        if (!consume(&p, "to=user<|message|>") && !consume(&p, "<|message|>")) break;
        const char *end = strstr(p, "<|");
        if (end) {
            const char *tail = end;
            if ((!consume(&tail, "<|eot|>") && !consume(&tail, "<|end_of_text|>")) ||
                *tool_space(tail)) break;
            n = end - p;
        } else n = strlen(p);
        memmove(out->text, p, n);
        break;
    }
    out->text[n] = 0;
    out->size = n;
}
