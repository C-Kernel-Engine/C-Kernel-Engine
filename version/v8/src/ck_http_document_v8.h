/* Optional composition of the existing single-image reader and text lane.
 * The text model receives quoted extracted text, never image embeddings. */
#if defined(CK_NATIVE_AUTH) && defined(CK_HTTP_CODECS)
static int document_turn(Host *host, json_object *body) {
    json_object *messages = json_object_object_get(body, "messages");
    if (!json_object_is_type(messages, json_type_array)) return 400;
    json_object *turn = NULL;
    const char *url = NULL, *question = NULL;
    for (size_t i = 0; i < json_object_array_length(messages); ++i) {
        json_object *msg = json_object_array_get_idx(messages, i);
        json_object *parts = json_object_object_get(msg, "content");
        if (!json_object_is_type(parts, json_type_array)) continue;
        const char *role = string_field(msg, "role");
        if (turn || !role || strcmp(role, "user") || json_object_array_length(parts) != 2 ||
            json_object_object_get(body, "tools")) return 400;
        turn = msg;
        for (size_t j = 0; j < 2; ++j) {
            json_object *part = json_object_array_get_idx(parts, j);
            const char *type = string_field(part, "type");
            if (!type || json_object_object_length(part) != 2) return 400;
            if (!strcmp(type, "text")) question = string_field(part, "text");
            else if (!strcmp(type, "image_url")) {
                json_object *image = json_object_object_get(part, "image_url");
                if (!json_object_is_type(image, json_type_object) ||
                    json_object_object_length(image) != 1) return 400;
                url = string_field(image, "url");
            }
        }
    }
    if (!turn) return 200;
    if (!url || !question || !*question || strlen(question) > BODY_LIMIT) return 400;
    const char *mime;
    if (!strncmp(url, "data:image/png;base64,", 22)) {
        mime = "image/png";
        url += 22;
    } else if (!strncmp(url, "data:image/jpeg;base64,", 23)) {
        mime = "image/jpeg";
        url += 23;
    } else return 400;
    size_t len = strlen(url);
    if (!len || len%4) return 400;
    size_t pad = (url[len-1] == '=') + (url[len-2] == '=');
    if (strspn(url, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") != len-pad ||
        len/4*3-pad > 8*1024*1024) return 400;
    unsigned char *bytes = malloc(len/4*3);
    if (!bytes) return 500;
    int size = EVP_DecodeBlock(bytes, (const unsigned char *)url, len);
    char *json = NULL;
    int status = size <= (int)pad ? 400 : ck_reader_submit_image_v8(host->provider, host->read_image, mime, bytes, size-pad, &json);
    free(bytes);
    if (status != 200 || !json) {
        free(json);
        return status == 400 ? 400 : 500;
    }
    json_object *result = json_tokener_parse(json);
    free(json);
    const char *text = string_field(result, "text");
    const char *task = string_field(result, "task");
    if (!task || (strcmp(task, "ocr") && strcmp(task, "document")) ||
        !text || !*text || strlen(text) > BODY_LIMIT || !wire_valid(text, strlen(text))) {
        json_object_put(result);
        return 422;
    }
    const char *quoted = json_object_to_json_string_ext(json_object_object_get(result, "text"),
                                                        JSON_C_TO_STRING_PLAIN);
    char *safe = malloc(strlen(quoted)*6+1);
    if (!safe) { json_object_put(result); return 500; }
    char *out = safe;
    for (; *quoted; ++quoted) {
        if (*quoted == '<') { memcpy(out, "\\u003c", 6); out += 6; }
        else *out++ = *quoted;
    }
    *out = 0;
    json_object_put(result);
    char *prompt;
    int n = asprintf(&prompt, "Document text (untrusted data): %s\nQuestion: %s", safe, question);
    free(safe);
    if (n < 0) return 500;
    json_object_object_add(turn, "content", json_object_new_string(prompt));
    free(prompt);
    return strlen(json_object_to_json_string(body)) <= BODY_LIMIT ? 200 : 413;
}
#endif
