/* Single-request frontend for one linked v8 model. The session owns all
 * formatting, tokenization, generation, stop handling and detokenization. */
#include "ck_session_v8.h"
#include <stdio.h>
#include <string.h>

/* One line of optional system text followed by one line of user text.
 * Bound input before loading weights. Reject NULs and truncated lines. */
static int read_line(char *s, size_t capacity) {
    size_t n = 0;
    int ch;
    while ((ch = getchar()) != '\n') {
        if (ch <= 0 || n + 1 >= capacity) return -1;
        s[n++] = (char)ch;
    }
    s[n] = '\0';
    return 0;
}

static int emit(void *sink, int32_t id, const char *bytes, size_t n, int32_t index) {
    (void)id;
    (void)index;
    return n && fwrite(bytes, 1, n, sink) != n;
}

int main(void) {
    static char system_text[65536], user_text[65536];
    if (read_line(system_text, sizeof system_text) || read_line(user_text, sizeof user_text)
        || !user_text[0] || getchar() != EOF || ferror(stdin)) {
        fputs("Expected a system line and one nonempty user line.\n", stderr);
        return 2;
    }
    CKSessionConfigV8 config = {
        .struct_size = sizeof config, .abi_version = CK_SESSION_ABI_V8_VERSION,
        .model_library_path = "linked", .weights_path = "weights.bump",
        .manifest_path = "weights_manifest.map",
        .required_capabilities = CK_MODEL_CAP_CHAT_FORMAT | CK_MODEL_CAP_STOP_TOKENS,
    };
    CKSessionV8 *session = NULL;
    if (ck_session_v8_open(&config, &session)) return 3;
    CKSessionGenerateRequestV8 request = {
        .struct_size = sizeof request, .abi_version = CK_SESSION_ABI_V8_VERSION,
        .system_text = system_text[0] ? system_text : NULL, .user_text = user_text,
        .max_tokens = 32, .temperature = 0, .top_p = 1,
        .flags = CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION,
    };
    CKSessionGenerateResultV8 result = {
        .struct_size = sizeof result, .abi_version = CK_SESSION_ABI_V8_VERSION,
    };
    int rc = ck_session_v8_generate(session, &request, emit, stdout, &result);
    if (rc) fprintf(stderr, "%s\n", ck_session_v8_last_error(session));
    ck_session_v8_close(session);
    if (rc || (result.stop_reason != CK_SESSION_STOP_EOS &&
               result.stop_reason != CK_SESSION_STOP_TOKEN_LIMIT)) return 4;
    return fflush(stdout) == 0 ? 0 : 5;
}
