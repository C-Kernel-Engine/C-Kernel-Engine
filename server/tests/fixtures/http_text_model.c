/* Test the native host/session boundary. One ASCII byte per token, always emit x. */
#include "ck_model_abi_v8.h"
#include <string.h>
#include <unistd.h>

#ifdef GENERATED_CHAT
#define CONTEXT 1024
#else
#define CONTEXT 64
#endif
static int active;
static int32_t ids[CONTEXT];
static float logits[128] = {['x'] = 1.0f};
static const uint64_t caps = CK_MODEL_CAP_INIT | CK_MODEL_CAP_AUTOREGRESSIVE_DECODE |
    CK_MODEL_CAP_TEXT_ENCODE | CK_MODEL_CAP_TOKEN_DECODE |
    CK_MODEL_CAP_CHAT_FORMAT | CK_MODEL_CAP_STOP_TOKENS;
uint32_t ck_model_get_abi_version(void) { return CK_MODEL_ABI_V8_VERSION; }
uint64_t ck_model_get_capabilities(void) { return caps; }
int ck_model_get_runtime_descriptor(CKModelRuntimeDescriptorV8 *out, size_t size) {
    if (size < sizeof(*out)) return -1;
    *out = (CKModelRuntimeDescriptorV8){.struct_size=sizeof(*out),
        .abi_version=CK_MODEL_ABI_V8_VERSION, .capabilities=caps,
        .artifact_role=CK_MODEL_ROLE_DECODER, .context_length=CONTEXT, .vocab_size=128};
    return 0;
}
int ck_model_init(const char *path) { return path ? 0 : -1; }
void ck_model_free(void) {}
int ck_model_get_context_window(void) { return CONTEXT; }
int ck_model_get_vocab_size(void) { return 128; }
int ck_model_get_active_tokens(void) { return active; }
int ck_model_get_logits_stride(void) { return 0; }
float *ck_model_get_logits(void) { return logits; }
int ck_model_kv_cache_enable(int count) { return count == CONTEXT ? 0 : -1; }
void ck_model_kv_cache_reset(void) { active = 0; }
int ck_model_forward(float *output) { return 0; }
int ck_model_embed_tokens(const int32_t *tokens, int count) { if (count == 4) usleep(300000); active += count; return 0; }
int ck_model_decode(int32_t token, float *output) { active++; return 0; }
int ck_model_can_encode_text(void) { return 1; }
#ifndef GENERATED_CHAT
int ck_model_has_chat_template(void) { return 1; }
#endif
int ck_model_is_stop_token(int32_t id) { return id == 0; }
#ifndef GENERATED_CHAT
int ck_model_format_chat(const char *system, const char *text, char *out, int cap) {
    int n = (int)strlen(text);
    if (out && cap > n) memcpy(out, text, n+1);
    return n;
}
#endif
int ck_model_encode_prompt_ids(const char *text, int length, int32_t *out, int cap) {
    int n = (int)strlen(text);
    if (n > cap) return -1;
    for (int i = 0; i < n; i++) out[i] = text[i];
    return n;
}
int ck_model_encode_text(const char *s, int n) { return ck_model_encode_prompt_ids(s, n, ids, CONTEXT); }
const int32_t *ck_model_get_token_buffer(void) { return ids; }
int ck_model_decode_tokens(const int32_t *tokens, int count, char *text, int capacity) {
    if (capacity <= count) return -1;
    memset(text, 'x', count);
    text[count] = 0;
    return count;
}
