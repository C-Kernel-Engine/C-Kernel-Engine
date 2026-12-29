/* Test the native host/session boundary. One ASCII byte per token, always emit x. */
#include "ck_model_abi_v8.h"
#include <string.h>
#include <unistd.h>

#ifdef GENERATED_CHAT
#define CONTEXT 1024
#else
#define CONTEXT 64
#endif
static int initial, *cursor = &initial;
#define active (*cursor)
static int32_t ids[CONTEXT];
static float logits[128] = {['x'] = 1.0f};
static const uint64_t caps = CK_MODEL_CAP_INIT | CK_MODEL_CAP_AUTOREGRESSIVE_DECODE |
    CK_MODEL_CAP_TEXT_ENCODE | CK_MODEL_CAP_TOKEN_DECODE |
    CK_MODEL_CAP_SEQUENCE_STATE_SWITCH | CK_MODEL_CAP_BATCH_DECODE_TWO_ROWS |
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
int ck_model_forward(float *output) {
    if (output) memcpy(output, logits, sizeof logits);
    return 0;
}
int ck_model_embed_tokens(const int32_t *tokens, int count) { if (count == 4) usleep(300000); active += count; return 0; }
int ck_model_decode(int32_t token, float *output) { active++;
    if (cursor != &initial) usleep(10000);
    return ck_model_forward(output); }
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

int ck_model_get_num_stop_tokens(void) { return 1; }
const int32_t *ck_model_get_stop_tokens(void) { static int32_t eos = 0; return &eos; }
int ck_model_sequence_state_requirements(size_t *n, size_t *align) {
    *n = *align = 64;
    return 0;
}
uint64_t ck_model_sequence_state_default(void) { return (uintptr_t)&initial; }
int ck_model_sequence_state_create(void *arena, size_t bytes, uint64_t *handle) {
    if (bytes < 64) return -1;
    *handle = (uintptr_t)arena;
    memset(arena, 0, bytes);
    return 0;
}
int ck_model_sequence_state_activate(uint64_t handle) {
    cursor = (int *)(uintptr_t)handle;
    return 0;
}
int ck_model_sequence_state_destroy(uint64_t handle) { return 0; }
int ck_model_batch_decode_workspace(size_t *n, size_t *align) {
    return ck_model_sequence_state_requirements(n, align);
}
int ck_model_decode_batch2(const CKModelBatchDecodeRowV8 *rows, size_t n,
                           void *work, size_t bytes) {
    if (n != 2 || rows[0].sequence_handle == rows[1].sequence_handle) return -1;
    for (int i = 0; i < 2; ++i) {
        ck_model_sequence_state_activate(rows[i].sequence_handle);
        if (active != rows[i].position) return -1;
        ck_model_decode(rows[i].token, rows[i].logits);
    }
    return 0;
}
int ck_model_prefill_append_row_group(void) { return 1; }
int ck_model_decode_prefill_phase(int32_t token, float *out) {
    return ck_model_decode(token, out);
}
int ck_model_decode_batch2_mixed_prefill(const CKModelBatchDecodeRowV8 *rows,
        size_t n, void *work, size_t bytes, uint32_t slot) {
    return ck_model_decode_batch2(rows, n, work, bytes);
}
