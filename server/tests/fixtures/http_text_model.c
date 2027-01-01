/* Test the native host/session boundary. One ASCII byte per token, always emit x. */
#include "ck_model_abi_v8.h"
#include <string.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef GENERATED_CHAT
#ifdef SCRIPTED_CALL
#define CONTEXT 4096
#else
#define CONTEXT 1024
#endif
#else
#define CONTEXT 64
#endif
static int initial, *cursor = &initial;
#define active (*cursor)
static int32_t ids[CONTEXT];
static float logits[128] = {['x'] = 1.0f};
static const uint64_t caps = CK_MODEL_CAP_INIT | CK_MODEL_CAP_AUTOREGRESSIVE_DECODE |
    CK_MODEL_CAP_TEXT_ENCODE | CK_MODEL_CAP_TOKEN_DECODE |
#ifdef TEST_CHECKPOINT
    CK_MODEL_CAP_SEQUENCE_CHECKPOINT |
#endif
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
#ifdef APPEND_ONLY_KV
int ck_model_rewind_kv_prefix(int expected, int keep) {
    if (expected != active || keep <= 0 || keep >= expected) return -1;
    active = keep;
    return 0;
}
#endif
int ck_model_get_logits_stride(void) { return 0; }
float *ck_model_get_logits(void) { return logits; }
#ifdef SCRIPTED_CALL
static const char *script;
static size_t step;
#ifdef SCRIPTED_BATCH
static int prompt_rows;
#endif
static void scripted_logits(void) {
    memset(logits,0,sizeof logits);
    logits[(unsigned char)script[step]]=1;
}
#endif
int ck_model_kv_cache_enable(int count) { return count == CONTEXT ? 0 : -1; }
void ck_model_kv_cache_reset(void) { active = 0; }
int ck_model_forward(float *output) {
    if (output) memcpy(output, logits, sizeof logits);
    return 0;
}
int ck_model_embed_tokens(const int32_t *tokens, int count) { if (count == 4) usleep(300000); active += count; return 0; }
int ck_model_decode(int32_t token, float *output) { active++;
#ifdef SCRIPTED_CALL
#ifdef SCRIPTED_BATCH
    if (active > prompt_rows)
#endif
    if (script[step]) ++step;
    scripted_logits();
#endif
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
#ifdef SCRIPTED_CALL
#ifdef CAPTURE_RENDER
    FILE *capture = fopen("rendered", "wb");
    if (!capture) return -1;
    size_t written = fwrite(text, 1, strlen(text), capture);
    if (fclose(capture) || written != strlen(text)) return -1;
#endif
#ifdef FILE_CALL
    static char replay[1024];
    FILE *source = fopen("output", "rb");
    if (!source) return -1;
    size_t count = fread(replay, 1, sizeof replay - 1, source);
    fclose(source);
    replay[count] = 0;
    script = replay;
#else
    if (!strstr(text,"<tools>") || !strstr(text,"lookup")) return -1;
    script = strstr(text,"<tool_response>\nanswer\n</tool_response>") ? "done" :
        "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"n\":3}}\n</tool_call>";
    if (strstr(text,"group request") && !strstr(text,"<tool_response>"))
        script="<tool_call>{\"name\":\"lookup\",\"arguments\":{\"n\":1}}</tool_call>\n"
               "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"n\":2}}</tool_call>";
    if (strstr(text,"bad group"))
        script="<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>"
               "<tool_call>{\"name\":\"unknown\",\"arguments\":{}}</tool_call>";
    if (strstr(text,"source excerpt"))
        script="<tool_call>{\"name\":\"lookup\",\"arguments\":{\"text\":\"literal </tool_call> in code\"}}</tool_call>";
    if (strstr(text,"premature verdict"))
        script="<tool_call>{\"name\":\"lookup\",\"arguments\":{}}</tool_call>\nPASS";
    if (strstr(text,"bad suffix"))
        script="<tool_call>{\"name\":\"lookup\",\"arguments\":{}} extra</tool_call>";
#endif
    step=0;
#ifdef SCRIPTED_BATCH
    prompt_rows = (int)strlen(text);
#endif
    scripted_logits();
#endif
    int n = (int)strlen(text);
    if (n > cap) return -1;
    for (int i = 0; i < n; i++) out[i] = (unsigned char)text[i];
    return n;
}
int ck_model_encode_text(const char *s, int n) { return ck_model_encode_prompt_ids(s, n, ids, CONTEXT); }
const int32_t *ck_model_get_token_buffer(void) { return ids; }
int ck_model_decode_tokens(const int32_t *tokens, int count, char *text, int capacity) {
    if (capacity <= count) return -1;
#ifdef SCRIPTED_CALL
    for (int i=0;i<count;i++) text[i]=(char)tokens[i];
#else
    memset(text, 'x', count);
#endif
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

#ifdef TEST_CHECKPOINT
/* A single default handle with a checked cursor. The generated hybrid
 * state composition tests exercise actual KV, convolution and SSM bytes. */
int ck_model_sequence_checkpoint_bind_instance(uint64_t hi, uint64_t lo) {
    return !(hi || lo);
}
int ck_model_sequence_checkpoint_requirements(size_t *bytes, size_t *align) {
    *bytes = *align = 64;
    return 0;
}
int ck_model_sequence_checkpoint_save(uint64_t handle, void *out, size_t size) {
    if (handle != (uintptr_t)&initial || size != 64) return -1;
    memcpy(out, &initial, sizeof initial);
    return 0;
}
int ck_model_sequence_checkpoint_restore(uint64_t handle, const void *snapshot, size_t size) {
    if (handle != (uintptr_t)&initial || size != 64 || getenv("FAIL_RESTORE")) return -1;
    memcpy(&initial, snapshot, sizeof initial);
    if (getenv("BAD_POSITION")) ++initial;
    return 0;
}
#endif
