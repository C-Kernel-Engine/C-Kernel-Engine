/* Private to the native session implementation. Clients use ck_session_v8.h. */
#ifndef CK_SESSION_INTERNAL_V8_H
#define CK_SESSION_INTERNAL_V8_H

#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include "ck_session_v8.h"
#include "ckernel_audio.h"

/* Function bindings for one generated library. */
typedef int (*init_t)(const char *weights_path);
typedef int (*init_with_manifest_t)(const char *weights_path, const char *manifest_path);
typedef int (*embed_t)(const int32_t *tokens, int num_tokens);
typedef int (*forward_t)(float *logits_out);
typedef int (*kv_enable_t)(int capacity);
typedef void (*kv_reset_t)(void);
typedef int (*decode_t)(int32_t token, float *logits_out);
typedef void (*prefill_t)(const int32_t *tokens, int num_tokens);
typedef int (*write_embeddings_t)(const float *embeddings, int num_tokens, int start_pos);
typedef int (*embed_tokens_at_t)(const int32_t *tokens, int num_tokens, int start_pos);
typedef int (*forward_from_embeddings_t)(int embedded_tokens, int total_tokens, float *logits_out);
typedef int (*forward_mixed_t)(const float *prefix_embeddings, int prefix_tokens, const int32_t *tokens, int num_tokens, float *logits_out);
typedef int (*forward_mixed_ex_t)(const float *prefix_embeddings, int prefix_tokens, int prefix_embed_dim, const int32_t *tokens, int num_tokens, float *logits_out);
typedef int (*forward_mixed_grid_ex_t)(const float *prefix_embeddings, int prefix_tokens, int prefix_embed_dim, int prefix_grid_x, int prefix_grid_y, int prefix_text_pos, const int32_t *tokens, int num_tokens, float *logits_out);
typedef int (*forward_segments_grid_ex_t)(const int32_t *tokens_before, int tokens_before_count, const float *prefix_embeddings, int prefix_tokens, int prefix_embed_dim, int prefix_grid_x, int prefix_grid_y, int prefix_text_pos, const int32_t *tokens_after, int tokens_after_count, float *logits_out);
typedef float *(*get_logits_t)(void);
typedef int (*get_int_t)(void);
typedef void (*free_t)(void);
typedef uintptr_t (*get_base_ptr_t)(void);
typedef intptr_t (*get_named_activation_i_t)(const char *name);
typedef uintptr_t (*get_named_activation_ptr_t)(const char *name);

/* Tokenizer API - uses model's built-in tokenizer (one source of truth) */
typedef int (*encode_text_t)(const char *text, int text_len);
typedef int (*encode_prompt_ids_t)(const char *text, int text_len, int32_t *output, int capacity);
typedef int (*decode_tokens_t)(const int32_t *ids, int num_ids, char *text, int max_len);
typedef int (*has_tokenizer_t)(void);
typedef int (*can_encode_text_t)(void);
typedef int32_t (*lookup_token_t)(const char *text);
typedef const char *(*id_to_token_t)(int32_t id);
typedef const int32_t *(*get_token_buffer_t)(void);
typedef int (*get_vocab_strings_size_t)(void);
typedef const int32_t *(*get_vocab_offsets_t)(void);
typedef const uint8_t *(*get_vocab_strings_t)(void);
typedef int (*format_turns_t)(const char *, const char *const *, int, char *, int);
typedef int (*format_chat_t)(const char *system_text, const char *user_text, char *output, int output_capacity);
typedef int (*is_stop_token_t)(int32_t token_id);
typedef const int32_t *(*get_stop_tokens_t)(void);
typedef uint32_t (*get_abi_version_t)(void);
typedef uint64_t (*get_capabilities_t)(void);
typedef int (*get_runtime_descriptor_t)(CKModelRuntimeDescriptorV8 *, size_t);
typedef int (*run_audio_wav_t)(const uint8_t *, size_t, CKAudioWavInfo *);
typedef int (*get_image_tensor_shape_t)(int *, int *, int *);
typedef int (*run_image_tensor_f32_t)(const float *, int, int, int);
typedef int (*get_encoder_output_t)(const float **, int *, int *);
typedef int (*set_encoder_memory_t)(const float *, int, int);
typedef int (*build_generation_prefix_t)(const char *, const char *, uint32_t, int32_t *, int);
typedef int (*apply_generation_policy_t)(float *, int, const int32_t *, int, int, uint32_t);
typedef int (*set_gemm_schedule_t)(int);
typedef void (*set_cancel_flag_t)(const atomic_int *);
typedef void (*model_progress_callback_t)(void *, int32_t, int32_t, int32_t, int32_t);
typedef void (*set_progress_callback_t)(model_progress_callback_t, void *);

typedef struct {
    void *handle;
    init_t init;
    init_with_manifest_t init_with_manifest;
    embed_t embed;
    forward_t forward;
    kv_enable_t kv_enable;
    kv_reset_t kv_reset;
    decode_t decode;
    ck_model_decode_prefill_phase_v8_fn decode_prefill_phase;
    ck_model_prefill_append_row_group_v8_fn prefill_append_row_group;
    get_int_t prefill_append_min_prefix;
    get_int_t prefill_append_alignment;
    int (*rewind_kv_prefix)(int expected, int keep);
    get_int_t resident_append_alignment;
    embed_t embed_resident_suffix;
    prefill_t prefill;  /* ck_prefill for batched prefill (optional) */
    write_embeddings_t write_embeddings;
    embed_tokens_at_t embed_tokens_at;
    forward_from_embeddings_t forward_from_embeddings;
    forward_mixed_t forward_mixed;
    forward_mixed_ex_t forward_mixed_ex;
    forward_mixed_grid_ex_t forward_mixed_grid_ex;
    forward_segments_grid_ex_t forward_segments_grid_ex;
    get_int_t get_visual_prefix_width;
    ck_model_get_visual_position_policy_v8_fn get_visual_position_policy;
    get_logits_t get_logits;
    get_int_t get_logits_stride;
    get_int_t get_context;
    get_int_t get_vocab_size;
    get_vocab_strings_size_t get_vocab_strings_size;
    get_int_t get_active_tokens;
    get_base_ptr_t get_base_ptr;
    get_named_activation_i_t get_named_activation_runtime_offset;
    get_named_activation_i_t get_named_activation_nbytes;
    get_named_activation_ptr_t get_named_activation_ptr;
    free_t free_fn;

    /* Built-in tokenizer API (from generated model) */
    encode_text_t encode_text;
    encode_text_t count_text_tokens;
    encode_prompt_ids_t encode_prompt_ids;
    decode_tokens_t decode_tokens;
    has_tokenizer_t has_tokenizer;
    can_encode_text_t can_encode_text;
    lookup_token_t lookup_token;
    id_to_token_t id_to_token;
    get_token_buffer_t get_token_buffer;
    get_vocab_offsets_t get_vocab_offsets;
    get_vocab_strings_t get_vocab_strings;
    get_int_t has_chat_template;
    format_chat_t format_chat;
    format_turns_t format_turns;
    const char *(*tool_protocol)(void);
    const CKServingV1 *(*serving)(void);
    get_int_t get_num_stop_tokens;
    get_stop_tokens_t get_stop_tokens;
    is_stop_token_t is_stop_token;
    get_int_t get_eos_token_id;
    get_int_t get_bos_token_id;
    get_abi_version_t get_abi_version;
    get_capabilities_t get_capabilities;
    get_runtime_descriptor_t get_runtime_descriptor;
    CKModelRuntimeDescriptorV8 descriptor;
    run_audio_wav_t run_audio_wav;
    get_image_tensor_shape_t get_image_tensor_shape;
    run_image_tensor_f32_t run_image_tensor_f32;
    get_encoder_output_t get_encoder_output;
    set_encoder_memory_t set_encoder_memory;
    build_generation_prefix_t build_generation_prefix;
    apply_generation_policy_t apply_generation_policy;
    set_gemm_schedule_t set_gemm_schedule;
    set_cancel_flag_t set_cancel_flag;
    set_progress_callback_t set_progress_callback;
    ck_model_sequence_state_requirements_v8_fn sequence_requirements;
    ck_model_sequence_state_default_v8_fn sequence_default;
    ck_model_sequence_state_create_v8_fn sequence_create;
    ck_model_sequence_state_activate_v8_fn sequence_activate;
    ck_model_sequence_state_destroy_v8_fn sequence_destroy;
    ck_model_sequence_checkpoint_requirements_v8_fn checkpoint_requirements;
    ck_model_sequence_checkpoint_bind_instance_v8_fn checkpoint_bind_instance;
    ck_model_sequence_checkpoint_save_v8_fn checkpoint_save;
    ck_model_sequence_checkpoint_restore_v8_fn checkpoint_restore;
    ck_model_batch_decode_workspace_v8_fn batch_workspace;
    ck_model_decode_batch2_v8_fn decode_batch2;
    ck_model_decode_batch2_mixed_prefill_v8_fn decode_batch2_mixed_prefill;
} ModelAPI;

struct CKSessionV8 {
    ModelAPI api;
    pthread_mutex_t generation_lock;
    pthread_mutex_t progress_lock;
    CKSessionProgressV8 progress;
    atomic_int cancel_requested;
    pthread_t generation_thread;
    volatile sig_atomic_t generation_thread_valid;
    int context_length;
    char last_error[256];
    struct {
        uint64_t handle;
        void *arena;
        int ready;
        int32_t prefill_total;
        int32_t prefill_done;
        uint64_t suspended;
        atomic_uint_fast64_t ticket_state;
    } batch_slot[2];
    void *batch_workspace;
    size_t batch_workspace_bytes;
    size_t batch_extra_bytes;
    uint64_t batch_next_ticket;
    int batch_enabled;
    int batch_poisoned;
    unsigned batch_poison_reset_mask;
    int checkpoint_ready;
    uint64_t state_generation;
    uint64_t resident_ticket[3];
    uint32_t extra_states;
    void *resident_arena[2];
    uint64_t resident_handle[3];
};

#endif
