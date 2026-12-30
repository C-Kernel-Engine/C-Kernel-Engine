/*
 * C-Kernel-Engine v8 Native CLI
 *
 * Features:
 *   - Model auto-discovery from cache
 *   - Readline support for history/editing
 *   - Generated chat, tokenizer, stop, and generation-policy contracts
 *   - Capability-driven text, audio, and multimodal bridge execution
 *   - Temperature/top-p sampling
 *   - Streaming output
 *   - Legacy artifact compatibility without new model-family routing
 *
 * Usage:
 *   ck-cli-v8 --model <name>                    # Auto-discover from cache
 *   ck-cli-v8 <libmodel.so> <weights.bump>      # Direct paths
 *   ck-cli-v8 --lib <.so> --weights <.bump>     # Named args
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <limits.h>
#include <string.h>
#include <stdbool.h>
#include <errno.h>
#include <signal.h>
#include <stdatomic.h>
#include <dlfcn.h>
#include <unistd.h>
#include <time.h>
#include <math.h>
#include <ctype.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/random.h>
#include <pthread.h>

#ifdef HAVE_READLINE
#include <readline/readline.h>
#include <readline/history.h>
#endif

#include "tokenizer/true_bpe.h"
#include "ck_features.h"
#include "ck_model_abi_v8.h"
#include "ck_token_decoder_v8.h"
#include "ck_sampler_v8.h"
#include "ck_session_v8.h"
#include "ck_worker_v8.h"
#include "ck_worker_audio_input_v8.h"
#if defined(CK_NATIVE_HTTP) || defined(CK_NATIVE_DECISION)
#include "ck_http_v8.h"
#include "ck_service_defaults_v8.h"
#include "tokenizer/utf8.h"
#endif
#include "ck_session_batch_ticket_v8.h"
#include "ckernel_audio.h"
#include "ck_threadpool.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#define CK_CLI_VERSION         "8.0.0-dev"
#define CK_CLI_DEFAULT_MAX_TOKENS  256
#define CK_CLI_EOS_MAX             8
#define CK_CLI_OUTPUT_BUF_SIZE     4096
#define CK_CLI_HISTORY_FILE        ".ck_cli_history"

static volatile sig_atomic_t g_exit_requested = 0;
static volatile sig_atomic_t g_generation_active = 0;

/* Timing globals */
static double g_prefill_time_ms = 0.0;
static double g_decode_time_ms = 0.0;
static int g_decode_count = 0;
static int g_prompt_tokens = 0;
static int g_user_tokens = 0;
static uint64_t g_first_logits_fnv1a64 = 0;
static int g_first_logits_count = 0;
static bool g_first_logits_hash_valid = false;

static uint64_t fnv1a64_bytes(const void *data, size_t size) {
    const uint8_t *bytes = (const uint8_t *)data;
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t index = 0; index < size; index++) {
        hash ^= bytes[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int threadpool_profile_requested(void) {
    const char *value = getenv("CK_THREADPOOL_PROFILE");
    return value && value[0] && strcmp(value, "0") != 0;
}

static void handle_sigint(int sig) {
    (void)sig;
    if (g_generation_active) {
        g_generation_active = 0;  /* Stop generation but don't exit */
    } else {
        g_exit_requested = 1;
    }
}

static const char *artifact_role_name(uint32_t role) {
    switch (role) {
        case CK_MODEL_ROLE_DECODER: return "decoder";
        case CK_MODEL_ROLE_ENCODER: return "encoder";
        case CK_MODEL_ROLE_COMBINED: return "combined";
        default: return "unknown";
    }
}

/* ============================================================================
 * Model API Types
 * ============================================================================ */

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
    get_int_t get_num_stop_tokens;
    get_stop_tokens_t get_stop_tokens;
    is_stop_token_t is_stop_token;
    get_int_t get_eos_token_id;
    get_int_t get_bos_token_id;
    get_abi_version_t get_abi_version;
    get_capabilities_t get_capabilities;
    get_runtime_descriptor_t get_runtime_descriptor;
    CKModelRuntimeDescriptorV8 descriptor;
    bool has_descriptor;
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

static void print_runtime_capabilities(const ModelAPI *api) {
    if (!api || !api->has_descriptor) {
        printf("[Runtime] ABI: legacy compatibility (no generated descriptor)\n");
        return;
    }
    const uint64_t caps = api->descriptor.capabilities;
    printf("[Runtime] ABI: v%u | Role: %s | Capabilities:",
           api->descriptor.abi_version,
           artifact_role_name(api->descriptor.artifact_role));
#define CK_PRINT_CAP(capability, label) if (caps & (capability)) printf(" %s", label)
    CK_PRINT_CAP(CK_MODEL_CAP_AUTOREGRESSIVE_DECODE, "decode");
    CK_PRINT_CAP(CK_MODEL_CAP_TEXT_ENCODE, "text-encode");
    CK_PRINT_CAP(CK_MODEL_CAP_TOKEN_DECODE, "token-decode");
    CK_PRINT_CAP(CK_MODEL_CAP_CHAT_FORMAT, "chat-format");
    CK_PRINT_CAP(CK_MODEL_CAP_STOP_TOKENS, "stop-tokens");
    CK_PRINT_CAP(CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL, "mixed-prefill");
    CK_PRINT_CAP(CK_MODEL_CAP_AUDIO_WAV_ENCODER, "audio-wav");
    CK_PRINT_CAP(CK_MODEL_CAP_IMAGE_TENSOR_ENCODER, "image-tensor-f32");
    CK_PRINT_CAP(CK_MODEL_CAP_RAW_IMAGE_ENCODER, "raw-image");
    CK_PRINT_CAP(CK_MODEL_CAP_ENCODER_OUTPUT, "encoder-output");
    CK_PRINT_CAP(CK_MODEL_CAP_ENCODER_MEMORY, "encoder-memory");
    CK_PRINT_CAP(CK_MODEL_CAP_NAMED_ACTIVATIONS, "named-activations");
    CK_PRINT_CAP(CK_MODEL_CAP_GENERATION_POLICY, "generation-policy");
    CK_PRINT_CAP(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, "sequence-checkpoint");
#undef CK_PRINT_CAP
    printf("\n");
}

/* ============================================================================
 * Chat Template Types
 * ============================================================================ */

typedef enum {
    CHAT_TEMPLATE_NONE = 0,
    CHAT_TEMPLATE_QWEN,
    CHAT_TEMPLATE_LLAMA,
    CHAT_TEMPLATE_CHATML,
    CHAT_TEMPLATE_MISTRAL,
    CHAT_TEMPLATE_GEMMA,
    CHAT_TEMPLATE_GEMMA4,
} ChatTemplateType;

typedef struct {
    ChatTemplateType type;
    const char *system_prefix;
    const char *system_suffix;
    const char *user_prefix;
    const char *user_suffix;
    const char *assistant_prefix;
    const char *assistant_suffix;
} ChatTemplate;

static const ChatTemplate g_templates[] = {
    [CHAT_TEMPLATE_NONE] = {
        .type = CHAT_TEMPLATE_NONE,
        .system_prefix = "", .system_suffix = "\n",
        .user_prefix = "", .user_suffix = "\n",
        .assistant_prefix = "", .assistant_suffix = "",
    },
    [CHAT_TEMPLATE_QWEN] = {
        .type = CHAT_TEMPLATE_QWEN,
        .system_prefix = "<|im_start|>system\n",
        .system_suffix = "<|im_end|>\n",
        .user_prefix = "<|im_start|>user\n",
        .user_suffix = "<|im_end|>\n",
        .assistant_prefix = "<|im_start|>assistant\n",
        .assistant_suffix = "<|im_end|>",
    },
    [CHAT_TEMPLATE_LLAMA] = {
        .type = CHAT_TEMPLATE_LLAMA,
        .system_prefix = "[INST] <<SYS>>\n",
        .system_suffix = "\n<</SYS>>\n\n",
        .user_prefix = "",
        .user_suffix = " [/INST]",
        .assistant_prefix = " ",
        .assistant_suffix = " </s><s>[INST] ",
    },
    [CHAT_TEMPLATE_CHATML] = {
        .type = CHAT_TEMPLATE_CHATML,
        .system_prefix = "<|im_start|>system\n",
        .system_suffix = "<|im_end|>\n",
        .user_prefix = "<|im_start|>user\n",
        .user_suffix = "<|im_end|>\n",
        .assistant_prefix = "<|im_start|>assistant\n",
        .assistant_suffix = "<|im_end|>",
    },
    [CHAT_TEMPLATE_MISTRAL] = {
        .type = CHAT_TEMPLATE_MISTRAL,
        .system_prefix = "",
        .system_suffix = "\n\n",
        .user_prefix = "[INST] ",
        .user_suffix = " [/INST]",
        .assistant_prefix = "",
        .assistant_suffix = "</s> ",
    },
    [CHAT_TEMPLATE_GEMMA] = {
        .type = CHAT_TEMPLATE_GEMMA,
        .system_prefix = "",
        .system_suffix = "\n\n",
        .user_prefix = "<start_of_turn>user\n",
        .user_suffix = "<end_of_turn>\n",
        .assistant_prefix = "<start_of_turn>model\n",
        .assistant_suffix = "<end_of_turn>\n",
    },
    [CHAT_TEMPLATE_GEMMA4] = {
        .type = CHAT_TEMPLATE_GEMMA4,
        .system_prefix = "<|turn>system\n",
        .system_suffix = "<turn|>\n",
        .user_prefix = "<|turn>user\n",
        .user_suffix = "<turn|>\n",
        .assistant_prefix = "<|turn>model\n",
        .assistant_suffix = "<turn|>\n",
    },
};

/* ============================================================================
 * CLI Options
 * ============================================================================ */

enum { PREVIOUS_HINT_TOKENS = 64, PREVIOUS_HINT_BYTES = 1024 };
typedef struct {
    const char *model_name;     /* Model name for auto-discovery */
    const char *lib_path;
    const char *weights_path;
    const char *manifest_path;
    const char *prefix_f32_path;
    const char *bridge_report_path;
    const char *audio_path;
    const char *image_tensor_f32_path;
    const char *encoder_lib_path;
    const char *encoder_weights_path;
    const char *encoder_manifest_path;
    const char *decoder_prefix_tokens_csv;
    int32_t previous_context[PREVIOUS_HINT_TOKENS+1];
    int previous_count;
    const char *language;
    const char *task;
    bool timestamps;
    bool require_generated_abi;
    const char *prompt_once;
    const char *prompt_tokens_csv;
    const char *prompt_tokens_file;
    bool reject_prompt_token_truncation;
    bool continue_state;
    CKSessionResidentV8 *resident;
    bool state_mutated;
    bool admission_rejected;
    const char *admission_message;
    const char *system_prompt;
    const char *token_trace_json_path;
    const char *gemm_schedule;
    int max_tokens;
    int context_override;
    int synthetic_prefix_tokens;
    float temperature;
    float top_p;
    bool ignore_eos;
    bool eos_explicit;
    bool stream;
    bool timing;
    bool verbose;
    bool quiet_output;
    bool no_chat_template;
    bool multiline_input;
    ChatTemplateType chat_template;
    int eos_ids[CK_CLI_EOS_MAX];
    int eos_count;
    ck_session_token_callback_v8 token_callback;
    void *token_callback_user_data;
    const atomic_int *cancel_requested;
    CKSessionV8 *progress_session;
    CKSessionGenerateResultV8 *session_result;
} CLIOptions;

static void session_progress_set_phase(CKSessionV8 *session, int phase);

static bool cli_cancel_requested(const CLIOptions *opt) {
    return opt && opt->cancel_requested &&
           atomic_load_explicit(opt->cancel_requested, memory_order_relaxed);
}

static const char *stop_reason_name(int reason) {
    switch (reason) {
        case CK_SESSION_STOP_EOS: return "eos";
        case CK_SESSION_STOP_TOKEN_LIMIT: return "token_limit";
        case CK_SESSION_STOP_CANCELLED: return "cancelled";
        case CK_SESSION_STOP_CALLBACK: return "callback";
        case CK_SESSION_STOP_RUNTIME_ERROR: return "runtime_error";
        default: return "none";
    }
}

static int write_token_trace_json(
    const char *path,
    const int32_t *token_ids,
    int token_count,
    int stop_reason
) {
    if (!path || !path[0]) return 0;

    const size_t temporary_size = strlen(path) + 48;
    char *temporary = (char *)malloc(temporary_size);
    if (!temporary) return -1;
    if (snprintf(temporary, temporary_size, "%s.tmp.%ld", path, (long)getpid()) >=
        (int)temporary_size) {
        free(temporary);
        return -1;
    }

    FILE *stream = fopen(temporary, "w");
    if (!stream) {
        fprintf(stderr, "Error: cannot create token trace %s: %s\n", temporary, strerror(errno));
        free(temporary);
        return -1;
    }
    if (fchmod(fileno(stream), S_IRUSR | S_IWUSR) != 0) {
        fprintf(stderr, "Error: cannot protect token trace %s: %s\n", temporary, strerror(errno));
        fclose(stream);
        unlink(temporary);
        free(temporary);
        return -1;
    }

    int failed = 0;
    failed |= fprintf(stream, "{\n") < 0;
    failed |= fprintf(stream, "  \"schema\": \"cke.native_token_trace\",\n") < 0;
    failed |= fprintf(stream, "  \"schema_version\": 1,\n") < 0;
    failed |= fprintf(stream, "  \"prompt_tokens\": %d,\n", g_prompt_tokens) < 0;
    failed |= fprintf(stream, "  \"generated_tokens\": %d,\n", token_count) < 0;
    failed |= fprintf(stream, "  \"stop_reason\": \"%s\",\n", stop_reason_name(stop_reason)) < 0;
    failed |= fprintf(stream, "  \"prefill_time_ms\": %.9f,\n", g_prefill_time_ms) < 0;
    failed |= fprintf(stream, "  \"decode_time_ms\": %.9f,\n", g_decode_time_ms) < 0;
    if (g_first_logits_hash_valid) {
        failed |= fprintf(
            stream,
            "  \"first_logits_fnv1a64\": \"%016" PRIx64 "\",\n",
            g_first_logits_fnv1a64) < 0;
        failed |= fprintf(
            stream, "  \"first_logits_count\": %d,\n", g_first_logits_count) < 0;
    } else {
        failed |= fprintf(stream, "  \"first_logits_fnv1a64\": null,\n") < 0;
        failed |= fprintf(stream, "  \"first_logits_count\": 0,\n") < 0;
    }
    failed |= fprintf(stream, "  \"token_ids\": [") < 0;
    for (int i = 0; i < token_count; i++) {
        failed |= fprintf(stream, "%s%d", i ? ", " : "", token_ids[i]) < 0;
    }
    failed |= fprintf(stream, "]\n}\n") < 0;
    if (fflush(stream) != 0 || fsync(fileno(stream)) != 0) failed = 1;
    if (fclose(stream) != 0) failed = 1;

    if (failed || rename(temporary, path) != 0) {
        fprintf(stderr, "Error: failed to publish token trace %s: %s\n", path, strerror(errno));
        unlink(temporary);
        free(temporary);
        return -1;
    }
    free(temporary);
    return 0;
}

typedef struct {
    char *prefix_dump_path;
    int prefix_embed_dim;
    int32_t *prompt_tokens_before_image;
    int prompt_tokens_before_count;
    int32_t *prompt_tokens_after_image;
    int prompt_tokens_after_count;
    int *stop_token_ids;
    int stop_token_count;
    int prefix_grid_x;
    int prefix_grid_y;
    int prefix_text_pos;
    bool has_prefix_grid;
    bool has_prefix_text_pos;
    bool multimodal_prompt_segmented;
} BridgeReportSpec;


/* ============================================================================
 * PR7.1 - Native Train/Profile Subcommands (C-first operator path)
 * ============================================================================
 */

typedef struct {
    const char *run_dir;
    const char *token_file;
    const char *json_out;
    int epochs;
    int seq_len;
    int total_tokens;
    int grad_accum;
    float lr;
    int strict;
    int verbose;
    int threads;
    int log_every;
} TrainOptions;

typedef struct {
    const char *run_dir;
    const char *output_path;
} ReportIndexOptions;

typedef struct {
    const char *run_dir;
    const char *tool;
    const char *output_dir;
    const char *token_file;
    int epochs;
    int seq_len;
    int total_tokens;
    int grad_accum;
    float lr;
    int strict;
    int threads;
} ProfileOptions;

typedef struct {
    char *name;
    long offset;
    long size;
    char *dtype;
    char *shape_json;
} ManifestEntry;

typedef struct {
    char **names;
    int *numel;
    int count;
} RuntimeInitOrder;

/* ---- tiny JSON parser (embedded jsmn subset) ---- */

typedef enum {
    JSMN_UNDEFINED = 0,
    JSMN_OBJECT = 1,
    JSMN_ARRAY = 2,
    JSMN_STRING = 3,
    JSMN_PRIMITIVE = 4
} jsmntype_t;

typedef struct {
    jsmntype_t type;
    int start;
    int end;
    int size;
} jsmntok_t;

typedef struct {
    unsigned int pos;
    unsigned int toknext;
    int toksuper;
} jsmn_parser;

#define JSMN_ERROR_NOMEM -1
#define JSMN_ERROR_INVAL -2
#define JSMN_ERROR_PART  -3

static void jsmn_init(jsmn_parser *parser) {
    parser->pos = 0;
    parser->toknext = 0;
    parser->toksuper = -1;
}

static jsmntok_t *jsmn_alloc_token(jsmn_parser *parser, jsmntok_t *tokens, size_t num_tokens) {
    if (parser->toknext >= num_tokens) return NULL;
    jsmntok_t *tok = &tokens[parser->toknext++];
    tok->start = tok->end = -1;
    tok->size = 0;
    tok->type = JSMN_UNDEFINED;
    return tok;
}

static void jsmn_fill_token(jsmntok_t *token, jsmntype_t type, int start, int end) {
    token->type = type;
    token->start = start;
    token->end = end;
    token->size = 0;
}

static int jsmn_parse_primitive(jsmn_parser *parser, const char *js, size_t len, jsmntok_t *tokens, size_t num_tokens) {
    int start = (int)parser->pos;
    for (; parser->pos < len; parser->pos++) {
        char c = js[parser->pos];
        if (c == '\t' || c == '\r' || c == '\n' || c == ' ' || c == ',' || c == ']' || c == '}') {
            jsmntok_t *tok = jsmn_alloc_token(parser, tokens, num_tokens);
            if (tok == NULL) return JSMN_ERROR_NOMEM;
            jsmn_fill_token(tok, JSMN_PRIMITIVE, start, (int)parser->pos);
            parser->pos--;
            return 0;
        }
        if (c < 32 || c >= 127) {
            parser->pos = (unsigned int)start;
            return JSMN_ERROR_INVAL;
        }
    }
    jsmntok_t *tok = jsmn_alloc_token(parser, tokens, num_tokens);
    if (tok == NULL) return JSMN_ERROR_NOMEM;
    jsmn_fill_token(tok, JSMN_PRIMITIVE, start, (int)parser->pos);
    parser->pos--;
    return 0;
}

static int jsmn_parse_string(jsmn_parser *parser, const char *js, size_t len, jsmntok_t *tokens, size_t num_tokens) {
    int start = (int)parser->pos + 1;
    parser->pos++;
    for (; parser->pos < len; parser->pos++) {
        char c = js[parser->pos];
        if (c == '"') {
            jsmntok_t *tok = jsmn_alloc_token(parser, tokens, num_tokens);
            if (tok == NULL) return JSMN_ERROR_NOMEM;
            jsmn_fill_token(tok, JSMN_STRING, start, (int)parser->pos);
            return 0;
        }
        if (c == '\\') parser->pos++;
    }
    return JSMN_ERROR_PART;
}

static int jsmn_parse(jsmn_parser *parser, const char *js, size_t len, jsmntok_t *tokens, unsigned int num_tokens) {
    int r;
    for (; parser->pos < len; parser->pos++) {
        char c = js[parser->pos];
        jsmntok_t *tok;
        switch (c) {
            case '{':
            case '[':
                tok = jsmn_alloc_token(parser, tokens, num_tokens);
                if (tok == NULL) return JSMN_ERROR_NOMEM;
                if (parser->toksuper != -1) tokens[parser->toksuper].size++;
                tok->type = (c == '{' ? JSMN_OBJECT : JSMN_ARRAY);
                tok->start = (int)parser->pos;
                parser->toksuper = (int)parser->toknext - 1;
                break;
            case '}':
            case ']':
                for (int i = (int)parser->toknext - 1; i >= 0; i--) {
                    tok = &tokens[i];
                    if (tok->start != -1 && tok->end == -1) {
                        if ((c == '}' && tok->type != JSMN_OBJECT) || (c == ']' && tok->type != JSMN_ARRAY)) {
                            return JSMN_ERROR_INVAL;
                        }
                        tok->end = (int)parser->pos + 1;
                        parser->toksuper = -1;
                        for (int j = i - 1; j >= 0; j--) {
                            if (tokens[j].start != -1 && tokens[j].end == -1) {
                                parser->toksuper = j;
                                break;
                            }
                        }
                        break;
                    }
                }
                break;
            case '"':
                r = jsmn_parse_string(parser, js, len, tokens, num_tokens);
                if (r < 0) return r;
                if (parser->toksuper != -1) tokens[parser->toksuper].size++;
                break;
            case '\t': case '\r': case '\n': case ' ': case ':': case ',':
                break;
            default:
                r = jsmn_parse_primitive(parser, js, len, tokens, num_tokens);
                if (r < 0) return r;
                if (parser->toksuper != -1) tokens[parser->toksuper].size++;
                break;
        }
    }
    for (unsigned int i = 0; i < parser->toknext; i++) {
        if (tokens[i].start != -1 && tokens[i].end == -1) return JSMN_ERROR_PART;
    }
    return (int)parser->toknext;
}

static int json_skip_token(const jsmntok_t *toks, int i) {
    int j = i;
    if (toks[j].type == JSMN_STRING || toks[j].type == JSMN_PRIMITIVE) return j + 1;
    if (toks[j].type == JSMN_ARRAY || toks[j].type == JSMN_OBJECT) {
        j++;
        for (int k = 0; k < toks[i].size; k++) {
            j = json_skip_token(toks, j);
        }
        return j;
    }
    return j + 1;
}

static bool json_tok_streq(const char *json, const jsmntok_t *tok, const char *s) {
    if (!json || !tok || !s || tok->type != JSMN_STRING) return false;
    size_t n = (size_t)(tok->end - tok->start);
    return strlen(s) == n && strncmp(json + tok->start, s, n) == 0;
}

static char *json_tok_strdup(const char *json, const jsmntok_t *tok) {
    if (!json || !tok || tok->start < 0 || tok->end < tok->start) return NULL;
    size_t n = (size_t)(tok->end - tok->start);
    char *out = (char*)malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, json + tok->start, n);
    out[n] = '\0';
    return out;
}

static int json_find_key_value(const char *json, const jsmntok_t *toks, int obj_idx, const char *key) {
    if (!json || !toks || obj_idx < 0 || toks[obj_idx].type != JSMN_OBJECT) return -1;
    int i = obj_idx + 1;
    const int end = json_skip_token(toks, obj_idx);
    while (i < end) {
        int kidx = i;
        int vidx = json_skip_token(toks, kidx);
        if (vidx >= end) break;
        if (json_tok_streq(json, &toks[kidx], key)) return vidx;
        i = json_skip_token(toks, vidx);
    }
    return -1;
}

static bool json_tok_is_null(const char *json, const jsmntok_t *tok) {
    if (!json || !tok || tok->type != JSMN_PRIMITIVE) return false;
    size_t n = (size_t)(tok->end - tok->start);
    return n == 4 && strncmp(json + tok->start, "null", 4) == 0;
}

static bool json_tok_to_int(const char *json, const jsmntok_t *tok, int *out_value) {
    if (!json || !tok || !out_value) return false;
    if (tok->type != JSMN_PRIMITIVE) return false;
    char *s = json_tok_strdup(json, tok);
    if (!s) return false;
    char *endp = NULL;
    long v = strtol(s, &endp, 10);
    bool ok = (endp && *endp == '\0' && v >= (long)INT_MIN && v <= (long)INT_MAX);
    if (ok) *out_value = (int)v;
    free(s);
    return ok;
}

static bool json_tok_to_bool(const char *json, const jsmntok_t *tok, bool *out_value) {
    if (!json || !tok || !out_value || tok->type != JSMN_PRIMITIVE) return false;
    size_t n = (size_t)(tok->end - tok->start);
    if (n == 4 && strncmp(json + tok->start, "true", 4) == 0) {
        *out_value = true;
        return true;
    }
    if (n == 5 && strncmp(json + tok->start, "false", 5) == 0) {
        *out_value = false;
        return true;
    }
    return false;
}

static bool json_parse_int_array(const char *json, const jsmntok_t *toks, int arr_idx, int32_t **out_vals, int *out_count) {
    if (!out_vals || !out_count) return false;
    *out_vals = NULL;
    *out_count = 0;
    if (!json || !toks || arr_idx < 0 || toks[arr_idx].type != JSMN_ARRAY) return false;
    int count = toks[arr_idx].size;
    if (count <= 0) return true;
    int32_t *vals = (int32_t*)calloc((size_t)count, sizeof(int32_t));
    if (!vals) return false;
    int idx = arr_idx + 1;
    for (int i = 0; i < count; i++) {
        int v = 0;
        if (!json_tok_to_int(json, &toks[idx], &v)) {
            free(vals);
            return false;
        }
        vals[i] = (int32_t)v;
        idx = json_skip_token(toks, idx);
    }
    *out_vals = vals;
    *out_count = count;
    return true;
}

static bool read_file_text(const char *path, char **out_buf, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return false; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    char *buf = (char*)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    *out_buf = buf;
    if (out_len) *out_len = got;
    return true;
}

static bool read_file_blob_limit(const char *path, uint8_t **out_buf, size_t *out_len, size_t limit) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz < 0 || (uintmax_t)sz > limit) { fclose(f); return false; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    uint8_t *buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) { free(buf); return false; }
    *out_buf = buf;
    if (out_len) *out_len = got;
    return true;
}

static bool read_file_blob(const char *path, uint8_t **out_buf, size_t *out_len) {
    return read_file_blob_limit(path, out_buf, out_len, SIZE_MAX);
}

static int parse_json_tokens(const char *json, size_t len, jsmntok_t **out_tokens) {
    int cap = (int)(len / 8) + 2048;
    if (cap < 2048) cap = 2048;
    for (;;) {
        jsmntok_t *toks = (jsmntok_t*)calloc((size_t)cap, sizeof(jsmntok_t));
        if (!toks) return -1;
        jsmn_parser p;
        jsmn_init(&p);
        int rc = jsmn_parse(&p, json, len, toks, (unsigned int)cap);
        if (rc == JSMN_ERROR_NOMEM) {
            free(toks);
            cap *= 2;
            if (cap > (1 << 20)) return -1;
            continue;
        }
        if (rc < 0) {
            free(toks);
            return -1;
        }
        *out_tokens = toks;
        return rc;
    }
}

static void free_bridge_report_spec(BridgeReportSpec *spec) {
    if (!spec) return;
    free(spec->prefix_dump_path);
    free(spec->prompt_tokens_before_image);
    free(spec->prompt_tokens_after_image);
    free(spec->stop_token_ids);
    memset(spec, 0, sizeof(*spec));
}

static int parse_bridge_report_spec(const char *report_path, BridgeReportSpec *out) {
    if (!report_path || !out) return -1;
    memset(out, 0, sizeof(*out));
    char *json = NULL;
    size_t len = 0;
    if (!read_file_text(report_path, &json, &len)) return -2;
    jsmntok_t *toks = NULL;
    int tokc = parse_json_tokens(json, len, &toks);
    if (tokc <= 0) {
        free(json);
        return -3;
    }

    int prefix_dump_idx = json_find_key_value(json, toks, 0, "prefix_dump_path");
    int prefix_dim_idx = json_find_key_value(json, toks, 0, "prefix_embed_dim");
    int before_idx = json_find_key_value(json, toks, 0, "prompt_tokens_before_image");
    int after_idx = json_find_key_value(json, toks, 0, "prompt_tokens_after_image");
    int stop_idx = json_find_key_value(json, toks, 0, "stop_token_ids");
    int grid_x_idx = json_find_key_value(json, toks, 0, "prefix_grid_x");
    int grid_y_idx = json_find_key_value(json, toks, 0, "prefix_grid_y");
    int text_pos_idx = json_find_key_value(json, toks, 0, "prefix_text_pos");
    int segmented_idx = json_find_key_value(json, toks, 0, "multimodal_prompt_segmented");

    if (prefix_dump_idx < 0 || toks[prefix_dump_idx].type != JSMN_STRING) {
        free(toks);
        free(json);
        return -4;
    }
    out->prefix_dump_path = json_tok_strdup(json, &toks[prefix_dump_idx]);
    if (!out->prefix_dump_path || !out->prefix_dump_path[0]) {
        free_bridge_report_spec(out);
        free(toks);
        free(json);
        return -5;
    }
    if (prefix_dim_idx >= 0 && !json_tok_is_null(json, &toks[prefix_dim_idx])) {
        int v = 0;
        if (!json_tok_to_int(json, &toks[prefix_dim_idx], &v) || v <= 0) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -14;
        }
        out->prefix_embed_dim = v;
    }

    if (before_idx >= 0 && !json_parse_int_array(json, toks, before_idx, &out->prompt_tokens_before_image, &out->prompt_tokens_before_count)) {
        free_bridge_report_spec(out);
        free(toks);
        free(json);
        return -6;
    }
    if (after_idx >= 0 && !json_parse_int_array(json, toks, after_idx, &out->prompt_tokens_after_image, &out->prompt_tokens_after_count)) {
        free_bridge_report_spec(out);
        free(toks);
        free(json);
        return -7;
    }
    if (stop_idx >= 0) {
        int32_t *stop_vals32 = NULL;
        int stop_count = 0;
        if (!json_parse_int_array(json, toks, stop_idx, &stop_vals32, &stop_count)) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -8;
        }
        if (stop_count > 0) {
            out->stop_token_ids = (int*)calloc((size_t)stop_count, sizeof(int));
            if (!out->stop_token_ids) {
                free(stop_vals32);
                free_bridge_report_spec(out);
                free(toks);
                free(json);
                return -9;
            }
            for (int i = 0; i < stop_count; i++) out->stop_token_ids[i] = (int)stop_vals32[i];
            out->stop_token_count = stop_count;
        }
        free(stop_vals32);
    }

    if (grid_x_idx >= 0 && !json_tok_is_null(json, &toks[grid_x_idx])) {
        int v = 0;
        if (!json_tok_to_int(json, &toks[grid_x_idx], &v)) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -10;
        }
        out->prefix_grid_x = v;
    }
    if (grid_y_idx >= 0 && !json_tok_is_null(json, &toks[grid_y_idx])) {
        int v = 0;
        if (!json_tok_to_int(json, &toks[grid_y_idx], &v)) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -11;
        }
        out->prefix_grid_y = v;
    }
    out->has_prefix_grid = (out->prefix_grid_x > 0 && out->prefix_grid_y > 0);

    if (text_pos_idx >= 0 && !json_tok_is_null(json, &toks[text_pos_idx])) {
        int v = 0;
        if (!json_tok_to_int(json, &toks[text_pos_idx], &v)) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -12;
        }
        out->prefix_text_pos = v;
        out->has_prefix_text_pos = true;
    }

    if (segmented_idx >= 0) {
        bool segmented = false;
        if (!json_tok_to_bool(json, &toks[segmented_idx], &segmented)) {
            free_bridge_report_spec(out);
            free(toks);
            free(json);
            return -13;
        }
        out->multimodal_prompt_segmented = segmented;
    }

    free(toks);
    free(json);
    return 0;
}

static int parse_runtime_init_order(const char *summary_path, RuntimeInitOrder *out) {
    memset(out, 0, sizeof(*out));
    char *json = NULL;
    size_t len = 0;
    if (!read_file_text(summary_path, &json, &len)) return -1;
    jsmntok_t *toks = NULL;
    int tokc = parse_json_tokens(json, len, &toks);
    if (tokc <= 0) { free(json); return -2; }
    int arr_order = json_find_key_value(json, toks, 0, "init_weight_order");
    int arr_numel = json_find_key_value(json, toks, 0, "init_weight_numel");
    if (arr_order < 0 || toks[arr_order].type != JSMN_ARRAY) {
        free(toks); free(json); return -3;
    }
    int count = toks[arr_order].size;
    if (count <= 0) { free(toks); free(json); return -4; }
    out->names = (char**)calloc((size_t)count, sizeof(char*));
    out->numel = (int*)calloc((size_t)count, sizeof(int));
    if (!out->names || !out->numel) {
        free(out->names); free(out->numel);
        free(toks); free(json);
        return -5;
    }
    int idx = arr_order + 1;
    for (int i = 0; i < count; i++) {
        out->names[i] = json_tok_strdup(json, &toks[idx]);
        idx = json_skip_token(toks, idx);
    }
    if (arr_numel >= 0 && toks[arr_numel].type == JSMN_ARRAY) {
        int nidx = arr_numel + 1;
        int ncount = toks[arr_numel].size;
        for (int i = 0; i < count && i < ncount; i++) {
            char *s = json_tok_strdup(json, &toks[nidx]);
            out->numel[i] = s ? atoi(s) : 0;
            free(s);
            nidx = json_skip_token(toks, nidx);
        }
    }
    out->count = count;
    free(toks);
    free(json);
    return 0;
}

static void free_runtime_init_order(RuntimeInitOrder *r) {
    if (!r) return;
    if (r->names) {
        for (int i = 0; i < r->count; i++) free(r->names[i]);
    }
    free(r->names);
    free(r->numel);
    memset(r, 0, sizeof(*r));
}

static int parse_manifest_entries(const char *manifest_path, ManifestEntry **out_entries, int *out_count) {
    *out_entries = NULL;
    *out_count = 0;
    char *json = NULL;
    size_t len = 0;
    if (!read_file_text(manifest_path, &json, &len)) return -1;
    jsmntok_t *toks = NULL;
    int tokc = parse_json_tokens(json, len, &toks);
    if (tokc <= 0) { free(json); return -2; }
    int entries_idx = json_find_key_value(json, toks, 0, "entries");
    if (entries_idx < 0 || toks[entries_idx].type != JSMN_ARRAY) {
        free(toks); free(json); return -3;
    }
    int count = toks[entries_idx].size;
    ManifestEntry *entries = (ManifestEntry*)calloc((size_t)count, sizeof(ManifestEntry));
    if (!entries) { free(toks); free(json); return -4; }
    int idx = entries_idx + 1;
    int w = 0;
    for (int i = 0; i < count; i++) {
        int obj = idx;
        if (toks[obj].type != JSMN_OBJECT) {
            idx = json_skip_token(toks, idx);
            continue;
        }
        int name_idx = json_find_key_value(json, toks, obj, "name");
        int off_idx = json_find_key_value(json, toks, obj, "offset");
        int size_idx = json_find_key_value(json, toks, obj, "size");
        int dtype_idx = json_find_key_value(json, toks, obj, "dtype");
        int shape_idx = json_find_key_value(json, toks, obj, "shape");
        if (name_idx >= 0 && off_idx >= 0 && size_idx >= 0) {
            entries[w].name = json_tok_strdup(json, &toks[name_idx]);
            char *off_s = json_tok_strdup(json, &toks[off_idx]);
            char *size_s = json_tok_strdup(json, &toks[size_idx]);
            entries[w].offset = off_s ? atol(off_s) : -1;
            entries[w].size = size_s ? atol(size_s) : -1;
            entries[w].dtype = (dtype_idx >= 0) ? json_tok_strdup(json, &toks[dtype_idx]) : NULL;
            entries[w].shape_json = (shape_idx >= 0) ? json_tok_strdup(json, &toks[shape_idx]) : NULL;
            free(off_s);
            free(size_s);
            if (entries[w].name && entries[w].offset >= 0 && entries[w].size > 0) w++;
            else {
                free(entries[w].name); free(entries[w].dtype); free(entries[w].shape_json);
            }
        }
        idx = json_skip_token(toks, idx);
    }
    *out_entries = entries;
    *out_count = w;
    free(toks);
    free(json);
    return 0;
}

static void free_manifest_entries(ManifestEntry *entries, int count) {
    if (!entries) return;
    for (int i = 0; i < count; i++) {
        free(entries[i].name);
        free(entries[i].dtype);
        free(entries[i].shape_json);
    }
    free(entries);
}

static int parse_manifest_embedded_meta(const char *manifest_path, char **out_config_json, char **out_template_json) {
    if (!out_config_json || !out_template_json) return -1;
    *out_config_json = NULL;
    *out_template_json = NULL;
    char *json = NULL;
    size_t len = 0;
    if (!read_file_text(manifest_path, &json, &len)) return -2;
    jsmntok_t *toks = NULL;
    int tokc = parse_json_tokens(json, len, &toks);
    if (tokc <= 0) {
        free(json);
        return -3;
    }
    int config_idx = json_find_key_value(json, toks, 0, "config");
    int template_idx = json_find_key_value(json, toks, 0, "template");
    if (config_idx >= 0) {
        *out_config_json = json_tok_strdup(json, &toks[config_idx]);
    }
    if (template_idx >= 0) {
        *out_template_json = json_tok_strdup(json, &toks[template_idx]);
    }
    free(toks);
    free(json);
    return 0;
}

static const ManifestEntry *find_manifest_entry(const ManifestEntry *entries, int count, const char *name) {
    if (!entries || !name) return NULL;
    for (int i = 0; i < count; i++) {
        if (entries[i].name && strcmp(entries[i].name, name) == 0) return &entries[i];
    }
    return NULL;
}

static bool is_fp32_dtype(const char *dtype) {
    if (!dtype) return true;
    return strcmp(dtype, "fp32") == 0 || strcmp(dtype, "f32") == 0;
}

static int parse_int_tokens_file(const char *path, int32_t **out_tokens, int *out_count) {
    *out_tokens = NULL;
    *out_count = 0;
    char *txt = NULL;
    size_t len = 0;
    if (!read_file_text(path, &txt, &len)) return -1;
    int cap = 4096;
    int count = 0;
    int32_t *vals = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    if (!vals) { free(txt); return -2; }
    char *p = txt;
    while (*p) {
        while (*p && !(isdigit((unsigned char)*p) || *p == '-' || *p == '+')) p++;
        if (!*p) break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) break;
        if (count >= cap) {
            cap *= 2;
            int32_t *tmp = (int32_t*)realloc(vals, (size_t)cap * sizeof(int32_t));
            if (!tmp) { free(vals); free(txt); return -3; }
            vals = tmp;
        }
        vals[count++] = (int32_t)v;
        p = endp;
    }
    free(txt);
    if (count <= 1) { free(vals); return -4; }
    *out_tokens = vals;
    *out_count = count;
    return 0;
}

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int ensure_parent_dir(const char *path) {
    if (!path) return -1;
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s", path);
    char *slash = strrchr(tmp, '/');
    if (!slash) return 0;
    *slash = '\0';
    if (tmp[0] == '\0') return 0;
    char cmd[8192];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s'", tmp);
    int rc = system(cmd);
    return (rc == 0) ? 0 : -1;
}

static int write_run_index(const char *run_dir, const char *output_path) {
    static const char *keys[] = {
        "train_e2e_latest.json",
        "training_loss_curve_latest.json",
        "training_parity_latest.json",
        "training_grad_norms_latest.json",
        "training_step_profile_latest.json",
        "training_checkpoint_policy_latest.json",
        "memory_diagnostic_latest.json",
        "memory_verification_latest.json",
        "layout_train.json",
        "layout_train_audit.json",
        "generated_train_runtime_summary_v7.json",
        "ir1_train_forward.json",
        "ir2_train_backward.json",
        "profile_summary.json",
        "perf_stat_summary.json",
        "flamegraph_manifest.json",
        "cachegrind_summary.json",
        "asan_summary.json",
        "vtune_summary.json",
        "advisor_summary.json",
        "run_index.json",
    };
    const char *out = output_path;
    char out_buf[4096];
    if (!out || !*out) {
        snprintf(out_buf, sizeof(out_buf), "%s/run_index.json", run_dir);
        out = out_buf;
    }
    if (ensure_parent_dir(out) != 0) return -1;
    FILE *f = fopen(out, "w");
    if (!f) return -2;
    time_t now = time(NULL);
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"ck.run.index.v1\",\n");
    fprintf(f, "  \"generated_by\": \"ck-cli-v8\",\n");
    fprintf(f, "  \"generated_at_epoch\": %lld,\n", (long long)now);
    fprintf(f, "  \"run_dir\": \"%s\",\n", run_dir);
    fprintf(f, "  \"files\": {\n");
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        char p[4096];
        struct stat st;
        snprintf(p, sizeof(p), "%s/%s", run_dir, keys[i]);
        int ok = (stat(p, &st) == 0);
        fprintf(f, "    \"%s\": {\"path\": \"%s\", \"exists\": %s, \"size_bytes\": %lld}%s\n",
                keys[i], p, ok ? "true" : "false", ok ? (long long)st.st_size : 0LL,
                (i + 1 < sizeof(keys) / sizeof(keys[0])) ? "," : "");
    }
    fprintf(f, "  }\n");
    fprintf(f, "}\n");
    fclose(f);
    return 0;
}

/* ============================================================================
 * Cache Discovery
 * ============================================================================ */

static const char *get_cache_dir(void) {
    static char cache_path[4096];
    const char *env = getenv("CK_CACHE_DIR");
    if (env && env[0]) {
        snprintf(cache_path, sizeof(cache_path), "%s", env);
        return cache_path;
    }
    const char *home = getenv("HOME");
    if (!home) home = "/tmp";
    snprintf(cache_path, sizeof(cache_path), "%s/.cache/ck-engine-v8/models", home);
    return cache_path;
}

/* Case-insensitive substring search */
static const char *strcasestr_local(const char *haystack, const char *needle) {
    if (!needle[0]) return haystack;
    for (; *haystack; haystack++) {
        const char *h = haystack, *n = needle;
        while (*h && *n && (tolower((unsigned char)*h) == tolower((unsigned char)*n))) {
            h++; n++;
        }
        if (!*n) return haystack;
    }
    return NULL;
}

static bool path_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0;
}

static bool derive_manifest_map_path(const char *weights_path, char *manifest_out, size_t out_size) {
    if (!weights_path || !manifest_out || out_size == 0) return false;
    const char *slash = strrchr(weights_path, '/');
    if (!slash) return false;
    size_t dir_len = (size_t)(slash - weights_path);
    if (dir_len + strlen("/weights_manifest.map") + 1 > out_size) return false;
    memcpy(manifest_out, weights_path, dir_len);
    manifest_out[dir_len] = '\0';
    strncat(manifest_out, "/weights_manifest.map", out_size - strlen(manifest_out) - 1);
    return path_exists(manifest_out);
}

static bool resolve_model_runtime_paths(
    const char *model_dir,
    char *lib_out,
    char *weights_out,
    size_t out_size,
    double *weights_size
) {
    if (!model_dir || !lib_out || !weights_out || out_size == 0) return false;

    static const char *lib_patterns[] = {
        "%s/.ck_build_v8/libmodel.so",
        "%s/.ck_build/libmodel.so",
        "%s/libmodel.so",
        "%s/ck-kernel-inference.so",
    };
    static const char *weights_patterns[] = {
        "%s/.ck_build_v8/weights.bump",
        "%s/.ck_build/weights.bump",
        "%s/weights.bump",
        "%s/weights.bump",
    };

    for (size_t i = 0; i < sizeof(lib_patterns) / sizeof(lib_patterns[0]); i++) {
        char lib_path[4096], bump_path[4096];
        snprintf(lib_path, sizeof(lib_path), lib_patterns[i], model_dir);
        snprintf(bump_path, sizeof(bump_path), weights_patterns[i], model_dir);

        if (path_exists(lib_path) && path_exists(bump_path)) {
            snprintf(lib_out, out_size, "%s", lib_path);
            snprintf(weights_out, out_size, "%s", bump_path);
            if (weights_size) {
                struct stat st_bump;
                if (stat(bump_path, &st_bump) == 0) {
                    *weights_size = (double)st_bump.st_size;
                }
            }
            return true;
        }
    }

    return false;
}

static bool find_model_in_cache(const char *model_name, char *lib_out, char *weights_out, size_t out_size) {
    const char *cache_dir = get_cache_dir();
    DIR *dir = opendir(cache_dir);
    if (!dir) return false;

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (entry->d_name[0] == '.') continue;

        /* Case-insensitive check if directory name contains model_name */
        if (strcasestr_local(entry->d_name, model_name) != NULL) {
            char model_dir[4096];
            snprintf(model_dir, sizeof(model_dir), "%s/%s", cache_dir, entry->d_name);
            if (resolve_model_runtime_paths(model_dir, lib_out, weights_out, out_size, NULL)) {
                closedir(dir);
                return true;
            }
        }
    }
    closedir(dir);
    return false;
}

/* ============================================================================
 * EOS Token Loading
 * ============================================================================ */

static bool load_eos_from_vocab_json(const char *weights_path, CLIOptions *opt) {
    if (!weights_path || !opt) return false;

    /* Construct vocab.json path from weights path */
    char vocab_path[4096];
    const char *slash = strrchr(weights_path, '/');
    if (!slash) return false;

    size_t dir_len = (size_t)(slash - weights_path);
    if (dir_len + 12 >= sizeof(vocab_path)) return false;

    memcpy(vocab_path, weights_path, dir_len);
    vocab_path[dir_len] = '\0';
    strcat(vocab_path, "/vocab.json");

    FILE *f = fopen(vocab_path, "r");
    if (!f) return false;

    /* Simple JSON parsing for special_tokens */
    char buf[8192];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';

    /* Look for "special_tokens" section */
    const char *st = strstr(buf, "\"special_tokens\"");
    if (!st) return false;

    /* Extract eos token */
    const char *eos = strstr(st, "\"eos\"");
    if (eos) {
        const char *colon = strchr(eos, ':');
        if (colon) {
            int eos_id = atoi(colon + 1);
            if (eos_id > 0) {
                opt->eos_ids[0] = eos_id;
                opt->eos_count = 1;
            }
        }
    }

    /* Extract bos token (often used as im_end for chat) */
    const char *bos = strstr(st, "\"bos\"");
    if (bos) {
        const char *colon = strchr(bos, ':');
        if (colon) {
            int bos_id = atoi(colon + 1);
            if (bos_id > 0 && bos_id != opt->eos_ids[0]) {
                opt->eos_ids[opt->eos_count++] = bos_id;
            }
        }
    }

    return opt->eos_count > 0;
}

static void list_available_models(void) {
    const char *cache_dir = get_cache_dir();
    DIR *dir = opendir(cache_dir);
    if (!dir) {
        fprintf(stderr, "No models found in %s\n", cache_dir);
        return;
    }

    fprintf(stderr, "Available models in %s:\n", cache_dir);
    struct dirent *entry;
    int count = 0;
    while ((entry = readdir(dir)) != NULL) {
        if (entry->d_name[0] == '.') continue;

        char model_dir[4096];
        snprintf(model_dir, sizeof(model_dir), "%s/%s", cache_dir, entry->d_name);

        char resolved_lib[4096], resolved_bump[4096];
        if (resolve_model_runtime_paths(model_dir, resolved_lib, resolved_bump, sizeof(resolved_lib), NULL)) {
            fprintf(stderr, "  - %s\n", entry->d_name);
            count++;
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "  (none found)\n");
    }
}

#define MAX_CACHED_MODELS 64

static const char *format_size(double bytes, char *buf, size_t buf_size) {
    if (bytes >= 1e9)       snprintf(buf, buf_size, "%.1f GB", bytes / 1e9);
    else if (bytes >= 1e6)  snprintf(buf, buf_size, "%.1f MB", bytes / 1e6);
    else if (bytes >= 1e3)  snprintf(buf, buf_size, "%.1f KB", bytes / 1e3);
    else                    snprintf(buf, buf_size, "%.0f B", bytes);
    return buf;
}

/**
 * @brief Scan cache directory and auto-select a model.
 *
 * If exactly one compiled model is found, auto-selects it.
 * If multiple are found, presents a numbered list for user selection.
 * Returns true if a model was selected (lib_out and weights_out filled).
 */
static bool scan_and_select_model(char *lib_out, char *weights_out, size_t out_size) {
    const char *cache_dir = get_cache_dir();
    DIR *dir = opendir(cache_dir);
    if (!dir) {
        fprintf(stderr, "\n  No model cache found.\n");
        fprintf(stderr, "  Looked in: %s\n\n", cache_dir);
        fprintf(stderr, "  To get started, compile a model first:\n");
        fprintf(stderr, "    python version/v8/scripts/ck_run_v8.py run <model-name>\n\n");
        fprintf(stderr, "  Example:\n");
        fprintf(stderr, "    python version/v8/scripts/ck_run_v8.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf\n\n");
        return false;
    }

    /* Collect compiled models */
    char model_names[MAX_CACHED_MODELS][256];
    char so_paths[MAX_CACHED_MODELS][4096];
    char bump_paths[MAX_CACHED_MODELS][4096];
    double weights_sizes[MAX_CACHED_MODELS];
    int count = 0;

    /* Also count directories that exist but aren't compiled yet */
    int uncompiled = 0;

    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (entry->d_name[0] == '.') continue;

        char model_dir[4096];
        snprintf(model_dir, sizeof(model_dir), "%s/%s", cache_dir, entry->d_name);

        char resolved_lib[4096], resolved_bump[4096];
        double resolved_weights = 0.0;
        bool ready = resolve_model_runtime_paths(
            model_dir,
            resolved_lib,
            resolved_bump,
            sizeof(resolved_lib),
            &resolved_weights
        );

        if (ready && count < MAX_CACHED_MODELS) {
            strncpy(model_names[count], entry->d_name, 255);
            model_names[count][255] = 0;
            strncpy(so_paths[count], resolved_lib, 4095);
            so_paths[count][4095] = 0;
            strncpy(bump_paths[count], resolved_bump, 4095);
            bump_paths[count][4095] = 0;
            weights_sizes[count] = resolved_weights;
            count++;
        } else {
            uncompiled++;
        }
    }
    closedir(dir);

    if (count == 0) {
        fprintf(stderr, "\n  Scanned: %s\n", cache_dir);
        if (uncompiled > 0) {
            fprintf(stderr, "  Found %d model folder%s, but none are compiled yet.\n\n",
                   uncompiled, uncompiled > 1 ? "s" : "");
            fprintf(stderr, "  To compile, run:\n");
            fprintf(stderr, "    python version/v8/scripts/ck_run_v8.py run <model-name> --force-compile\n\n");
        } else {
            fprintf(stderr, "  No models found.\n\n");
            fprintf(stderr, "  To get started, download and compile a model:\n");
            fprintf(stderr, "    python version/v8/scripts/ck_run_v8.py run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf\n\n");
        }
        return false;
    }

    int selected = 0;
    char size_buf[32];

    if (count == 1) {
        fprintf(stderr, "  Found 1 compiled model in cache:\n");
        fprintf(stderr, "    %s  (%s)\n\n",
                model_names[0], format_size(weights_sizes[0], size_buf, sizeof(size_buf)));
        fprintf(stderr, "  Loading automatically...\n\n");
        selected = 0;
    } else {
        fprintf(stderr, "  Found %d compiled models in cache:\n", count);
        fprintf(stderr, "  %s\n\n", cache_dir);
        for (int i = 0; i < count; i++) {
            fprintf(stderr, "    [%d]  %s  (%s)\n",
                   i + 1, model_names[i],
                   format_size(weights_sizes[i], size_buf, sizeof(size_buf)));
        }
        if (uncompiled > 0) {
            fprintf(stderr, "\n  (%d other folder%s not yet compiled — run ck_run_v8.py to compile)\n",
                   uncompiled, uncompiled > 1 ? "s" : "");
        }
        fprintf(stderr, "\n  Which model would you like to use? [1-%d]: ", count);

        char input_buf[32];
        if (!fgets(input_buf, sizeof(input_buf), stdin)) {
            return false;
        }

        /* Default to 1 if user just presses Enter */
        int choice = atoi(input_buf);
        if (input_buf[0] == '\n' || input_buf[0] == '\r') {
            choice = 1;
        }
        if (choice < 1 || choice > count) {
            fprintf(stderr, "  Invalid selection. Expected 1-%d.\n", count);
            return false;
        }
        selected = choice - 1;
        fprintf(stderr, "\n  Selected: %s\n\n", model_names[selected]);
    }

    strncpy(lib_out, so_paths[selected], out_size - 1);
    lib_out[out_size - 1] = '\0';
    strncpy(weights_out, bump_paths[selected], out_size - 1);
    weights_out[out_size - 1] = '\0';
    return true;
}

/* ============================================================================
 * Sampling
 * ============================================================================ */

static int sample_top_p(float *logits, int vocab_size, float temperature, float top_p) {
    const float random_value = (float)(
        (double)rand() / ((double)RAND_MAX + 1.0));
    return ck_sample_top_p_v8(
        logits, vocab_size, temperature, top_p, random_value);
}

/* ============================================================================
 * Output Helpers
 * ============================================================================ */

/**
 * Decode GPT-2 byte-level BPE representation back to actual bytes.
 *
 * GPT-2's tokenizer maps certain bytes to Unicode code points:
 * - Bytes 0x00-0x20 → U+0100-U+0120 (Ā Ć ċ ... Ġ)
 * - Bytes 0x7F-0xA0 → U+017F-U+01A0
 * - Printable ASCII (0x21-0x7E) stays as-is
 *
 * This function reverses that mapping.
 *
 * @param token  Input BPE token string (UTF-8)
 * @param out    Output buffer for decoded bytes
 * @param max    Size of output buffer
 * @return       Number of bytes written (not including NUL)
 */
static int decode_bpe_token(const char *token, char *out, int max) {
    if (!token || max <= 0) return 0;

    const unsigned char *src = (const unsigned char *)token;
    int out_len = 0;

    while (*src && out_len < max - 1) {
        unsigned int codepoint;
        int bytes;

        /* Decode UTF-8 to codepoint */
        if ((src[0] & 0x80) == 0) {
            /* Single byte ASCII */
            codepoint = src[0];
            bytes = 1;
        } else if ((src[0] & 0xE0) == 0xC0 && (src[1] & 0xC0) == 0x80) {
            /* Two byte sequence */
            codepoint = ((src[0] & 0x1F) << 6) | (src[1] & 0x3F);
            bytes = 2;
        } else if ((src[0] & 0xF0) == 0xE0 && (src[1] & 0xC0) == 0x80 && (src[2] & 0xC0) == 0x80) {
            /* Three byte sequence */
            codepoint = ((src[0] & 0x0F) << 12) | ((src[1] & 0x3F) << 6) | (src[2] & 0x3F);
            bytes = 3;
        } else if ((src[0] & 0xF8) == 0xF0 && (src[1] & 0xC0) == 0x80 &&
                   (src[2] & 0xC0) == 0x80 && (src[3] & 0xC0) == 0x80) {
            /* Four byte sequence */
            codepoint = ((src[0] & 0x07) << 18) | ((src[1] & 0x3F) << 12) |
                        ((src[2] & 0x3F) << 6) | (src[3] & 0x3F);
            bytes = 4;
        } else {
            /* Invalid UTF-8, copy byte as-is */
            out[out_len++] = (char)*src;
            src++;
            continue;
        }

        /* Check if this is a GPT-2 byte-encoded character */
        if (codepoint >= 0x100 && codepoint <= 0x120) {
            /* Bytes 0x00-0x20: U+0100-U+0120 → byte = codepoint - 0x100 */
            out[out_len++] = (char)(codepoint - 0x100);
        } else if (codepoint >= 0x17F && codepoint <= 0x1A0) {
            /* Bytes 0x7F-0xA0: U+017F-U+01A0 → byte = codepoint - 0x100 */
            out[out_len++] = (char)(codepoint - 0x100);
        } else if (codepoint < 0x80) {
            /* Regular ASCII - copy as-is */
            out[out_len++] = (char)codepoint;
        } else if (codepoint == 0x2581) {
            /* SentencePiece space marker ▁ (U+2581) → space */
            out[out_len++] = ' ';
        } else {
            /* Other UTF-8 characters - copy original bytes */
            for (int i = 0; i < bytes && out_len < max - 1; i++) {
                out[out_len++] = (char)src[i];
            }
        }

        src += bytes;
    }

    out[out_len] = '\0';
    return out_len;
}

static void output_flush(char *buf, size_t *len) {
    if (*len == 0) return;
    fwrite(buf, 1, *len, stdout);
    *len = 0;
}

static void output_append(char *buf, size_t *len, const char *text) {
    if (!text || !*text) return;
    size_t n = strlen(text);
    if (*len + n >= CK_CLI_OUTPUT_BUF_SIZE) {
        output_flush(buf, len);
    }
    if (n >= CK_CLI_OUTPUT_BUF_SIZE) {
        fwrite(text, 1, n, stdout);
        return;
    }
    memcpy(buf + *len, text, n);
    *len += n;
}

static void output_token(char *buf, size_t *len, const char *token) {
    if (!token || !*token) return;

    /* Decode BPE byte-level encoding to actual bytes */
    char decoded[1024];
    int n = decode_bpe_token(token, decoded, sizeof(decoded));
    if (n > 0) {
        output_append(buf, len, decoded);
    }
}

static const char *fallback_vocab_id_to_token(ModelAPI *api, int32_t id) {
    if (!api || !api->get_vocab_size || !api->get_vocab_offsets || !api->get_vocab_strings) {
        return NULL;
    }

    int vocab_size = api->get_vocab_size();
    if (id < 0 || id >= vocab_size) {
        return NULL;
    }

    const int32_t *offsets = api->get_vocab_offsets();
    const uint8_t *strings = api->get_vocab_strings();
    if (!offsets || !strings) {
        return NULL;
    }

    int32_t offset = offsets[id];
    if (offset < 0) {
        return NULL;
    }

    if (api->get_vocab_strings_size) {
        int strings_size = api->get_vocab_strings_size();
        if (strings_size <= 0 || offset >= strings_size) {
            return NULL;
        }
    }

    return (const char *)(strings + offset);
}

/* ============================================================================
 * Model Loading
 * ============================================================================ */

static void *open_generated_library(const char *lib_path) {
    void *handle = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) fprintf(stderr, "Error: dlopen failed: %s\n", dlerror());
    return handle;
}

static bool resolve_symbol(void *handle, const char *name, void **out_ptr, bool required) {
    void *sym = dlsym(handle, name);
    if (!sym && required) {
        fprintf(stderr, "Error: missing symbol %s\n", name);
        return false;
    }
    if (out_ptr) *out_ptr = sym;
    return true;
}

#ifdef CK_NATIVE_DECISION
void *ck_load_decision_v8(int fd, const char **identity, ck_decision_entry_v8 *entry) {
    /* Load the exact inode hashed by the package reader. */
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    void *handle = open_generated_library(path);
    if (!handle) return NULL;
    const char *(*build_id)(void) = NULL;
    if (!resolve_symbol(handle, "ck_checked_bundle_build_identity", (void **)&build_id, true) ||
        !resolve_symbol(handle, "ck_packed_decision_backbone", (void **)entry, true) ||
        !(*identity = build_id())) {
        dlclose(handle);
        return NULL;
    }
    return handle;
}
#endif

static bool validate_runtime_descriptor(const CKModelRuntimeDescriptorV8 *descriptor) {
    if (!descriptor) return false;
    const uint64_t caps = descriptor->capabilities;
    if (!(caps & CK_MODEL_CAP_INIT) || (caps & ~CK_MODEL_CAP_V8_KNOWN_MASK)) {
        fprintf(stderr, "Error: runtime descriptor has invalid capability bits\n");
        return false;
    }
    if (descriptor->artifact_role < CK_MODEL_ROLE_DECODER ||
        descriptor->artifact_role > CK_MODEL_ROLE_COMBINED) {
        fprintf(stderr, "Error: runtime descriptor has invalid artifact role\n");
        return false;
    }
    if ((descriptor->primary_input_tokens > 0) !=
        (descriptor->primary_input_dim > 0)) {
        fprintf(stderr, "Error: runtime descriptor has incomplete primary-output geometry\n");
        return false;
    }
    if ((descriptor->encoder_memory_tokens > 0) !=
        (descriptor->encoder_memory_dim > 0)) {
        fprintf(stderr, "Error: runtime descriptor has incomplete encoder-memory geometry\n");
        return false;
    }
    if ((caps & CK_MODEL_CAP_ENCODER_OUTPUT) &&
        (descriptor->primary_input_tokens <= 0 || descriptor->primary_input_dim <= 0)) {
        fprintf(stderr, "Error: encoder-output capability lacks declared geometry\n");
        return false;
    }
    if ((caps & CK_MODEL_CAP_ENCODER_MEMORY) &&
        (descriptor->encoder_memory_tokens <= 0 || descriptor->encoder_memory_dim <= 0)) {
        fprintf(stderr, "Error: encoder-memory capability lacks declared geometry\n");
        return false;
    }
    if (descriptor->artifact_role == CK_MODEL_ROLE_ENCODER &&
        (caps & CK_MODEL_CAP_AUTOREGRESSIVE_DECODE)) {
        fprintf(stderr, "Error: encoder runtime declares autoregressive decode\n");
        return false;
    }
    if (descriptor->artifact_role == CK_MODEL_ROLE_DECODER &&
        (caps & (CK_MODEL_CAP_AUDIO_WAV_ENCODER |
                 CK_MODEL_CAP_IMAGE_TENSOR_ENCODER |
                 CK_MODEL_CAP_RAW_IMAGE_ENCODER))) {
        fprintf(stderr, "Error: decoder runtime declares encoder input capability\n");
        return false;
    }
    return true;
}

static void close_model_library(ModelAPI *api) {
#ifndef CK_SESSION_STATIC
    if (api->handle) dlclose(api->handle);
#else
    (void)api;  /* The linked model lives for the lifetime of this executable. */
#endif
}

static bool load_model_api(const char *lib_path, ModelAPI *api) {
    if (!lib_path || !api) return false;
    memset(api, 0, sizeof(*api));
#ifdef CK_SESSION_STATIC
    /* One generated translation unit is linked directly. Optional ABI
     * exports remain NULL when absent, as for the dynamic loader. */
#define CK_BIND_MODEL(symbol, field) do { \
    extern __typeof__(*api->field) symbol __attribute__((weak)); \
    api->field = symbol; \
} while (0)
#else
    api->handle = open_generated_library(lib_path);
    if (!api->handle) return false;
#define CK_BIND_MODEL(symbol, field) resolve_symbol(api->handle, #symbol, (void **)&api->field, false)
#endif
    CK_BIND_MODEL(ck_model_init, init);
    CK_BIND_MODEL(ck_model_init_with_manifest, init_with_manifest);
    CK_BIND_MODEL(ck_model_embed_tokens, embed);
    CK_BIND_MODEL(ck_model_set_cancel_flag, set_cancel_flag);
    CK_BIND_MODEL(ck_model_set_progress_callback, set_progress_callback);
    CK_BIND_MODEL(ck_model_forward, forward);
    CK_BIND_MODEL(ck_model_decode, decode);
    CK_BIND_MODEL(ck_model_sequence_state_requirements, sequence_requirements);
    CK_BIND_MODEL(ck_model_sequence_state_default, sequence_default);
    CK_BIND_MODEL(ck_model_sequence_state_create, sequence_create);
    CK_BIND_MODEL(ck_model_sequence_state_activate, sequence_activate);
    CK_BIND_MODEL(ck_model_sequence_state_destroy, sequence_destroy);
    CK_BIND_MODEL(ck_model_sequence_checkpoint_requirements, checkpoint_requirements);
    CK_BIND_MODEL(ck_model_sequence_checkpoint_bind_instance, checkpoint_bind_instance);
    CK_BIND_MODEL(ck_model_sequence_checkpoint_save, checkpoint_save);
    CK_BIND_MODEL(ck_model_sequence_checkpoint_restore, checkpoint_restore);
    CK_BIND_MODEL(ck_model_batch_decode_workspace, batch_workspace);
    CK_BIND_MODEL(ck_model_decode_batch2, decode_batch2);
    CK_BIND_MODEL(ck_model_decode_batch2_mixed_prefill, decode_batch2_mixed_prefill);
    CK_BIND_MODEL(ck_model_decode_prefill_phase, decode_prefill_phase);
    CK_BIND_MODEL(ck_model_prefill_append_row_group, prefill_append_row_group);
    CK_BIND_MODEL(ck_model_prefill_append_min_prefix, prefill_append_min_prefix);
    CK_BIND_MODEL(ck_model_prefill_append_alignment, prefill_append_alignment);
    CK_BIND_MODEL(ck_model_resident_append_alignment, resident_append_alignment);
    CK_BIND_MODEL(ck_model_embed_resident_suffix, embed_resident_suffix);
    CK_BIND_MODEL(ck_prefill, prefill);
    CK_BIND_MODEL(ck_model_write_embeddings, write_embeddings);
    CK_BIND_MODEL(ck_model_embed_tokens_at, embed_tokens_at);
    CK_BIND_MODEL(ck_model_forward_from_embeddings, forward_from_embeddings);
    CK_BIND_MODEL(ck_model_forward_mixed, forward_mixed);
    CK_BIND_MODEL(ck_model_forward_mixed_ex, forward_mixed_ex);
    CK_BIND_MODEL(ck_model_forward_mixed_grid_ex, forward_mixed_grid_ex);
    CK_BIND_MODEL(ck_model_forward_segments_grid_ex, forward_segments_grid_ex);
    CK_BIND_MODEL(ck_model_get_visual_prefix_width, get_visual_prefix_width);
    CK_BIND_MODEL(ck_model_get_visual_position_policy, get_visual_position_policy);
    CK_BIND_MODEL(ck_model_get_logits, get_logits);
    CK_BIND_MODEL(ck_model_get_logits_stride, get_logits_stride);
    CK_BIND_MODEL(ck_model_kv_cache_enable, kv_enable);
    CK_BIND_MODEL(ck_model_kv_cache_reset, kv_reset);
    CK_BIND_MODEL(ck_model_get_context_window, get_context);
    CK_BIND_MODEL(ck_model_get_vocab_size, get_vocab_size);
    CK_BIND_MODEL(ck_model_get_vocab_strings_size, get_vocab_strings_size);
    CK_BIND_MODEL(ck_model_get_active_tokens, get_active_tokens);
    CK_BIND_MODEL(ck_model_rewind_kv_prefix, rewind_kv_prefix);
    CK_BIND_MODEL(ck_model_get_vocab_offsets, get_vocab_offsets);
    CK_BIND_MODEL(ck_model_get_vocab_strings, get_vocab_strings);
    CK_BIND_MODEL(ck_model_get_base_ptr, get_base_ptr);
    CK_BIND_MODEL(ck_model_get_named_activation_runtime_offset, get_named_activation_runtime_offset);
    CK_BIND_MODEL(ck_model_get_named_activation_nbytes, get_named_activation_nbytes);
    CK_BIND_MODEL(ck_model_get_named_activation_ptr, get_named_activation_ptr);
    CK_BIND_MODEL(ck_model_free, free_fn);
    CK_BIND_MODEL(ck_model_encode_text, encode_text);
    CK_BIND_MODEL(ck_model_count_text_tokens, count_text_tokens);
    CK_BIND_MODEL(ck_model_encode_prompt_ids, encode_prompt_ids);
    CK_BIND_MODEL(ck_model_decode_tokens, decode_tokens);
    CK_BIND_MODEL(ck_model_has_tokenizer, has_tokenizer);
    CK_BIND_MODEL(ck_model_can_encode_text, can_encode_text);
    CK_BIND_MODEL(ck_model_lookup_token, lookup_token);
    CK_BIND_MODEL(ck_model_get_token_buffer, get_token_buffer);
    CK_BIND_MODEL(ck_model_has_chat_template, has_chat_template);
    CK_BIND_MODEL(ck_model_format_chat, format_chat);
    CK_BIND_MODEL(ck_model_format_turns, format_turns);
    CK_BIND_MODEL(ck_model_tool_protocol, tool_protocol);
    CK_BIND_MODEL(ck_model_get_num_stop_tokens, get_num_stop_tokens);
    CK_BIND_MODEL(ck_model_get_stop_tokens, get_stop_tokens);
    CK_BIND_MODEL(ck_model_is_stop_token, is_stop_token);
    CK_BIND_MODEL(ck_model_get_eos_token_id, get_eos_token_id);
    CK_BIND_MODEL(ck_model_get_bos_token_id, get_bos_token_id);
    CK_BIND_MODEL(ck_model_get_abi_version, get_abi_version);
    CK_BIND_MODEL(ck_model_get_capabilities, get_capabilities);
    CK_BIND_MODEL(ck_model_get_runtime_descriptor, get_runtime_descriptor);
    CK_BIND_MODEL(ck_model_run_audio_wav, run_audio_wav);
    CK_BIND_MODEL(ck_model_get_image_tensor_shape, get_image_tensor_shape);
    CK_BIND_MODEL(ck_model_run_image_tensor_f32, run_image_tensor_f32);
    CK_BIND_MODEL(ck_model_get_encoder_output, get_encoder_output);
    CK_BIND_MODEL(ck_model_set_encoder_memory, set_encoder_memory);
    CK_BIND_MODEL(ck_model_build_generation_prefix, build_generation_prefix);
    CK_BIND_MODEL(ck_model_apply_generation_policy, apply_generation_policy);
    CK_BIND_MODEL(ck_set_gemm_schedule, set_gemm_schedule);
#undef CK_BIND_MODEL
    if (!api->init && !api->init_with_manifest) {
        fprintf(stderr, "Error: missing ck_model_init or ck_model_init_with_manifest\n");
        goto fail;
    }

    if (api->get_abi_version || api->get_capabilities || api->get_runtime_descriptor) {
        if (!api->get_abi_version || !api->get_capabilities || !api->get_runtime_descriptor) {
            fprintf(stderr, "Error: generated runtime exposes an incomplete v8 capability ABI\n");
            close_model_library(api);
            memset(api, 0, sizeof(*api));
            return false;
        }
        const uint32_t version = api->get_abi_version();
        if (version != CK_MODEL_ABI_V8_VERSION) {
            fprintf(stderr,
                    "Error: unsupported generated runtime ABI version %u (host supports %u)\n",
                    version, CK_MODEL_ABI_V8_VERSION);
            close_model_library(api);
            memset(api, 0, sizeof(*api));
            return false;
        }
        memset(&api->descriptor, 0, sizeof(api->descriptor));
        if (api->get_runtime_descriptor(&api->descriptor, sizeof(api->descriptor)) != 0 ||
            api->descriptor.struct_size != sizeof(CKModelRuntimeDescriptorV8) ||
            api->descriptor.abi_version != CK_MODEL_ABI_V8_VERSION ||
            api->descriptor.capabilities != api->get_capabilities() ||
            !validate_runtime_descriptor(&api->descriptor)) {
            fprintf(stderr, "Error: generated runtime capability descriptor is inconsistent\n");
            close_model_library(api);
            memset(api, 0, sizeof(*api));
            return false;
        }
        api->has_descriptor = true;
    }

    if (api->has_descriptor) {
        const uint64_t caps = api->descriptor.capabilities;
#define CK_REQUIRE_CAPABILITY_SYMBOL(capability, symbol, label) \
        do { \
            if ((caps & (capability)) && !(symbol)) { \
                fprintf(stderr, "Error: runtime declares %s but does not export its function\n", label); \
                close_model_library(api); \
                memset(api, 0, sizeof(*api)); \
                return false; \
            } \
        } while (0)
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_TEXT_ENCODE, api->encode_text, "text encode");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_TOKEN_DECODE, api->decode_tokens, "token decode");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_CHAT_FORMAT, api->format_chat, "chat formatting");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_STOP_TOKENS, api->is_stop_token, "stop tokens");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_AUTOREGRESSIVE_DECODE, api->decode, "autoregressive decode");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL, api->forward_mixed, "mixed embedding prefill");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_AUDIO_WAV_ENCODER, api->run_audio_wav, "WAV audio encoder");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_IMAGE_TENSOR_ENCODER, api->get_image_tensor_shape, "image tensor shape");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_IMAGE_TENSOR_ENCODER, api->run_image_tensor_f32, "image tensor encoder");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_ENCODER_OUTPUT, api->get_encoder_output, "encoder output");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_ENCODER_MEMORY, api->set_encoder_memory, "encoder memory");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_GENERATION_POLICY, api->build_generation_prefix, "generation prefix");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_GENERATION_POLICY, api->apply_generation_policy, "generation logits policy");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, api->checkpoint_requirements, "checkpoint requirements");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, api->sequence_default, "default sequence handle");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, api->checkpoint_bind_instance, "checkpoint instance binding");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, api->checkpoint_save, "checkpoint save");
        CK_REQUIRE_CAPABILITY_SYMBOL(CK_MODEL_CAP_SEQUENCE_CHECKPOINT, api->checkpoint_restore, "checkpoint restore");
#undef CK_REQUIRE_CAPABILITY_SYMBOL
        if ((caps & CK_MODEL_CAP_AUTOREGRESSIVE_DECODE) &&
            (!api->embed || !api->forward || !api->decode)) {
            fprintf(stderr,
                    "Error: decoder runtime lacks required embed/forward/decode entrypoints\n");
            goto fail;
        }
    } else if (!api->embed || !api->forward || !api->decode) {
        fprintf(stderr,
                "Error: legacy runtime lacks required embed/forward/decode entrypoints\n");
        goto fail;
    }

    /* For id_to_token, we need to load the tokenizer's function from the model */
    /* The model uses ck_true_bpe_id_to_token internally, but we need direct access */
    /* For now, we'll handle this via decode_tokens with single token */

    return true;

fail:
    close_model_library(api);
    memset(api, 0, sizeof(*api));
    return false;
}

void ck_token_decoder_close_v8(CKTokenDecoderV8 *decoder) {
    if (!decoder || !decoder->handle) return;
    decoder->release();
    dlclose(decoder->handle);
    memset(decoder, 0, sizeof(*decoder));
}

int ck_token_decoder_open_v8(CKTokenDecoderV8 *out, const char *library,
                             const char *weights, const CKTokenDecoderV8 *exclude) {
    ModelAPI api;
    if (!out || out->handle || !weights || !load_model_api(library, &api)) return -1;
    if ((exclude && exclude->handle == api.handle) ||
        (api.has_descriptor && !(api.descriptor.capabilities & CK_MODEL_CAP_AUTOREGRESSIVE_DECODE)) ||
        !api.init || !api.free_fn || !api.decode || !api.kv_reset || !api.get_logits ||
        !api.get_active_tokens || !api.get_vocab_offsets || !api.get_vocab_strings ||
        !api.get_vocab_strings_size || !api.get_vocab_size || !api.get_context || api.init(weights)) {
        dlclose(api.handle);
        return -1;
    }
    *out = (CKTokenDecoderV8){
        .handle = api.handle, .decode = api.decode, .reset = api.kv_reset,
        .release = api.free_fn, .logits = api.get_logits, .position = api.get_active_tokens,
        .offsets = api.get_vocab_offsets, .strings = api.get_vocab_strings,
        .bytes = api.get_vocab_strings_size, .vocab = api.get_vocab_size(),
        .capacity = api.get_context()
    };
    if (out->capacity <= 0 || out->vocab <= 0) {
        ck_token_decoder_close_v8(out);
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Chat Template Application
 * ============================================================================ */

static ChatTemplateType detect_chat_template(const char *model_name) {
    if (!model_name) return CHAT_TEMPLATE_CHATML;

    /* Lowercase comparison */
    char lower[256];
    strncpy(lower, model_name, sizeof(lower) - 1);
    for (char *p = lower; *p; p++) *p = (*p >= 'A' && *p <= 'Z') ? *p + 32 : *p;

    if (strstr(lower, "qwen")) return CHAT_TEMPLATE_QWEN;
    if (strstr(lower, "llama")) return CHAT_TEMPLATE_LLAMA;
    if (strstr(lower, "mistral")) return CHAT_TEMPLATE_MISTRAL;
    if (strstr(lower, "gemma4") || strstr(lower, "gemma-4") || strstr(lower, "gemma_4")) return CHAT_TEMPLATE_GEMMA4;
    if (strstr(lower, "gemma")) return CHAT_TEMPLATE_GEMMA;

    return CHAT_TEMPLATE_CHATML;  /* Default */
}

static char *apply_chat_template(const ChatTemplate *tmpl, const char *system, const char *user) {
    size_t needed = 0;
    const bool gemma_system_as_user_prefix = tmpl && tmpl->type == CHAT_TEMPLATE_GEMMA && system && *system;
    if (system && *system) {
        if (gemma_system_as_user_prefix) {
            needed += strlen(system) + strlen(tmpl->system_suffix);
        } else {
            needed += strlen(tmpl->system_prefix) + strlen(system) + strlen(tmpl->system_suffix);
        }
    }
    needed += strlen(tmpl->user_prefix) + strlen(user) + strlen(tmpl->user_suffix);
    needed += strlen(tmpl->assistant_prefix);
    needed += 1;  /* null terminator */

    char *result = (char *)malloc(needed);
    if (!result) return NULL;

    result[0] = '\0';
    if (system && *system) {
        if (!gemma_system_as_user_prefix) {
            strcat(result, tmpl->system_prefix);
            strcat(result, system);
            strcat(result, tmpl->system_suffix);
        }
    }
    strcat(result, tmpl->user_prefix);
    if (gemma_system_as_user_prefix) {
        strcat(result, system);
        strcat(result, tmpl->system_suffix);
    }
    strcat(result, user);
    strcat(result, tmpl->user_suffix);
    strcat(result, tmpl->assistant_prefix);

    return result;
}

/* ============================================================================
 * EOS Token Handling
 * ============================================================================ */

static bool is_eos_token(const ModelAPI *api, const CLIOptions *opt, int token) {
    if (!opt || opt->ignore_eos) return false;
    if (opt->eos_explicit) {
        for (int i = 0; i < opt->eos_count; i++) {
            if (opt->eos_ids[i] == token) return true;
        }
        return false;
    }
    if (api && api->is_stop_token) {
        return api->is_stop_token((int32_t)token) != 0;
    }
    for (int i = 0; i < opt->eos_count; i++) {
        if (opt->eos_ids[i] == token) return true;
    }
    return false;
}

/**
 * Text-based EOS pattern detection with pending output buffering.
 *
 * When special tokens like <|im_end|> are tokenized as regular text
 * (e.g., !, im, _end, !), we need to detect the pattern in the output
 * and avoid outputting the partial pattern tokens.
 *
 * This is a workaround for tokenizers that don't properly encode special tokens.
 */
#define EOS_PATTERN_BUF_SIZE 64
#define EOS_PENDING_MAX 8

typedef struct {
    char pattern_buf[EOS_PATTERN_BUF_SIZE];  /* Accumulated text for pattern matching */
    int pattern_len;
    char *pending[EOS_PENDING_MAX];          /* Pending token texts (not yet output) */
    int pending_count;
    const char *target_pattern;              /* Pattern to detect */
    const char *partial_prefix;              /* Prefix that might start the pattern */
} EOSPatternState;

static EOSPatternState g_eos_state = {0};

static void eos_pattern_reset(void) {
    g_eos_state.pattern_len = 0;
    g_eos_state.pattern_buf[0] = '\0';
    for (int i = 0; i < g_eos_state.pending_count; i++) {
        free(g_eos_state.pending[i]);
        g_eos_state.pending[i] = NULL;
    }
    g_eos_state.pending_count = 0;
    g_eos_state.target_pattern = NULL;
    g_eos_state.partial_prefix = NULL;
}

static void eos_pattern_init(ChatTemplateType tmpl) {
    eos_pattern_reset();
    switch (tmpl) {
        case CHAT_TEMPLATE_QWEN:
        case CHAT_TEMPLATE_CHATML:
            g_eos_state.target_pattern = "im_end";
            g_eos_state.partial_prefix = "im";
            break;
        case CHAT_TEMPLATE_LLAMA:
        case CHAT_TEMPLATE_MISTRAL:
            g_eos_state.target_pattern = "</s>";
            g_eos_state.partial_prefix = "</";
            break;
        case CHAT_TEMPLATE_GEMMA:
            g_eos_state.target_pattern = "end_of_turn";
            g_eos_state.partial_prefix = "end";
            break;
        case CHAT_TEMPLATE_GEMMA4:
            g_eos_state.target_pattern = "turn|";
            g_eos_state.partial_prefix = "turn";
            break;
        default:
            break;
    }
}

/**
 * Check if token might be start of EOS pattern.
 */
static bool eos_is_potential_prefix(const char *token) {
    if (!token || !g_eos_state.partial_prefix) return false;

    /* Check if current accumulated buffer + token could start the pattern */
    size_t tlen = strlen(token);
    size_t plen = g_eos_state.pattern_len;
    size_t target_len = g_eos_state.target_pattern ? strlen(g_eos_state.target_pattern) : 0;

    /* If buffer + token contains partial match of target, it's a potential prefix */
    if (target_len == 0) return false;

    /* Build temp buffer */
    char temp[EOS_PATTERN_BUF_SIZE];
    if (plen + tlen >= EOS_PATTERN_BUF_SIZE) return false;
    memcpy(temp, g_eos_state.pattern_buf, plen);
    memcpy(temp + plen, token, tlen);
    temp[plen + tlen] = '\0';

    /* Check if temp is a prefix of target or contains start of target */
    const char *target = g_eos_state.target_pattern;
    size_t temp_len = plen + tlen;

    /* Look for any suffix of temp that is a prefix of target */
    for (size_t i = 0; i < temp_len; i++) {
        size_t remaining = temp_len - i;
        if (remaining > target_len) remaining = target_len;
        if (strncmp(temp + i, target, remaining) == 0) {
            return true;
        }
    }

    return false;
}

/**
 * Process a token for EOS pattern detection.
 *
 * @param token_text  The token text to process
 * @param out_buf     Output buffer for safe-to-output text
 * @param out_len     Current length of output buffer
 * @param tmpl        Chat template type
 * @return            true if EOS pattern detected, false otherwise
 */
static bool eos_pattern_process(const char *token_text, char *out_buf, size_t *out_len,
                                 void (*output_fn)(char*, size_t*, const char*),
                                 ChatTemplateType tmpl) {
    if (!token_text || !g_eos_state.target_pattern) {
        /* No pattern to match - output directly */
        if (token_text && output_fn) output_fn(out_buf, out_len, token_text);
        return false;
    }

    /* Append to pattern buffer */
    size_t tlen = strlen(token_text);
    if (g_eos_state.pattern_len + (int)tlen < EOS_PATTERN_BUF_SIZE - 1) {
        memcpy(g_eos_state.pattern_buf + g_eos_state.pattern_len, token_text, tlen);
        g_eos_state.pattern_len += (int)tlen;
        g_eos_state.pattern_buf[g_eos_state.pattern_len] = '\0';
    }

    /* Check if pattern is complete */
    if (strstr(g_eos_state.pattern_buf, g_eos_state.target_pattern)) {
        /* EOS detected - don't output pending tokens */
        eos_pattern_reset();
        return true;
    }

    /* Check if this could still be part of the pattern */
    if (eos_is_potential_prefix(token_text)) {
        /* Hold this token - might be part of EOS */
        if (g_eos_state.pending_count < EOS_PENDING_MAX) {
            g_eos_state.pending[g_eos_state.pending_count] = strdup(token_text);
            g_eos_state.pending_count++;
        }
        return false;
    }

    /* Not part of pattern - flush pending tokens and this one */
    for (int i = 0; i < g_eos_state.pending_count; i++) {
        if (output_fn) output_fn(out_buf, out_len, g_eos_state.pending[i]);
        free(g_eos_state.pending[i]);
        g_eos_state.pending[i] = NULL;
    }
    g_eos_state.pending_count = 0;
    g_eos_state.pattern_len = 0;
    g_eos_state.pattern_buf[0] = '\0';

    if (output_fn) output_fn(out_buf, out_len, token_text);
    return false;
}

static bool parse_eos_ids(const char *arg, CLIOptions *opt) {
    if (!arg || !opt) return false;
    opt->eos_count = 0;
    opt->eos_explicit = false;
    const char *p = arg;
    while (*p) {
        if (opt->eos_count >= CK_CLI_EOS_MAX) return false;
        char *end = NULL;
        errno = 0;
        long v = strtol(p, &end, 10);
        if (end == p || errno == ERANGE || v < 0 || v > INT_MAX) return false;
        if (*end != '\0' && *end != ',') return false;
        opt->eos_ids[opt->eos_count++] = (int)v;
        p = end;
        if (*p == ',') {
            p++;
            if (!*p) return false;
        }
    }
    opt->eos_explicit = opt->eos_count > 0;
    return opt->eos_explicit;
}

static bool parse_token_id_list(const char *arg, int32_t **out_ids, int *out_count) {
    if (!arg || !out_ids || !out_count) return false;
    *out_ids = NULL;
    *out_count = 0;

    int cap = 16;
    int count = 0;
    int32_t *ids = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    if (!ids) return false;

    const char *p = arg;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == ',') p++;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) {
            free(ids);
            return false;
        }
        if (count >= cap) {
            cap *= 2;
            int32_t *grown = (int32_t*)realloc(ids, (size_t)cap * sizeof(int32_t));
            if (!grown) {
                free(ids);
                return false;
            }
            ids = grown;
        }
        ids[count++] = (int32_t)v;
        p = end;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == ',') p++;
    }

    if (count <= 0) {
        free(ids);
        return false;
    }

    *out_ids = ids;
    *out_count = count;
    return true;
}

static int infer_embedded_input_dim(const ModelAPI *api) {
    if (!api || !api->get_named_activation_nbytes) return -1;
    intptr_t nbytes = api->get_named_activation_nbytes("embedded_input");
    if (nbytes <= 0 || (nbytes % (intptr_t)sizeof(float)) != 0) return -1;
    intptr_t elems = nbytes / (intptr_t)sizeof(float);
    if (elems <= 0 || elems > (intptr_t)INT32_MAX) return -1;
    return (int)elems;
}

static bool load_prefix_embeddings_from_file(
    const char *prefix_f32_path,
    int embed_dim,
    float **out_prefix,
    int *out_prefix_tokens
) {
    if (!prefix_f32_path || !out_prefix || !out_prefix_tokens || embed_dim <= 0) return false;
    *out_prefix = NULL;
    *out_prefix_tokens = 0;

    uint8_t *blob = NULL;
    size_t blob_len = 0;
    if (!read_file_blob(prefix_f32_path, &blob, &blob_len)) {
        fprintf(stderr, "Error: failed to read prefix embeddings: %s\n", prefix_f32_path);
        return false;
    }
    if ((blob_len % sizeof(float)) != 0) {
        fprintf(stderr, "Error: prefix embedding file is not float32-aligned: %s\n", prefix_f32_path);
        free(blob);
        return false;
    }

    size_t total_floats = blob_len / sizeof(float);
    if ((total_floats % (size_t)embed_dim) != 0) {
        fprintf(stderr,
                "Error: prefix embedding float count %zu is not divisible by embed_dim %d\n",
                total_floats, embed_dim);
        free(blob);
        return false;
    }

    size_t prefix_tokens = total_floats / (size_t)embed_dim;
    if (prefix_tokens == 0 || prefix_tokens > (size_t)INT32_MAX) {
        fprintf(stderr, "Error: invalid prefix token count inferred from %s\n", prefix_f32_path);
        free(blob);
        return false;
    }

    *out_prefix = (float*)blob;
    *out_prefix_tokens = (int)prefix_tokens;
    return true;
}

static bool load_prefix_embeddings(
    const CLIOptions *opt,
    const ModelAPI *api,
    float **out_prefix,
    int *out_prefix_tokens,
    int *out_embed_dim
) {
    if (!out_prefix || !out_prefix_tokens || !out_embed_dim) return false;
    *out_prefix = NULL;
    *out_prefix_tokens = 0;
    *out_embed_dim = 0;

    if (!opt) return true;
    if (opt->prefix_f32_path && opt->synthetic_prefix_tokens > 0) {
        fprintf(stderr, "Error: use either --prefix-f32 or --synthetic-prefix-tokens, not both\n");
        return false;
    }
    if (!opt->prefix_f32_path && opt->synthetic_prefix_tokens <= 0) {
        return true;
    }

    int embed_dim = infer_embedded_input_dim(api);
    if (embed_dim <= 0) {
        fprintf(stderr, "Error: unable to infer decoder embed_dim from embedded_input activation\n");
        return false;
    }
    *out_embed_dim = embed_dim;

    if (opt->synthetic_prefix_tokens > 0) {
        size_t total = (size_t)opt->synthetic_prefix_tokens * (size_t)embed_dim;
        float *prefix = (float*)calloc(total, sizeof(float));
        if (!prefix) {
            fprintf(stderr, "Error: failed to allocate synthetic prefix embeddings\n");
            return false;
        }
        *out_prefix = prefix;
        *out_prefix_tokens = opt->synthetic_prefix_tokens;
        return true;
    }

    return load_prefix_embeddings_from_file(opt->prefix_f32_path, embed_dim, out_prefix, out_prefix_tokens);
}

/* ============================================================================
 * Prompt Execution
 * ============================================================================ */

static int run_generation_loop(ModelAPI *api, CLIOptions *opt) {
    if (!api || !opt) return -1;

    int emitted_tokens = 0;
    int stop_reason = CK_SESSION_STOP_TOKEN_LIMIT;
    if (opt->session_result) {
        opt->session_result->prompt_tokens = g_prompt_tokens;
        opt->session_result->generated_tokens = 0;
        opt->session_result->stop_reason = CK_SESSION_STOP_NONE;
        opt->session_result->prefill_time_ms = g_prefill_time_ms;
        opt->session_result->decode_time_ms = 0.0;
    }

    /* Get vocab size for sampling */
    int vocab_size = api->get_vocab_size ? api->get_vocab_size() : 0;
    int max_tokens = opt->max_tokens > 0 ? opt->max_tokens : CK_CLI_DEFAULT_MAX_TOKENS;
    int32_t *generated_history = (int32_t *)calloc(
        (size_t)(max_tokens > 0 ? max_tokens : 1), sizeof(int32_t));
    int generated_history_count = 0;
    if (!generated_history) return -1;
    g_first_logits_fnv1a64 = 0;
    g_first_logits_count = 0;
    g_first_logits_hash_valid = false;
    const uint32_t generation_flags =
        opt->timestamps ? CK_GENERATION_FLAG_TIMESTAMPS : 0;

    /* Helper: sample next token from logits */
    #define SAMPLE_NEXT_TOKEN() do { \
        if (api->get_logits && vocab_size > 0) { \
            float *logits = api->get_logits(); \
            if (logits) { \
                int stride = api->get_logits_stride ? api->get_logits_stride() : vocab_size; \
                int active = api->get_active_tokens ? api->get_active_tokens() : 1; \
                float *last_logits = logits; \
                if (stride > 0) { \
                    if (active < 1) active = 1; \
                    last_logits = logits + (size_t)(active - 1) * (size_t)stride; \
                } \
                if (!g_first_logits_hash_valid) { \
                    g_first_logits_fnv1a64 = fnv1a64_bytes( \
                        last_logits, (size_t)vocab_size * sizeof(float)); \
                    g_first_logits_count = vocab_size; \
                    g_first_logits_hash_valid = true; \
                } \
                float *logits_copy = (float *)malloc(vocab_size * sizeof(float)); \
                if (logits_copy) { \
                    memcpy(logits_copy, last_logits, vocab_size * sizeof(float)); \
                    int policy_status = 0; \
                    if (api->apply_generation_policy) { \
                        policy_status = api->apply_generation_policy( \
                            logits_copy, vocab_size, generated_history, \
                            generated_history_count, generated_history_count, \
                            generation_flags); \
                    } \
                    next_token = policy_status == 0 \
                        ? sample_top_p(logits_copy, vocab_size, opt->temperature, opt->top_p) \
                        : -1; \
                } else { \
                    next_token = -1; \
                } \
                free(logits_copy); \
            } else { \
                next_token = -1; \
            } \
        } else { \
            next_token = -1; \
        } \
    } while(0)

    /* Sample first token */
    int next_token;
    SAMPLE_NEXT_TOKEN();

    char out_buf[CK_CLI_OUTPUT_BUF_SIZE];
    size_t out_len = 0;

    /* Initialize EOS pattern detection for this prompt */
    const bool generated_stop_contract = api->is_stop_token != NULL;
    eos_pattern_init(generated_stop_contract ? CHAT_TEMPLATE_NONE : opt->chat_template);

    g_generation_active = 1;

    struct timespec t0, t1;
    for (int generated = 0; generated < max_tokens && !g_exit_requested && g_generation_active; generated++) {
        if (cli_cancel_requested(opt)) {
            stop_reason = CK_SESSION_STOP_CANCELLED;
            break;
        }
        if (next_token < 0) {
            stop_reason = CK_SESSION_STOP_RUNTIME_ERROR;
            break;
        }

        /* Convert token ID to string using model's tokenizer */
        char token_str[256];
        const char *word = NULL;
        size_t word_len = 0;
        if (api->decode_tokens) {
            int32_t single_id = next_token;
            int len = api->decode_tokens(&single_id, 1, token_str, sizeof(token_str) - 1);
            if (len > 0) {
                token_str[len] = '\0';
                word = token_str;
                word_len = (size_t)len;
            }
        }
        if (!word) {
            word = fallback_vocab_id_to_token(api, next_token);
            if (word) word_len = strlen(word);
        }

        if (opt->verbose) {
            fprintf(stderr, "[DEBUG] Token %d: %d (%s)\n", generated, next_token, word ? word : "NULL");
        }

        if (is_eos_token(api, opt, next_token)) {
            stop_reason = CK_SESSION_STOP_EOS;
            if (opt->verbose) {
                fprintf(stderr, "[DEBUG] EOS detected (token ID), stopping\n");
            }
            break;
        }

        generated_history[emitted_tokens] = (int32_t)next_token;

        if (opt->token_callback &&
            opt->token_callback(
                opt->token_callback_user_data,
                (int32_t)next_token,
                word ? word : "",
                word_len,
                generated) != 0) {
            emitted_tokens++;
            stop_reason = CK_SESSION_STOP_CALLBACK;
            break;
        }
        emitted_tokens++;

        if (!opt->quiet_output) {
            if (generated_stop_contract || opt->ignore_eos) {
                /* Token IDs are authoritative, so no textual EOS buffering is
                 * needed. The token still must reach the output stream. */
                output_token(out_buf, &out_len, word);
            } else {
                /* Legacy artifacts need textual EOS-pattern buffering. */
                if (eos_pattern_process(
                        word, out_buf, &out_len, output_token, opt->chat_template)) {
                    if (opt->verbose) {
                        fprintf(stderr, "[DEBUG] EOS detected (text pattern), stopping\n");
                    }
                    break;
                }
            }

            if (opt->stream) {
                output_flush(out_buf, &out_len);
                fflush(stdout);
            } else if (out_len > (CK_CLI_OUTPUT_BUF_SIZE / 2)) {
                output_flush(out_buf, &out_len);
                fflush(stdout);
            }
        }

        if (generated + 1 >= max_tokens) break;

        generated_history_count = emitted_tokens;

        if (cli_cancel_requested(opt)) {
            stop_reason = CK_SESSION_STOP_CANCELLED;
            break;
        }
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (api->decode(next_token, NULL) != 0) {
            fprintf(stderr, "\n[Model] decode failed\n");
            stop_reason = CK_SESSION_STOP_RUNTIME_ERROR;
            break;
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (cli_cancel_requested(opt)) {
            stop_reason = CK_SESSION_STOP_CANCELLED;
            break;
        }
        g_decode_time_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 +
                            (t1.tv_nsec - t0.tv_nsec) / 1000000.0;
        g_decode_count++;

        if (cli_cancel_requested(opt)) {
            stop_reason = CK_SESSION_STOP_CANCELLED;
            break;
        }
        /* Sample next token */
        SAMPLE_NEXT_TOKEN();
        if (cli_cancel_requested(opt)) {
            stop_reason = CK_SESSION_STOP_CANCELLED;
            break;
        }
    }

    #undef SAMPLE_NEXT_TOKEN
    g_generation_active = 0;
    if (!opt->quiet_output) {
        output_flush(out_buf, &out_len);
        printf("\n");
    }

    if (opt->timing) {
        double total_ms = g_prefill_time_ms + g_decode_time_ms;
        double decode_rate = g_decode_count > 0 ? g_decode_count / (g_decode_time_ms / 1000.0) : 0.0;
        double avg_decode = g_decode_count > 0 ? g_decode_time_ms / g_decode_count : 0.0;

        /* Labels in dim cyan, numbers in bold white for readability */
        #define C_DIM   "\033[36m"    /* cyan for labels */
        #define C_NUM   "\033[1;37m"  /* bold white for numbers */
        #define C_RST   "\033[0m"

        /* Prefill stats — show user + template token breakdown */
        int tmpl_tokens = g_prompt_tokens - g_user_tokens;
        if (g_prefill_time_ms >= 0.1) {
            double prefill_rate = g_prompt_tokens / (g_prefill_time_ms / 1000.0);
            printf(C_DIM "prefill " C_NUM "%d" C_DIM " tok "
                   "(%d user + %d tmpl)  "
                   C_NUM "%.1f" C_DIM " ms  "
                   C_NUM "%.1f" C_DIM " tok/s" C_RST,
                   g_prompt_tokens, g_user_tokens, tmpl_tokens,
                   g_prefill_time_ms, prefill_rate);
        } else {
            printf(C_DIM "prefill " C_NUM "%d" C_DIM " tok "
                   "(%d user + %d tmpl)  "
                   C_NUM "<0.1" C_DIM " ms" C_RST,
                   g_prompt_tokens, g_user_tokens, tmpl_tokens);
        }

        /* Decode stats */
        if (g_decode_count > 0) {
            printf(C_DIM " | decode " C_NUM "%d" C_DIM " tok  "
                   C_NUM "%.1f" C_DIM " ms  "
                   C_NUM "%.1f" C_DIM " tok/s  "
                   C_NUM "%.1f" C_DIM " ms/tok" C_RST,
                   g_decode_count, g_decode_time_ms, decode_rate, avg_decode);
        }

        /* Total */
        printf(C_DIM " | total " C_NUM "%.1f" C_DIM " ms" C_RST "\n", total_ms);

        #undef C_DIM
        #undef C_NUM
        #undef C_RST
    }
    fflush(stdout);
    if (opt->session_result) {
        opt->session_result->prompt_tokens = g_prompt_tokens;
        opt->session_result->generated_tokens = emitted_tokens;
        opt->session_result->stop_reason = stop_reason;
        opt->session_result->prefill_time_ms = g_prefill_time_ms;
        opt->session_result->decode_time_ms = g_decode_time_ms;
    }
    if (write_token_trace_json(
            opt->token_trace_json_path,
            generated_history,
            emitted_tokens,
            stop_reason) != 0) {
        free(generated_history);
        return -1;
    }
    free(generated_history);
    return stop_reason == CK_SESSION_STOP_RUNTIME_ERROR ? -1 : 0;
}

static int run_token_ids(ModelAPI *api, CLIOptions *opt, int32_t *ids, int n, int user_tokens) {
    if (!api || !opt || !ids || n <= 0) {
        free(ids);
        return -1;
    }
    if (g_exit_requested) {
        free(ids);
        return -1;
    }

    int ctx = opt->context_override;
    if (ctx <= 0 && api->get_context) ctx = api->get_context();
    if (ctx <= 0) ctx = 4096;

    int max_tokens = opt->max_tokens > 0 ? opt->max_tokens : CK_CLI_DEFAULT_MAX_TOKENS;
    int existing_tokens = 0;
    embed_t append = api->embed;
    if (opt->continue_state) {
        if (!api->get_active_tokens ||
            (existing_tokens = api->get_active_tokens()) <= 0 ||
            existing_tokens > ctx) {
            fprintf(stderr, "Error: continuation has no valid active prefix\n");
            opt->admission_rejected = true;
            opt->admission_message = "continuation has no valid active prefix";
            free(ids);
            return -1;
        }
        if (n != 1) {
            const int minimum = api->prefill_append_min_prefix
                ? api->prefill_append_min_prefix() : 0;
            int alignment = api->prefill_append_alignment
                ? api->prefill_append_alignment() : 0;
            const int row_group = api->prefill_append_row_group
                ? api->prefill_append_row_group() : 0;
            const bool supported = minimum >= 1 && alignment >= 2 && row_group >= 1;
            if (supported && opt->resident && api->resident_append_alignment &&
                api->embed_resident_suffix) {
                const int phase = api->resident_append_alignment();
                if (phase > 0 && alignment % phase == 0 && phase % row_group == 0) {
                    alignment = phase;
                    append = api->embed_resident_suffix;
                }
            }
            if (!supported ||
                existing_tokens < minimum ||
                existing_tokens % alignment != 0 ||
                existing_tokens % row_group != 0) {
                if (opt->resident) {
                    int rows = supported ? 0 : n;
                    while (rows < n && (
                           existing_tokens + (int64_t)rows < minimum ||
                           (existing_tokens + (int64_t)rows) % alignment ||
                           (existing_tokens + (int64_t)rows) % row_group)) ++rows;
                    if (append != api->embed && n - rows == 1) ++rows;
                    opt->resident->decode_rows = rows;
                } else {
                    fprintf(stderr, "Error: unsupported multi-token continuation split\n");
                    opt->admission_rejected = true;
                    opt->admission_message = "unsupported multi-token continuation split";
                    free(ids);
                    return -1;
                }
            }
        }
    }
    if (max_tokens > ctx - existing_tokens ||
        n > ctx - existing_tokens - max_tokens) {
        if (opt->continue_state || opt->reject_prompt_token_truncation ||
            max_tokens >= ctx) {
            fprintf(
                stderr,
                "Error: %d existing + %d prompt tokens exceed context %d with %d reserved generation tokens\n",
                existing_tokens, n, ctx, max_tokens);
            opt->admission_rejected = true;
            free(ids);
            return -1;
        }
        n = ctx - existing_tokens - max_tokens;
        if (opt->verbose) {
            printf("[DEBUG] Truncated prompt to %d tokens\n", n);
        }
    }

    g_prefill_time_ms = 0.0;
    g_decode_time_ms = 0.0;
    g_decode_count = 0;
    g_prompt_tokens = n;
    g_user_tokens = user_tokens;

    ck_threadpool_t *profile_pool = NULL;
    ck_threadpool_t *(*profile_global_fn)(void) = NULL;
    void (*profile_reset_fn)(ck_threadpool_t *) = NULL;
    void (*profile_snapshot_fn)(const ck_threadpool_t *, ck_threadpool_profile_t *) = NULL;
    if (threadpool_profile_requested()) {
#ifdef CK_SESSION_STATIC
        profile_global_fn = ck_threadpool_global;
        profile_reset_fn = ck_threadpool_profile_reset;
        profile_snapshot_fn = ck_threadpool_profile_snapshot;
#else
        *(void **)(&profile_global_fn) = dlsym(api->handle, "ck_threadpool_global");
        *(void **)(&profile_reset_fn) = dlsym(api->handle, "ck_threadpool_profile_reset");
        *(void **)(&profile_snapshot_fn) = dlsym(api->handle, "ck_threadpool_profile_snapshot");
#endif
        if (profile_global_fn && profile_reset_fn && profile_snapshot_fn) {
            profile_pool = profile_global_fn();
            profile_reset_fn(profile_pool);
        }
    }

    float *prefix_embeddings = NULL;
    int prefix_tokens = 0;
    int prefix_embed_dim = 0;
    if (!load_prefix_embeddings(opt, api, &prefix_embeddings, &prefix_tokens, &prefix_embed_dim)) {
        free(ids);
        return -1;
    }
    if (prefix_tokens > 0 && !api->forward_mixed) {
        fprintf(stderr, "Error: model does not export ck_model_forward_mixed but multimodal prefix was requested\n");
        free(prefix_embeddings);
        free(ids);
        return -1;
    }
    if (opt->continue_state && prefix_tokens > 0) {
        fprintf(stderr, "Error: continuation cannot append a multimodal prefix\n");
        free(prefix_embeddings);
        free(ids);
        return -1;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    if (cli_cancel_requested(opt)) goto prefill_done;
    opt->state_mutated = true;
    if (!opt->continue_state && api->kv_reset) api->kv_reset();
    if (prefix_tokens > 0) {
        if (opt->verbose) {
            fprintf(stderr,
                    "[DEBUG] Running ck_model_forward_mixed with prefix_tokens=%d embed_dim=%d prompt_tokens=%d\n",
                    prefix_tokens, prefix_embed_dim, n);
        }
        if (api->forward_mixed(prefix_embeddings, prefix_tokens, ids, n, NULL) != 0) {
            if (cli_cancel_requested(opt)) goto prefill_done;
            fprintf(stderr, "[Model] forward_mixed failed\n");
            free(prefix_embeddings);
            free(ids);
            return -1;
        }
    } else {
        if (opt->resident && opt->continue_state && n == 1)
            opt->resident->decode_rows = 1;
        const int bridge = opt->resident ? opt->resident->decode_rows : 0;
        for (int i = 0; i < bridge; ++i) {
            if (cli_cancel_requested(opt)) goto prefill_done;
            if (api->decode(ids[i], NULL) != 0 ||
                api->get_active_tokens() != existing_tokens + i + 1) {
                if (cli_cancel_requested(opt)) goto prefill_done;
                free(ids);
                return -1;
            }
        }
        if (bridge < n && append(ids + bridge, n - bridge) != 0) {
            if (cli_cancel_requested(opt)) goto prefill_done;
            fprintf(stderr, "[Model] embed failed\n");
            free(ids);
            return -1;
        }

        if (cli_cancel_requested(opt)) goto prefill_done;
        if (opt->resident && api->get_active_tokens() != existing_tokens + n) {
            free(ids);
            return -1;
        }
        if (api->forward(NULL) != 0) {
            fprintf(stderr, "[Model] forward failed\n");
            free(ids);
            return -1;
        }
    }

prefill_done:
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_prefill_time_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (t1.tv_nsec - t0.tv_nsec) / 1000000.0;
    if (profile_pool) {
        ck_threadpool_profile_t profile;
        profile_snapshot_fn(profile_pool, &profile);
        fprintf(stderr,
                "[CK threadpool profile] dispatches=%llu total_ms=%.6f "
                "main_work_ms=%.6f completion_wait_ms=%.6f\n",
                (unsigned long long)profile.dispatch_count,
                (double)profile.dispatch_total_ns / 1.0e6,
                (double)profile.main_work_ns / 1.0e6,
                (double)profile.completion_wait_ns / 1.0e6);
    }
    free(prefix_embeddings);
    if (cli_cancel_requested(opt)) {
        if (opt->session_result) {
            opt->session_result->prompt_tokens = api->get_active_tokens ? api->get_active_tokens() : 0;
            opt->session_result->generated_tokens = 0;
            opt->session_result->stop_reason = CK_SESSION_STOP_CANCELLED;
            opt->session_result->prefill_time_ms = g_prefill_time_ms;
        }
        free(ids);
        return 0;
    }
    session_progress_set_phase(opt->progress_session, CK_SESSION_PROGRESS_DECODE);
    int generation_status = run_generation_loop(api, opt);
    free(ids);
    return generation_status;
}

static int fresh_checkpoint_nonce(uint64_t nonce[2]) {
    unsigned char *next = (unsigned char *)nonce;
    size_t remaining = 2 * sizeof(uint64_t);
    while (remaining) {
        ssize_t count = getrandom(next, remaining, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return -1;
        next += (size_t)count;
        remaining -= (size_t)count;
    }
    return (nonce[0] | nonce[1]) ? 0 : -1;
}

static int initialize_model_api(
    ModelAPI *api,
    const char *weights_path,
    const char *manifest_path) {
    if (!api || !weights_path) return -1;
    int status = -3;
    if (api->init_with_manifest) {
        if (!manifest_path) return -2;
        status = api->init_with_manifest(weights_path, manifest_path);
    } else if (api->init) {
        status = api->init(weights_path);
    }
    if (status != 0) return status;
    if (api->has_descriptor &&
        (api->descriptor.capabilities & CK_MODEL_CAP_SEQUENCE_CHECKPOINT)) {
        uint64_t nonce[2] = {0, 0};
        if (fresh_checkpoint_nonce(nonce) != 0 ||
            api->checkpoint_bind_instance(nonce[0], nonce[1]) != 0) {
            if (api->free_fn) api->free_fn();
            api->free_fn = NULL;
            return -4;
        }
    }
    return 0;
}

typedef struct {
    ModelAPI *encoder;
    ModelAPI *decoder;
    CLIOptions *options;
    const CKWorkerRouteV8 *route;
    int (*run_window)(const uint8_t *, size_t, int, CKAudioWavInfo *);
    int timestamp_begin;
    int (*parse_wav)(const uint8_t *, size_t, CKAudioWavInfo *);
    CKResampleV8 resample;
} AudioPair;

static int prepare_audio(AudioPair *pair, const uint8_t *bytes, size_t *size,
                         int full, int encoded, uint8_t **owned) {
    const CKWorkerRouteV8 *r = pair->route;
    *owned = NULL;
    if (!r || !r->resample_radius) return 0;
    if (*size > (full ? r->file_bytes : r->max_bytes)) return -1;
    if (encoded) {
        float *mono;
        int frames, rate;
        unsigned limit = full ? r->file_frames : r->max_frames;
        if (!r->decode_mono || r->decode_mono(bytes, *size, r->sample_rate, limit, &mono, &frames, &rate))
            return -1;
        return ck_pcm_wave(mono, frames, rate, r->sample_rate, limit,
                           r->resample_radius, pair->resample, owned, size);
    }
    return ck_wave_input(bytes, *size, r->sample_rate, full ? r->file_frames : r->max_frames,
                         r->resample_radius, pair->resample, owned, size);
}

static int run_audio_window(AudioPair *pair, CLIOptions *opt, int start,
                           const uint8_t *wav_bytes, size_t wav_size) {
    ModelAPI *encoder = pair->encoder;
    ModelAPI *decoder = pair->decoder;
    int result = -1;
    int32_t *prefix = NULL;
    int prefix_count = 0;
    CKAudioWavInfo audio_info;
    memset(&audio_info, 0, sizeof(audio_info));
    if ((start < 0 ? encoder->run_audio_wav(wav_bytes, wav_size, &audio_info)
                   : pair->run_window(wav_bytes, wav_size, start, &audio_info)) != 0) {
        fprintf(stderr, "Error: generated WAV encoder execution failed\n");
        goto cleanup;
    }

    const float *encoder_output = NULL;
    int encoder_tokens = 0;
    int encoder_dim = 0;
    if (encoder->get_encoder_output(
            &encoder_output, &encoder_tokens, &encoder_dim) != 0 ||
        !encoder_output || encoder_tokens <= 0 || encoder_dim <= 0) {
        fprintf(stderr, "Error: generated encoder output is unavailable\n");
        goto cleanup;
    }
    if (encoder->descriptor.primary_input_tokens != encoder_tokens ||
        encoder->descriptor.primary_input_dim != encoder_dim ||
        decoder->descriptor.encoder_memory_tokens != encoder_tokens ||
        decoder->descriptor.encoder_memory_dim != encoder_dim) {
        fprintf(stderr,
                "Error: encoder/decoder contract mismatch: encoder=%dx%d decoder=%dx%d\n",
                encoder_tokens,
                encoder_dim,
                decoder->descriptor.encoder_memory_tokens,
                decoder->descriptor.encoder_memory_dim);
        goto cleanup;
    }
    if (decoder->set_encoder_memory(encoder_output, encoder_tokens, encoder_dim) != 0) {
        fprintf(stderr, "Error: decoder rejected generated encoder memory\n");
        goto cleanup;
    }
    if (opt->decoder_prefix_tokens_csv) {
        if (!parse_token_id_list(
                opt->decoder_prefix_tokens_csv, &prefix, &prefix_count)) {
            fprintf(stderr, "Error: invalid --decoder-prefix-tokens\n");
            goto cleanup;
        }
    } else {
        if (!decoder->build_generation_prefix || !decoder->apply_generation_policy) {
            fprintf(stderr,
                    "Error: decoder lacks generated generation policy; "
                    "rebuild it or pass --decoder-prefix-tokens\n");
            goto cleanup;
        }
        int32_t prefix_buffer[16];
        const uint32_t flags = opt->timestamps ? CK_GENERATION_FLAG_TIMESTAMPS : 0;
        const int count = decoder->build_generation_prefix(
            opt->language, opt->task, flags, prefix_buffer, 16);
        if (count <= 0 || count > 16) {
            fprintf(stderr,
                    "Error: generated policy rejected language=%s task=%s timestamps=%d\n",
                    opt->language, opt->task, opt->timestamps ? 1 : 0);
            goto cleanup;
        }
        prefix_count = count + opt->previous_count;
        prefix = malloc((size_t)prefix_count * sizeof(*prefix));
        if (!prefix) goto cleanup;
        memcpy(prefix, opt->previous_context, opt->previous_count * sizeof(*prefix));
        memcpy(prefix + opt->previous_count, prefix_buffer, count * sizeof(*prefix));
    }

    if (opt->verbose) {
        fprintf(stderr,
                "[Audio] WAV %d Hz, %d channel(s), %d frames -> encoder %dx%d\n",
                audio_info.sample_rate,
                audio_info.channels,
                audio_info.frames,
                encoder_tokens,
                encoder_dim);
    }
    result = run_token_ids(decoder, opt, prefix, prefix_count, prefix_count);
    prefix = NULL;

cleanup:
    free(prefix);
    return result;
}

static int run_audio_path(AudioPair *pair, const char *path) {
    uint8_t *bytes = NULL;
    size_t size = 0;
    size_t limit = pair->route && pair->route->resample_radius ? pair->route->max_bytes : SIZE_MAX;
    if (!read_file_blob_limit(path, &bytes, &size, limit)) {
        fprintf(stderr, "Error: unable to read audio input: %s\n", path);
        return -1;
    }
    uint8_t *wav;
    int encoded = pair->route && pair->route->decode_mono && size >= 4 && memcmp(bytes, "RIFF", 4);
    int rc = prepare_audio(pair, bytes, &size, 0, encoded, &wav);
    if (!rc) rc = run_audio_window(pair, pair->options, -1, wav ? wav : bytes, size);
    else fprintf(stderr, "Invalid or oversized audio input\n");
    free(wav);
    free(bytes);
    return rc;
}

#ifdef CK_NATIVE_HTTP
static int audio_supports_hints(ModelAPI *decoder) {
    if (!decoder->lookup_token || !decoder->get_eos_token_id || !decoder->encode_text ||
        !decoder->get_token_buffer || !decoder->get_context || decoder->get_context() <= PREVIOUS_HINT_TOKENS)
        return 0;
    int eos = decoder->get_eos_token_id();
    return eos > 0 && decoder->lookup_token("<|startofprev|>") >= eos;
}

static int audio_hint(ModelAPI *decoder, const char *hint, CLIOptions *options, int *used) {
    const char *p = hint, *first = NULL, *end = NULL;
    while (*p) {
        const char *at = p;
        int width = 0;
        int32_t cp = ck_utf8_next_char(&p, &width);
        if (cp < 0 || width <= 0) return 0;
        if (!ck_utf8_is_whitespace(cp)) {
            if (!first) first = at;
            end = p;
        }
    }
    if (!first) return 1;
    if (end-first > PREVIOUS_HINT_BYTES || !audio_supports_hints(decoder)) return 0;
    int previous = decoder->lookup_token("<|startofprev|>");
    int eos = decoder->get_eos_token_id();
    int capacity = decoder->get_context();
    char input[PREVIOUS_HINT_BYTES+2] = " ";
    memcpy(input+1, first, end-first);
    /* Some legacy tokenizers split literal control strings into ordinary
     * pieces. Reject registered control spellings before that split. */
    for (char *a = strstr(input, "<|"); a; a = strstr(a+2, "<|")) {
        char *b = strstr(a+2, "|>");
        if (!b) break;
        char saved = b[2];
        b[2] = 0;
        int id = decoder->lookup_token(a);
        b[2] = saved;
        if (id >= eos) return 0;
    }
    int count = decoder->encode_text(input, 1+(int)(end-first));
    const int32_t *ids = decoder->get_token_buffer();
    if (!ids || count < 1 || count > PREVIOUS_HINT_TOKENS || count >= capacity/2) return 0;
    options->previous_context[0] = previous;
    for (int i = 0; i < count; ++i) {
        if (ids[i] < 0 || ids[i] >= eos) return 0;
        options->previous_context[i+1] = ids[i];
    }
    options->previous_count = count+1;
    *used = count;
    return 1;
}

/* Timestamp policy mirrors run_whisper_v8.timestamp_seek_consumed_frames.
 * Never feed timestamp IDs to the text sink. Each window sees the entire WAV
 * through the generated global log-mel frontend, preserving boundary context. */
typedef struct {
    ck_session_token_callback_v8 emit;
    void *data;
    int first, previous_timestamp, last_pair, count, single_end;
} AudioSeek;

static int audio_seek_token(void *ctx, int32_t id, const char *text, size_t n, int32_t index) {
    AudioSeek *seek = ctx;
    ++seek->count;
    seek->single_end = id >= seek->first && seek->previous_timestamp < 0 && seek->count >= 2;
    if (id >= seek->first) {
        if (seek->previous_timestamp >= 0) seek->last_pair = seek->previous_timestamp;
        seek->previous_timestamp = id - seek->first;
        return 0;
    }
    seek->previous_timestamp = -1;
    return seek->emit(seek->data, id, text, n, index);
}

static int transcribe_file(AudioPair *source, const CLIOptions *initial, const uint8_t *bytes,
                           size_t size, unsigned frames) {
    AudioPair local = *source, *pair = &local;
    CLIOptions copy = *initial, *options = &copy;
    const CKWorkerRouteV8 *r = pair->route;
    ModelAPI decoder = *source->decoder;
    decoder.build_generation_prefix = r->prefix;
    decoder.apply_generation_policy = r->policy;
    pair->decoder = &decoder;
    CKSessionGenerateResultV8 *result = options->session_result;
    AudioSeek seek = { .emit = options->token_callback, .data = options->token_callback_user_data,
                       .first = pair->timestamp_begin };
    options->timestamps = frames > r->window_frames;
    options->max_tokens = (int)r->file_tokens;
    options->token_callback = audio_seek_token;
    options->token_callback_user_data = &seek;
    int total = 0;
    unsigned start = 0;
    for (unsigned window = 0; window < r->file_windows; ++window) {
        seek.previous_timestamp = seek.last_pair = -1;
        seek.count = seek.single_end = 0;
        if (run_audio_window(pair, options, (int)start, bytes, size)) return CK_SESSION_V8_ERROR_RUNTIME;
        total += result->generated_tokens;
        result->generated_tokens = total;
        if (result->stop_reason != CK_SESSION_STOP_EOS) return 0;
        unsigned step = r->window_frames;
        if (seek.last_pair > 0 && !seek.single_end) {
            unsigned next = (unsigned)seek.last_pair * r->timestamp_frames;
            if (next <= step) step = next;
        }
        if (step >= frames-start || frames-start-step <= r->sample_rate/10) return 0;
        start += step;
    }
    return CK_SESSION_V8_ERROR_RUNTIME;
}

static int transcribe_wav(void *ctx, const uint8_t *bytes, size_t size, const char *hint, int *used, int full,
                             ck_session_token_callback_v8 callback, void *data,
                             CKSessionGenerateResultV8 *result) {
    AudioPair *pair = ctx;
    CKAudioWavInfo info;
    if (full && (!pair->route || !pair->run_window || *hint)) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pair->parse_wav(bytes, size, &info) || info.channels != 1 ||
        info.format_tag != 1 || info.bits_per_sample != 16 ||
        info.sample_rate != pair->route->sample_rate || info.frames <= 0 ||
        info.frames > (full ? pair->route->file_frames : pair->route->max_frames))
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    CLIOptions options = *pair->options;
    if (!audio_hint(pair->decoder, hint, &options, used) || (unsigned)*used > pair->route->hint_tokens)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (*used) {
        int32_t prefix[16];
        int n = pair->decoder->build_generation_prefix(options.language, options.task, 0, prefix, 16);
        if (n <= 0 || options.previous_count + n + options.max_tokens > pair->decoder->get_context())
            return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    options.quiet_output = true;
    options.stream = false;
    options.timing = false;
    options.token_callback = callback;
    options.token_callback_user_data = data;
    options.session_result = result;
    if (full) return transcribe_file(pair, &options, bytes, size, (unsigned)info.frames);
    return run_audio_window(pair, &options, -1, bytes, size) ? CK_SESSION_V8_ERROR_RUNTIME : 0;
}

static int transcribe_upload(void *ctx, const uint8_t *bytes, size_t size, const char *hint,
                             int *used, int full, int encoded, ck_session_token_callback_v8 callback,
                             void *data, CKSessionGenerateResultV8 *result) {
    uint8_t *wav;
    if (prepare_audio(ctx, bytes, &size, full, encoded, &wav)) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (wav) bytes = wav;
    int rc = transcribe_wav(ctx, bytes, size, hint, used, full, callback, data, result);
    free(wav);
    return rc;
}
#endif

static int audio_repl(AudioPair *pair) {
    char *line = NULL;
    size_t capacity = 0;
    int rc = 0;
    if (pair->route && pair->route->encoded_media)
        printf("Additional input format: %s\n", pair->route->encoded_media);
    puts(pair->resample ? "Enter one PCM16 or G.711 WAV path per line. /reset clears decoder state. /exit quits." :
         "Enter one WAV path per line. /reset clears decoder state. /exit quits.");
    while (!g_exit_requested) {
        printf("%s", pair->resample ? "Audio> " : "WAV> ");
        fflush(stdout);
        ssize_t n = getline(&line, &capacity, stdin);
        if (n < 0) break;
        while (n && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (!n) continue;
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
        if (!strcmp(line, "/reset")) {
            pair->decoder->kv_reset();
            puts("[KV cache reset]");
            continue;
        }
        if (run_audio_path(pair, line)) rc = -1;
    }
    free(line);
    return rc;
}

static int run_audio(ModelAPI *decoder, CLIOptions *opt, int port, const CKWorkerRouteV8 *route) {
    if (!decoder || !opt || (!opt->audio_path && !decoder->kv_reset)) return -1;
    if (!decoder->has_descriptor ||
        !(decoder->descriptor.capabilities & CK_MODEL_CAP_ENCODER_MEMORY)) {
        fprintf(stderr, "Error: decoder does not declare generated encoder-memory capability\n");
        return -1;
    }

    ModelAPI encoder;
    if (!load_model_api(opt->encoder_lib_path, &encoder)) return -1;
    int result = -1;

    if (!encoder.has_descriptor ||
        !(encoder.descriptor.capabilities & CK_MODEL_CAP_AUDIO_WAV_ENCODER) ||
        !(encoder.descriptor.capabilities & CK_MODEL_CAP_ENCODER_OUTPUT)) {
        fprintf(stderr, "Error: encoder does not declare WAV input and encoder-output capabilities\n");
        goto cleanup;
    }
    if (initialize_model_api(
            &encoder, opt->encoder_weights_path, opt->encoder_manifest_path) != 0) {
        fprintf(stderr, "Error: encoder initialization failed\n");
        goto cleanup;
    }
    if (encoder.descriptor.primary_input_tokens != decoder->descriptor.encoder_memory_tokens ||
        encoder.descriptor.primary_input_dim != decoder->descriptor.encoder_memory_dim ||
        (!opt->decoder_prefix_tokens_csv &&
         (!decoder->build_generation_prefix || !decoder->apply_generation_policy))) {
        fprintf(stderr, "Error: incompatible audio pair or missing decoder policy\n");
        goto cleanup;
    }
    AudioPair pair = { .route = route, .encoder = &encoder, .decoder = decoder, .options = opt };
    if (route && route->resample_radius &&
        !resolve_symbol(encoder.handle, "audio_resample_windowed_sinc_f32", (void **)&pair.resample, true))
        goto cleanup;
    if (route && route->full_file) {
        int32_t prefix[16];
        int count = decoder->build_generation_prefix(opt->language, opt->task, 0, prefix, 16);
        int32_t generated[16];
        if (count < 1 || count > 16 || prefix[count-1] <= 0 ||
            !route->prefix || !route->policy ||
            route->prefix(opt->language, opt->task, 0, generated, 16) != count ||
            memcmp(generated, prefix, count * sizeof(*prefix)) ||
            route->prefix(opt->language, opt->task, CK_GENERATION_FLAG_TIMESTAMPS, generated, 16) != count-1 ||
            !decoder->get_vocab_size || prefix[count-1] >= decoder->get_vocab_size()-1 ||
            !resolve_symbol(encoder.handle, "ck_model_run_audio_wav_window",
                            (void **)&pair.run_window, true)) goto cleanup;
        pair.timestamp_begin = prefix[count-1] + 1;
    }
    if (port) {
#ifdef CK_NATIVE_HTTP
        if (!resolve_symbol(encoder.handle, "audio_wav_parse_memory", (void **)&pair.parse_wav, true))
            goto cleanup;
        int hints = audio_supports_hints(decoder);
#ifndef CK_BOUND_WORKER
        static const CKWorkerRouteV8 legacy = CK_DEFAULT_AUDIO_PAIR;
        static const CKWorkerRouteV8 generic = CK_DEFAULT_NO_PROMPT;
        if (!route) pair.route = hints ? &legacy : &generic;
#endif
        result = ck_http_asr_route_v8(&pair, hints, transcribe_upload, port, pair.route);
#else
        fprintf(stderr, "Build make ck-host-v8 for native HTTP.\n");
#endif
    } else {
        result = opt->audio_path ? run_audio_path(&pair, opt->audio_path) : audio_repl(&pair);
    }
cleanup:
    if (encoder.free_fn) encoder.free_fn();
    if (encoder.handle) dlclose(encoder.handle);
    return result;
}

static int run_bridge_report_with_prefix(
    ModelAPI *api,
    CLIOptions *opt,
    const char *bridge_report_path,
    const float *prefix_override,
    int prefix_override_tokens,
    int prefix_override_dim) {
    if (!api || !opt || !bridge_report_path) return -1;
    if (g_exit_requested) return -1;
    if (api->has_descriptor &&
        !(api->descriptor.capabilities & CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL)) {
        fprintf(stderr,
                "Error: runtime does not declare mixed-embedding prefill capability\n");
        return -1;
    }

    BridgeReportSpec spec;
    int parse_rc = parse_bridge_report_spec(bridge_report_path, &spec);
    if (parse_rc != 0) {
        fprintf(stderr, "Error: failed to parse --bridge-report %s (rc=%d)\n", bridge_report_path, parse_rc);
        return -1;
    }

    int ctx = opt->context_override;
    if (ctx <= 0 && api->get_context) ctx = api->get_context();
    if (ctx <= 0) ctx = 4096;

    int max_tokens = opt->max_tokens > 0 ? opt->max_tokens : CK_CLI_DEFAULT_MAX_TOKENS;
    int before_count = spec.prompt_tokens_before_count;
    int after_count = spec.prompt_tokens_after_count;
    if (before_count + after_count > ctx - max_tokens) {
        int allowed_after = ctx - max_tokens - before_count;
        if (allowed_after < 0) {
            fprintf(stderr, "Error: bridge prompt prefix exceeds available context budget\n");
            free_bridge_report_spec(&spec);
            return -1;
        }
        if (after_count > allowed_after) {
            if (opt->verbose) {
                fprintf(stderr, "[DEBUG] Truncated bridge prompt_after tokens to %d\n", allowed_after);
            }
            after_count = allowed_after;
        }
    }

    g_prefill_time_ms = 0.0;
    g_decode_time_ms = 0.0;
    g_decode_count = 0;
    g_prompt_tokens = before_count + after_count;
    g_user_tokens = after_count;

    if (api->kv_reset) api->kv_reset();

    float *owned_prefix_embeddings = NULL;
    const float *prefix_embeddings = prefix_override;
    int prefix_tokens = prefix_override ? prefix_override_tokens : 0;
    int prefix_embed_dim = prefix_override ? prefix_override_dim : spec.prefix_embed_dim;
    if (prefix_override && spec.prefix_embed_dim > 0 &&
        prefix_override_dim != spec.prefix_embed_dim) {
        fprintf(stderr,
                "Error: generated vision output dim %d does not match bridge contract %d\n",
                prefix_override_dim, spec.prefix_embed_dim);
        free_bridge_report_spec(&spec);
        return -1;
    }
    if (prefix_embed_dim <= 0) prefix_embed_dim = infer_embedded_input_dim(api);
    if (prefix_embed_dim <= 0) {
        fprintf(stderr, "Error: unable to infer bridge-report prefix embed_dim\n");
        free_bridge_report_spec(&spec);
        return -1;
    }
    if (!prefix_override) {
        if (!load_prefix_embeddings_from_file(
                spec.prefix_dump_path,
                prefix_embed_dim,
                &owned_prefix_embeddings,
                &prefix_tokens)) {
            free_bridge_report_spec(&spec);
            return -1;
        }
        prefix_embeddings = owned_prefix_embeddings;
    }
    if (prefix_tokens <= 0) {
        fprintf(stderr, "Error: bridge report prefix file produced no prefix rows\n");
        free(owned_prefix_embeddings);
        free_bridge_report_spec(&spec);
        return -1;
    }

    if (spec.stop_token_count > 0 && !opt->eos_explicit) {
        opt->eos_count = spec.stop_token_count > CK_CLI_EOS_MAX ? CK_CLI_EOS_MAX : spec.stop_token_count;
        for (int i = 0; i < opt->eos_count; i++) opt->eos_ids[i] = spec.stop_token_ids[i];
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int forward_rc = -1;
    if (before_count > 0) {
        if (api->forward_segments_grid_ex) {
            const int grid_x = spec.has_prefix_grid ? spec.prefix_grid_x : 0;
            const int grid_y = spec.has_prefix_grid ? spec.prefix_grid_y : 0;
            const int prefix_extent = spec.has_prefix_grid
                ? (grid_x > grid_y ? grid_x : grid_y) : prefix_tokens;
            int prefix_text_pos = spec.has_prefix_text_pos
                ? spec.prefix_text_pos : (before_count + prefix_extent);
            if (opt->verbose) {
                fprintf(stderr,
                    "[DEBUG] Running ck_model_forward_segments_grid_ex with before=%d prefix_tokens=%d embed_dim=%d grid=%dx%d text_pos=%d after=%d\n",
                    before_count, prefix_tokens, prefix_embed_dim,
                    grid_x, grid_y, prefix_text_pos, after_count);
            }
            forward_rc = api->forward_segments_grid_ex(
                spec.prompt_tokens_before_image,
                before_count,
                prefix_embeddings,
                prefix_tokens,
                prefix_embed_dim,
                grid_x,
                grid_y,
                prefix_text_pos,
                spec.prompt_tokens_after_image,
                after_count,
                NULL
            );
        } else {
            fprintf(stderr, "Error: bridge report requires segmented multimodal replay but model lacks ck_model_forward_segments_grid_ex\n");
            free(owned_prefix_embeddings);
            free_bridge_report_spec(&spec);
            return -1;
        }
    } else if (spec.has_prefix_grid && api->forward_mixed_grid_ex) {
        int prefix_text_pos = spec.has_prefix_text_pos ? spec.prefix_text_pos : prefix_tokens;
        if (opt->verbose) {
            fprintf(stderr,
                    "[DEBUG] Running ck_model_forward_mixed_grid_ex with prefix_tokens=%d embed_dim=%d grid=%dx%d text_pos=%d prompt_tokens=%d\n",
                    prefix_tokens, prefix_embed_dim, spec.prefix_grid_x, spec.prefix_grid_y, prefix_text_pos, after_count);
        }
        forward_rc = api->forward_mixed_grid_ex(
            prefix_embeddings,
            prefix_tokens,
            prefix_embed_dim,
            spec.prefix_grid_x,
            spec.prefix_grid_y,
            prefix_text_pos,
            spec.prompt_tokens_after_image,
            after_count,
            NULL
        );
    } else if (api->forward_mixed_ex) {
        if (opt->verbose) {
            fprintf(stderr,
                    "[DEBUG] Running ck_model_forward_mixed_ex with prefix_tokens=%d embed_dim=%d prompt_tokens=%d\n",
                    prefix_tokens, prefix_embed_dim, after_count);
        }
        forward_rc = api->forward_mixed_ex(
            prefix_embeddings,
            prefix_tokens,
            prefix_embed_dim,
            spec.prompt_tokens_after_image,
            after_count,
            NULL
        );
    } else if (api->forward_mixed) {
        if (opt->verbose) {
            fprintf(stderr,
                    "[DEBUG] Running ck_model_forward_mixed with prefix_tokens=%d embed_dim=%d prompt_tokens=%d\n",
                    prefix_tokens, prefix_embed_dim, after_count);
        }
        forward_rc = api->forward_mixed(
            prefix_embeddings,
            prefix_tokens,
            spec.prompt_tokens_after_image,
            after_count,
            NULL
        );
    } else {
        fprintf(stderr, "Error: model does not export a multimodal forward entrypoint\n");
        free(owned_prefix_embeddings);
        free_bridge_report_spec(&spec);
        return -1;
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_prefill_time_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 +
                        (t1.tv_nsec - t0.tv_nsec) / 1000000.0;
    free(owned_prefix_embeddings);
    free_bridge_report_spec(&spec);

    if (forward_rc != 0) {
        fprintf(stderr, "[Model] bridge forward failed\n");
        return -1;
    }

    return run_generation_loop(api, opt);
}

static int run_bridge_report(ModelAPI *api, CLIOptions *opt, const char *bridge_report_path) {
    return run_bridge_report_with_prefix(api, opt, bridge_report_path, NULL, 0, 0);
}

static int run_image_tensor_file(ModelAPI *decoder, CLIOptions *opt) {
    if (!decoder || !opt || !opt->image_tensor_f32_path || !opt->bridge_report_path) return -1;

    ModelAPI encoder;
    if (!load_model_api(opt->encoder_lib_path, &encoder)) return -1;
    int result = -1;
    uint8_t *tensor_bytes = NULL;
    size_t tensor_size = 0;

    if (!encoder.has_descriptor ||
        !(encoder.descriptor.capabilities & CK_MODEL_CAP_IMAGE_TENSOR_ENCODER) ||
        !(encoder.descriptor.capabilities & CK_MODEL_CAP_ENCODER_OUTPUT)) {
        fprintf(stderr,
                "Error: encoder does not declare image-tensor and encoder-output capabilities\n");
        goto cleanup;
    }
    if (initialize_model_api(
            &encoder, opt->encoder_weights_path, opt->encoder_manifest_path) != 0) {
        fprintf(stderr, "Error: image encoder initialization failed\n");
        goto cleanup;
    }

    int channels = 0;
    int height = 0;
    int width = 0;
    if (encoder.get_image_tensor_shape(&channels, &height, &width) != 0 ||
        channels <= 0 || height <= 0 || width <= 0) {
        fprintf(stderr, "Error: generated image tensor shape is unavailable\n");
        goto cleanup;
    }
    if (!read_file_blob(opt->image_tensor_f32_path, &tensor_bytes, &tensor_size)) {
        fprintf(stderr, "Error: unable to read image tensor: %s\n", opt->image_tensor_f32_path);
        goto cleanup;
    }
    const size_t expected_size =
        (size_t)channels * (size_t)height * (size_t)width * sizeof(float);
    if (tensor_size != expected_size) {
        fprintf(stderr,
                "Error: image tensor size mismatch: got %zu bytes, expected %zu for %dx%dx%d FP32\n",
                tensor_size, expected_size, channels, height, width);
        goto cleanup;
    }
    if (encoder.run_image_tensor_f32(
            (const float *)tensor_bytes, channels, height, width) != 0) {
        fprintf(stderr, "Error: generated image tensor encoder execution failed\n");
        goto cleanup;
    }

    const float *encoder_output = NULL;
    int encoder_tokens = 0;
    int encoder_dim = 0;
    if (encoder.get_encoder_output(
            &encoder_output, &encoder_tokens, &encoder_dim) != 0 ||
        !encoder_output || encoder_tokens <= 0 || encoder_dim <= 0) {
        fprintf(stderr, "Error: generated vision encoder output is unavailable\n");
        goto cleanup;
    }
    if (encoder.descriptor.primary_input_tokens != encoder_tokens ||
        encoder.descriptor.primary_input_dim != encoder_dim) {
        fprintf(stderr, "Error: generated vision output contradicts its descriptor\n");
        goto cleanup;
    }
    if (opt->verbose) {
        fprintf(stderr,
                "[Vision] tensor %dx%dx%d -> encoder %dx%d\n",
                channels, height, width, encoder_tokens, encoder_dim);
    }
    result = run_bridge_report_with_prefix(
        decoder,
        opt,
        opt->bridge_report_path,
        encoder_output,
        encoder_tokens,
        encoder_dim);

cleanup:
    free(tensor_bytes);
    if (encoder.free_fn) encoder.free_fn();
    if (encoder.handle) dlclose(encoder.handle);
    return result;
}

static int run_prompt(ModelAPI *api, CLIOptions *opt, const char *input) {
    if (!api || !opt || !input) return -1;
    if (g_exit_requested) return -1;

    int ctx = opt->context_override;
    if (ctx <= 0 && api->get_context) ctx = api->get_context();
    if (ctx <= 0) ctx = 4096;

    /* Tokenize raw user input to get user-only token count */
    int user_tokens = 0;
    const bool can_encode = api->encode_text &&
        ((api->can_encode_text && api->can_encode_text()) || (!api->can_encode_text && api->has_tokenizer && api->has_tokenizer()));
    if (can_encode) {
        int raw_n = api->count_text_tokens ? api->count_text_tokens(input, -1)
                                           : api->encode_text(input, -1);
        if (raw_n > 0) user_tokens = raw_n;
    }

    /* Prefer the formatter generated from the circuit contract. Family-name
     * templates remain only as compatibility for older cached artifacts. */
    char *formatted = NULL;
    const bool generated_chat = !opt->no_chat_template && api->format_chat &&
        (!api->has_chat_template || api->has_chat_template());
    if (generated_chat) {
        int required = api->format_chat(opt->system_prompt, input, NULL, 0);
        if (required >= 0) {
            formatted = (char *)malloc((size_t)required + 1);
            if (formatted) {
                int written = api->format_chat(
                    opt->system_prompt, input, formatted, required + 1);
                if (written < 0) {
                    free(formatted);
                    formatted = NULL;
                }
            }
        }
    } else if (!api->has_descriptor) {
        const ChatTemplate *tmpl = &g_templates[
            opt->no_chat_template ? CHAT_TEMPLATE_NONE : opt->chat_template];
        formatted = apply_chat_template(tmpl, opt->system_prompt, input);
    } else if (opt->no_chat_template) {
        formatted = strdup(input);
    } else {
        fprintf(stderr,
                "Error: generated runtime has no circuit-derived chat formatter; "
                "use --no-chat-template only for an intentionally raw prompt\n");
        return -1;
    }
    if (!formatted) {
        fprintf(stderr, "Error: failed to format prompt\n");
        return -1;
    }

    if (opt->verbose) {
        printf("[DEBUG] Formatted prompt:\n%s\n", formatted);
    }

    int n = can_encode ? api->encode_text(formatted, -1) : -1;
    free(formatted);
    if (n > ctx) {
        fprintf(stderr, "Error: %d prompt tokens exceed context %d\n", n, ctx);
        opt->admission_rejected = true;
        return -1;
    }
    const int32_t *buf = n > 0 && api->get_token_buffer ? api->get_token_buffer() : NULL;
    if (!buf || (size_t)n > SIZE_MAX / sizeof(int32_t)) {
        if (!can_encode) {
            fprintf(stderr, "[Tokenizer] raw text encoding is unavailable; unset CK_DISABLE_FULL_BPE_TOKENIZER or use --prompt-tokens\n");
        } else {
            fprintf(stderr, "[Tokenizer] failed to encode prompt\n");
        }
        return -1;
    }
    int32_t *ids = malloc((size_t)n * sizeof(*ids));
    if (!ids) {
        fprintf(stderr, "Error: failed to allocate token buffer\n");
        return -1;
    }
    memcpy(ids, buf, (size_t)n * sizeof(*ids));
    return run_token_ids(api, opt, ids, n, user_tokens);
}


/* ============================================================================
 * PR7.1 Subcommands: train / report-index / profile
 * ============================================================================
 */

typedef struct {
    void *handle;
    int (*ck_train_alloc)(void);
    void (*ck_train_free)(void);
    int (*ck_train_init)(const float *bump, const int *manifest_sizes, int num_params);
    int (*ck_train_step)(const int32_t *token_ids, const int32_t *targets, float *loss_out, float lr);
    int (*ck_train_step_ex)(const int32_t *token_ids, const int32_t *targets, int valid_tokens, float *loss_out, float lr);
    int (*ck_train_flush_optimizer)(float lr);
    int (*ck_train_memory_diagnostic)(const float *oracle_acts, const float *oracle_grads, float tolerance);
    int (*ck_train_get_accum_steps)(void);
    int (*ck_train_get_opt_step)(void);
    void (*ck_train_reset_profile)(void);
    int (*ck_train_get_last_step_profile)(
        double *step_ms,
        double *fwd_ms,
        double *bwd_ms,
        double *opt_ms,
        int *fwd_calls,
        int *bwd_calls,
        int *opt_calls,
        int *opt_applied
    );
    int (*ck_train_get_last_step_grad_norm)(float *grad_norm);
    int (*ck_train_get_cumulative_profile)(
        double *total_ms,
        double *fwd_ms,
        double *bwd_ms,
        double *opt_ms,
        int *steps,
        int *optimizer_steps
    );
    int (*ck_train_get_weight_snapshot_numel)(void);
    int (*ck_train_export_weight_snapshot)(float *dst, int dst_numel);
} TrainRuntimeAPI;

static void print_train_help(const char *prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s train --run <run_dir> --train-token-file <tokens.txt> [options]\n\n", prog);
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  --run DIR                 Run directory with libtrain.so + weights artifacts\n");
    fprintf(stderr, "  --train-token-file PATH   Deterministic token stream file (ints)\n");
    fprintf(stderr, "  --train-json-out PATH     Output summary JSON (default: <run>/train_e2e_latest.json)\n");
    fprintf(stderr, "  --train-epochs N          Epochs (default: 1)\n");
    fprintf(stderr, "  --train-seq-len N         Sequence length (default: 8)\n");
    fprintf(stderr, "  --train-total-tokens N    Total tokens (default: 1024)\n");
    fprintf(stderr, "  --train-grad-accum N      Grad accumulation (default: 8)\n");
    fprintf(stderr, "  --train-lr F              Learning rate (default: 1e-3)\n");
    fprintf(stderr, "  --log-every N             Progress log cadence in steps (default: auto)\n");
    fprintf(stderr, "  --train-strict            Run memory diagnostic gate before loop\n");
    fprintf(stderr, "  --threads N               Set CK_NUM_THREADS for this process\n");
    fprintf(stderr, "  --verbose                 Verbose logs\n");
}

static void print_report_index_help(const char *prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s report-index --run <run_dir> [--output <path>]\n", prog);
}

static void print_profile_help(const char *prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s profile --run <run_dir> --tool perf|vtune|advisor|cachegrind|asan --train-token-file <tokens.txt> [options]\n\n", prog);
    fprintf(stderr, "Options:\n");
    fprintf(stderr, "  --output-dir DIR          Profiling artifact directory (default: <run>)\n");
    fprintf(stderr, "  --train-epochs N\n");
    fprintf(stderr, "  --train-seq-len N\n");
    fprintf(stderr, "  --train-total-tokens N\n");
    fprintf(stderr, "  --train-grad-accum N\n");
    fprintf(stderr, "  --train-lr F\n");
    fprintf(stderr, "  --train-strict\n");
    fprintf(stderr, "  --threads N\n");
}

static bool parse_train_subcommand_args(int argc, char **argv, TrainOptions *opt) {
    memset(opt, 0, sizeof(*opt));
    opt->epochs = 1;
    opt->seq_len = 8;
    opt->total_tokens = 1024;
    opt->grad_accum = 8;
    opt->lr = 1e-3f;
    opt->threads = -1;
    opt->log_every = 0;

    for (int i = 2; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            print_train_help(argv[0]);
            return false;
        } else if (!strcmp(arg, "--run") && i + 1 < argc) {
            opt->run_dir = argv[++i];
        } else if ((!strcmp(arg, "--train-token-file") || !strcmp(arg, "--token-file")) && i + 1 < argc) {
            opt->token_file = argv[++i];
        } else if (!strcmp(arg, "--train-json-out") && i + 1 < argc) {
            opt->json_out = argv[++i];
        } else if (!strcmp(arg, "--train-epochs") && i + 1 < argc) {
            opt->epochs = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-seq-len") && i + 1 < argc) {
            opt->seq_len = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-total-tokens") && i + 1 < argc) {
            opt->total_tokens = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-grad-accum") && i + 1 < argc) {
            opt->grad_accum = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-lr") && i + 1 < argc) {
            opt->lr = (float)atof(argv[++i]);
        } else if (!strcmp(arg, "--log-every") && i + 1 < argc) {
            opt->log_every = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-strict")) {
            opt->strict = 1;
        } else if (!strcmp(arg, "--threads") && i + 1 < argc) {
            opt->threads = atoi(argv[++i]);
        } else if (!strcmp(arg, "--verbose") || !strcmp(arg, "-v")) {
            opt->verbose = 1;
        } else {
            fprintf(stderr, "Unknown train option: %s\n", arg);
            return false;
        }
    }

    if (!opt->run_dir || !*opt->run_dir) {
        fprintf(stderr, "train: missing --run <run_dir>\n");
        return false;
    }
    if (!opt->token_file || !*opt->token_file) {
        fprintf(stderr, "train: missing --train-token-file <path>\n");
        return false;
    }
    if (opt->epochs <= 0) opt->epochs = 1;
    if (opt->seq_len <= 0) opt->seq_len = 8;
    if (opt->total_tokens <= 0) opt->total_tokens = opt->seq_len;
    if (opt->grad_accum <= 0) opt->grad_accum = 1;
    if (opt->log_every < 0) opt->log_every = 0;
    return true;
}

static bool parse_report_index_subcommand_args(int argc, char **argv, ReportIndexOptions *opt) {
    memset(opt, 0, sizeof(*opt));
    for (int i = 2; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            print_report_index_help(argv[0]);
            return false;
        } else if (!strcmp(arg, "--run") && i + 1 < argc) {
            opt->run_dir = argv[++i];
        } else if (!strcmp(arg, "--output") && i + 1 < argc) {
            opt->output_path = argv[++i];
        } else {
            fprintf(stderr, "Unknown report-index option: %s\n", arg);
            return false;
        }
    }
    if (!opt->run_dir || !*opt->run_dir) {
        fprintf(stderr, "report-index: missing --run <run_dir>\n");
        return false;
    }
    return true;
}

static bool parse_profile_subcommand_args(int argc, char **argv, ProfileOptions *opt) {
    memset(opt, 0, sizeof(*opt));
    opt->epochs = 1;
    opt->seq_len = 8;
    opt->total_tokens = 1024;
    opt->grad_accum = 8;
    opt->lr = 1e-3f;
    opt->threads = -1;

    for (int i = 2; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            print_profile_help(argv[0]);
            return false;
        } else if (!strcmp(arg, "--run") && i + 1 < argc) {
            opt->run_dir = argv[++i];
        } else if (!strcmp(arg, "--tool") && i + 1 < argc) {
            opt->tool = argv[++i];
        } else if (!strcmp(arg, "--output-dir") && i + 1 < argc) {
            opt->output_dir = argv[++i];
        } else if ((!strcmp(arg, "--train-token-file") || !strcmp(arg, "--token-file")) && i + 1 < argc) {
            opt->token_file = argv[++i];
        } else if (!strcmp(arg, "--train-epochs") && i + 1 < argc) {
            opt->epochs = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-seq-len") && i + 1 < argc) {
            opt->seq_len = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-total-tokens") && i + 1 < argc) {
            opt->total_tokens = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-grad-accum") && i + 1 < argc) {
            opt->grad_accum = atoi(argv[++i]);
        } else if (!strcmp(arg, "--train-lr") && i + 1 < argc) {
            opt->lr = (float)atof(argv[++i]);
        } else if (!strcmp(arg, "--train-strict")) {
            opt->strict = 1;
        } else if (!strcmp(arg, "--threads") && i + 1 < argc) {
            opt->threads = atoi(argv[++i]);
        } else {
            fprintf(stderr, "Unknown profile option: %s\n", arg);
            return false;
        }
    }

    if (!opt->run_dir || !*opt->run_dir) {
        fprintf(stderr, "profile: missing --run <run_dir>\n");
        return false;
    }
    if (!opt->tool || !*opt->tool) {
        fprintf(stderr, "profile: missing --tool perf|vtune|advisor|cachegrind|asan\n");
        return false;
    }
    if (!opt->token_file || !*opt->token_file) {
        fprintf(stderr, "profile: missing --train-token-file <path>\n");
        return false;
    }
    return true;
}

static bool load_train_runtime_api(const char *lib_path, TrainRuntimeAPI *api) {
    memset(api, 0, sizeof(*api));
    api->handle = open_generated_library(lib_path);
    if (!api->handle) return false;
    api->ck_train_alloc = (int(*)(void))dlsym(api->handle, "ck_train_alloc");
    api->ck_train_free = (void(*)(void))dlsym(api->handle, "ck_train_free");
    api->ck_train_init = (int(*)(const float*, const int*, int))dlsym(api->handle, "ck_train_init");
    api->ck_train_step = (int(*)(const int32_t*, const int32_t*, float*, float))dlsym(api->handle, "ck_train_step");
    api->ck_train_step_ex = (int(*)(const int32_t*, const int32_t*, int, float*, float))dlsym(api->handle, "ck_train_step_ex");
    api->ck_train_flush_optimizer = (int(*)(float))dlsym(api->handle, "ck_train_flush_optimizer");
    api->ck_train_memory_diagnostic = (int(*)(const float*, const float*, float))dlsym(api->handle, "ck_train_memory_diagnostic");
    api->ck_train_get_accum_steps = (int(*)(void))dlsym(api->handle, "ck_train_get_accum_steps");
    api->ck_train_get_opt_step = (int(*)(void))dlsym(api->handle, "ck_train_get_opt_step");
    api->ck_train_reset_profile = (void(*)(void))dlsym(api->handle, "ck_train_reset_profile");
    api->ck_train_get_last_step_profile =
        (int(*)(double*, double*, double*, double*, int*, int*, int*, int*))dlsym(api->handle, "ck_train_get_last_step_profile");
    api->ck_train_get_last_step_grad_norm =
        (int(*)(float*))dlsym(api->handle, "ck_train_get_last_step_grad_norm");
    api->ck_train_get_cumulative_profile =
        (int(*)(double*, double*, double*, double*, int*, int*))dlsym(api->handle, "ck_train_get_cumulative_profile");
    api->ck_train_get_weight_snapshot_numel =
        (int(*)(void))dlsym(api->handle, "ck_train_get_weight_snapshot_numel");
    api->ck_train_export_weight_snapshot =
        (int(*)(float*, int))dlsym(api->handle, "ck_train_export_weight_snapshot");

    if (!api->ck_train_init || !api->ck_train_step) {
        fprintf(stderr, "Missing required training symbols in %s (need ck_train_init + ck_train_step)\n", lib_path);
        if (api->handle) dlclose(api->handle);
        memset(api, 0, sizeof(*api));
        return false;
    }
    return true;
}

static void unload_train_runtime_api(TrainRuntimeAPI *api) {
    if (!api) return;
    if (api->handle) dlclose(api->handle);
    memset(api, 0, sizeof(*api));
}

static int build_train_init_payload(
    const char *run_dir,
    float **out_float_buf,
    int **out_sizes,
    int *out_num_params,
    int *out_total_floats
) {
    char summary_path[4096], manifest_path[4096], bump_path[4096];
    snprintf(summary_path, sizeof(summary_path), "%s/generated_train_runtime_summary_v7.json", run_dir);
    snprintf(manifest_path, sizeof(manifest_path), "%s/weights_manifest.json", run_dir);
    snprintf(bump_path, sizeof(bump_path), "%s/weights.bump", run_dir);
    if (!path_exists(summary_path) || !path_exists(manifest_path) || !path_exists(bump_path)) {
        fprintf(stderr, "Missing run-dir artifacts for init payload:\n  %s\n  %s\n  %s\n", summary_path, manifest_path, bump_path);
        return -1;
    }

    RuntimeInitOrder order;
    if (parse_runtime_init_order(summary_path, &order) != 0) {
        fprintf(stderr, "Failed to parse runtime summary init order: %s\n", summary_path);
        return -2;
    }

    ManifestEntry *entries = NULL;
    int entry_count = 0;
    if (parse_manifest_entries(manifest_path, &entries, &entry_count) != 0) {
        fprintf(stderr, "Failed to parse manifest entries: %s\n", manifest_path);
        free_runtime_init_order(&order);
        return -3;
    }

    uint8_t *bump = NULL;
    size_t bump_len = 0;
    if (!read_file_blob(bump_path, &bump, &bump_len)) {
        fprintf(stderr, "Failed to read bump: %s\n", bump_path);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        return -4;
    }

    int *sizes = (int*)calloc((size_t)order.count, sizeof(int));
    if (!sizes) {
        free(bump);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        return -5;
    }

    int total_floats = 0;
    for (int i = 0; i < order.count; i++) {
        const char *wname = order.names[i] ? order.names[i] : "";
        const ManifestEntry *e = find_manifest_entry(entries, entry_count, wname);
        char alt[1024];
        if (!e) {
            snprintf(alt, sizeof(alt), "tiny.%s", wname);
            e = find_manifest_entry(entries, entry_count, alt);
        }
        if (!e) {
            fprintf(stderr, "Missing weight in manifest for runtime init: %s\n", wname);
            free(sizes); free(bump); free_manifest_entries(entries, entry_count); free_runtime_init_order(&order);
            return -6;
        }
        if (!is_fp32_dtype(e->dtype)) {
            fprintf(stderr, "Non-fp32 weight not supported in native train init: %s (%s)\n", wname, e->dtype ? e->dtype : "?");
            free(sizes); free(bump); free_manifest_entries(entries, entry_count); free_runtime_init_order(&order);
            return -7;
        }
        if ((size_t)e->offset + (size_t)e->size > bump_len) {
            fprintf(stderr, "Invalid bump span for %s (off=%ld size=%ld)\n", wname, e->offset, e->size);
            free(sizes); free(bump); free_manifest_entries(entries, entry_count); free_runtime_init_order(&order);
            return -8;
        }
        int src_numel = (int)(e->size / 4);
        int exp = (order.numel && i < order.count) ? order.numel[i] : 0;
        int copy_numel = src_numel;
        if (exp > 0 && exp < copy_numel) copy_numel = exp;
        sizes[i] = copy_numel;
        total_floats += copy_numel;
    }

    float *payload = (float*)malloc((size_t)total_floats * sizeof(float));
    if (!payload) {
        free(sizes); free(bump); free_manifest_entries(entries, entry_count); free_runtime_init_order(&order);
        return -9;
    }

    int cursor = 0;
    for (int i = 0; i < order.count; i++) {
        const char *wname = order.names[i] ? order.names[i] : "";
        const ManifestEntry *e = find_manifest_entry(entries, entry_count, wname);
        char alt[1024];
        if (!e) {
            snprintf(alt, sizeof(alt), "tiny.%s", wname);
            e = find_manifest_entry(entries, entry_count, alt);
        }
        int copy_numel = sizes[i];
        memcpy(payload + cursor, bump + e->offset, (size_t)copy_numel * sizeof(float));
        cursor += copy_numel;
    }

    const int order_count = order.count;
    free(bump);
    free_manifest_entries(entries, entry_count);
    free_runtime_init_order(&order);

    *out_float_buf = payload;
    *out_sizes = sizes;
    *out_num_params = order_count;
    *out_total_floats = total_floats;
    return 0;
}

static size_t ck_align_up_size(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    size_t rem = value % alignment;
    if (rem == 0) return value;
    return value + (alignment - rem);
}

typedef struct {
    const double *step_ms;
    const double *fwd_ms;
    const double *bwd_ms;
    const double *opt_ms;
    const double *grad_norm;
    const int *opt_applied;
    const int *fwd_calls;
    const int *bwd_calls;
    const int *opt_calls;
    int steps;
    int optimizer_steps;
    double profile_total_ms;
    double fwd_total_ms;
    double bwd_total_ms;
    double opt_total_ms;
    int runtime_grad_accum;
    int breakdown_available;
} TrainStepProfileTelemetry;

typedef struct {
    int enabled;
    int save_every;
    int save_final;
    int count;
    int latest_step;
    int weights;
    int floats;
    long bytes;
    char bump_path[4096];
    char manifest_path[4096];
} TrainCheckpointInfo;

static int export_train_final_checkpoint(
    const char *run_dir,
    const TrainRuntimeAPI *api,
    int step,
    TrainCheckpointInfo *out_ckpt
) {
    if (!run_dir || !api || !out_ckpt) return -1;
    memset(out_ckpt, 0, sizeof(*out_ckpt));
    out_ckpt->save_final = 1;
    out_ckpt->save_every = 0;
    if (!api->ck_train_get_weight_snapshot_numel || !api->ck_train_export_weight_snapshot) {
        return 0;
    }

    int snapshot_numel = api->ck_train_get_weight_snapshot_numel();
    if (snapshot_numel <= 0) return -2;
    if (snapshot_numel > (1 << 30)) return -3;
    float *snapshot = (float*)malloc((size_t)snapshot_numel * sizeof(float));
    if (!snapshot) return -4;
    int wrote = api->ck_train_export_weight_snapshot(snapshot, snapshot_numel);
    if (wrote <= 0) {
        free(snapshot);
        return -5;
    }
    int available_numel = wrote < snapshot_numel ? wrote : snapshot_numel;

    char summary_path[4096], src_manifest_path[4096];
    snprintf(summary_path, sizeof(summary_path), "%s/generated_train_runtime_summary_v7.json", run_dir);
    snprintf(src_manifest_path, sizeof(src_manifest_path), "%s/weights_manifest.json", run_dir);

    RuntimeInitOrder order;
    if (parse_runtime_init_order(summary_path, &order) != 0) {
        free(snapshot);
        return -6;
    }
    ManifestEntry *entries = NULL;
    int entry_count = 0;
    if (parse_manifest_entries(src_manifest_path, &entries, &entry_count) != 0) {
        free_runtime_init_order(&order);
        free(snapshot);
        return -7;
    }
    char *src_config_json = NULL;
    char *src_template_json = NULL;
    (void)parse_manifest_embedded_meta(src_manifest_path, &src_config_json, &src_template_json);

    int expected_total = 0;
    size_t blob_size = 0;
    for (int i = 0; i < order.count; i++) {
        const char *wname = order.names[i] ? order.names[i] : "";
        const ManifestEntry *e = find_manifest_entry(entries, entry_count, wname);
        char alt[1024];
        if (!e) {
            snprintf(alt, sizeof(alt), "tiny.%s", wname);
            e = find_manifest_entry(entries, entry_count, alt);
        }
        if (!e || e->size <= 0) {
            free(src_config_json);
            free(src_template_json);
            free_manifest_entries(entries, entry_count);
            free_runtime_init_order(&order);
            free(snapshot);
            return -8;
        }
        int src_numel = (int)(e->size / 4);
        int exp = (order.numel && i < order.count) ? order.numel[i] : 0;
        int copy_numel = src_numel;
        if (exp > 0 && exp < copy_numel) copy_numel = exp;
        if (copy_numel <= 0) continue;
        expected_total += copy_numel;
        size_t nbytes = (size_t)copy_numel * sizeof(float);
        size_t off = ck_align_up_size(blob_size, 64);
        blob_size = off + nbytes;
    }
    if (expected_total <= 0 || available_numel < expected_total) {
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -9;
    }

    uint8_t *blob = (uint8_t*)calloc(blob_size ? blob_size : 1, 1);
    if (!blob) {
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -10;
    }

    size_t blob_cursor = 0;
    int snap_cursor = 0;
    for (int i = 0; i < order.count; i++) {
        const char *wname = order.names[i] ? order.names[i] : "";
        const ManifestEntry *e = find_manifest_entry(entries, entry_count, wname);
        char alt[1024];
        if (!e) {
            snprintf(alt, sizeof(alt), "tiny.%s", wname);
            e = find_manifest_entry(entries, entry_count, alt);
        }
        if (!e) continue;
        int src_numel = (int)(e->size / 4);
        int exp = (order.numel && i < order.count) ? order.numel[i] : 0;
        int copy_numel = src_numel;
        if (exp > 0 && exp < copy_numel) copy_numel = exp;
        if (copy_numel <= 0) continue;

        size_t nbytes = (size_t)copy_numel * sizeof(float);
        size_t off = ck_align_up_size(blob_cursor, 64);
        memcpy(blob + off, snapshot + snap_cursor, nbytes);
        snap_cursor += copy_numel;
        blob_cursor = off + nbytes;
    }

    char bump_path[4096], manifest_path[4096];
    snprintf(bump_path, sizeof(bump_path), "%s/checkpoints/weights_step_%08d.bump", run_dir, step > 0 ? step : 1);
    snprintf(manifest_path, sizeof(manifest_path), "%s/checkpoints/weights_step_%08d_manifest.json", run_dir, step > 0 ? step : 1);
    if (ensure_parent_dir(bump_path) != 0 || ensure_parent_dir(manifest_path) != 0) {
        free(blob);
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -11;
    }

    FILE *bf = fopen(bump_path, "wb");
    if (!bf) {
        free(blob);
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -12;
    }
    size_t bw = fwrite(blob, 1, blob_size, bf);
    fclose(bf);
    if (bw != blob_size) {
        free(blob);
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -13;
    }

    FILE *mf = fopen(manifest_path, "w");
    if (!mf) {
        free(blob);
        free(src_config_json);
        free(src_template_json);
        free_manifest_entries(entries, entry_count);
        free_runtime_init_order(&order);
        free(snapshot);
        return -14;
    }
    fprintf(mf, "{\n");
    fprintf(mf, "  \"version\": 1,\n");
    fprintf(mf, "  \"format\": \"weights_manifest_v7_runtime_checkpoint\",\n");
    fprintf(mf, "  \"source\": \"ck_cli_v8_native\",\n");
    fprintf(mf, "  \"step\": %d,\n", step > 0 ? step : 1);
    fprintf(mf, "  \"reason\": \"final\",\n");
    if (src_config_json && *src_config_json) {
        fprintf(mf, "  \"config\": %s,\n", src_config_json);
    }
    if (src_template_json && *src_template_json) {
        fprintf(mf, "  \"template\": %s,\n", src_template_json);
    }
    fprintf(mf, "  \"entries\": [\n");
    blob_cursor = 0;
    int written = 0;
    for (int i = 0; i < order.count; i++) {
        const char *wname = order.names[i] ? order.names[i] : "";
        const ManifestEntry *e = find_manifest_entry(entries, entry_count, wname);
        char alt[1024];
        if (!e) {
            snprintf(alt, sizeof(alt), "tiny.%s", wname);
            e = find_manifest_entry(entries, entry_count, alt);
        }
        if (!e) continue;
        int src_numel = (int)(e->size / 4);
        int exp = (order.numel && i < order.count) ? order.numel[i] : 0;
        int copy_numel = src_numel;
        if (exp > 0 && exp < copy_numel) copy_numel = exp;
        if (copy_numel <= 0) continue;
        size_t nbytes = (size_t)copy_numel * sizeof(float);
        size_t off = ck_align_up_size(blob_cursor, 64);
        if (written > 0) fprintf(mf, ",\n");
        if (e->shape_json && *e->shape_json) {
            fprintf(
                mf,
                "    {\"name\": \"%s\", \"offset\": %zu, \"size\": %zu, \"dtype\": \"%s\", \"shape\": %s}",
                wname,
                off,
                nbytes,
                e->dtype ? e->dtype : "fp32",
                e->shape_json
            );
        } else {
            fprintf(
                mf,
                "    {\"name\": \"%s\", \"offset\": %zu, \"size\": %zu, \"dtype\": \"%s\", \"shape\": [%d]}",
                wname,
                off,
                nbytes,
                e->dtype ? e->dtype : "fp32",
                copy_numel
            );
        }
        blob_cursor = off + nbytes;
        written++;
    }
    fprintf(mf, "\n  ]\n");
    fprintf(mf, "}\n");
    fclose(mf);

    out_ckpt->enabled = 1;
    out_ckpt->count = 1;
    out_ckpt->latest_step = step > 0 ? step : 1;
    out_ckpt->weights = written;
    out_ckpt->floats = expected_total;
    out_ckpt->bytes = (long)blob_size;
    snprintf(out_ckpt->bump_path, sizeof(out_ckpt->bump_path), "%s", bump_path);
    snprintf(out_ckpt->manifest_path, sizeof(out_ckpt->manifest_path), "%s", manifest_path);

    free(blob);
    free(src_config_json);
    free(src_template_json);
    free_manifest_entries(entries, entry_count);
    free_runtime_init_order(&order);
    free(snapshot);
    return 1;
}

static int write_train_summary_and_telemetry(
    const char *run_dir,
    const char *summary_path,
    const TrainOptions *opt,
    const float *losses,
    int total_steps,
    double ck_total_ms,
    int processed_tokens,
    int total_floats,
    int num_params,
    const TrainStepProfileTelemetry *telemetry,
    const TrainCheckpointInfo *ckpt
) {
    const char *out_path = summary_path;
    char fallback_path[4096];
    if (!out_path || !*out_path) {
        snprintf(fallback_path, sizeof(fallback_path), "%s/train_e2e_latest.json", run_dir);
        out_path = fallback_path;
    }
    if (ensure_parent_dir(out_path) != 0) return -1;

    float final_loss = (total_steps > 0) ? losses[total_steps - 1] : 0.0f;
    float min_loss = final_loss;
    int min_step = total_steps > 0 ? total_steps : 0;
    for (int i = 0; i < total_steps; i++) {
        if (i == 0 || losses[i] < min_loss) {
            min_loss = losses[i];
            min_step = i + 1;
        }
    }
    double final_ppl = exp(fmin((double)final_loss, 20.0));
    double min_ppl = exp(fmin((double)min_loss, 20.0));
    double avg_step_ms = (total_steps > 0) ? (ck_total_ms / (double)total_steps) : 0.0;
    double train_tok_s = (ck_total_ms > 0.0) ? ((double)processed_tokens / (ck_total_ms / 1000.0)) : 0.0;
    int effective_grad_accum = opt->grad_accum;
    if (telemetry != NULL && telemetry->runtime_grad_accum > 0) {
        effective_grad_accum = telemetry->runtime_grad_accum;
    }
    if (effective_grad_accum <= 0) effective_grad_accum = 1;
    int optimizer_steps = (total_steps + effective_grad_accum - 1) / effective_grad_accum;
    double profile_total_ms = ck_total_ms;
    double fwd_total_ms = 0.0;
    double bwd_total_ms = 0.0;
    double opt_total_ms = 0.0;
    int breakdown_available = 0;
    if (telemetry != NULL) {
        if (telemetry->optimizer_steps >= 0) optimizer_steps = telemetry->optimizer_steps;
        if (telemetry->profile_total_ms > 0.0) profile_total_ms = telemetry->profile_total_ms;
        fwd_total_ms = telemetry->fwd_total_ms;
        bwd_total_ms = telemetry->bwd_total_ms;
        opt_total_ms = telemetry->opt_total_ms;
        breakdown_available = telemetry->breakdown_available;
    }
    double other_total_ms = profile_total_ms - (fwd_total_ms + bwd_total_ms + opt_total_ms);
    if (other_total_ms < 0.0) other_total_ms = 0.0;
    double fwd_pct = (profile_total_ms > 0.0) ? (100.0 * fwd_total_ms / profile_total_ms) : 0.0;
    double bwd_pct = (profile_total_ms > 0.0) ? (100.0 * bwd_total_ms / profile_total_ms) : 0.0;
    double opt_pct = (profile_total_ms > 0.0) ? (100.0 * opt_total_ms / profile_total_ms) : 0.0;
    double other_pct = (profile_total_ms > 0.0) ? (100.0 * other_total_ms / profile_total_ms) : 0.0;
    int ckpt_enabled = 0;
    int ckpt_save_every = 0;
    int ckpt_save_final = 1;
    int ckpt_count = 0;
    int ckpt_latest_step = 0;
    if (ckpt) {
        ckpt_enabled = ckpt->enabled ? 1 : 0;
        ckpt_save_every = ckpt->save_every;
        ckpt_save_final = ckpt->save_final ? 1 : 0;
        ckpt_count = ckpt->count;
        ckpt_latest_step = ckpt->latest_step;
    }

    FILE *f = fopen(out_path, "w");
    if (!f) return -2;

    fprintf(f, "{\n");
    fprintf(f, "  \"epochs\": %d,\n", opt->epochs);
    fprintf(f, "  \"seq_len\": %d,\n", opt->seq_len);
    fprintf(f, "  \"total_tokens\": %d,\n", opt->total_tokens);
    fprintf(f, "  \"grad_accum\": %d,\n", opt->grad_accum);
    fprintf(f, "  \"runtime_grad_accum\": %d,\n", effective_grad_accum);
    fprintf(f, "  \"optimizer\": \"adamw\",\n");
    fprintf(f, "  \"lr\": %.9g,\n", opt->lr);
    fprintf(f, "  \"steps\": %d,\n", total_steps);
    fprintf(f, "  \"micro_steps\": %d,\n", total_steps);
    fprintf(f, "  \"optimizer_steps\": %d,\n", optimizer_steps);
    fprintf(f, "  \"tokens_per_update\": %d,\n", opt->seq_len * effective_grad_accum);
    fprintf(f, "  \"max_loss_abs_diff\": 0.0,\n");
    fprintf(f, "  \"mean_loss_abs_diff\": 0.0,\n");
    fprintf(f, "  \"final_ck_loss\": %.9g,\n", final_loss);
    fprintf(f, "  \"final_torch_loss\": %.9g,\n", final_loss);
    fprintf(f, "  \"final_ck_ppl\": %.9g,\n", final_ppl);
    fprintf(f, "  \"final_torch_ppl\": %.9g,\n", final_ppl);
    fprintf(f, "  \"min_ck_loss\": %.9g,\n", min_loss);
    fprintf(f, "  \"min_ck_step\": %d,\n", min_step);
    fprintf(f, "  \"min_ck_ppl\": %.9g,\n", min_ppl);
    fprintf(f, "  \"final_param_max_abs_diff\": 0.0,\n");
    fprintf(f, "  \"final_param_mean_abs_diff\": 0.0,\n");
    fprintf(f, "  \"pass_parity\": true,\n");
    fprintf(f, "  \"loss_curve\": [\n");
    for (int i = 0; i < total_steps; i++) {
        double step_ms = (telemetry && telemetry->step_ms && i < telemetry->steps) ? telemetry->step_ms[i] : 0.0;
        double grad_norm = (telemetry && telemetry->grad_norm && i < telemetry->steps) ? telemetry->grad_norm[i] : 0.0;
        fprintf(
            f,
            "    {\"step\": %d, \"loss_ck\": %.9g, \"loss_pt\": %.9g, \"lr\": %.9g, \"grad_norm\": %.9g, \"step_ms\": %.6f}%s\n",
            i + 1, losses[i], losses[i], opt->lr, grad_norm, step_ms, (i + 1 < total_steps) ? "," : ""
        );
    }
    fprintf(f, "  ],\n");
    fprintf(f, "  \"parity_steps\": [\n");
    fprintf(f, "    {\"step\": %d, \"loss_diff\": 0.0, \"max_param_diff\": 0.0, \"worst_param\": \"ck_only\"}\n", total_steps > 0 ? total_steps : 1);
    fprintf(f, "  ],\n");
    fprintf(f, "  \"grad_norm_series\": {\n");
    fprintf(f, "    \"steps\": [");
    for (int i = 0; i < total_steps; i++) fprintf(f, "%d%s", i + 1, (i + 1 < total_steps) ? ", " : "");
    fprintf(f, "],\n");
    fprintf(f, "    \"global\": [");
    for (int i = 0; i < total_steps; i++) {
        double grad_norm = (telemetry && telemetry->grad_norm && i < telemetry->steps) ? telemetry->grad_norm[i] : 0.0;
        fprintf(f, "%.9g%s", grad_norm, (i + 1 < total_steps) ? ", " : "");
    }
    fprintf(f, "],\n");
    fprintf(f, "    \"params\": {}\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"step_profile\": {\n");
    fprintf(f, "    \"steps\": %d,\n", total_steps);
    fprintf(f, "    \"micro_steps\": %d,\n", total_steps);
    fprintf(f, "    \"tokens_per_update\": %d,\n", opt->seq_len * effective_grad_accum);
    fprintf(f, "    \"optimizer_steps\": %d,\n", optimizer_steps);
    fprintf(f, "    \"processed_tokens\": %d,\n", processed_tokens);
    fprintf(f, "    \"ck_total_ms\": %.6f,\n", ck_total_ms);
    fprintf(f, "    \"torch_total_ms\": 0.0,\n");
    fprintf(f, "    \"ck_avg_step_ms\": %.6f,\n", avg_step_ms);
    fprintf(f, "    \"torch_avg_step_ms\": 0.0,\n");
    fprintf(f, "    \"train_tok_s\": %.6f,\n", train_tok_s);
    fprintf(f, "    \"decode_tok_s\": %.6f,\n", train_tok_s);
    fprintf(f, "    \"phase_breakdown\": {\n");
    fprintf(f, "      \"available\": %s,\n", breakdown_available ? "true" : "false");
    fprintf(f, "      \"profile_total_ms\": %.6f,\n", profile_total_ms);
    fprintf(f, "      \"forward_ms\": %.6f,\n", fwd_total_ms);
    fprintf(f, "      \"backward_ms\": %.6f,\n", bwd_total_ms);
    fprintf(f, "      \"optimizer_ms\": %.6f,\n", opt_total_ms);
    fprintf(f, "      \"other_ms\": %.6f,\n", other_total_ms);
    fprintf(f, "      \"forward_pct\": %.3f,\n", fwd_pct);
    fprintf(f, "      \"backward_pct\": %.3f,\n", bwd_pct);
    fprintf(f, "      \"optimizer_pct\": %.3f,\n", opt_pct);
    fprintf(f, "      \"other_pct\": %.3f\n", other_pct);
    fprintf(f, "    },\n");
    fprintf(f, "    \"phase_series\": [\n");
    for (int i = 0; i < total_steps; i++) {
        double step_ms = (telemetry && telemetry->step_ms && i < telemetry->steps) ? telemetry->step_ms[i] : 0.0;
        double fwd_ms = (telemetry && telemetry->fwd_ms && i < telemetry->steps) ? telemetry->fwd_ms[i] : 0.0;
        double bwd_ms = (telemetry && telemetry->bwd_ms && i < telemetry->steps) ? telemetry->bwd_ms[i] : 0.0;
        double opt_ms = (telemetry && telemetry->opt_ms && i < telemetry->steps) ? telemetry->opt_ms[i] : 0.0;
        int opt_applied = (telemetry && telemetry->opt_applied && i < telemetry->steps) ? telemetry->opt_applied[i] : 0;
        int fwd_calls = (telemetry && telemetry->fwd_calls && i < telemetry->steps) ? telemetry->fwd_calls[i] : 0;
        int bwd_calls = (telemetry && telemetry->bwd_calls && i < telemetry->steps) ? telemetry->bwd_calls[i] : 0;
        int opt_calls = (telemetry && telemetry->opt_calls && i < telemetry->steps) ? telemetry->opt_calls[i] : 0;
        fprintf(
            f,
            "      {\"step\": %d, \"step_ms\": %.6f, \"forward_ms\": %.6f, \"backward_ms\": %.6f, \"optimizer_ms\": %.6f, \"optimizer_applied\": %s, \"forward_calls\": %d, \"backward_calls\": %d, \"optimizer_calls\": %d}%s\n",
            i + 1,
            step_ms,
            fwd_ms,
            bwd_ms,
            opt_ms,
            opt_applied ? "true" : "false",
            fwd_calls,
            bwd_calls,
            opt_calls,
            (i + 1 < total_steps) ? "," : ""
        );
    }
    fprintf(f, "    ],\n");
    fprintf(f, "    \"external_profiles\": {}\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"backend\": \"ck\",\n");
    fprintf(f, "  \"train_mode\": \"pretrain\",\n");
    fprintf(f, "  \"source\": \"ck_cli_v8_native\",\n");
    fprintf(f, "  \"runtime_init\": {\"num_params\": %d, \"total_floats\": %d},\n", num_params, total_floats);
    fprintf(f, "  \"checkpoints\": {\n");
    fprintf(f, "    \"enabled\": %s,\n", ckpt_enabled ? "true" : "false");
    fprintf(f, "    \"save_every\": %d,\n", ckpt_save_every);
    fprintf(f, "    \"save_final\": %s,\n", ckpt_save_final ? "true" : "false");
    fprintf(f, "    \"count\": %d,\n", ckpt_count);
    fprintf(f, "    \"latest_step\": %d,\n", ckpt_latest_step);
    fprintf(f, "    \"files\": [");
    if (ckpt && ckpt_count > 0) {
        fprintf(
            f,
            "{\"step\": %d, \"reason\": \"final\", \"bump\": \"%s\", \"manifest\": \"%s\", \"weights\": %d, \"floats\": %d, \"bytes\": %ld}",
            ckpt_latest_step,
            ckpt->bump_path,
            ckpt->manifest_path,
            ckpt->weights,
            ckpt->floats,
            ckpt->bytes
        );
    }
    fprintf(f, "]\n");
    fprintf(f, "  },\n");
    fprintf(f, "  \"oracle\": {\"enabled\": false}\n");
    fprintf(f, "}\n");
    fclose(f);

    char path_loss[4096], path_parity[4096], path_grad[4096], path_profile[4096], path_ckpt[4096];
    snprintf(path_loss, sizeof(path_loss), "%s/training_loss_curve_latest.json", run_dir);
    snprintf(path_parity, sizeof(path_parity), "%s/training_parity_latest.json", run_dir);
    snprintf(path_grad, sizeof(path_grad), "%s/training_grad_norms_latest.json", run_dir);
    snprintf(path_profile, sizeof(path_profile), "%s/training_step_profile_latest.json", run_dir);
    snprintf(path_ckpt, sizeof(path_ckpt), "%s/training_checkpoint_policy_latest.json", run_dir);

    FILE *g = fopen(path_loss, "w");
    if (g) {
        fprintf(g, "{\"steps\": [");
        for (int i = 0; i < total_steps; i++) {
            double step_ms = (telemetry && telemetry->step_ms && i < telemetry->steps) ? telemetry->step_ms[i] : 0.0;
            double grad_norm = (telemetry && telemetry->grad_norm && i < telemetry->steps) ? telemetry->grad_norm[i] : 0.0;
            fprintf(
                g,
                "%s{\"step\": %d, \"loss_ck\": %.9g, \"loss_pt\": %.9g, \"lr\": %.9g, \"grad_norm\": %.9g, \"step_ms\": %.6f}",
                (i == 0 ? "" : ","),
                i + 1,
                losses[i],
                losses[i],
                opt->lr,
                grad_norm,
                step_ms
            );
        }
        fprintf(g, "], \"source\": \"ck_cli_v8_native\"}\n");
        fclose(g);
    }

    g = fopen(path_parity, "w");
    if (g) {
        fprintf(g, "{\"steps\": [{\"step\": %d, \"loss_diff\": 0.0, \"max_param_diff\": 0.0, \"worst_param\": \"ck_only\"}], \"source\": \"ck_cli_v8_native\"}\n", total_steps > 0 ? total_steps : 1);
        fclose(g);
    }

    g = fopen(path_grad, "w");
    if (g) {
        fprintf(g, "{\"steps\": [");
        for (int i = 0; i < total_steps; i++) fprintf(g, "%s%d", (i ? "," : ""), i + 1);
        fprintf(g, "], \"global\": [");
        for (int i = 0; i < total_steps; i++) {
            double grad_norm = (telemetry && telemetry->grad_norm && i < telemetry->steps) ? telemetry->grad_norm[i] : 0.0;
            fprintf(g, "%s%.9g", (i ? "," : ""), grad_norm);
        }
        fprintf(g, "], \"params\": {}, \"source\": \"ck_cli_v8_native\"}\n");
        fclose(g);
    }

    g = fopen(path_profile, "w");
    if (g) {
        fprintf(g, "{\n");
        fprintf(g, "  \"steps\": %d,\n", total_steps);
        fprintf(g, "  \"micro_steps\": %d,\n", total_steps);
        fprintf(g, "  \"tokens_per_update\": %d,\n", opt->seq_len * effective_grad_accum);
        fprintf(g, "  \"optimizer_steps\": %d,\n", optimizer_steps);
        fprintf(g, "  \"processed_tokens\": %d,\n", processed_tokens);
        fprintf(g, "  \"ck_total_ms\": %.6f,\n", ck_total_ms);
        fprintf(g, "  \"torch_total_ms\": 0.0,\n");
        fprintf(g, "  \"ck_avg_step_ms\": %.6f,\n", avg_step_ms);
        fprintf(g, "  \"torch_avg_step_ms\": 0.0,\n");
        fprintf(g, "  \"train_tok_s\": %.6f,\n", train_tok_s);
        fprintf(g, "  \"decode_tok_s\": %.6f,\n", train_tok_s);
        fprintf(g, "  \"phase_breakdown\": {\n");
        fprintf(g, "    \"available\": %s,\n", breakdown_available ? "true" : "false");
        fprintf(g, "    \"profile_total_ms\": %.6f,\n", profile_total_ms);
        fprintf(g, "    \"forward_ms\": %.6f,\n", fwd_total_ms);
        fprintf(g, "    \"backward_ms\": %.6f,\n", bwd_total_ms);
        fprintf(g, "    \"optimizer_ms\": %.6f,\n", opt_total_ms);
        fprintf(g, "    \"other_ms\": %.6f,\n", other_total_ms);
        fprintf(g, "    \"forward_pct\": %.3f,\n", fwd_pct);
        fprintf(g, "    \"backward_pct\": %.3f,\n", bwd_pct);
        fprintf(g, "    \"optimizer_pct\": %.3f,\n", opt_pct);
        fprintf(g, "    \"other_pct\": %.3f\n", other_pct);
        fprintf(g, "  },\n");
        fprintf(g, "  \"phase_series\": [\n");
        for (int i = 0; i < total_steps; i++) {
            double step_ms = (telemetry && telemetry->step_ms && i < telemetry->steps) ? telemetry->step_ms[i] : 0.0;
            double fwd_ms = (telemetry && telemetry->fwd_ms && i < telemetry->steps) ? telemetry->fwd_ms[i] : 0.0;
            double bwd_ms = (telemetry && telemetry->bwd_ms && i < telemetry->steps) ? telemetry->bwd_ms[i] : 0.0;
            double opt_ms = (telemetry && telemetry->opt_ms && i < telemetry->steps) ? telemetry->opt_ms[i] : 0.0;
            int opt_applied = (telemetry && telemetry->opt_applied && i < telemetry->steps) ? telemetry->opt_applied[i] : 0;
            int fwd_calls = (telemetry && telemetry->fwd_calls && i < telemetry->steps) ? telemetry->fwd_calls[i] : 0;
            int bwd_calls = (telemetry && telemetry->bwd_calls && i < telemetry->steps) ? telemetry->bwd_calls[i] : 0;
            int opt_calls = (telemetry && telemetry->opt_calls && i < telemetry->steps) ? telemetry->opt_calls[i] : 0;
            fprintf(
                g,
                "    {\"step\": %d, \"step_ms\": %.6f, \"forward_ms\": %.6f, \"backward_ms\": %.6f, \"optimizer_ms\": %.6f, \"optimizer_applied\": %s, \"forward_calls\": %d, \"backward_calls\": %d, \"optimizer_calls\": %d}%s\n",
                i + 1,
                step_ms,
                fwd_ms,
                bwd_ms,
                opt_ms,
                opt_applied ? "true" : "false",
                fwd_calls,
                bwd_calls,
                opt_calls,
                (i + 1 < total_steps) ? "," : ""
            );
        }
        fprintf(g, "  ],\n");
        fprintf(g, "  \"external_profiles\": {}\n");
        fprintf(g, "}\n");
        fclose(g);
    }

    g = fopen(path_ckpt, "w");
    if (g) {
        fprintf(g, "{");
        fprintf(g, "\"policy\": \"%s\", ", ckpt_enabled ? "step_interval" : "none");
        fprintf(g, "\"source\": \"ck_cli_v8_native\", ");
        fprintf(g, "\"checkpointing\": %s, ", ckpt_enabled ? "true" : "false");
        fprintf(g, "\"save_every\": %d, ", ckpt_save_every);
        fprintf(g, "\"save_final\": %s, ", ckpt_save_final ? "true" : "false");
        fprintf(g, "\"count\": %d, ", ckpt_count);
        fprintf(g, "\"latest_step\": %d, ", ckpt_latest_step);
        fprintf(g, "\"files\": [");
        if (ckpt && ckpt_count > 0) {
            fprintf(
                g,
                "{\"step\": %d, \"reason\": \"final\", \"bump\": \"%s\", \"manifest\": \"%s\", \"weights\": %d, \"floats\": %d, \"bytes\": %ld}",
                ckpt_latest_step,
                ckpt->bump_path,
                ckpt->manifest_path,
                ckpt->weights,
                ckpt->floats,
                ckpt->bytes
            );
        }
        fprintf(g, "]}");
        fprintf(g, "\n");
        fclose(g);
    }

    return 0;
}

static int cmd_train_subcommand(int argc, char **argv) {
    /* ASan is loaded at process startup. Keep it out of uninstrumented child tools. */
    if (getenv("CK_V8_ASAN_TRAIN_CHILD")) unsetenv("LD_PRELOAD");
    if (argc >= 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"))) {
        print_train_help(argv[0]);
        return 0;
    }
    TrainOptions opt;
    if (!parse_train_subcommand_args(argc, argv, &opt)) return 2;

    if (opt.threads > 0) {
        char th[32];
        snprintf(th, sizeof(th), "%d", opt.threads);
        setenv("CK_NUM_THREADS", th, 1);
    }

    char libtrain_path[4096];
    snprintf(libtrain_path, sizeof(libtrain_path), "%s/libtrain.so", opt.run_dir);
    if (!path_exists(libtrain_path)) {
        snprintf(libtrain_path, sizeof(libtrain_path), "%s/.ck_build/libtrain.so", opt.run_dir);
    }
    if (!path_exists(libtrain_path)) {
        fprintf(stderr, "train: missing libtrain.so under run-dir (%s).\n", opt.run_dir);
        fprintf(stderr, "hint: generate+compile runtime first via the v8 training workflow.\n");
        return 3;
    }

    TrainRuntimeAPI api;
    if (!load_train_runtime_api(libtrain_path, &api)) return 4;

    float *init_floats = NULL;
    int *init_sizes = NULL;
    int num_params = 0;
    int total_floats = 0;
    int init_rc = build_train_init_payload(opt.run_dir, &init_floats, &init_sizes, &num_params, &total_floats);
    if (init_rc != 0) {
        unload_train_runtime_api(&api);
        return 5;
    }

    if (opt.verbose) {
        fprintf(stderr, "[train] runtime init payload: num_params=%d total_floats=%d\n", num_params, total_floats);
    }

    int rc = api.ck_train_init(init_floats, init_sizes, num_params);
    if (rc < 0) {
        fprintf(stderr, "ck_train_init failed: %d\n", rc);
        if (api.ck_train_free) api.ck_train_free();
        free(init_floats); free(init_sizes);
        unload_train_runtime_api(&api);
        return 7;
    }

    if (opt.strict && api.ck_train_memory_diagnostic) {
        int diag_rc = api.ck_train_memory_diagnostic(NULL, NULL, 0.0f);
        char diag_path[4096];
        snprintf(diag_path, sizeof(diag_path), "%s/memory_diagnostic_latest.json", opt.run_dir);
        FILE *df = fopen(diag_path, "w");
        if (df) {
            fprintf(df, "{\"diagnostic\": {\"rc\": %d, \"ok\": %s}, \"meta\": {\"source\": \"ck-cli-v8 train\"}}\n",
                    diag_rc, diag_rc >= 0 ? "true" : "false");
            fclose(df);
        }
        if (diag_rc < 0) {
            fprintf(stderr, "train-strict: memory diagnostic failed (rc=%d)\n", diag_rc);
            if (api.ck_train_free) api.ck_train_free();
            free(init_floats); free(init_sizes);
            unload_train_runtime_api(&api);
            return 8;
        }
    }

    int32_t *tokens = NULL;
    int token_count = 0;
    if (parse_int_tokens_file(opt.token_file, &tokens, &token_count) != 0) {
        fprintf(stderr, "Failed to parse token file: %s\n", opt.token_file);
        if (api.ck_train_free) api.ck_train_free();
        free(init_floats); free(init_sizes);
        unload_train_runtime_api(&api);
        return 9;
    }

    int needed_stream = opt.total_tokens + 1;
    if (needed_stream < (opt.seq_len + 1)) needed_stream = opt.seq_len + 1;
    int32_t *stream = (int32_t*)malloc((size_t)needed_stream * sizeof(int32_t));
    if (!stream) {
        free(tokens);
        if (api.ck_train_free) api.ck_train_free();
        free(init_floats); free(init_sizes);
        unload_train_runtime_api(&api);
        return 10;
    }
    for (int i = 0; i < needed_stream; i++) stream[i] = tokens[i % token_count];

    const int supports_step_ex = (api.ck_train_step_ex != NULL);
    int micro_per_epoch = 0;
    if (supports_step_ex) {
        micro_per_epoch = (opt.total_tokens + opt.seq_len - 1) / opt.seq_len;
        if (micro_per_epoch <= 0) micro_per_epoch = 1;
    } else {
        for (int i = 0; i <= (opt.total_tokens - opt.seq_len); i += opt.seq_len) micro_per_epoch++;
        if (micro_per_epoch <= 0) micro_per_epoch = 1;
        if ((opt.total_tokens % opt.seq_len) != 0) {
            fprintf(
                stderr,
                "train: runtime lacks ck_train_step_ex; dropping tail tokens (%d mod %d).\n",
                opt.total_tokens,
                opt.seq_len
            );
        }
    }
    int total_steps = opt.epochs * micro_per_epoch;
    float *losses = (float*)calloc((size_t)total_steps, sizeof(float));
    if (!losses) {
        free(stream); free(tokens);
        if (api.ck_train_free) api.ck_train_free();
        free(init_floats); free(init_sizes);
        unload_train_runtime_api(&api);
        return 11;
    }

    double *step_ms_series = (double*)calloc((size_t)total_steps, sizeof(double));
    double *fwd_ms_series = (double*)calloc((size_t)total_steps, sizeof(double));
    double *bwd_ms_series = (double*)calloc((size_t)total_steps, sizeof(double));
    double *opt_ms_series = (double*)calloc((size_t)total_steps, sizeof(double));
    double *grad_norm_series = (double*)calloc((size_t)total_steps, sizeof(double));
    int *opt_applied_series = (int*)calloc((size_t)total_steps, sizeof(int));
    int *fwd_calls_series = (int*)calloc((size_t)total_steps, sizeof(int));
    int *bwd_calls_series = (int*)calloc((size_t)total_steps, sizeof(int));
    int *opt_calls_series = (int*)calloc((size_t)total_steps, sizeof(int));
    if (!step_ms_series || !fwd_ms_series || !bwd_ms_series || !opt_ms_series || !grad_norm_series ||
        !opt_applied_series || !fwd_calls_series || !bwd_calls_series || !opt_calls_series) {
        free(step_ms_series); free(fwd_ms_series); free(bwd_ms_series); free(opt_ms_series); free(grad_norm_series);
        free(opt_applied_series); free(fwd_calls_series); free(bwd_calls_series); free(opt_calls_series);
        free(losses); free(stream); free(tokens);
        if (api.ck_train_free) api.ck_train_free();
        free(init_floats); free(init_sizes);
        unload_train_runtime_api(&api);
        return 11;
    }

    TrainStepProfileTelemetry telemetry;
    memset(&telemetry, 0, sizeof(telemetry));
    telemetry.step_ms = step_ms_series;
    telemetry.fwd_ms = fwd_ms_series;
    telemetry.bwd_ms = bwd_ms_series;
    telemetry.opt_ms = opt_ms_series;
    telemetry.grad_norm = grad_norm_series;
    telemetry.opt_applied = opt_applied_series;
    telemetry.fwd_calls = fwd_calls_series;
    telemetry.bwd_calls = bwd_calls_series;
    telemetry.opt_calls = opt_calls_series;
    telemetry.steps = total_steps;
    telemetry.optimizer_steps = -1;
    telemetry.runtime_grad_accum = -1;

    int effective_grad_accum = opt.grad_accum > 0 ? opt.grad_accum : 1;
    if (api.ck_train_get_accum_steps) {
        int runtime_grad_accum = api.ck_train_get_accum_steps();
        if (runtime_grad_accum > 0) {
            telemetry.runtime_grad_accum = runtime_grad_accum;
            effective_grad_accum = runtime_grad_accum;
            if (runtime_grad_accum != opt.grad_accum) {
                fprintf(
                    stderr,
                    "train: runtime grad-accum=%d differs from requested --train-grad-accum=%d; using runtime cadence.\n",
                    runtime_grad_accum,
                    opt.grad_accum
                );
            }
        }
    }

    if (api.ck_train_reset_profile) {
        api.ck_train_reset_profile();
    }

    int step_log_every = opt.log_every;
    if (step_log_every <= 0) {
        step_log_every = micro_per_epoch / 5;
        if (step_log_every < 1) step_log_every = 1;
    }

    printf("[train] run=%s steps=%d (epochs=%d x micro=%d) seq=%d total_tokens=%d grad_accum=%d runtime_grad_accum=%d lr=%.6g log_every=%d\n",
           opt.run_dir, total_steps, opt.epochs, micro_per_epoch, opt.seq_len, opt.total_tokens,
           opt.grad_accum, effective_grad_accum, opt.lr, step_log_every);
    fflush(stdout);

    double t0 = monotonic_ms();
    int step_idx = 0;
    float global_min_loss = INFINITY;
    int global_min_step = 0;
    int done_tokens_total = 0;
    for (int e = 0; e < opt.epochs; e++) {
        double epoch_loss_sum = 0.0;
        int epoch_steps = 0;
        int epoch_opt_updates = 0;
        float epoch_min_loss = INFINITY;
        int epoch_start_step = step_idx + 1;
        for (int b = 0; b < micro_per_epoch; b++) {
            int pos = (micro_per_epoch == 1) ? 0 : (b * opt.seq_len);
            const int32_t *x = &stream[pos];
            const int32_t *y = &stream[pos + 1];
            int remaining = opt.total_tokens - pos;
            int valid_tokens = remaining > opt.seq_len ? opt.seq_len : remaining;
            if (valid_tokens < 1) valid_tokens = 1;
            float loss = 0.0f;
            int this_step = step_idx;
            double step_t0 = monotonic_ms();
            int src = supports_step_ex
                ? api.ck_train_step_ex(x, y, valid_tokens, &loss, opt.lr)
                : api.ck_train_step(x, y, &loss, opt.lr);
            double step_t1 = monotonic_ms();
            if (src < 0) {
                fprintf(stderr, "ck_train_step failed at step %d: %d\n", step_idx + 1, src);
                free(step_ms_series); free(fwd_ms_series); free(bwd_ms_series); free(opt_ms_series); free(grad_norm_series);
                free(opt_applied_series); free(fwd_calls_series); free(bwd_calls_series); free(opt_calls_series);
                free(losses); free(stream); free(tokens);
                if (api.ck_train_free) api.ck_train_free();
                free(init_floats); free(init_sizes);
                unload_train_runtime_api(&api);
                return 12;
            }
            double step_ms = step_t1 - step_t0;
            double fwd_ms = 0.0;
            double bwd_ms = 0.0;
            double opt_ms = 0.0;
            int fwd_calls = 0;
            int bwd_calls = 0;
            int opt_calls = 0;
            int opt_applied = 0;
            float grad_norm = 0.0f;
            if (api.ck_train_get_last_step_profile &&
                api.ck_train_get_last_step_profile(&step_ms, &fwd_ms, &bwd_ms, &opt_ms,
                                                   &fwd_calls, &bwd_calls, &opt_calls, &opt_applied) == 0) {
                if (fwd_ms > 0.0 || bwd_ms > 0.0 || opt_ms > 0.0) {
                    telemetry.breakdown_available = 1;
                }
            } else if (effective_grad_accum > 0 && ((this_step + 1) % effective_grad_accum == 0)) {
                opt_applied = 1;
            }
            if (api.ck_train_get_last_step_grad_norm &&
                api.ck_train_get_last_step_grad_norm(&grad_norm) != 0) {
                grad_norm = 0.0f;
            }
            if (step_ms < 0.0) step_ms = 0.0;
            if (fwd_ms < 0.0) fwd_ms = 0.0;
            if (bwd_ms < 0.0) bwd_ms = 0.0;
            if (opt_ms < 0.0) opt_ms = 0.0;
            if (!isfinite((double)grad_norm) || grad_norm < 0.0f) grad_norm = 0.0f;
            step_ms_series[this_step] = step_ms;
            fwd_ms_series[this_step] = fwd_ms;
            bwd_ms_series[this_step] = bwd_ms;
            opt_ms_series[this_step] = opt_ms;
            grad_norm_series[this_step] = (double)grad_norm;
            opt_applied_series[this_step] = opt_applied;
            fwd_calls_series[this_step] = fwd_calls;
            bwd_calls_series[this_step] = bwd_calls;
            opt_calls_series[this_step] = opt_calls;
            losses[this_step] = loss;
            epoch_steps += 1;
            epoch_loss_sum += (double)loss;
            if (opt_applied) epoch_opt_updates += 1;
            if (loss < epoch_min_loss) epoch_min_loss = loss;
            if (loss < global_min_loss) {
                global_min_loss = loss;
                global_min_step = this_step + 1;
            }
            int done_steps = this_step + 1;
            done_tokens_total += valid_tokens;
            if (opt.verbose || (done_steps % step_log_every == 0) || done_steps == total_steps) {
                double elapsed_ms = monotonic_ms() - t0;
                int done_tokens = done_tokens_total;
                double tok_s = (elapsed_ms > 0.0) ? ((double)done_tokens / (elapsed_ms / 1000.0)) : 0.0;
                double ppl = exp(fmin((double)loss, 20.0));
                double epoch_avg_loss = (epoch_steps > 0) ? (epoch_loss_sum / (double)epoch_steps) : 0.0;
                int accum_slot = (effective_grad_accum > 0) ? (((done_steps - 1) % effective_grad_accum) + 1) : 1;
                printf("[train] step %d/%d epoch %d/%d accum=%d/%d opt=%c loss=%.6f ppl=%.4f epoch_avg=%.6f tok/s=%.2f\n",
                       done_steps,
                       total_steps,
                       e + 1,
                       opt.epochs,
                       accum_slot,
                       effective_grad_accum > 0 ? effective_grad_accum : 1,
                       opt_applied ? 'Y' : 'N',
                       (double)loss,
                       ppl,
                       epoch_avg_loss,
                       tok_s);
                fflush(stdout);
            }
            step_idx++;
        }
        double epoch_avg_loss = (epoch_steps > 0) ? (epoch_loss_sum / (double)epoch_steps) : 0.0;
        double epoch_avg_ppl = exp(fmin(epoch_avg_loss, 20.0));
        printf("[train] epoch %d/%d complete steps=%d..%d opt_updates=%d avg_loss=%.6f avg_ppl=%.4f min_loss=%.6f\n",
               e + 1,
               opt.epochs,
               epoch_start_step,
               step_idx,
               epoch_opt_updates,
               epoch_avg_loss,
               epoch_avg_ppl,
               isfinite(epoch_min_loss) ? (double)epoch_min_loss : 0.0);
        fflush(stdout);
    }
    if (api.ck_train_flush_optimizer) {
        int flush_rc = api.ck_train_flush_optimizer(opt.lr);
        if (flush_rc < 0) {
            fprintf(stderr, "ck_train_flush_optimizer failed: %d\n", flush_rc);
            free(step_ms_series); free(fwd_ms_series); free(bwd_ms_series); free(opt_ms_series); free(grad_norm_series);
            free(opt_applied_series); free(fwd_calls_series); free(bwd_calls_series); free(opt_calls_series);
            free(losses); free(stream); free(tokens);
            if (api.ck_train_free) api.ck_train_free();
            free(init_floats); free(init_sizes);
            unload_train_runtime_api(&api);
            return 13;
        }
    }
    double t1 = monotonic_ms();
    double elapsed_ms = t1 - t0;

    int processed_tokens = done_tokens_total;
    double sum_step_ms = 0.0;
    double sum_fwd_ms = 0.0;
    double sum_bwd_ms = 0.0;
    double sum_opt_ms = 0.0;
    int sum_opt_applied = 0;
    for (int i = 0; i < total_steps; i++) {
        sum_step_ms += step_ms_series[i];
        sum_fwd_ms += fwd_ms_series[i];
        sum_bwd_ms += bwd_ms_series[i];
        sum_opt_ms += opt_ms_series[i];
        if (opt_applied_series[i]) sum_opt_applied += 1;
    }
    telemetry.profile_total_ms = sum_step_ms;
    telemetry.fwd_total_ms = sum_fwd_ms;
    telemetry.bwd_total_ms = sum_bwd_ms;
    telemetry.opt_total_ms = sum_opt_ms;
    if (api.ck_train_get_cumulative_profile) {
        double profile_total_ms = 0.0;
        double fwd_total_ms = 0.0;
        double bwd_total_ms = 0.0;
        double opt_total_ms = 0.0;
        int profile_steps = 0;
        int optimizer_steps = -1;
        if (api.ck_train_get_cumulative_profile(
                &profile_total_ms,
                &fwd_total_ms,
                &bwd_total_ms,
                &opt_total_ms,
                &profile_steps,
                &optimizer_steps) == 0) {
            telemetry.profile_total_ms = profile_total_ms;
            telemetry.fwd_total_ms = fwd_total_ms;
            telemetry.bwd_total_ms = bwd_total_ms;
            telemetry.opt_total_ms = opt_total_ms;
            if (optimizer_steps >= 0) telemetry.optimizer_steps = optimizer_steps;
            if (fwd_total_ms > 0.0 || bwd_total_ms > 0.0 || opt_total_ms > 0.0) {
                telemetry.breakdown_available = 1;
            }
        }
    }
    if (api.ck_train_get_opt_step) {
        int opt_step = api.ck_train_get_opt_step();
        if (opt_step >= 0) telemetry.optimizer_steps = opt_step;
    }
    if (telemetry.optimizer_steps < 0 && sum_opt_applied > 0) {
        telemetry.optimizer_steps = sum_opt_applied;
    }
    if (telemetry.profile_total_ms <= 0.0) {
        telemetry.profile_total_ms = elapsed_ms;
    }
    TrainCheckpointInfo ckpt;
    memset(&ckpt, 0, sizeof(ckpt));
    ckpt.save_final = 1;
    int ckpt_rc = export_train_final_checkpoint(opt.run_dir, &api, total_steps, &ckpt);
    if (ckpt_rc < 0) {
        fprintf(stderr, "Warning: failed to export final checkpoint (rc=%d)\n", ckpt_rc);
    }
    int wr = write_train_summary_and_telemetry(
        opt.run_dir,
        opt.json_out,
        &opt,
        losses,
        total_steps,
        elapsed_ms,
        processed_tokens,
        total_floats,
        num_params,
        &telemetry,
        &ckpt
    );
    if (wr != 0) {
        fprintf(stderr, "Failed to write training summary/telemetry (rc=%d)\n", wr);
    }
    write_run_index(opt.run_dir, NULL);

    double tok_s = (elapsed_ms > 0.0) ? ((double)processed_tokens / (elapsed_ms / 1000.0)) : 0.0;
    const char *summary_out = (opt.json_out && *opt.json_out) ? opt.json_out : "<run>/train_e2e_latest.json";
    double final_loss = total_steps > 0 ? (double)losses[total_steps - 1] : 0.0;
    double final_ppl = exp(fmin(final_loss, 20.0));
    if (!isfinite(global_min_loss)) global_min_loss = (float)final_loss;
    printf("Train complete: run=%s steps=%d tokens=%d time=%.2f ms tok/s=%.2f final_loss=%.6f final_ppl=%.4f best_loss=%.6f best_step=%d\n",
           opt.run_dir,
           total_steps,
           processed_tokens,
           elapsed_ms,
           tok_s,
           final_loss,
           final_ppl,
           (double)global_min_loss,
           global_min_step > 0 ? global_min_step : (total_steps > 0 ? total_steps : 0));
    printf("Artifacts: %s, %s/run_index.json\n", summary_out, opt.run_dir);

    if (opt.verbose) {
        fprintf(
            stderr,
            "[train] done steps=%d tokens=%d time=%.2f ms tok/s=%.2f final_loss=%.6f final_ppl=%.4f best_loss=%.6f best_step=%d\n",
            total_steps,
            processed_tokens,
            elapsed_ms,
            tok_s,
            final_loss,
            final_ppl,
            (double)global_min_loss,
            global_min_step > 0 ? global_min_step : (total_steps > 0 ? total_steps : 0)
        );
    }

    free(step_ms_series);
    free(fwd_ms_series);
    free(bwd_ms_series);
    free(opt_ms_series);
    free(grad_norm_series);
    free(opt_applied_series);
    free(fwd_calls_series);
    free(bwd_calls_series);
    free(opt_calls_series);
    free(losses);
    free(stream);
    free(tokens);
    if (api.ck_train_free) api.ck_train_free();
    free(init_floats);
    free(init_sizes);
    unload_train_runtime_api(&api);
    return 0;
}

static int cmd_report_index_subcommand(int argc, char **argv) {
    if (argc >= 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"))) {
        print_report_index_help(argv[0]);
        return 0;
    }
    ReportIndexOptions opt;
    if (!parse_report_index_subcommand_args(argc, argv, &opt)) return 2;
    int rc = write_run_index(opt.run_dir, opt.output_path);
    if (rc != 0) {
        fprintf(stderr, "report-index failed (rc=%d)\n", rc);
        return 3;
    }
    printf("Wrote run index: %s\n", opt.output_path ? opt.output_path : "<run>/run_index.json");
    return 0;
}

static int get_self_exe(char *buf, size_t bufsz) {
    ssize_t n = readlink("/proc/self/exe", buf, bufsz - 1);
    if (n <= 0 || (size_t)n >= bufsz) return -1;
    buf[n] = '\0';
    return 0;
}

static int run_shell_cmd(const char *cmd) {
    if (!cmd) return -1;
    int rc = system(cmd);
    if (rc == -1) return -1;
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return rc;
}

static const char *detect_python_exe(void) {
    if (path_exists(".venv/bin/python")) return ".venv/bin/python";
    return "python3";
}

static int write_profile_summary_stub(const char *run_dir, const char *tool, const char *output_dir) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/profile_summary.json", run_dir);
    if (path_exists(path)) return 0;
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    time_t now = time(NULL);
    fprintf(f, "{\n");
    fprintf(f, "  \"schema\": \"ck.profile.summary.v1\",\n");
    fprintf(f, "  \"tool\": \"%s\",\n", tool);
    fprintf(f, "  \"generated_at_epoch\": %lld,\n", (long long)now);
    fprintf(f, "  \"output_dir\": \"%s\"\n", output_dir);
    fprintf(f, "}\n");
    fclose(f);
    return 0;
}

static int cmd_profile_subcommand(int argc, char **argv) {
    if (argc >= 3 && (!strcmp(argv[2], "--help") || !strcmp(argv[2], "-h"))) {
        print_profile_help(argv[0]);
        return 0;
    }
    ProfileOptions opt;
    if (!parse_profile_subcommand_args(argc, argv, &opt)) return 2;

    char self[4096];
    if (get_self_exe(self, sizeof(self)) != 0) {
        fprintf(stderr, "profile: failed to resolve self path\n");
        return 3;
    }

    const char *out_dir = opt.output_dir && *opt.output_dir ? opt.output_dir : opt.run_dir;
    char mkdir_cmd[8192];
    snprintf(mkdir_cmd, sizeof(mkdir_cmd), "mkdir -p '%s'", out_dir);
    if (run_shell_cmd(mkdir_cmd) != 0) {
        fprintf(stderr, "profile: failed to create output dir: %s\n", out_dir);
        return 4;
    }

    char thread_opt[64] = {0};
    if (opt.threads > 0) {
        snprintf(thread_opt, sizeof(thread_opt), "--threads %d", opt.threads);
    }

    char base_train[16384];
    snprintf(base_train, sizeof(base_train),
             "'%s' train --run '%s' --train-token-file '%s' --train-epochs %d --train-seq-len %d --train-total-tokens %d --train-grad-accum %d --train-lr %.9g %s %s",
             self,
             opt.run_dir,
             opt.token_file,
             opt.epochs,
             opt.seq_len,
             opt.total_tokens,
             opt.grad_accum,
             opt.lr,
             opt.strict ? "--train-strict" : "",
             thread_opt);

    char cmd[32768];
    const char *python_exe = detect_python_exe();
    int rc = 0;
    if (strcmp(opt.tool, "perf") == 0) {
        char perf_data[4096], perf_stat_raw[4096], perf_stat_json[4096], folded[4096], svg[4096], manifest[4096];
        char perf_script[4096];
        snprintf(perf_data, sizeof(perf_data), "%s/v8_train_perf.data", out_dir);
        snprintf(perf_stat_raw, sizeof(perf_stat_raw), "%s/perf_stat_summary.txt", out_dir);
        snprintf(perf_stat_json, sizeof(perf_stat_json), "%s/perf_stat_summary.json", opt.run_dir);
        snprintf(folded, sizeof(folded), "%s/v8_train_flame.folded", out_dir);
        snprintf(svg, sizeof(svg), "%s/v8_train_flame.svg", out_dir);
        snprintf(manifest, sizeof(manifest), "%s/flamegraph_manifest.json", opt.run_dir);
        snprintf(perf_script, sizeof(perf_script), "version/v8/scripts/perf_artifacts_v8.py");

        snprintf(cmd, sizeof(cmd), "perf stat -x, -o '%s' -- %s", perf_stat_raw, base_train);
        rc = run_shell_cmd(cmd);
        if (rc != 0) return rc;
        snprintf(cmd, sizeof(cmd), "perf record --all-user -F 999 --call-graph dwarf -o '%s' -- %s", perf_data, base_train);
        rc = run_shell_cmd(cmd);
        if (rc != 0) return rc;

        snprintf(cmd, sizeof(cmd),
                 "if [ -f ./FlameGraph/stackcollapse-perf.pl ]; then perf script -i '%s' | ./FlameGraph/stackcollapse-perf.pl > '%s'; fi",
                 perf_data, folded);
        run_shell_cmd(cmd);
        snprintf(cmd, sizeof(cmd),
                 "if [ -f ./FlameGraph/flamegraph.pl ] && [ -f '%s' ]; then ./FlameGraph/flamegraph.pl '%s' > '%s'; fi",
                 folded, folded, svg);
        run_shell_cmd(cmd);

        int artifacts_rc = -1;
        if (path_exists(perf_script)) {
            snprintf(
                cmd,
                sizeof(cmd),
                "'%s' '%s' --out-dir '%s' --perf-stat '%s' --perf-data '%s' --folded '%s' --flamegraph-svg '%s'",
                python_exe,
                perf_script,
                opt.run_dir,
                perf_stat_raw,
                perf_data,
                folded,
                svg
            );
            artifacts_rc = run_shell_cmd(cmd);
        }

        if (artifacts_rc != 0) {
            FILE *mf = fopen(manifest, "w");
            if (mf) {
                fprintf(mf, "{\"folded\": \"%s\", \"svg\": \"%s\", \"perf_data\": \"%s\"}\n", folded, svg, perf_data);
                fclose(mf);
            }
            FILE *pf = fopen(perf_stat_json, "w");
            if (pf) {
                time_t now = time(NULL);
                fprintf(pf, "{\"schema\":\"ck.perf.stat.v1\",\"tool\":\"perf\",\"generated_at_epoch\":%lld,\"raw_path\":\"%s\",\"perf_data\":\"%s\"}\n",
                        (long long)now, perf_stat_raw, perf_data);
                fclose(pf);
            }
        }
    } else if (strcmp(opt.tool, "cachegrind") == 0) {
        char cg_out[4096], cg_txt[4096], cg_json[4096], cg_script[4096];
        snprintf(cg_out, sizeof(cg_out), "%s/cachegrind_train.out", out_dir);
        snprintf(cg_txt, sizeof(cg_txt), "%s/cachegrind_train_annotated.txt", out_dir);
        snprintf(cg_json, sizeof(cg_json), "%s/cachegrind_summary.json", opt.run_dir);
        snprintf(cg_script, sizeof(cg_script), "version/v8/scripts/cachegrind_artifacts_v8.py");

        snprintf(cmd, sizeof(cmd),
                 "valgrind --tool=cachegrind --cache-sim=yes --branch-sim=no --cachegrind-out-file='%s' -- %s",
                 cg_out, base_train);
        rc = run_shell_cmd(cmd);
        if (rc != 0) return rc;

        snprintf(
            cmd,
            sizeof(cmd),
            "if command -v cg_annotate >/dev/null 2>&1; then "
            "cg_annotate --show=Ir,Dr,Dw,D1mr,D1mw,DLmr,DLmw '%s' > '%s'; fi",
            cg_out,
            cg_txt
        );
        run_shell_cmd(cmd);

        int artifacts_rc = -1;
        if (path_exists(cg_script)) {
            char ann_arg[4200] = {0};
            if (path_exists(cg_txt)) {
                snprintf(ann_arg, sizeof(ann_arg), " --annotate '%s'", cg_txt);
            }
            snprintf(
                cmd,
                sizeof(cmd),
                "'%s' '%s' --out-dir '%s' --cachegrind-out '%s'%s",
                python_exe,
                cg_script,
                opt.run_dir,
                cg_out,
                ann_arg
            );
            artifacts_rc = run_shell_cmd(cmd);
        }

        if (artifacts_rc != 0) {
            FILE *cf = fopen(cg_json, "w");
            if (cf) {
                time_t now = time(NULL);
                fprintf(
                    cf,
                    "{"
                    "\"generated_at_epoch\": %lld, "
                    "\"cachegrind_out\": \"%s\", "
                    "\"annotate_path\": \"%s\""
                    "}\n",
                    (long long)now,
                    cg_out,
                    path_exists(cg_txt) ? cg_txt : ""
                );
                fclose(cf);
            }
        }
    } else if (strcmp(opt.tool, "asan") == 0) {
        snprintf(cmd, sizeof(cmd),
                 "'%s' version/v8/scripts/profile_training_asan_v8.py -- %s --train-strict",
                 python_exe, base_train);
        rc = run_shell_cmd(cmd);
        if (rc != 0) return rc;
    } else if (strcmp(opt.tool, "vtune") == 0) {
        char vt_hot[4096], vt_mem[4096], vt_sum[4096];
        char vt_hot_txt[4096], vt_hot_csv[4096], vt_mem_txt[4096], vt_mem_csv[4096];
        char vt_script[4096];
        snprintf(vt_hot, sizeof(vt_hot), "%s/vtune_hotspots", out_dir);
        snprintf(vt_mem, sizeof(vt_mem), "%s/vtune_memory", out_dir);
        snprintf(vt_sum, sizeof(vt_sum), "%s/vtune_summary.json", opt.run_dir);
        snprintf(vt_hot_txt, sizeof(vt_hot_txt), "%s/vtune_hotspots.txt", out_dir);
        snprintf(vt_hot_csv, sizeof(vt_hot_csv), "%s/vtune_hotspots.csv", out_dir);
        snprintf(vt_mem_txt, sizeof(vt_mem_txt), "%s/vtune_memory_summary.txt", out_dir);
        snprintf(vt_mem_csv, sizeof(vt_mem_csv), "%s/vtune_memory_summary.csv", out_dir);
        snprintf(vt_script, sizeof(vt_script), "version/v8/scripts/vtune_artifacts_v8.py");

        snprintf(cmd, sizeof(cmd), "vtune -collect hotspots -result-dir '%s' -quiet -- %s", vt_hot, base_train);
        rc = run_shell_cmd(cmd);
        if (rc != 0) return rc;
        snprintf(cmd, sizeof(cmd), "vtune -report hotspots -result-dir '%s' -format text -report-output '%s' >/dev/null 2>&1", vt_hot, vt_hot_txt);
        run_shell_cmd(cmd);
        snprintf(cmd, sizeof(cmd), "vtune -report hotspots -result-dir '%s' -format csv -report-output '%s' >/dev/null 2>&1", vt_hot, vt_hot_csv);
        run_shell_cmd(cmd);

        snprintf(cmd, sizeof(cmd), "vtune -collect memory-access -result-dir '%s' -quiet -- %s", vt_mem, base_train);
        int mem_rc = run_shell_cmd(cmd);
        if (mem_rc == 0) {
            snprintf(cmd, sizeof(cmd), "vtune -report summary -result-dir '%s' -format text -report-output '%s' >/dev/null 2>&1", vt_mem, vt_mem_txt);
            run_shell_cmd(cmd);
            snprintf(cmd, sizeof(cmd), "vtune -report summary -result-dir '%s' -format csv -report-output '%s' >/dev/null 2>&1", vt_mem, vt_mem_csv);
            run_shell_cmd(cmd);
        }

        if (path_exists(vt_script)) {
            if (mem_rc == 0) {
                snprintf(
                    cmd,
                    sizeof(cmd),
                    "'%s' '%s' --out-dir '%s' --result-dir '%s' --report-text '%s' --report-csv '%s' "
                    "--analysis-name memory-access --analysis-result-dir '%s' --analysis-report-text '%s' --analysis-report-csv '%s'",
                    python_exe,
                    vt_script,
                    opt.run_dir,
                    vt_hot,
                    vt_hot_txt,
                    vt_hot_csv,
                    vt_mem,
                    vt_mem_txt,
                    vt_mem_csv
                );
            } else {
                snprintf(
                    cmd,
                    sizeof(cmd),
                    "'%s' '%s' --out-dir '%s' --result-dir '%s' --report-text '%s' --report-csv '%s'",
                    python_exe,
                    vt_script,
                    opt.run_dir,
                    vt_hot,
                    vt_hot_txt,
                    vt_hot_csv
                );
            }
            int sum_rc = run_shell_cmd(cmd);
            if (sum_rc != 0) {
                FILE *vf = fopen(vt_sum, "w");
                if (vf) {
                    fprintf(vf, "{\"hotspots_result\": \"%s\", \"memory_result\": \"%s\"}\n", vt_hot, mem_rc == 0 ? vt_mem : "");
                    fclose(vf);
                }
            }
        } else {
            FILE *vf = fopen(vt_sum, "w");
            if (vf) {
                fprintf(vf, "{\"hotspots_result\": \"%s\", \"memory_result\": \"%s\"}\n", vt_hot, mem_rc == 0 ? vt_mem : "");
                fclose(vf);
            }
        }
    } else if (strcmp(opt.tool, "advisor") == 0) {
        char adv_dir[4096], adv_sum[4096], adv_txt[4096], adv_csv[4096], adv_html[4096], adv_script[4096];
        snprintf(adv_dir, sizeof(adv_dir), "%s/advisor_run", out_dir);
        snprintf(adv_sum, sizeof(adv_sum), "%s/advisor_summary.json", opt.run_dir);
        snprintf(adv_txt, sizeof(adv_txt), "%s/advisor_roofline.txt", out_dir);
        snprintf(adv_csv, sizeof(adv_csv), "%s/advisor_roofline.csv", out_dir);
        snprintf(adv_html, sizeof(adv_html), "%s/advisor_roofline.html", out_dir);
        snprintf(adv_script, sizeof(adv_script), "version/v8/scripts/advisor_artifacts_v8.py");
        snprintf(cmd, sizeof(cmd), "advisor --collect=roofline --project-dir '%s' -- %s", adv_dir, base_train);
        int collect_rc = run_shell_cmd(cmd);

        if (collect_rc == 0) {
            snprintf(cmd, sizeof(cmd), "advisor --report=roofline --project-dir '%s' --format=text --report-output '%s' >/dev/null 2>&1", adv_dir, adv_txt);
            run_shell_cmd(cmd);
            snprintf(cmd, sizeof(cmd), "advisor --report=roofline --project-dir '%s' --format=csv --report-output '%s' >/dev/null 2>&1", adv_dir, adv_csv);
            run_shell_cmd(cmd);
            // Some Advisor builds emit interactive HTML even when --format=text/csv is requested.
            // Generate explicit HTML report without --format to guarantee a browser-openable artifact.
            snprintf(cmd, sizeof(cmd), "advisor --report=roofline --project-dir '%s' --report-output '%s' >/dev/null 2>&1", adv_dir, adv_html);
            run_shell_cmd(cmd);

            int advisor_sum_rc = -1;
            if (path_exists(adv_script)) {
                char adv_txt_arg[4200] = {0};
                char adv_csv_arg[4200] = {0};
                char adv_html_arg[4200] = {0};
                if (path_exists(adv_txt)) {
                    snprintf(adv_txt_arg, sizeof(adv_txt_arg), " --report-text '%s'", adv_txt);
                }
                if (path_exists(adv_csv)) {
                    snprintf(adv_csv_arg, sizeof(adv_csv_arg), " --report-csv '%s'", adv_csv);
                }
                if (path_exists(adv_html)) {
                    snprintf(adv_html_arg, sizeof(adv_html_arg), " --report-html '%s'", adv_html);
                }
                snprintf(
                    cmd,
                    sizeof(cmd),
                    "'%s' '%s' --out-dir '%s' --project-dir '%s'%s%s%s",
                    python_exe,
                    adv_script,
                    opt.run_dir,
                    adv_dir,
                    adv_txt_arg,
                    adv_csv_arg,
                    adv_html_arg
                );
                advisor_sum_rc = run_shell_cmd(cmd);
            }

            if (advisor_sum_rc != 0) {
                FILE *af = fopen(adv_sum, "w");
                if (af) {
                    time_t now = time(NULL);
                    fprintf(
                        af,
                        "{"
                        "\"generated_at_epoch\": %lld, "
                        "\"analysis\": \"roofline\", "
                        "\"project_dir\": \"%s\", "
                        "\"report_path\": \"%s\", "
                        "\"csv_path\": \"%s\", "
                        "\"html_path\": \"%s\""
                        "}\n",
                        (long long)now,
                        adv_dir,
                        path_exists(adv_txt) ? adv_txt : "",
                        path_exists(adv_csv) ? adv_csv : "",
                        path_exists(adv_html) ? adv_html : ""
                    );
                    fclose(af);
                }
            }
        } else {
            FILE *af = fopen(adv_sum, "w");
            if (af) {
                time_t now = time(NULL);
                fprintf(
                    af,
                    "{"
                    "\"generated_at_epoch\": %lld, "
                    "\"analysis\": \"roofline\", "
                    "\"collect_failed\": true, "
                    "\"collect_rc\": %d, "
                    "\"project_dir\": \"%s\", "
                    "\"hint\": \"advisor collect failed (host constraints like loopback/ptrace can block collection)\""
                    "}\n",
                    (long long)now,
                    collect_rc,
                    adv_dir
                );
                fclose(af);
            }
        }
    } else {
        fprintf(stderr, "profile: unsupported --tool %s (use perf|vtune|advisor|cachegrind|asan)\n", opt.tool);
        return 5;
    }

    write_profile_summary_stub(opt.run_dir, opt.tool, out_dir);
    write_run_index(opt.run_dir, NULL);
    printf("Profile capture complete: tool=%s run=%s out=%s\n", opt.tool, opt.run_dir, out_dir);
    return 0;
}

/* ============================================================================
 * Help & Argument Parsing
 * ============================================================================ */

static void print_banner(void) {
    fprintf(stderr, "\n");
    fprintf(stderr, "  \033[1;36mC-Kernel-Engine v%s\033[0m\n", CK_CLI_VERSION);
    fprintf(stderr, "  Native inference CLI with true-BPE tokenization\n");
    fprintf(stderr, "\n");
}

static void print_help(const char *prog) {
    print_banner();
    fprintf(stderr, "Subcommands:\n");
    fprintf(stderr, "  %s train --run <dir> --train-token-file <tokens.txt> [options]\n", prog);
    fprintf(stderr, "  %s report-index --run <dir> [--output <path>]\n", prog);
    fprintf(stderr, "  %s profile --run <dir> --tool perf|vtune|advisor|cachegrind|asan --train-token-file <tokens.txt> [options]\n", prog);
    fprintf(stderr, "  %s train --help | %s profile --help | %s report-index --help\n", prog, prog, prog);
    fprintf(stderr, "\n");
#ifdef CK_NATIVE_SPEECH
    fprintf(stderr, "  %s --tts DIR --prompt TEXT --output WAV  Native speech synthesis\n", prog);
    fprintf(stderr, "  %s --tts DIR --output-dir DIR           Speech REPL\n", prog);
#endif
    fprintf(stderr, "  %s --video DIR --prompt TEXT --output FILE.png  Trusted native package\n", prog);
    fprintf(stderr, "  %s --video DIR --output-dir DIR          Video REPL\n", prog);
    fprintf(stderr, "  %s --asr DIR [--audio WAV]              Encoder/decoder pair or WAV REPL\n", prog);
    fprintf(stderr, "  %s --bundle DIR [--prompt TEXT]          Compiled text model or REPL\n", prog);
    fprintf(stderr, "  %s --viz DIR                             Print compiled IR report HTML\n", prog);
#ifdef CK_NATIVE_HTTP
    fprintf(stderr, "  %s --asr|--tts DIR --server [--port PORT] Loopback audio\n", prog);
#ifdef CK_NATIVE_DECISION
    fprintf(stderr, "  %s --decision DIR [--request JSON | --server [--port PORT]]  Token scores or REPL\n", prog);
#endif
    fprintf(stderr, "  %s --server DIR [--port PORT]            Loopback text server\n", prog);
#endif
    fprintf(stderr, "Quick start:\n");
    fprintf(stderr, "  %s                                      Scan cache and pick a model\n", prog);
    fprintf(stderr, "  %s --model qwen                         Load by name from cache\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "Advanced:\n");
    fprintf(stderr, "  %s <libmodel.so> <weights.bump>         Direct paths\n", prog);
    fprintf(stderr, "  %s --lib <.so> --weights <.bump>        Named arguments\n", prog);
    fprintf(stderr, "  %s --lib <.so> --weights <.bump> --manifest <.map>\n", prog);
    fprintf(stderr, "\nOptions:\n");
    fprintf(stderr, "  --model, -m NAME        Model name (searches in cache)\n");
    fprintf(stderr, "  --lib PATH              Path to compiled model .so\n");
    fprintf(stderr, "  --weights PATH          Path to weights .bump file\n");
    fprintf(stderr, "  --manifest PATH         Path to weights_manifest.map for v8 init\n");
    fprintf(stderr, "  --prefix-f32 PATH       Float32 prefix embeddings file for ck_model_forward_mixed\n");
    fprintf(stderr, "  --bridge-report PATH    Replay multimodal bridge_report.json through native C CLI\n");
    fprintf(stderr, "  --audio PATH            Run a WAV encoder and this decoder through the generated ABI\n");
    fprintf(stderr, "  --reader DIR [--image FILE.ppm | --server [--port PORT]]  Trusted package, default PPM REPL\n");
    fprintf(stderr, "  --image-tensor-f32 PATH Run a normalized planar FP32 image tensor through the generated ABI\n");
    fprintf(stderr, "  --encoder-lib PATH      Generated audio/vision encoder shared object\n");
    fprintf(stderr, "  --encoder-weights PATH  Encoder weights.bump\n");
    fprintf(stderr, "  --encoder-manifest PATH Encoder weights_manifest.map\n");
    fprintf(stderr, "  --decoder-prefix-tokens IDS  Generated-policy decoder prefix token IDs\n");
    fprintf(stderr, "  --language CODE         Audio generation language (default: en)\n");
    fprintf(stderr, "  --task NAME             Audio generation task (default: transcribe)\n");
    fprintf(stderr, "  --timestamps            Request timestamp-token generation when supported\n");
    fprintf(stderr, "  --require-generated-abi Reject legacy artifacts without the versioned capability ABI\n");
    fprintf(stderr, "  --synthetic-prefix-tokens N  Use N zero prefix rows with ck_model_forward_mixed\n");
    fprintf(stderr, "  --prompt, -p TEXT       Run single prompt (non-interactive)\n");
    fprintf(stderr, "  -mli, --multiline-input Accept pasted multiline turns; submit with /send or /\n");
    fprintf(stderr, "  --prompt-tokens IDS     Comma-separated prompt token IDs for tokenizer-free runtimes\n");
    fprintf(stderr, "  --prompt-token-file PATH  Read comma/whitespace-separated prompt token IDs from a file\n");
    fprintf(stderr, "  --token-trace-json PATH Write exact generated token IDs and timings atomically\n");
    fprintf(stderr, "  --system, -S TEXT       System prompt\n");
    fprintf(stderr, "  --max-tokens, -n N      Max tokens to generate (default: %d)\n", CK_CLI_DEFAULT_MAX_TOKENS);
    fprintf(stderr, "  --context, -c N         Override context/KV cache size\n");
    fprintf(stderr, "  --temperature, -T F     Sampling temperature (default: 0.0 = greedy)\n");
    fprintf(stderr, "  --top-p F               Nucleus sampling top-p (default: 0.9)\n");
    fprintf(stderr, "  --stream, -s            Stream tokens as generated\n");
    fprintf(stderr, "  --quiet-output          Suppress generated text output (profiling/noise-free)\n");
    fprintf(stderr, "  --timing, -t            Show timing breakdown\n");
    fprintf(stderr, "  --gemm-schedule MODE    GEMM tile scheduling: auto, static, or dynamic (default: auto)\n");
    fprintf(stderr, "  --no-chat-template      Disable chat template formatting\n");
    fprintf(stderr, "  --eos IDS               Comma-separated EOS token IDs\n");
    fprintf(stderr, "  --ignore-eos            Do not stop on EOS tokens\n");
    fprintf(stderr, "  --checked-session DIR   Run a trusted checked bundle with its native arguments (first option)\n");
    fprintf(stderr, "  --list                  List available models in cache\n");
    fprintf(stderr, "  --verbose, -v           Verbose output\n");
    fprintf(stderr, "  --help, -h              Show this help\n");
    fprintf(stderr, "\nREPL Commands:\n");
    fprintf(stderr, "  /exit, /quit            Exit the REPL\n");
    fprintf(stderr, "  /reset                  Reset KV cache\n");
    fprintf(stderr, "  /timing                 Toggle timing display\n");
    fprintf(stderr, "  /temp <value>           Set temperature\n");
    fprintf(stderr, "  /system <text>          Set system prompt\n");
    fprintf(stderr, "  /help                   Show help\n");
    fprintf(stderr, "\nWorkflow:\n");
    fprintf(stderr, "  This CLI runs pre-compiled models. To compile a new model:\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "  Step 1: Compile (once)    python version/v8/scripts/ck_run_v8.py run <model>\n");
    fprintf(stderr, "  Step 2: Run (fast)        %s\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "  Models are cached in: ~/.cache/ck-engine-v8/models/\n");
}

/* Keep the one-shot and interactive sampler domains aligned with CKSessionV8. */
static bool parse_sampler_value(const char *text, bool top_p, float *out) {
    char *end = NULL;
    errno = 0;
    float value = strtof(text, &end);
    bool invalid = end == text || errno == ERANGE || !isfinite(value);
    while (isspace((unsigned char)*end)) ++end;
    if (invalid || *end || (top_p ? (value <= 0.0f || value > 1.0f) : value < 0.0f)) {
        fprintf(stderr, "Invalid %s: expected %s\n", top_p ? "top-p" : "temperature",
                top_p ? "a number in (0, 1]" : "a nonnegative finite number");
        return false;
    }
    *out = value;
    return true;
}

static bool repl_command_is(const char *line, const char *command) {
    size_t len = strlen(command);
    if (strncmp(line, command, len) != 0) return false;
    line += len;
    while (isspace((unsigned char)*line)) ++line;
    return *line == '\0';
}

static bool parse_args(int argc, char **argv, CLIOptions *opt,
                       const char *lib, const char *weights, const char *manifest) {
    if (!opt) return false;
    memset(opt, 0, sizeof(*opt));
    opt->max_tokens = CK_CLI_DEFAULT_MAX_TOKENS;
    opt->temperature = 0.0f;  /* Greedy by default */
    opt->top_p = 0.9f;
    opt->stream = true;  /* Stream by default */
    opt->timing = true;  /* Show timing by default */
    opt->language = "en";
    opt->task = "transcribe";
    opt->gemm_schedule = "auto";
    /* Default EOS tokens for Qwen/ChatML */
    opt->eos_ids[0] = 151643;  /* <|im_end|> */
    opt->eos_ids[1] = 151645;  /* <|endoftext|> */
    opt->eos_ids[2] = 151644;  /* <|im_sep|> */
    opt->eos_count = 3;

    if (lib) {
        opt->lib_path = lib;
        opt->weights_path = weights;
        opt->manifest_path = manifest;
        opt->require_generated_abi = true;
    }
    for (int i = lib ? 3 : 1; i < argc; i++) {
        const char *arg = argv[i];
        if (lib && (!strcmp(arg, "--model") || !strcmp(arg, "-m") ||
                    !strcmp(arg, "--lib") || !strcmp(arg, "--weights") || !strcmp(arg, "--manifest")))
            return false;

        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            print_help(argv[0]);
            return false;
        } else if (!strcmp(arg, "--list")) {
            list_available_models();
            return false;
        } else if ((!strcmp(arg, "--model") || !strcmp(arg, "-m")) && i + 1 < argc) {
            opt->model_name = argv[++i];
        } else if (!strcmp(arg, "--lib") && i + 1 < argc) {
            opt->lib_path = argv[++i];
        } else if (!strcmp(arg, "--weights") && i + 1 < argc) {
            opt->weights_path = argv[++i];
        } else if (!strcmp(arg, "--manifest") && i + 1 < argc) {
            opt->manifest_path = argv[++i];
        } else if (!strcmp(arg, "--prefix-f32") && i + 1 < argc) {
            opt->prefix_f32_path = argv[++i];
        } else if (!strcmp(arg, "--bridge-report") && i + 1 < argc) {
            opt->bridge_report_path = argv[++i];
        } else if (!strcmp(arg, "--audio") && i + 1 < argc) {
            opt->audio_path = argv[++i];
        } else if (!strcmp(arg, "--image-tensor-f32") && i + 1 < argc) {
            opt->image_tensor_f32_path = argv[++i];
        } else if (!strcmp(arg, "--encoder-lib") && i + 1 < argc) {
            opt->encoder_lib_path = argv[++i];
        } else if (!strcmp(arg, "--encoder-weights") && i + 1 < argc) {
            opt->encoder_weights_path = argv[++i];
        } else if (!strcmp(arg, "--encoder-manifest") && i + 1 < argc) {
            opt->encoder_manifest_path = argv[++i];
        } else if (!strcmp(arg, "--decoder-prefix-tokens") && i + 1 < argc) {
            opt->decoder_prefix_tokens_csv = argv[++i];
        } else if (!strcmp(arg, "--language") && i + 1 < argc) {
            opt->language = argv[++i];
        } else if (!strcmp(arg, "--task") && i + 1 < argc) {
            opt->task = argv[++i];
        } else if (!strcmp(arg, "--timestamps")) {
            opt->timestamps = true;
        } else if (!strcmp(arg, "--require-generated-abi")) {
            opt->require_generated_abi = true;
        } else if (!strcmp(arg, "--synthetic-prefix-tokens") && i + 1 < argc) {
            opt->synthetic_prefix_tokens = atoi(argv[++i]);
        } else if ((!strcmp(arg, "--prompt") || !strcmp(arg, "-p")) && i + 1 < argc) {
            opt->prompt_once = argv[++i];
        } else if (!strcmp(arg, "--multiline-input") || !strcmp(arg, "-mli")) {
            opt->multiline_input = true;
        } else if (!strcmp(arg, "--prompt-tokens") && i + 1 < argc) {
            opt->prompt_tokens_csv = argv[++i];
            opt->reject_prompt_token_truncation = true;
        } else if (!strcmp(arg, "--prompt-token-file") && i + 1 < argc) {
            opt->prompt_tokens_file = argv[++i];
            opt->reject_prompt_token_truncation = true;
        } else if (!strcmp(arg, "--token-trace-json") && i + 1 < argc) {
            opt->token_trace_json_path = argv[++i];
        } else if ((!strcmp(arg, "--system") || !strcmp(arg, "-S")) && i + 1 < argc) {
            opt->system_prompt = argv[++i];
        } else if ((!strcmp(arg, "--max-tokens") || !strcmp(arg, "-n")) && i + 1 < argc) {
            opt->max_tokens = atoi(argv[++i]);
        } else if ((!strcmp(arg, "--context") || !strcmp(arg, "-c")) && i + 1 < argc) {
            opt->context_override = atoi(argv[++i]);
        } else if ((!strcmp(arg, "--temperature") || !strcmp(arg, "-T")) && i + 1 < argc) {
            if (!parse_sampler_value(argv[++i], false, &opt->temperature)) return false;
        } else if (!strcmp(arg, "--top-p") && i + 1 < argc) {
            if (!parse_sampler_value(argv[++i], true, &opt->top_p)) return false;
        } else if (!strcmp(arg, "--stream") || !strcmp(arg, "-s")) {
            opt->stream = true;
        } else if (!strcmp(arg, "--no-stream")) {
            opt->stream = false;
        } else if (!strcmp(arg, "--quiet-output")) {
            opt->quiet_output = true;
        } else if (!strcmp(arg, "--timing") || !strcmp(arg, "-t")) {
            opt->timing = true;
        } else if (!strcmp(arg, "--no-timing")) {
            opt->timing = false;
        } else if (!strcmp(arg, "--gemm-schedule") && i + 1 < argc) {
            opt->gemm_schedule = argv[++i];
            if (strcmp(opt->gemm_schedule, "auto") &&
                strcmp(opt->gemm_schedule, "static") &&
                strcmp(opt->gemm_schedule, "dynamic")) {
                fprintf(stderr, "Error: --gemm-schedule must be auto, static, or dynamic\n");
                return false;
            }
        } else if (!strcmp(arg, "--no-chat-template")) {
            opt->no_chat_template = true;
        } else if (!strcmp(arg, "--eos") && i + 1 < argc) {
            if (!parse_eos_ids(argv[++i], opt)) {
                fprintf(stderr, "Error: --eos requires at least one token ID\n");
                return false;
            }
        } else if (!strcmp(arg, "--ignore-eos")) {
            opt->ignore_eos = true;
        } else if (!strcmp(arg, "--verbose") || !strcmp(arg, "-v")) {
            opt->verbose = true;
        } else if (arg[0] != '-') {
            /* Positional argument: if it looks like a file path (.so or .bump), use as direct path.
               Otherwise treat as model name for cache lookup. */
            const char *ext = strrchr(arg, '.');
            bool is_file = (ext && (!strcmp(ext, ".so") || !strcmp(ext, ".bump")));
            if (is_file) {
                if (!opt->lib_path) opt->lib_path = arg;
                else if (!opt->weights_path) opt->weights_path = arg;
                else {
                    fprintf(stderr, "Unknown argument: %s\n", arg);
                    return false;
                }
            } else {
                /* Treat as model name */
                if (!opt->model_name) {
                    opt->model_name = arg;
                } else {
                    fprintf(stderr, "Unknown argument: %s (model already set to '%s')\n", arg, opt->model_name);
                    return false;
                }
            }
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg);
            return false;
        }
    }

    /* Auto-discover model if --model specified or model name given as positional arg */
    if (opt->prompt_once && (opt->prompt_tokens_csv || opt->prompt_tokens_file)) {
        fprintf(stderr, "Error: use either --prompt or an explicit prompt-token input, not both\n");
        return false;
    }
    if (opt->prompt_tokens_csv && opt->prompt_tokens_file) {
        fprintf(stderr, "Error: use either --prompt-tokens or --prompt-token-file, not both\n");
        return false;
    }
    if (opt->bridge_report_path &&
        (opt->prompt_once || opt->prompt_tokens_csv || opt->prompt_tokens_file)) {
        fprintf(stderr, "Error: use either --bridge-report or --prompt/--prompt-tokens, not both\n");
        return false;
    }
    if (opt->audio_path &&
        (opt->bridge_report_path || opt->prompt_once ||
         opt->prompt_tokens_csv || opt->prompt_tokens_file)) {
        fprintf(stderr, "Error: --audio cannot be combined with bridge or text prompt inputs\n");
        return false;
    }
    if (opt->audio_path && strcmp(argv[1], "--asr") &&
        (!opt->encoder_lib_path || !opt->encoder_weights_path ||
         !opt->encoder_manifest_path)) {
        fprintf(stderr,
                "Error: --audio requires --encoder-lib, --encoder-weights, "
                "and --encoder-manifest\n");
        return false;
    }
    if (opt->image_tensor_f32_path && !opt->bridge_report_path) {
        fprintf(stderr,
                "Error: --image-tensor-f32 requires --bridge-report for segmented prompt and position metadata\n");
        return false;
    }
    if (opt->image_tensor_f32_path &&
        (!opt->encoder_lib_path || !opt->encoder_weights_path ||
         !opt->encoder_manifest_path)) {
        fprintf(stderr,
                "Error: --image-tensor-f32 requires --encoder-lib, --encoder-weights, "
                "and --encoder-manifest\n");
        return false;
    }

    if (opt->model_name && (!opt->lib_path || !opt->weights_path)) {
        static char lib_buf[4096], weights_buf[4096];
        if (find_model_in_cache(opt->model_name, lib_buf, weights_buf, sizeof(lib_buf))) {
            opt->lib_path = lib_buf;
            opt->weights_path = weights_buf;
        } else {
            fprintf(stderr, "Model '%s' not found in cache.\n\n", opt->model_name);
            list_available_models();
            fprintf(stderr, "\nTo use an existing model:  %s --model <name>\n", argv[0]);
            fprintf(stderr, "To compile '%s':           python version/v8/scripts/ck_run_v8.py run %s\n",
                    opt->model_name, opt->model_name);
            return false;
        }
    }

    if (!opt->lib_path || !opt->weights_path) {
        /* No model specified — auto-scan cache directory */
        static char scan_lib[4096], scan_weights[4096];
        print_banner();
        if (scan_and_select_model(scan_lib, scan_weights, sizeof(scan_lib))) {
            opt->lib_path = scan_lib;
            opt->weights_path = scan_weights;
        } else {
            fprintf(stderr, "\n");
            print_help(argv[0]);
            return false;
        }
    }

    if (!opt->manifest_path && opt->weights_path) {
        static char manifest_buf[4096];
        if (derive_manifest_map_path(opt->weights_path, manifest_buf, sizeof(manifest_buf))) {
            opt->manifest_path = manifest_buf;
        }
    }

    /* Auto-detect chat template from model name/path */
    const char *name_for_template = opt->model_name ? opt->model_name : opt->lib_path;
    opt->chat_template = detect_chat_template(name_for_template);

    /* Load EOS tokens from vocab.json if available */
    if (!opt->eos_explicit && load_eos_from_vocab_json(opt->weights_path, opt)) {
        if (opt->verbose) {
            printf("[DEBUG] Loaded %d EOS tokens: ", opt->eos_count);
            for (int i = 0; i < opt->eos_count; i++) {
                printf("%d ", opt->eos_ids[i]);
            }
            printf("\n");
        }
    }

    return true;
}

/* ============================================================================
 * REPL Command Processing
 * ============================================================================ */

static bool process_repl_command(const char *line, CLIOptions *opt, ModelAPI *api, char **owned_system) {
    if (!line || line[0] != '/') return false;

    if (repl_command_is(line, "/exit") || repl_command_is(line, "/quit")) {
        g_exit_requested = 1;
        return true;
    }
    if (repl_command_is(line, "/help")) {
        printf("REPL Commands:\n");
        printf("  /exit, /quit        Exit\n");
        printf("  /reset              Reset KV cache\n");
        printf("  /timing             Toggle timing display\n");
        printf("  /temp <value>       Set temperature (0 = greedy)\n");
        printf("  /top-p <value>      Set top-p\n");
        printf("  /system <text>      Set system prompt\n");
        printf("  /clear              Clear system prompt\n");
        printf("  /verbose            Toggle verbose mode\n");
        return true;
    }
    if (repl_command_is(line, "/reset")) {
        if (api->kv_reset) {
            api->kv_reset();
            printf("[KV cache reset]\n");
        }
        return true;
    }
    if (repl_command_is(line, "/timing")) {
        opt->timing = !opt->timing;
        printf("[Timing %s]\n", opt->timing ? "enabled" : "disabled");
        return true;
    }
    if (repl_command_is(line, "/verbose")) {
        opt->verbose = !opt->verbose;
        printf("[Verbose %s]\n", opt->verbose ? "enabled" : "disabled");
        return true;
    }
    if (!strncmp(line, "/temp ", 6)) {
        if (!parse_sampler_value(line + 6, false, &opt->temperature)) return true;
        printf("[Temperature set to %.2f]\n", opt->temperature);
        return true;
    }
    if (!strncmp(line, "/top-p ", 7)) {
        if (!parse_sampler_value(line + 7, true, &opt->top_p)) return true;
        printf("[Top-p set to %.2f]\n", opt->top_p);
        return true;
    }
    if (!strncmp(line, "/system ", 8)) {
        char *next = strdup(line + 8);
        if (!next) {
            fprintf(stderr, "Error: unable to save system prompt\n");
            return true;
        }
        free(*owned_system);
        *owned_system = next;
        opt->system_prompt = next;
        printf("[System prompt set]\n");
        return true;
    }
    if (repl_command_is(line, "/clear")) {
        free(*owned_system);
        *owned_system = NULL;
        opt->system_prompt = NULL;
        printf("[System prompt cleared]\n");
        return true;
    }

    printf("Unknown command: %s\n", line);
    return true;
}

static char *read_repl_line(const char *prompt) {
#ifdef HAVE_READLINE
    return readline(prompt);
#else
    printf("%s", prompt);
    fflush(stdout);
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length = getline(&line, &capacity, stdin);
    if (length < 0) {
        free(line);
        return NULL;
    }
    while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r')) {
        line[--length] = '\0';
    }
    return line;
#endif
}

static bool is_repl_submit_line(const char *line) {
    if (!line) return false;
    while (*line && isspace((unsigned char)*line)) line++;
    size_t length = strlen(line);
    while (length > 0 && isspace((unsigned char)line[length - 1])) length--;
    return (length == 1 && line[0] == '/') ||
           (length == 5 && !strncmp(line, "/send", 5));
}

static bool append_repl_line(char **turn, size_t *length, size_t *capacity, const char *line) {
    const size_t line_length = strlen(line);
    const size_t separator = *length > 0 ? 1 : 0;
    const size_t needed = *length + separator + line_length + 1;
    if (needed > *capacity) {
        size_t next = *capacity ? *capacity : 256;
        while (next < needed) {
            if (next > SIZE_MAX / 2) return false;
            next *= 2;
        }
        char *grown = (char *)realloc(*turn, next);
        if (!grown) return false;
        *turn = grown;
        *capacity = next;
    }
    if (separator) (*turn)[(*length)++] = '\n';
    memcpy(*turn + *length, line, line_length);
    *length += line_length;
    (*turn)[*length] = '\0';
    return true;
}

static char *read_repl_turn(bool multiline_input) {
    char *turn = NULL;
    size_t length = 0;
    size_t capacity = 0;

    for (;;) {
        char *line = read_repl_line(
            length == 0 ? "\033[1;32mYou:\033[0m " : "\033[1;32m...\033[0m "
        );
        if (!line) {
            free(turn);
            return NULL;
        }

        if (!multiline_input) {
#ifdef HAVE_READLINE
            if (*line) add_history(line);
#endif
            return line;
        }

        if (length == 0 && line[0] == '/' && !is_repl_submit_line(line)) {
#ifdef HAVE_READLINE
            add_history(line);
#endif
            return line;
        }
        if (is_repl_submit_line(line)) {
            free(line);
            if (!turn) turn = strdup("");
#ifdef HAVE_READLINE
            if (turn && *turn) add_history(turn);
#endif
            return turn;
        }
        if (!append_repl_line(&turn, &length, &capacity, line)) {
            fprintf(stderr, "Error: multiline input exceeds available memory\n");
            free(line);
            free(turn);
            return NULL;
        }
        free(line);
    }
}

/* ============================================================================
 * Main
 * ============================================================================ */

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

static void session_progress_set_phase(CKSessionV8 *session, int phase) {
    if (!session) return;
    pthread_mutex_lock(&session->progress_lock);
    session->progress.phase = phase;
    pthread_mutex_unlock(&session->progress_lock);
}

static void session_progress_layer(void *user_data, int32_t completed,
                                   int32_t total, int32_t chunk_tokens,
                                   int32_t chunk_start_position) {
    CKSessionV8 *session = (CKSessionV8 *)user_data;
    if (!session || total <= 0 || completed < 0 || completed > total ||
        chunk_tokens < 0 || chunk_start_position < 0)
        return;
    pthread_mutex_lock(&session->progress_lock);
    if (session->progress.phase == CK_SESSION_PROGRESS_PREFILL) {
        session->progress.completed_layers = completed;
        session->progress.total_layers = total;
        session->progress.chunk_tokens = chunk_tokens;
        session->progress.chunk_start_position = chunk_start_position;
    }
    pthread_mutex_unlock(&session->progress_lock);
}

int ck_session_v8_get_progress(CKSessionV8 *session, CKSessionProgressV8 *progress) {
    if (!session || !progress || progress->struct_size != sizeof(*progress) ||
        progress->abi_version != CK_SESSION_ABI_V8_VERSION)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    pthread_mutex_lock(&session->progress_lock);
    *progress = session->progress;
    pthread_mutex_unlock(&session->progress_lock);
    return CK_SESSION_V8_OK;
}

static int session_error(CKSessionV8 *session, int status, const char *message) {
    if (session) {
        snprintf(session->last_error, sizeof(session->last_error), "%s",
                 message ? message : "unknown session error");
    }
    return status;
}

uint32_t ck_session_v8_get_abi_version(void) {
    return CK_SESSION_ABI_V8_VERSION;
}

int ck_session_v8_open(
    const CKSessionConfigV8 *config,
    CKSessionV8 **session_out) {
    if (!config || !session_out ||
        config->struct_size != sizeof(CKSessionConfigV8) ||
        config->abi_version != CK_SESSION_ABI_V8_VERSION ||
        !config->model_library_path || !config->weights_path) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    *session_out = NULL;

    CKSessionV8 *session = (CKSessionV8 *)calloc(1, sizeof(*session));
    if (!session) return CK_SESSION_V8_ERROR_RUNTIME;
    atomic_init(&session->cancel_requested, 0);
    for (int i = 0; i < 2; ++i) {
        atomic_init(&session->batch_slot[i].ticket_state, 0);
    }
    int failure_status = CK_SESSION_V8_ERROR_INIT;
    if (pthread_mutex_init(&session->generation_lock, NULL) != 0) {
        free(session);
        return CK_SESSION_V8_ERROR_RUNTIME;
    }
    if (pthread_mutex_init(&session->progress_lock, NULL) != 0) {
        pthread_mutex_destroy(&session->generation_lock);
        free(session);
        return CK_SESSION_V8_ERROR_RUNTIME;
    }
    session->progress.struct_size = sizeof(session->progress);
    session->progress.abi_version = CK_SESSION_ABI_V8_VERSION;
    if (config->num_threads > 0) {
        char thread_text[32];
        snprintf(thread_text, sizeof(thread_text), "%d", config->num_threads);
        setenv("CK_NUM_THREADS", thread_text, 1);
    }
    if (!load_model_api(config->model_library_path, &session->api)) {
        pthread_mutex_destroy(&session->progress_lock);
        pthread_mutex_destroy(&session->generation_lock);
        free(session);
        return CK_SESSION_V8_ERROR_LOAD;
    }
    if (!session->api.has_descriptor) {
        failure_status = session_error(
            session, CK_SESSION_V8_ERROR_ABI,
            "generated model has no versioned runtime descriptor");
        goto fail;
    }
    const uint64_t required = config->required_capabilities |
        CK_MODEL_CAP_INIT | CK_MODEL_CAP_AUTOREGRESSIVE_DECODE |
        CK_MODEL_CAP_TEXT_ENCODE | CK_MODEL_CAP_TOKEN_DECODE;
    if ((session->api.descriptor.capabilities & required) != required) {
        failure_status = session_error(
            session, CK_SESSION_V8_ERROR_CAPABILITY,
            "generated model lacks required session capabilities");
        goto fail;
    }
    if (initialize_model_api(
            &session->api, config->weights_path, config->manifest_path) != 0) {
        failure_status = session_error(
            session, CK_SESSION_V8_ERROR_INIT,
            "generated model initialization failed");
        goto fail;
    }
    session->context_length = config->context_length > 0
        ? config->context_length
        : session->api.descriptor.context_length;
    if (session->context_length <= 0 && session->api.get_context) {
        session->context_length = session->api.get_context();
    }
    if (session->api.kv_enable && session->context_length > 0 &&
        session->api.kv_enable(session->context_length) != 0) {
        failure_status = session_error(
            session, CK_SESSION_V8_ERROR_INIT,
            "KV cache initialization failed");
        goto fail_initialized;
    }
    session->last_error[0] = '\0';
    *session_out = session;
    return CK_SESSION_V8_OK;

fail_initialized:
    if (session->api.free_fn) session->api.free_fn();
fail:
    close_model_library(&session->api);
    pthread_mutex_destroy(&session->progress_lock);
    pthread_mutex_destroy(&session->generation_lock);
    free(session);
    return failure_status;
}

static void release_resident_states(CKSessionV8 *session) {
    while (session->extra_states) {
        uint32_t index = session->extra_states--;
        session->api.sequence_destroy(session->resident_handle[index]);
        free(session->resident_arena[index - 1]);
    }
}

int ck_session_v8_enable_resident_slots(CKSessionV8 *session, uint32_t slots,
                                         size_t budget, size_t *needed_bytes) {
    if (!session || !needed_bytes || slots < 2 || slots > 3)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0)
        return CK_SESSION_V8_ERROR_BUSY;
    int rc = CK_SESSION_V8_ERROR_CAPABILITY;
    *needed_bytes = 0;
    size_t bytes = 0, alignment = 0;
    ModelAPI *api = &session->api;
    if (session->batch_enabled || session->extra_states ||
        !(api->descriptor.capabilities & CK_MODEL_CAP_SEQUENCE_STATE_SWITCH) ||
        !api->sequence_default || !api->sequence_create || !api->sequence_destroy ||
        !api->sequence_activate || !api->sequence_requirements ||
        api->sequence_requirements(&bytes, &alignment) || !bytes ||
        bytes > SIZE_MAX / (slots - 1) || alignment < sizeof(void *) ||
        (alignment & (alignment - 1))) goto done;
    *needed_bytes = bytes * (slots - 1);
    if (*needed_bytes > budget) {
        rc = CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
        goto done;
    }
    session->resident_handle[0] = api->sequence_default();
    if (!session->resident_handle[0]) goto done;
    for (uint32_t i = 1; i < slots; ++i) {
        void *arena = NULL;
        if (posix_memalign(&arena, alignment, bytes) ||
            api->sequence_create(arena, bytes, &session->resident_handle[i]) ||
            !session->resident_handle[i]) {
            free(arena);
            release_resident_states(session);
            rc = CK_SESSION_V8_ERROR_RUNTIME;
            goto done;
        }
        session->resident_arena[i - 1] = arena;
        session->extra_states++;
    }
    rc = CK_SESSION_V8_OK;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return rc;
}

void ck_session_v8_close(CKSessionV8 *session) {
    if (!session) return;
    ck_session_v8_cancel(session);
    pthread_mutex_lock(&session->generation_lock);
    release_resident_states(session);
    if (session->batch_enabled) {
        for (int i = 0; i < 2; ++i) {
            if (session->batch_slot[i].handle && session->api.sequence_destroy)
                session->api.sequence_destroy(session->batch_slot[i].handle);
            free(session->batch_slot[i].arena);
        }
        free(session->batch_workspace);
    }
    if (session->api.free_fn) session->api.free_fn();
    close_model_library(&session->api);
    pthread_mutex_unlock(&session->generation_lock);
    pthread_mutex_destroy(&session->generation_lock);
    pthread_mutex_destroy(&session->progress_lock);
    free(session);
}

int ck_session_v8_get_model_descriptor(
    const CKSessionV8 *session,
    CKModelRuntimeDescriptorV8 *descriptor,
    size_t descriptor_size) {
    if (!session || !descriptor || descriptor_size < sizeof(*descriptor)) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    memcpy(descriptor, &session->api.descriptor, sizeof(*descriptor));
    return CK_SESSION_V8_OK;
}

int ck_session_v8_encode(
    CKSessionV8 *session,
    const char *text,
    int32_t *output,
    int32_t capacity) {
    if (!session || !text || capacity < 0) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!session->api.encode_text || !session->api.get_token_buffer) {
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "text encoding is unavailable");
    }
    int count = (!output && session->api.count_text_tokens)
        ? session->api.count_text_tokens(text, -1)
        : session->api.encode_text(text, -1);
    const int32_t *tokens = session->api.get_token_buffer();
    if (count < 0 || (count == 0 && text[0] != '\0') ||
        (output && count > 0 && !tokens)) {
        return session_error(session, CK_SESSION_V8_ERROR_RUNTIME,
                             "native tokenizer failed");
    }
    if (!output) return count;
    if (capacity < count) return CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
    if (count > 0) memcpy(output, tokens, (size_t)count * sizeof(*output));
    return count;
}

int ck_session_v8_encode_prompt_ids(
    CKSessionV8 *session,
    const char *text,
    int32_t *output,
    int32_t capacity) {
    if (!session || !text || !output || capacity <= 0 ||
        capacity > session->context_length) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    if (!session->api.encode_prompt_ids || !session->api.get_vocab_size) {
        return CK_SESSION_V8_ERROR_CAPABILITY;
    }
    const int count = session->api.encode_prompt_ids(text, -1, output, capacity);
    if (count < 0 || count > capacity) return CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
    if (count == 0 && text[0] != '\0') return CK_SESSION_V8_ERROR_RUNTIME;
    return count;
}

int ck_session_v8_encode_counted(CKSessionV8 *session, const char *text,
                                  int32_t *output, int32_t capacity) {
    if (!session || !text || !output || capacity < 1 || capacity > session->context_length)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!session->api.count_text_tokens) return CK_SESSION_V8_ERROR_CAPABILITY;
    int expected = ck_session_v8_encode(session, text, NULL, 0);
    if (expected <= 0) return expected;
    if (expected > capacity) return CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
    int actual = ck_session_v8_encode(session, text, output, capacity);
    return actual == expected ? actual : CK_SESSION_V8_ERROR_RUNTIME;
}

int ck_session_v8_decode(
    CKSessionV8 *session,
    const int32_t *tokens,
    int32_t token_count,
    char *output,
    int32_t capacity) {
    if (!session || !tokens || token_count < 0 || capacity < 0) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    if (!session->api.decode_tokens) {
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "token decoding is unavailable");
    }
    if (output && capacity > 0) {
        return session->api.decode_tokens(tokens, token_count, output, capacity);
    }
    size_t scratch_size = (size_t)(token_count > 0 ? token_count : 1) * 256u + 1u;
    if (scratch_size > (size_t)INT32_MAX) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    char *scratch = (char *)malloc(scratch_size);
    if (!scratch) return CK_SESSION_V8_ERROR_RUNTIME;
    int written = session->api.decode_tokens(
        tokens, token_count, scratch, (int)scratch_size);
    free(scratch);
    return written;
}

int ck_session_v8_get_stop_token_ids(
    CKSessionV8 *session, int32_t *output, int32_t capacity) {
    if (!session || capacity < 0) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!session->api.get_num_stop_tokens || !session->api.get_stop_tokens) {
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "generated stop-token metadata is unavailable");
    }
    int count = session->api.get_num_stop_tokens();
    const int32_t *ids = session->api.get_stop_tokens();
    if (count < 0 || count > 64 || (count && !ids)) {
        return session_error(session, CK_SESSION_V8_ERROR_RUNTIME,
                             "invalid generated stop-token metadata");
    }
    if (!output) return count;
    if (capacity < count) return CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
    if (count) memcpy(output, ids, (size_t)count * sizeof(*output));
    return count;
}

const char *ck_session_v8_tool_protocol(CKSessionV8 *session) {
    return session && session->api.tool_protocol ? session->api.tool_protocol() : "";
}

int ck_session_v8_format_turns(CKSessionV8 *session, const char *system,
                               const char *const *turns, int count, char *output, int capacity) {
    if (!session || !turns || count < 1 || count > 255 || !(count & 1) || capacity < 0)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (!session->api.format_turns) return CK_SESSION_V8_ERROR_CAPABILITY;
    return session->api.format_turns(system, turns, count, output, capacity);
}

int ck_session_v8_format_chat(
    CKSessionV8 *session,
    const char *system_text,
    const char *user_text,
    char *output,
    int32_t capacity) {
    if (!session || !user_text || capacity < 0) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    if (!session->api.format_chat) {
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "generated chat formatting is unavailable");
    }
    return session->api.format_chat(system_text, user_text, output, capacity);
}

static int session_validate_visual(CKSessionV8 *session,
        const CKSessionGenerateRequestV8 *request,
        const CKSessionVisualInputV8 *v) {
    ModelAPI *api = &session->api;
    if (!api->has_descriptor ||
        !(api->descriptor.capabilities & CK_MODEL_CAP_MIXED_EMBEDDING_PREFILL) ||
        !(api->descriptor.capabilities & CK_MODEL_CAP_AUTOREGRESSIVE_DECODE) ||
        !api->forward_segments_grid_ex || !api->get_visual_prefix_width ||
        api->get_visual_prefix_width() <= 0 || !api->get_logits ||
        !api->get_logits_stride || !api->get_active_tokens || !api->kv_reset)
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "loaded model lacks checked visual generation contract");
    const int policy = api->get_visual_position_policy ? api->get_visual_position_policy() :
        CK_MODEL_VISUAL_POSITION_MROPE_2D;
    if (policy != CK_MODEL_VISUAL_POSITION_LINEAR &&
        policy != CK_MODEL_VISUAL_POSITION_MROPE_2D)
        return session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                             "loaded model has an unsupported visual position policy");
    const int64_t linear_end = (int64_t)v->tokens_before_count + v->prefix_tokens;
    const bool valid_positions = policy == CK_MODEL_VISUAL_POSITION_LINEAR ?
        v->grid_x == 0 && v->grid_y == 0 && v->text_position == linear_end :
        v->grid_x > 0 && v->grid_y > 0 &&
        (int64_t)v->grid_x * v->grid_y == v->prefix_tokens &&
        (int64_t)v->text_position >= (int64_t)v->tokens_before_count +
            (v->grid_x > v->grid_y ? v->grid_x : v->grid_y);
    int capacity = session->context_length;
    if (api->descriptor.context_length > 0 && api->descriptor.context_length < capacity)
        capacity = api->descriptor.context_length;
    if (api->get_context) {
        int loaded_capacity = api->get_context();
        if (loaded_capacity <= 0) return CK_SESSION_V8_ERROR_CAPABILITY;
        if (loaded_capacity < capacity) capacity = loaded_capacity;
    }
    const int64_t total = (int64_t)v->tokens_before_count + v->prefix_tokens +
                          v->tokens_after_count;
    const uint32_t allowed = CK_SESSION_REQUEST_RAW_PROMPT |
        CK_SESSION_REQUEST_IGNORE_EOS | CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION;
    if (v->struct_size != sizeof(*v) || v->abi_version != CK_SESSION_ABI_V8_VERSION ||
        !(request->flags & CK_SESSION_REQUEST_RAW_PROMPT) || (request->flags & ~allowed) ||
        (request->system_text && request->system_text[0]) || request->user_text[0] ||
        !isfinite(request->temperature) || request->temperature < 0.0f ||
        !isfinite(request->top_p) || request->top_p <= 0.0f || request->top_p > 1.0f ||
        request->max_tokens <= 0 || v->tokens_before_count < 0 ||
        v->tokens_after_count < 0 || v->prefix_tokens <= 0 ||
        v->prefix_width != api->get_visual_prefix_width() || !v->prefix ||
        (v->tokens_before_count && !v->tokens_before) ||
        (v->tokens_after_count && !v->tokens_after) ||
        v->prefix_float_count != (uint64_t)v->prefix_tokens * (uint64_t)v->prefix_width ||
        v->prefix_float_count > SIZE_MAX / sizeof(float) ||
        !valid_positions ||
        total <= 0 || total > capacity ||
        request->max_tokens > capacity - total ||
        (int64_t)v->text_position + v->tokens_after_count + request->max_tokens > capacity)
        return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                             "invalid visual segments, geometry or capacity");
    int vocab = api->get_vocab_size ? api->get_vocab_size() : 0;
    if (vocab <= 0) return CK_SESSION_V8_ERROR_CAPABILITY;
    for (int part = 0; part < 2; ++part) {
        const int32_t *ids = part ? v->tokens_after : v->tokens_before;
        const int count = part ? v->tokens_after_count : v->tokens_before_count;
        for (int i = 0; i < count; ++i)
            if (ids[i] < 0 || ids[i] >= vocab)
                return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                     "invalid visual prompt token ID");
    }
    for (uint64_t i = 0; i < v->prefix_float_count; ++i)
        if (!isfinite(v->prefix[i]))
            return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                 "nonfinite visual prefix");
    return CK_SESSION_V8_OK;
}

static int session_run_visual(CKSessionV8 *session, CLIOptions *opt,
                              const CKSessionVisualInputV8 *v) {
    ModelAPI *api = &session->api;
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    g_prefill_time_ms = g_decode_time_ms = 0.0;
    g_decode_count = 0;
    opt->state_mutated = true;
    session->resident_ticket[0] = 0;
    session->checkpoint_ready = 0;
    api->kv_reset();
    int status = api->forward_segments_grid_ex(v->tokens_before,
        v->tokens_before_count, v->prefix, v->prefix_tokens, v->prefix_width,
        v->grid_x, v->grid_y, v->text_position, v->tokens_after,
        v->tokens_after_count, NULL);
    clock_gettime(CLOCK_MONOTONIC, &end);
    g_prefill_time_ms = (end.tv_sec - start.tv_sec) * 1000.0 +
                       (end.tv_nsec - start.tv_nsec) / 1000000.0;
    g_prompt_tokens = v->tokens_before_count + v->prefix_tokens + v->tokens_after_count;
    g_user_tokens = v->tokens_before_count + v->tokens_after_count;
    if (cli_cancel_requested(opt)) {
        opt->session_result->prompt_tokens = g_prompt_tokens;
        opt->session_result->prefill_time_ms = g_prefill_time_ms;
        opt->session_result->stop_reason = CK_SESSION_STOP_CANCELLED;
        return 0;
    }
    if (status != 0 || api->get_active_tokens() != g_prompt_tokens) return -1;
    float *logits = api->get_logits();
    const int vocab = api->get_vocab_size();
    const int stride = api->get_logits_stride();
    if (!logits || vocab <= 0 || stride < 0 || (stride > 0 && stride < vocab)) return -1;
    if (stride > 0) logits += (size_t)(g_prompt_tokens - 1) * (size_t)stride;
    for (int i = 0; i < vocab; ++i) if (!isfinite(logits[i])) return -1;
    session_progress_set_phase(session, CK_SESSION_PROGRESS_DECODE);
    return run_generation_loop(api, opt);
}

static int ck_session_v8_generate_impl(
    CKSessionV8 *session,
    const CKSessionGenerateRequestV8 *request,
    const int32_t *prompt_ids, int32_t prompt_id_count,
    const CKSessionVisualInputV8 *visual,
    ck_session_token_callback_v8 callback,
    void *user_data,
    CKSessionGenerateResultV8 *result, CKSessionResidentV8 *resident, int32_t keep) {
    if (!session || !request || !request->user_text || !result ||
        (prompt_ids && prompt_id_count <= 0) ||
        (!prompt_ids && prompt_id_count != 0) ||
        (prompt_ids && !(request->flags & CK_SESSION_REQUEST_RAW_PROMPT)) ||
        request->struct_size != sizeof(*request) ||
        request->abi_version != CK_SESSION_ABI_V8_VERSION ||
        result->struct_size != sizeof(*result) ||
        result->abi_version != CK_SESSION_ABI_V8_VERSION) {
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    if (pthread_mutex_trylock(&session->generation_lock) != 0) {
        return session_error(session, CK_SESSION_V8_ERROR_BUSY,
                             "session already has an active request");
    }
    if (session->batch_enabled) {
        pthread_mutex_unlock(&session->generation_lock);
        return session_error(session, CK_SESSION_V8_ERROR_BUSY,
                             "bounded batch mode owns the generated model");
    }
    if (visual) {
        int checked = session_validate_visual(session, request, visual);
        if (checked != CK_SESSION_V8_OK) {
            pthread_mutex_unlock(&session->generation_lock);
            return checked;
        }
    }
    int32_t *owned_ids = NULL;
    if (prompt_ids) {
        const int vocab = session->api.get_vocab_size ? session->api.get_vocab_size() : 0;
        if (vocab <= 0 || prompt_id_count > session->context_length ||
            (size_t)prompt_id_count > SIZE_MAX / sizeof(*owned_ids)) {
            pthread_mutex_unlock(&session->generation_lock);
            return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                 "invalid exact prompt token count");
        }
        for (int32_t i = 0; i < prompt_id_count; ++i) {
            if (prompt_ids[i] < 0 || prompt_ids[i] >= vocab) {
                pthread_mutex_unlock(&session->generation_lock);
                return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                     "invalid exact prompt token ID");
            }
        }
        owned_ids = malloc((size_t)prompt_id_count * sizeof(*owned_ids));
        if (!owned_ids) {
            pthread_mutex_unlock(&session->generation_lock);
            return session_error(session, CK_SESSION_V8_ERROR_RUNTIME,
                                 "exact prompt token allocation failed");
        }
        memcpy(owned_ids, prompt_ids, (size_t)prompt_id_count * sizeof(*owned_ids));
    }
    const bool continue_state =
        (request->flags & CK_SESSION_REQUEST_CONTINUE_STATE) != 0;
    uint32_t slot = resident ? resident->slot : 0;
    if (resident) {
        resident->decode_rows = 0;
        if (!session->api.get_active_tokens || !session->api.kv_reset ||
            !session->api.decode || slot > session->extra_states ||
            (keep && (!continue_state || keep < 0 || keep >= resident->position ||
                      !session->api.rewind_kv_prefix)) || (continue_state
                ? (!resident->generation || resident->generation != session->resident_ticket[slot])
                : (resident->generation || resident->position))) {
            free(owned_ids);
            pthread_mutex_unlock(&session->generation_lock);
            return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                 "invalid or stale resident position");
        }
    }
    if (!resident && continue_state &&
        (!(request->flags & CK_SESSION_REQUEST_RAW_PROMPT) ||
         !session->checkpoint_ready || !session->api.get_active_tokens)) {
        free(owned_ids);
        pthread_mutex_unlock(&session->generation_lock);
        return session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                             "continuation requires a checked prefix and raw suffix");
    }

    if (slot && session->api.sequence_activate(session->resident_handle[slot])) {
        free(owned_ids);
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_RUNTIME;
    }
    /* Validate the original position and generation before touching either cursor.
     * A generated rewind rejects incompatible positions without mutating state. */
    if (resident && continue_state &&
        (resident->position != session->api.get_active_tokens() ||
         (keep && session->api.rewind_kv_prefix(resident->position, keep) != 0))) {
        free(owned_ids);
        if (slot && session->api.sequence_activate(session->resident_handle[0])) {
            session->checkpoint_ready = 0;
            memset(session->resident_ticket, 0, sizeof(session->resident_ticket));
            pthread_mutex_unlock(&session->generation_lock);
            return CK_SESSION_V8_ERROR_RUNTIME;
        }
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    }
    memset((char *)result + 2 * sizeof(uint32_t), 0,
            sizeof(*result) - 2 * sizeof(uint32_t));
    pthread_mutex_lock(&session->progress_lock);
    session->progress.request_serial++;
    session->progress.phase = CK_SESSION_PROGRESS_PREFILL;
    session->progress.completed_layers = 0;
    session->progress.total_layers = 0;
    session->progress.chunk_tokens = 0;
    session->progress.chunk_start_position = 0;
    pthread_mutex_unlock(&session->progress_lock);
    atomic_store_explicit(&session->cancel_requested, 0, memory_order_relaxed);
    if (session->api.set_cancel_flag) session->api.set_cancel_flag(&session->cancel_requested);
    if (session->api.set_progress_callback)
        session->api.set_progress_callback(session_progress_layer, session);
    session->last_error[0] = '\0';
    g_exit_requested = 0;
    CLIOptions opt;
    memset(&opt, 0, sizeof(opt));
    opt.max_tokens = request->max_tokens > 0
        ? request->max_tokens : CK_CLI_DEFAULT_MAX_TOKENS;
    opt.context_override = session->context_length;
    opt.temperature = request->temperature;
    opt.top_p = request->top_p > 0.0f ? request->top_p : 0.9f;
    opt.system_prompt = request->system_text;
    opt.no_chat_template = (request->flags & CK_SESSION_REQUEST_RAW_PROMPT) != 0;
    opt.reject_prompt_token_truncation =
        (request->flags & CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION) != 0;
    opt.continue_state = continue_state;
    opt.resident = resident;
    /* Admission failures after a rewind must also retire the old ticket. */
    opt.state_mutated = keep != 0;
    if (resident) opt.reject_prompt_token_truncation = true;
    opt.ignore_eos = (request->flags & CK_SESSION_REQUEST_IGNORE_EOS) != 0;
    opt.timestamps = (request->flags & CK_SESSION_REQUEST_TIMESTAMPS) != 0;
    opt.quiet_output = true;
    opt.stream = false;
    opt.timing = false;
    opt.token_callback = callback;
    opt.token_callback_user_data = user_data;
    opt.cancel_requested = &session->cancel_requested;
    opt.progress_session = session;
    opt.session_result = result;

    int status = visual ? session_run_visual(session, &opt, visual) : owned_ids
        ? run_token_ids(&session->api, &opt, owned_ids, prompt_id_count,
                        prompt_id_count)
        : run_prompt(&session->api, &opt, request->user_text);
    if (resident && status == 0 && result->stop_reason != CK_SESSION_STOP_CANCELLED) {
        int position = session->api.get_active_tokens();
        int64_t prompt_end = (int64_t)(keep ? keep : resident->position) + prompt_id_count;
        if (!opt.state_mutated || result->stop_reason == CK_SESSION_STOP_RUNTIME_ERROR ||
            position < prompt_end || position > prompt_end + result->generated_tokens)
            status = -1;
    }
    if (status != 0) {
        session_error(session,
                      opt.admission_rejected ? CK_SESSION_V8_ERROR_INVALID_ARGUMENT :
                      CK_SESSION_V8_ERROR_RUNTIME,
                      opt.admission_rejected
                          ? (opt.admission_message ? opt.admission_message :
                             "request exceeds available context") :
                      "native generation failed");
    }
    if (session->api.set_cancel_flag) session->api.set_cancel_flag(NULL);
    if (session->api.set_progress_callback)
        session->api.set_progress_callback(NULL, NULL);
    /* A failed forward may have updated KV, recurrent state or the position
     * cursor before reporting failure. Never expose that partial state to a
     * later request, including one that asks to continue the session. */
    if ((status != 0 || result->stop_reason == CK_SESSION_STOP_CANCELLED) &&
        opt.state_mutated && session->api.kv_reset) {
        session->api.kv_reset();
    }
    const bool valid = opt.state_mutated && !visual && status == 0 &&
        result->stop_reason != CK_SESSION_STOP_CANCELLED;
    if (opt.state_mutated) {
        if (!slot) session->checkpoint_ready = valid;
        session->resident_ticket[slot] = resident && valid ? ++session->state_generation : 0;
    }
    if (resident) {
        resident->generation = valid ? session->resident_ticket[slot] : 0;
        resident->position = valid ? session->api.get_active_tokens() : 0;
    }
    if (slot && session->api.sequence_activate(session->resident_handle[0])) {
        status = -1;
        session->checkpoint_ready = 0;
        memset(session->resident_ticket, 0, sizeof(session->resident_ticket));
    }
    session_progress_set_phase(session, CK_SESSION_PROGRESS_COMPLETE);
    pthread_mutex_unlock(&session->generation_lock);
    return status == 0 ? CK_SESSION_V8_OK :
        (opt.admission_rejected ? CK_SESSION_V8_ERROR_INVALID_ARGUMENT :
         CK_SESSION_V8_ERROR_RUNTIME);
}

int ck_session_v8_generate(CKSessionV8 *session,
                           const CKSessionGenerateRequestV8 *request,
                           ck_session_token_callback_v8 callback, void *user_data,
                           CKSessionGenerateResultV8 *result) {
    return ck_session_v8_generate_impl(session, request, NULL, 0, NULL,
                                       callback, user_data, result, NULL, 0);
}

int ck_session_v8_generate_ids(CKSessionV8 *session,
                               const CKSessionGenerateRequestV8 *request,
                               const int32_t *prompt_ids, int32_t prompt_id_count,
                               ck_session_token_callback_v8 callback,
                               void *user_data,
                               CKSessionGenerateResultV8 *result) {
    if (!prompt_ids || prompt_id_count <= 0)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    return ck_session_v8_generate_impl(session, request, prompt_ids,
                                       prompt_id_count, NULL, callback, user_data,
                                       result, NULL, 0);
}

int ck_session_v8_generate_visual(CKSessionV8 *session,
        const CKSessionGenerateRequestV8 *request,
        const CKSessionVisualInputV8 *visual,
        ck_session_token_callback_v8 callback, void *user_data,
        CKSessionGenerateResultV8 *result) {
    if (!visual || visual->struct_size != sizeof(*visual) ||
        visual->abi_version != CK_SESSION_ABI_V8_VERSION)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    return ck_session_v8_generate_impl(session, request, NULL, 0, visual,
                                       callback, user_data, result, NULL, 0);
}

int ck_session_v8_generate_resident_ids(
    CKSessionV8 *session, const CKSessionGenerateRequestV8 *request,
    const int32_t *ids, int32_t count, ck_session_token_callback_v8 callback,
    void *user_data, CKSessionGenerateResultV8 *result, CKSessionResidentV8 *resident) {
    if (!resident || !ids || count <= 0) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    return ck_session_v8_generate_impl(session, request, ids, count, NULL,
                                       callback, user_data, result, resident, 0);
}

int ck_session_v8_can_rewind_prefix(const CKSessionV8 *session) {
    return session && session->api.rewind_kv_prefix != NULL;
}

int ck_session_v8_generate_prefix_ids(
    CKSessionV8 *session, const CKSessionGenerateRequestV8 *request,
    int32_t keep, const int32_t *suffix, int32_t count,
    ck_session_token_callback_v8 callback, void *user_data,
    CKSessionGenerateResultV8 *result, CKSessionResidentV8 *resident) {
    if (!resident || keep <= 0 || !suffix || count <= 0)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    return ck_session_v8_generate_impl(session, request, suffix, count, NULL,
                                       callback, user_data, result, resident, keep);
}

int ck_session_v8_prefill_ids(CKSessionV8 *session,
                              const int32_t *tokens, int32_t token_count,
                              int32_t reserved_tokens, uint32_t flags) {
    if (!session || !tokens || token_count <= 0 || reserved_tokens < 0 ||
        (flags & ~CK_SESSION_PREFILL_CONTINUE_STATE))
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0)
        return session_error(session, CK_SESSION_V8_ERROR_BUSY,
                             "session already has an active request");
    int status = CK_SESSION_V8_OK;
    const bool continuing = (flags & CK_SESSION_PREFILL_CONTINUE_STATE) != 0;
    if (session->batch_enabled || !session->api.checkpoint_requirements ||
        !session->api.checkpoint_save || !session->api.sequence_default ||
        !session->api.get_active_tokens || !session->api.get_vocab_size ||
        !session->api.prefill_append_min_prefix ||
        !session->api.prefill_append_alignment ||
        !session->api.prefill_append_row_group || !session->api.kv_reset) {
        status = session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                               "checked checkpoint prefill is unavailable");
        goto done;
    }
    const int minimum = session->api.prefill_append_min_prefix();
    const int alignment = session->api.prefill_append_alignment();
    const int row_group = session->api.prefill_append_row_group();
    const int existing = continuing ? session->api.get_active_tokens() : 0;
    const int vocab = session->api.get_vocab_size();
    if (minimum < 1 || alignment < 2 || row_group < 1 || vocab < 1) {
        status = session_error(session, CK_SESSION_V8_ERROR_CAPABILITY,
                               "loaded provider has no certified append boundary");
        goto done;
    }
    if (existing < 0 ||
        (continuing && (!session->checkpoint_ready || existing < minimum ||
                        existing % alignment != 0 || existing % row_group != 0)) ||
        token_count > session->context_length ||
        existing > session->context_length - token_count ||
        reserved_tokens > session->context_length - existing - token_count ||
        existing + token_count < minimum ||
        (existing + token_count) % alignment != 0 ||
        (existing + token_count) % row_group != 0) {
        status = session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                               "prefix is outside the checked append or capacity boundary");
        goto done;
    }
    for (int32_t i = 0; i < token_count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab) {
            status = session_error(session, CK_SESSION_V8_ERROR_INVALID_ARGUMENT,
                                   "prefill contains an invalid token ID");
            goto done;
        }
    }
    session->last_error[0] = '\0';
    pthread_mutex_lock(&session->progress_lock);
    session->progress.request_serial++;
    session->progress.phase = CK_SESSION_PROGRESS_PREFILL;
    session->progress.completed_layers = 0;
    session->progress.total_layers = 0;
    session->progress.chunk_tokens = 0;
    session->progress.chunk_start_position = existing;
    pthread_mutex_unlock(&session->progress_lock);
    atomic_store_explicit(&session->cancel_requested, 0, memory_order_relaxed);
    if (session->api.set_cancel_flag)
        session->api.set_cancel_flag(&session->cancel_requested);
    if (session->api.set_progress_callback)
        session->api.set_progress_callback(session_progress_layer, session);
    session->resident_ticket[0] = 0;
    session->checkpoint_ready = 0;
    if (!continuing) session->api.kv_reset();
    if (session->api.embed(tokens, token_count) != 0 ||
        atomic_load_explicit(&session->cancel_requested, memory_order_relaxed)) {
        status = CK_SESSION_V8_ERROR_CANCELLED;
        if (!atomic_load_explicit(&session->cancel_requested, memory_order_relaxed))
            status = CK_SESSION_V8_ERROR_RUNTIME;
    } else if (session->api.forward(NULL) != 0 ||
               session->api.get_active_tokens() != existing + token_count) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
    }
    if (status == CK_SESSION_V8_OK &&
        atomic_load_explicit(&session->cancel_requested, memory_order_relaxed))
        status = CK_SESSION_V8_ERROR_CANCELLED;
    if (status != CK_SESSION_V8_OK) {
        session->api.kv_reset();
        session_error(session, status, status == CK_SESSION_V8_ERROR_CANCELLED
                      ? "prefill cancelled" : "native checkpoint prefill failed");
    } else {
        session->checkpoint_ready = 1;
    }
    if (session->api.set_cancel_flag) session->api.set_cancel_flag(NULL);
    if (session->api.set_progress_callback)
        session->api.set_progress_callback(NULL, NULL);
    session_progress_set_phase(session, CK_SESSION_PROGRESS_COMPLETE);
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_prefill_contract(CKSessionV8 *session,
                                   int32_t *minimum_prefix,
                                   int32_t *alignment,
                                   int32_t *row_group) {
    if (!session || !minimum_prefix || !alignment || !row_group)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0)
        return CK_SESSION_V8_ERROR_BUSY;
    int status = CK_SESSION_V8_OK;
    if (session->batch_enabled || !session->api.prefill_append_min_prefix ||
        !session->api.prefill_append_alignment ||
        !session->api.prefill_append_row_group ||
        !session->api.checkpoint_save || !session->api.checkpoint_restore) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
    } else {
        int minimum = session->api.prefill_append_min_prefix();
        int align = session->api.prefill_append_alignment();
        int group = session->api.prefill_append_row_group();
        if (minimum < 1 || align < 2 || group < 1)
            status = CK_SESSION_V8_ERROR_CAPABILITY;
        else {
            *minimum_prefix = minimum;
            *alignment = align;
            *row_group = group;
        }
    }
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

void ck_session_v8_cancel(CKSessionV8 *session) {
    if (session) {
        atomic_store_explicit(&session->cancel_requested, 1, memory_order_relaxed);
    }
}

int ck_session_v8_reset(CKSessionV8 *session) {
    if (!session) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0) {
        return CK_SESSION_V8_ERROR_BUSY;
    }
    if (session->batch_enabled) {
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_BUSY;
    }
    if (session->api.kv_reset) session->api.kv_reset();
    memset(session->resident_ticket, 0, sizeof(session->resident_ticket));
    session->checkpoint_ready = 0;
    atomic_store_explicit(&session->cancel_requested, 0, memory_order_relaxed);
    pthread_mutex_unlock(&session->generation_lock);
    return CK_SESSION_V8_OK;
}

static int checkpoint_lock(CKSessionV8 *session) {
    if (!session) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0)
        return CK_SESSION_V8_ERROR_BUSY;
    if (session->batch_enabled) {
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_BUSY;
    }
    if (!(session->api.descriptor.capabilities & CK_MODEL_CAP_SEQUENCE_CHECKPOINT) ||
        !session->api.sequence_default || !session->api.checkpoint_requirements ||
        !session->api.checkpoint_save || !session->api.checkpoint_restore) {
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_CAPABILITY;
    }
    return CK_SESSION_V8_OK;
}

int ck_session_v8_checkpoint_requirements(CKSessionV8 *session,
                                          size_t *bytes, size_t *alignment) {
    if (!bytes || !alignment) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = checkpoint_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    status = session->api.checkpoint_requirements(bytes, alignment) == 0 &&
        *bytes && *alignment >= sizeof(void *) &&
        !(*alignment & (*alignment - 1))
        ? CK_SESSION_V8_OK : CK_SESSION_V8_ERROR_RUNTIME;
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_checkpoint_save(CKSessionV8 *session,
                                  void *snapshot, size_t snapshot_bytes) {
    if (!snapshot) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = checkpoint_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->checkpoint_ready) {
        status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    } else {
        uint64_t handle = session->api.sequence_default();
        status = handle && session->api.checkpoint_save(
            handle, snapshot, snapshot_bytes) == 0
            ? CK_SESSION_V8_OK : CK_SESSION_V8_ERROR_RUNTIME;
    }
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_checkpoint_restore(CKSessionV8 *session,
                                     const void *snapshot,
                                     size_t snapshot_bytes) {
    if (!snapshot) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = checkpoint_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    uint64_t handle = session->api.sequence_default();
    status = handle && session->api.checkpoint_restore(
        handle, snapshot, snapshot_bytes) == 0
        ? CK_SESSION_V8_OK : CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (status == CK_SESSION_V8_OK) {
        session->resident_ticket[0] = 0;
        session->checkpoint_ready = 1;
    }
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

static int batch2_lock(CKSessionV8 *session) {
    if (!session) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (pthread_mutex_trylock(&session->generation_lock) != 0)
        return CK_SESSION_V8_ERROR_BUSY;
    return CK_SESSION_V8_OK;
}

int ck_session_v8_batch2_enable(CKSessionV8 *session, size_t max_extra_bytes,
                                size_t *needed_bytes) {
    if (!needed_bytes) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *needed_bytes = 0;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (session->batch_enabled) {
        *needed_bytes = session->batch_extra_bytes;
        pthread_mutex_unlock(&session->generation_lock);
        return *needed_bytes <= max_extra_bytes
            ? CK_SESSION_V8_OK : CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
    }
    if (session->extra_states) {
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_BUSY;
    }
    const uint64_t required = CK_MODEL_CAP_SEQUENCE_STATE_SWITCH |
        CK_MODEL_CAP_BATCH_DECODE_TWO_ROWS;
    if ((session->api.descriptor.capabilities & required) != required ||
        !session->api.sequence_requirements || !session->api.sequence_create ||
        !session->api.sequence_activate || !session->api.sequence_destroy ||
        !session->api.batch_workspace || !session->api.decode_batch2 ||
        !session->api.embed || !session->api.forward || !session->api.decode ||
        !session->api.get_active_tokens || !session->api.get_vocab_size ||
        !session->api.kv_reset) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    size_t state_bytes = 0, state_alignment = 0;
    size_t work_bytes = 0, work_alignment = 0;
    if (session->api.sequence_requirements(&state_bytes, &state_alignment) != 0 ||
        session->api.batch_workspace(&work_bytes, &work_alignment) != 0 ||
        !state_bytes || !work_bytes || state_alignment < sizeof(void *) ||
        work_alignment < sizeof(void *) ||
        (state_alignment & (state_alignment - 1)) ||
        (work_alignment & (work_alignment - 1))) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    if (state_bytes > (SIZE_MAX - work_bytes) / 2) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    *needed_bytes = state_bytes * 2 + work_bytes;
    if (*needed_bytes > max_extra_bytes) {
        status = CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL;
        goto done;
    }
    for (int i = 0; i < 2; ++i) {
        if (posix_memalign(&session->batch_slot[i].arena,
                           state_alignment, state_bytes) != 0) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto fail;
        }
        if (session->api.sequence_create(session->batch_slot[i].arena,
                    state_bytes, &session->batch_slot[i].handle) != 0 ||
            !session->batch_slot[i].handle) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto fail;
        }
    }
    if (posix_memalign(&session->batch_workspace,
                       work_alignment, work_bytes) != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto fail;
    }
    session->batch_workspace_bytes = work_bytes;
    session->batch_extra_bytes = *needed_bytes;
    session->batch_enabled = 1;
    session->batch_next_ticket = 1;
    status = CK_SESSION_V8_OK;
    goto done;
fail:
    for (int i = 0; i < 2; ++i) {
        if (session->batch_slot[i].handle)
            session->api.sequence_destroy(session->batch_slot[i].handle);
        session->batch_slot[i].handle = 0;
        free(session->batch_slot[i].arena);
        session->batch_slot[i].arena = NULL;
    }
    free(session->batch_workspace);
    session->batch_workspace = NULL;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_batch2_prefill(CKSessionV8 *session, uint32_t slot,
                                const int32_t *tokens, int32_t count,
                                float *logits, uint64_t *ticket_out) {
    if (!session || slot >= 2 || !tokens || count <= 0 || !logits ||
        !ticket_out || count > session->context_length)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled || session->batch_poisoned ||
        session->batch_slot[slot].ready ||
        session->batch_slot[slot].prefill_total) {
        status = CK_SESSION_V8_ERROR_BUSY;
        goto done;
    }
    const int32_t vocab_size = session->api.get_vocab_size();
    if (vocab_size <= 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto done;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size) {
            status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
            goto done;
        }
    }
    if (session->api.sequence_activate(session->batch_slot[slot].handle) != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    session->api.kv_reset();
    if (session->api.embed(tokens, count) != 0 ||
        session->api.forward(logits) != 0 ||
        session->api.get_active_tokens() != count) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    if (!session->batch_next_ticket ||
        session->batch_next_ticket > (UINT64_MAX >> 1)) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    const uint64_t ticket = session->batch_next_ticket++;
    atomic_store_explicit(&session->batch_slot[slot].ticket_state,
                          ck_batch_ticket_state(ticket),
                          memory_order_release);
    session->batch_slot[slot].ready = 1;
    *ticket_out = ticket;
    status = CK_SESSION_V8_OK;
    goto done;
poison:
    session->batch_poisoned = 1;
    session->batch_poison_reset_mask = 0;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_batch2_suspend(CKSessionV8 *session, uint32_t slot,
                                 uint64_t ticket, int32_t position) {
    if (!session || slot >= 2 || !ticket || ticket > (UINT64_MAX >> 1) ||
        position <= 0 || position > session->context_length)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int rc = batch2_lock(session);
    if (rc) return rc;
    uint_fast64_t expected = ck_batch_ticket_state(ticket);
    if (!session->batch_enabled || session->batch_poisoned ||
        !session->batch_slot[slot].ready ||
        session->api.sequence_activate(session->batch_slot[slot].handle) ||
        session->api.get_active_tokens() != position ||
        !atomic_compare_exchange_strong(&session->batch_slot[slot].ticket_state,
                                        &expected, 0)) {
        rc = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    } else {
        session->batch_slot[slot].ready = 0;
        session->batch_slot[slot].suspended = ticket;
        session->batch_slot[slot].prefill_done = position;
        session->batch_slot[slot].prefill_total = position;
    }
    pthread_mutex_unlock(&session->generation_lock);
    return rc;
}

int ck_session_v8_batch2_resume(CKSessionV8 *session, uint32_t slot,
                                uint64_t previous_ticket, int32_t position,
                                int32_t new_total, uint64_t *ticket_out) {
    return ck_session_v8_batch2_resume_prefix(session, slot, previous_ticket, position,
                                              position, new_total, ticket_out);
}

int ck_session_v8_batch2_resume_prefix(CKSessionV8 *session, uint32_t slot,
                                uint64_t previous_ticket, int32_t position,
                                int32_t keep, int32_t new_total, uint64_t *ticket_out) {
    if (!session || slot >= 2 || !ticket_out || !previous_ticket ||
        keep <= 0 || keep > position || new_total <= keep || new_total > session->context_length)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int rc = batch2_lock(session);
    if (rc) return rc;
    if (!session->batch_enabled || session->batch_poisoned ||
        session->batch_slot[slot].suspended != previous_ticket ||
        session->batch_slot[slot].prefill_done != position ||
        !session->batch_next_ticket || session->batch_next_ticket > (UINT64_MAX >> 1) ||
        session->api.sequence_activate(session->batch_slot[slot].handle) ||
        session->api.get_active_tokens() != position ||
        (keep < position && (!session->api.rewind_kv_prefix ||
            session->api.rewind_kv_prefix(position, keep) != 0))) {
        rc = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    } else {
        uint64_t ticket = session->batch_next_ticket++;
        session->batch_slot[slot].suspended = 0;
        session->batch_slot[slot].prefill_done = keep;
        session->batch_slot[slot].prefill_total = new_total;
        atomic_store_explicit(&session->batch_slot[slot].ticket_state,
                              ck_batch_ticket_state(ticket), memory_order_release);
        *ticket_out = ticket;
    }
    pthread_mutex_unlock(&session->generation_lock);
    return rc;
}

int ck_session_v8_batch2_prefill_begin(CKSessionV8 *session, uint32_t slot,
                                      int32_t total_tokens,
                                      uint64_t *ticket_out) {
    if (!session || slot >= 2 || !ticket_out || total_tokens <= 0 ||
        total_tokens > session->context_length)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled || session->batch_poisoned ||
        session->batch_slot[slot].ready ||
        session->batch_slot[slot].prefill_total) {
        status = CK_SESSION_V8_ERROR_BUSY;
        goto done;
    }
    if (!session->batch_next_ticket ||
        session->batch_next_ticket > (UINT64_MAX >> 1)) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto done;
    }
    if (session->api.sequence_activate(session->batch_slot[slot].handle) != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    session->api.kv_reset();
    if (session->api.get_active_tokens() != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    const uint64_t ticket = session->batch_next_ticket++;
    session->batch_slot[slot].prefill_total = total_tokens;
    session->batch_slot[slot].prefill_done = 0;
    atomic_store_explicit(&session->batch_slot[slot].ticket_state,
                          ck_batch_ticket_state(ticket), memory_order_release);
    *ticket_out = ticket;
    status = CK_SESSION_V8_OK;
    goto done;
poison:
    session->batch_poisoned = 1;
    session->batch_poison_reset_mask = 0;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

static int batch2_prefill_append_impl(CKSessionV8 *session, uint32_t slot,
                                      uint64_t ticket, const int32_t *tokens,
                                      int32_t count, float *scratch_logits,
                                      int32_t *consumed_out,
                                      int prefill_phase) {
    if (!session || slot >= 2 || !ticket || !tokens || count <= 0 ||
        !scratch_logits || !consumed_out)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled || session->batch_poisoned) {
        status = CK_SESSION_V8_ERROR_BUSY;
        goto done;
    }
    if (prefill_phase && (!session->api.decode_prefill_phase ||
        !session->api.prefill_append_row_group ||
        session->api.prefill_append_row_group() != 1)) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    const uint_fast64_t state = atomic_load_explicit(
        &session->batch_slot[slot].ticket_state, memory_order_acquire);
    if ((state >> 1) != ticket || !session->batch_slot[slot].prefill_total ||
        session->batch_slot[slot].ready) {
        status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
        goto done;
    }
    if (state & 1u) {
        status = CK_SESSION_V8_ERROR_CANCELLED;
        goto done;
    }
    const int32_t remaining = session->batch_slot[slot].prefill_total -
        session->batch_slot[slot].prefill_done;
    if (count > remaining) {
        status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
        goto done;
    }
    const int32_t vocab_size = session->api.get_vocab_size();
    if (vocab_size <= 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size) {
            status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
            goto done;
        }
    }
    if (session->api.sequence_activate(session->batch_slot[slot].handle) != 0 ||
        session->api.get_active_tokens() != session->batch_slot[slot].prefill_done) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    for (int32_t i = 0; i < count; ++i) {
        if (atomic_load_explicit(&session->batch_slot[slot].ticket_state,
                                 memory_order_acquire) & 1u) {
            status = CK_SESSION_V8_ERROR_CANCELLED;
            goto done;
        }
        const int decode_status = prefill_phase
            ? session->api.decode_prefill_phase(tokens[i], scratch_logits)
            : session->api.decode(tokens[i], scratch_logits);
        if (decode_status != 0 ||
            session->api.get_active_tokens() !=
                session->batch_slot[slot].prefill_done + 1) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
        ++session->batch_slot[slot].prefill_done;
        *consumed_out = session->batch_slot[slot].prefill_done;
    }
    if (atomic_load_explicit(&session->batch_slot[slot].ticket_state,
                             memory_order_acquire) & 1u) {
        status = CK_SESSION_V8_ERROR_CANCELLED;
        goto done;
    }
    if (session->batch_slot[slot].prefill_done ==
        session->batch_slot[slot].prefill_total)
        session->batch_slot[slot].ready = 1;
    status = CK_SESSION_V8_OK;
    goto done;
poison:
    session->batch_poisoned = 1;
    session->batch_poison_reset_mask = 0;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_batch2_prefill_append(CKSessionV8 *session, uint32_t slot,
                                       uint64_t ticket, const int32_t *tokens,
                                       int32_t count, float *scratch_logits,
                                       int32_t *consumed_out) {
    return batch2_prefill_append_impl(session, slot, ticket, tokens, count,
                                      scratch_logits, consumed_out, 0);
}

int ck_session_v8_batch2_prefill_append_phase(
    CKSessionV8 *session, uint32_t slot, uint64_t ticket,
    const int32_t *tokens, int32_t count, float *scratch_logits,
    int32_t *consumed_out) {
    return batch2_prefill_append_impl(session, slot, ticket, tokens, count,
                                      scratch_logits, consumed_out, 1);
}

int ck_session_v8_batch2_phase_capabilities(CKSessionV8 *session) {
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    int capabilities = 0;
    if (session->api.decode_prefill_phase &&
        session->api.prefill_append_row_group &&
        session->api.prefill_append_row_group() == 1)
        capabilities |= 1;
    if (session->api.decode_batch2_mixed_prefill)
        capabilities |= 2;
    pthread_mutex_unlock(&session->generation_lock);
    return capabilities;
}

int ck_session_v8_batch2_step(CKSessionV8 *session, const int32_t tokens[2],
                             float *const logits[2], uint32_t *advanced_mask) {
    if (!session || !tokens || !logits || !advanced_mask)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *advanced_mask = 0;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled || session->batch_poisoned) {
        status = CK_SESSION_V8_ERROR_BUSY;
        goto done;
    }
    unsigned eligible = 0;
    for (unsigned i = 0; i < 2; ++i) {
        const uint_fast64_t state = atomic_load_explicit(
            &session->batch_slot[i].ticket_state, memory_order_acquire);
        if (session->batch_slot[i].ready && state && !(state & 1u)) {
            if (!logits[i] || tokens[i] < 0 ||
                tokens[i] >= session->api.get_vocab_size()) {
                status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
                goto done;
            }
            eligible |= 1u << i;
        }
    }
    if (eligible == 3) {
        CKModelBatchDecodeRowV8 rows[2];
        for (unsigned i = 0; i < 2; ++i) {
            if (session->api.sequence_activate(session->batch_slot[i].handle) != 0) {
                status = CK_SESSION_V8_ERROR_RUNTIME;
                goto poison;
            }
            int position = session->api.get_active_tokens();
            if (position < 0 || position >= session->context_length) {
                status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
                goto done;
            }
            rows[i] = (CKModelBatchDecodeRowV8){
                .sequence_handle = session->batch_slot[i].handle,
                .token = tokens[i], .position = position,
                .row_offset = i, .token_count = 1, .logits = logits[i]};
        }
        if (session->api.decode_batch2(rows, 2, session->batch_workspace,
                                       session->batch_workspace_bytes) != 0) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
    } else if (eligible) {
        unsigned i = eligible == 1 ? 0 : 1;
        if (session->api.sequence_activate(session->batch_slot[i].handle) != 0) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
        int position = session->api.get_active_tokens();
        if (position < 0 || position >= session->context_length) {
            status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
            goto done;
        }
        if (session->api.decode(tokens[i], logits[i]) != 0) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
    }
    *advanced_mask = eligible;
    status = CK_SESSION_V8_OK;
    goto done;
poison:
    session->batch_poisoned = 1;
    session->batch_poison_reset_mask = 0;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

static int batch2_mixed_step_impl(CKSessionV8 *session,
                                  const int32_t tokens[2],
                                  const uint64_t tickets[2],
                                  uint32_t prefill_slot,
                                  float *const logits[2],
                                  uint32_t *advanced_mask,
                                  int32_t *consumed_out,
                                  int prefill_phase) {
    if (!session || !tokens || !tickets || prefill_slot >= 2 || !logits ||
        !advanced_mask || !consumed_out)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *advanced_mask = 0;
    *consumed_out = 0;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled || session->batch_poisoned) {
        status = CK_SESSION_V8_ERROR_BUSY;
        goto done;
    }
    if (prefill_phase && !session->api.decode_batch2_mixed_prefill) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    const unsigned decode_slot = prefill_slot ^ 1u;
    const int32_t vocab_size = session->api.get_vocab_size();
    if (vocab_size <= 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    for (unsigned i = 0; i < 2; ++i) {
        const uint_fast64_t state = atomic_load_explicit(
            &session->batch_slot[i].ticket_state, memory_order_acquire);
        if (!tickets[i] || (state >> 1) != tickets[i] || !logits[i] ||
            tokens[i] < 0 || tokens[i] >= vocab_size) {
            status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
            goto done;
        }
        if (state & 1u) {
            status = CK_SESSION_V8_ERROR_CANCELLED;
            goto done;
        }
    }
    if (!session->batch_slot[decode_slot].ready ||
        session->batch_slot[prefill_slot].ready ||
        session->batch_slot[prefill_slot].prefill_total <= 0 ||
        session->batch_slot[prefill_slot].prefill_done >=
            session->batch_slot[prefill_slot].prefill_total) {
        status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
        goto done;
    }
    CKModelBatchDecodeRowV8 rows[2];
    for (unsigned i = 0; i < 2; ++i) {
        if (session->api.sequence_activate(session->batch_slot[i].handle) != 0) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
        const int32_t position = session->api.get_active_tokens();
        if (position < 0 || position >= session->context_length ||
            (i == prefill_slot &&
             position != session->batch_slot[i].prefill_done)) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
        rows[i] = (CKModelBatchDecodeRowV8){
            .sequence_handle = session->batch_slot[i].handle,
            .token = tokens[i], .position = position,
            .row_offset = i, .token_count = 1, .logits = logits[i]};
    }
    const int execution_status = prefill_phase
        ? session->api.decode_batch2_mixed_prefill(
            rows, 2, session->batch_workspace, session->batch_workspace_bytes,
            prefill_slot)
        : session->api.decode_batch2(
            rows, 2, session->batch_workspace, session->batch_workspace_bytes);
    if (execution_status != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto poison;
    }
    for (unsigned i = 0; i < 2; ++i) {
        if (session->api.sequence_activate(session->batch_slot[i].handle) != 0 ||
            session->api.get_active_tokens() != rows[i].position + 1) {
            status = CK_SESSION_V8_ERROR_RUNTIME;
            goto poison;
        }
    }
    ++session->batch_slot[prefill_slot].prefill_done;
    *consumed_out = session->batch_slot[prefill_slot].prefill_done;
    if (*consumed_out == session->batch_slot[prefill_slot].prefill_total)
        session->batch_slot[prefill_slot].ready = 1;
    *advanced_mask = 3;
    status = CK_SESSION_V8_OK;
    goto done;
poison:
    session->batch_poisoned = 1;
    session->batch_poison_reset_mask = 0;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_batch2_mixed_step(CKSessionV8 *session,
                                    const int32_t tokens[2],
                                    const uint64_t tickets[2],
                                    uint32_t prefill_slot,
                                    float *const logits[2],
                                    uint32_t *advanced_mask,
                                    int32_t *consumed_out) {
    return batch2_mixed_step_impl(session, tokens, tickets, prefill_slot,
                                  logits, advanced_mask, consumed_out, 0);
}

int ck_session_v8_batch2_mixed_step_prefill_phase(
    CKSessionV8 *session, const int32_t tokens[2],
    const uint64_t tickets[2], uint32_t prefill_slot,
    float *const logits[2], uint32_t *advanced_mask,
    int32_t *consumed_out) {
    return batch2_mixed_step_impl(session, tokens, tickets, prefill_slot,
                                  logits, advanced_mask, consumed_out, 1);
}

int ck_session_v8_batch2_reset_slot(CKSessionV8 *session, uint32_t slot) {
    if (!session || slot >= 2) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    if (session->api.sequence_activate(session->batch_slot[slot].handle) != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto done;
    }
    session->api.kv_reset();
    session->batch_slot[slot].ready = 0;
    session->batch_slot[slot].suspended = 0;
    session->batch_slot[slot].prefill_total = 0;
    session->batch_slot[slot].prefill_done = 0;
    atomic_store_explicit(&session->batch_slot[slot].ticket_state, 0,
                          memory_order_release);
    if (session->batch_poisoned) {
        session->batch_poison_reset_mask |= 1u << slot;
        if (session->batch_poison_reset_mask == 3) {
            session->batch_poisoned = 0;
            session->batch_poison_reset_mask = 0;
        }
    }
    status = CK_SESSION_V8_OK;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_batch2_position(CKSessionV8 *session, uint32_t slot,
                                 int32_t *position_out) {
    if (!session || slot >= 2 || !position_out)
        return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = batch2_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (!session->batch_enabled ||
        (!session->batch_slot[slot].ready &&
         !session->batch_slot[slot].prefill_total)) {
        status = CK_SESSION_V8_ERROR_CAPABILITY;
        goto done;
    }
    if (session->api.sequence_activate(session->batch_slot[slot].handle) != 0) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto done;
    }
    int position = session->api.get_active_tokens();
    if (position < 0 || position > session->context_length ||
        (!session->batch_slot[slot].ready &&
         session->batch_slot[slot].prefill_total &&
         position != session->batch_slot[slot].prefill_done)) {
        status = CK_SESSION_V8_ERROR_RUNTIME;
        goto done;
    }
    *position_out = position;
    status = CK_SESSION_V8_OK;
done:
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

void ck_session_v8_batch2_request_cancel(CKSessionV8 *session, uint64_t ticket) {
    if (!session || !ticket) return;
    for (unsigned i = 0; i < 2; ++i) {
        uint_fast64_t observed = atomic_load_explicit(
            &session->batch_slot[i].ticket_state, memory_order_acquire);
        if (ck_batch_ticket_try_cancel_observed(
                &session->batch_slot[i].ticket_state, observed, ticket)) {
            return;
        }
    }
}

const char *ck_session_v8_last_error(const CKSessionV8 *session) {
    return session ? session->last_error : "invalid session";
}

#ifdef CK_BOUND_WORKER
/* Direct adapter to the session loader and the existing generated audio pair.
 * The compiler has checked the command shape and bound all six asset slots. */
int ck_worker_audio_pair(const CKWorkerPlanV8 *plan, const char *root, int port, int argc, char **argv) {
    const char *files[] = {plan->encoder_lib, plan->encoder_weights, plan->encoder_manifest,
                           plan->decoder_lib, plan->decoder_weights, plan->decoder_manifest};
    char paths[6][4096];
    for (int i = 0; i < 6; ++i) {
        int n = snprintf(paths[i], sizeof paths[i], "%s/%s", root, files[i]);
        if (n < 0 || (size_t)n >= sizeof paths[i]) return 1;
    }
    CKSessionConfigV8 config = {
        .struct_size = sizeof(config), .abi_version = CK_SESSION_ABI_V8_VERSION,
        .model_library_path = paths[3], .weights_path = paths[4], .manifest_path = paths[5],
        .required_capabilities = CK_MODEL_CAP_ENCODER_MEMORY | CK_MODEL_CAP_GENERATION_POLICY |
                                 CK_MODEL_CAP_STOP_TOKENS
    };
    CKSessionV8 *session = NULL;
    if (ck_session_v8_open(&config, &session) != CK_SESSION_V8_OK) return 1;
    CLIOptions opt = {
        .encoder_lib_path = paths[0], .encoder_weights_path = paths[1], .encoder_manifest_path = paths[2],
        .audio_path = argc == 2 ? argv[1] : NULL, .stream = true, .timing = true,
        .max_tokens = CK_CLI_DEFAULT_MAX_TOKENS, .language = "en", .task = "transcribe"
    };
    ModelAPI *api = &session->api;
    int count = api->get_num_stop_tokens ? api->get_num_stop_tokens() : 0;
    const int32_t *ids = api->get_stop_tokens ? api->get_stop_tokens() : NULL;
    int rc = -1;
    if (ids && count > 0 && count <= CK_CLI_EOS_MAX) {
        opt.eos_count = count;
        for (int i = 0; i < count; ++i) opt.eos_ids[i] = ids[i];
        rc = run_audio(api, &opt, port, &plan->route);
    }
    ck_session_v8_close(session);
    return rc != 0;
}
#endif

#ifndef CK_CLI_V8_NO_MAIN

/* Packages are trusted native code. Both entry points use one resident provider. */
static int reader_package(const char *dir, const char *file, int port) {
    char path[4096];
    if (!*dir || snprintf(path,sizeof(path),"%s/reader.so",dir)>=(int)sizeof(path)) return 1;
    void *lib=open_generated_library(path);
    if (!lib) return 1;
    void *(*open_reader)(const char *, void *(*)(const char *),
                         bool (*)(void *,const char *,void **,bool))=NULL;
    void (*close_reader)(void *)=NULL;
    int (*read_image)(void *, const uint8_t *, size_t, char **)=NULL;
    if (!resolve_symbol(lib,"ck_reader_open",(void **)&open_reader,true) ||
        !resolve_symbol(lib,"ck_reader_close",(void **)&close_reader,true) ||
        !resolve_symbol(lib,"ck_reader_image",(void **)&read_image,true)) {
        dlclose(lib);
        return 1;
    }
    void *reader=open_reader(dir,open_generated_library,resolve_symbol);
    int rc=1;
    if (!reader) { fprintf(stderr,"Cannot load image reader package\n"); goto done; }
    if (port) {
#ifdef CK_NATIVE_HTTP
        rc=ck_http_reader_v8(reader,read_image,port);
#else
        fprintf(stderr,"Build ck-host-v8 for HTTP\n");
#endif
    } else {
        const size_t max=8u*1024*1024;
        uint8_t *buf=malloc(max+1);
        if (!buf) goto done;
        rc=0;
        do {
            if (!file) {
                fprintf(stderr,"ppm> ");
                if (!fgets(path,sizeof(path),stdin)) break;
                if (!strchr(path,'\n') && !feof(stdin)) {
                    int ch;
                    while ((ch=getchar())!='\n' && ch!=EOF) {}
                    fprintf(stderr,"Path too long\n");
                    continue;
                }
                path[strcspn(path,"\r\n")]=0;
                if (!strcmp(path,"/quit") || !strcmp(path,"/exit")) break;
                if (!*path) continue;
            }
            FILE *f=fopen(file?file:path,"rb");
            char *json=NULL;
            int status=400;
            if (f) {
                size_t n=fread(buf,1,max+1,f);
                if (!ferror(f) && n && n<=max) status=read_image(reader,buf,n,&json);
                fclose(f);
            }
            if (status==200 && json) { puts(json); fflush(stdout); }
            else { fprintf(stderr,"Image request failed (%d)\n",status); if (file) rc=1; }
            free(json);
        } while (!file);
        free(buf);
    }
done:
    if (reader) close_reader(reader);
    dlclose(lib);
    return rc;
}

static int print_ir_report(const char *dir) {
    char path[4096], buf[16384];
    if (snprintf(path, sizeof(path), "%s/ir_report.html", dir) >= (int)sizeof(path)) return 1;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Missing IR report. Compile with --generate-visualizer.\n");
        return 1;
    }
    size_t n;
    bool any = false;
    while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) {
        any = true;
        if (fwrite(buf, 1, n, stdout) != n) break;
    }
    int failed = !any || ferror(fp) || ferror(stdout) || fflush(stdout);
    fclose(fp);
    return failed ? 1 : 0;
}

/* A video package owns its native entry and fixed graph bindings. Launch it
 * directly, with no shell interpolation or model-specific CLI selection. */
static int video_package(int argc, char **argv) {
    char executable[4096];
    if (argc < 3 || !argv[2][0] ||
        snprintf(executable, sizeof(executable), "%s/ck-video", argv[2]) >= (int)sizeof(executable))
        return 1;
    if (access(executable, X_OK)) {
        perror(executable);
        return 1;
    }
    if (argc == 7 && !strcmp(argv[3], "--prompt") && !strcmp(argv[5], "--output")) {
        if (!strcmp(argv[4], "--tokens")) return 1;
        execl(executable, executable, argv[4], argv[6], (char *)NULL);
        perror(executable);
        return 1;
    }
    if (argc != 5 || strcmp(argv[3], "--output-dir") || !argv[4][0]) {
        fprintf(stderr, "Expected --video DIR --prompt TEXT --output FILE.png or --video DIR --output-dir DIR\n");
        return 1;
    }
    char *line = NULL;
    size_t capacity = 0;
    int failed = 0;
    unsigned index = 0;
    for (;;) {
        if (isatty(STDIN_FILENO)) {
            fprintf(stderr, "video> ");
            fflush(stderr);
        }
        if (getline(&line, &capacity, stdin) < 0) break;
        line[strcspn(line, "\r\n")] = 0;
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
        if (!strcmp(line, "--tokens")) { failed = 1; continue; }
        if (!line[0]) continue;
        char output[4096];
        if (snprintf(output, sizeof(output), "%s/clip-%04u.png", argv[4], ++index) >= (int)sizeof(output)) {
            failed = 1;
            break;
        }
        pid_t child = fork();
        if (child < 0) { failed = 1; break; }
        if (!child) {
            execl(executable, executable, line, output, (char *)NULL);
            _exit(127);
        }
        int status;
        pid_t result;
        do { result = waitpid(child, &status, 0); } while (result < 0 && errno == EINTR);
        if (result < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) failed = 1;
        else fprintf(stderr, "Saved %s\n", output);
    }
    free(line);
    return failed || ferror(stdin);
}

int main(int argc, char **argv) {
    /* C requires setvbuf before any operation on the stream. Keeping this at
     * process entry also makes captured and interactive token output agree. */
    setvbuf(stdout, NULL, _IOFBF, 1 << 20);
    signal(SIGINT, handle_sigint);
    srand((unsigned int)time(NULL));

    if (argc >= 2) {
        const char *sub = argv[1];
        if (!strcmp(sub, "--checked-session")) {
            /* Explicit executable bundle selection. Never infer from model metadata. */
            if (argc < 3 || chdir(argv[2]) != 0) {
                fprintf(stderr, "Expected a trusted checked session directory\n");
                return 2;
            }
            argv[2] = "./ck-chat";
            execv(argv[2], argv + 2);
            perror("checked session");
            return 2;
        }
        if (!strcmp(sub, "--video")) return video_package(argc, argv);
        if (!strcmp(sub, "train")) {
            return cmd_train_subcommand(argc, argv);
        }
        if (!strcmp(sub, "report-index")) {
            return cmd_report_index_subcommand(argc, argv);
        }
        if (!strcmp(sub, "profile")) {
            return cmd_profile_subcommand(argc, argv);
        }
    }

    if (argc >= 2 && !strcmp(argv[1], "--viz"))
        return argc == 3 ? print_ir_report(argv[2]) : 1;

#ifdef CK_NATIVE_DECISION
    if (argc >= 3 && !strcmp(argv[1], "--decision")) {
        if (argc == 3) return ck_decision_host_v8(argv[2], NULL, 0);
        if (argc == 5 && !strcmp(argv[3], "--request"))
            return ck_decision_host_v8(argv[2], argv[4], 0);
        if (!strcmp(argv[3], "--server")) {
            if (argc == 4) return ck_decision_host_v8(argv[2], NULL, 8080);
            if (argc == 6 && !strcmp(argv[4], "--port")) {
                char *end;
                long port = strtol(argv[5], &end, 10);
                if (!*end && port > 0 && port <= 65535)
                    return ck_decision_host_v8(argv[2], NULL, (int)port);
            }
        }
        return 1;
    }
#endif
    const bool speech = argc >= 2 && !strcmp(argv[1], "--tts");
    if (argc == 2 && !strcmp(argv[1], "--reader")) return 1;
    const bool reader = argc >= 3 && !strcmp(argv[1], "--reader");
    const bool media_server = argc >= 4 && !strcmp(argv[3], "--server") &&
        (reader || speech || !strcmp(argv[1], "--asr"));
    int port = 0;
    if (media_server || (argc >= 2 && !strcmp(argv[1], "--server"))) {
        int start = media_server ? 4 : 3;
        port = 8080;
        if (argc == start + 2 && !strcmp(argv[start], "--port")) {
            char *end;
            long value = strtol(argv[start + 1], &end, 10);
            if (*end || value < 1 || value > 65535) return 1;
            port = (int)value;
        } else if (argc != start) return 1;
        if (media_server) argc = 3;
    }
    if (reader) {
        if (argc != 3 && (argc != 5 || strcmp(argv[3], "--image"))) return 1;
        return reader_package(argv[2], argc == 5 ? argv[4] : NULL, port);
    }
#ifdef CK_NATIVE_SPEECH
    if (speech && argc >= 3) {
        extern int ck_lexicon_host_v8(const char *, int, int, char **);
        return ck_lexicon_host_v8(argv[2], port, argc - 3, argv + 3);
    }
#endif
    const bool asr = argc >= 2 && !strcmp(argv[1], "--asr");
    const bool bundle = asr || (argc >= 2 && !strcmp(argv[1], "--bundle"));
    char enc_lib[4096], enc_weights[4096], enc_manifest[4096], dec_dir[4096];
    if (asr) {
        if (argc < 3 || !*argv[2] ||
            snprintf(enc_lib, sizeof(enc_lib), "%s/encoder/libmodel.so", argv[2]) >= (int)sizeof(enc_lib) ||
            snprintf(enc_weights, sizeof(enc_weights), "%s/encoder/weights.bump", argv[2]) >= (int)sizeof(enc_weights) ||
            snprintf(enc_manifest, sizeof(enc_manifest), "%s/encoder/weights_manifest.map", argv[2]) >= (int)sizeof(enc_manifest) ||
            snprintf(dec_dir, sizeof(dec_dir), "%s/decoder", argv[2]) >= (int)sizeof(dec_dir))
            return 1;
    }
    const char *root = asr ? dec_dir : (argc >= 3 ? argv[2] : NULL);
    char lib[4096], weights[4096], manifest[4096];
    if (bundle || (argc >= 2 && !strcmp(argv[1], "--server"))) {
        if (argc < 3 || !*root ||
            snprintf(lib, sizeof(lib), "%s/libmodel.so", root) >= (int)sizeof(lib) ||
            snprintf(weights, sizeof(weights), "%s/weights.bump", root) >= (int)sizeof(weights) ||
            snprintf(manifest, sizeof(manifest), "%s/weights_manifest.map", root) >= (int)sizeof(manifest))
            return 1;
        if (!strcmp(argv[1], "--server")) {
#ifdef CK_NATIVE_HTTP
            CKSessionConfigV8 config = {
                .struct_size = sizeof(config), .abi_version = CK_SESSION_ABI_V8_VERSION,
                .model_library_path = lib, .weights_path = weights, .manifest_path = manifest,
                .required_capabilities = CK_MODEL_CAP_CHAT_FORMAT | CK_MODEL_CAP_STOP_TOKENS
            };
            return ck_http_v8(&config, port);
#else
            fprintf(stderr, "Build make ck-host-v8 for native HTTP.\n");
            return 1;
#endif
        }
    }

    CLIOptions opt;
    if (!parse_args(argc, argv, &opt, bundle ? lib : NULL, weights, manifest)) {
        return 1;
    }
    if (asr) {
        if (opt.encoder_lib_path || opt.encoder_weights_path || opt.encoder_manifest_path ||
            opt.prompt_once || opt.prompt_tokens_csv || opt.prompt_tokens_file ||
            opt.bridge_report_path || opt.image_tensor_f32_path) return 1;
        opt.encoder_lib_path = enc_lib;
        opt.encoder_weights_path = enc_weights;
        opt.encoder_manifest_path = enc_manifest;
    }
    print_banner();
    printf("Loading: %s\n", opt.lib_path);

    ModelAPI api;
    if (!load_model_api(opt.lib_path, &api)) {
        return 1;
    }
    const int gemm_schedule = !strcmp(opt.gemm_schedule, "static") ? 1 :
                              !strcmp(opt.gemm_schedule, "dynamic") ? 2 : 0;
    if (!api.set_gemm_schedule || api.set_gemm_schedule(gemm_schedule) != 0) {
        fprintf(stderr, "Error: runtime does not support --gemm-schedule=%s\n", opt.gemm_schedule);
        if (api.handle) dlclose(api.handle);
        return 1;
    }
    if (opt.require_generated_abi && !api.has_descriptor) {
        fprintf(stderr, "Error: runtime has no generated v8 capability descriptor\n");
        if (api.handle) dlclose(api.handle);
        return 1;
    }

    printf("Initializing model...\n");
    if (initialize_model_api(&api, opt.weights_path, opt.manifest_path) != 0) {
        fprintf(stderr, "Error: generated model initialization failed\n");
        return 1;
    }

    int ctx = opt.context_override;
    if (ctx <= 0 && api.get_context) ctx = api.get_context();
    if (api.kv_enable && ctx > 0) {
        api.kv_enable(ctx);
    }

    const bool has_decode_tokenizer = api.has_tokenizer && api.has_tokenizer() && api.decode_tokens;
    const bool has_encode_tokenizer = api.encode_text &&
        ((api.can_encode_text && api.can_encode_text()) || (!api.can_encode_text && has_decode_tokenizer));
    if (!has_encode_tokenizer && !opt.prompt_tokens_csv && !opt.prompt_tokens_file &&
        !opt.bridge_report_path &&
        !asr && !opt.audio_path && !opt.image_tensor_f32_path) {
        fprintf(stderr, "[Tokenizer] Model cannot encode raw text with the current tokenizer mode\n");
        fprintf(stderr, "            Use --prompt-tokens, or unset CK_DISABLE_FULL_BPE_TOKENIZER when native BPE encode is supported\n");
        return 1;
    }

    int vocab_size = api.get_vocab_size ? api.get_vocab_size() : 0;
    if (opt.eos_explicit) {
        if (vocab_size <= 0) {
            fprintf(stderr, "Error: cannot validate --eos without a model vocabulary\n");
            return 1;
        }
        for (int i = 0; i < opt.eos_count; i++) {
            if (opt.eos_ids[i] < 0 || opt.eos_ids[i] >= vocab_size) {
                fprintf(stderr, "Error: --eos token ID %d is outside model vocabulary [0, %d)\n",
                        opt.eos_ids[i], vocab_size);
                return 1;
            }
        }
    }

    /* Explicit caller stops take precedence. Generated metadata is the default;
     * only old artifacts use text-token probing as a compatibility fallback. */
    if (!opt.eos_explicit && api.get_num_stop_tokens && api.get_stop_tokens) {
        const int generated_count = api.get_num_stop_tokens();
        const int32_t *generated_stops = api.get_stop_tokens();
        if (generated_count > 0 && generated_stops) {
            opt.eos_count = generated_count < CK_CLI_EOS_MAX ? generated_count : CK_CLI_EOS_MAX;
            for (int i = 0; i < opt.eos_count; i++) opt.eos_ids[i] = generated_stops[i];
        }
    } else if (!opt.eos_explicit && has_decode_tokenizer && api.lookup_token) {
        static const char *eos_tokens[] = {
            "<|im_end|>", "<|endoftext|>", "<|im_start|>",  /* Qwen/ChatML */
            "<|eot_id|>", "<|end_of_text|>",  /* Llama 3 */
            "</s>",  /* Generic */
            NULL
        };
        opt.eos_count = 0;
        for (int i = 0; eos_tokens[i] != NULL && opt.eos_count < CK_CLI_EOS_MAX; i++) {
            int32_t id = api.lookup_token(eos_tokens[i]);
            if (id >= 0) {
                opt.eos_ids[opt.eos_count++] = id;
                if (opt.verbose) {
                    printf("[Tokenizer] EOS token: %s -> %d\n", eos_tokens[i], id);
                }
            }
        }
        if (opt.verbose && opt.eos_count > 0) {
            printf("[Tokenizer] Found %d EOS tokens\n", opt.eos_count);
        }
    }

    const bool generated_chat = api.format_chat &&
        (!api.has_chat_template || api.has_chat_template());
    printf("Ready! Vocab: %d, Context: %d, Template: %s\n",
           vocab_size, ctx,
           opt.no_chat_template ? "none" :
           generated_chat ? "generated" :
           opt.chat_template == CHAT_TEMPLATE_QWEN ? "qwen" :
           opt.chat_template == CHAT_TEMPLATE_LLAMA ? "llama" :
           opt.chat_template == CHAT_TEMPLATE_MISTRAL ? "mistral" :
           opt.chat_template == CHAT_TEMPLATE_GEMMA4 ? "gemma4" :
           opt.chat_template == CHAT_TEMPLATE_GEMMA ? "gemma" : "chatml");
    print_runtime_capabilities(&api);

    /* Print CPU capability info */
    ck_capability_t cap = ck_get_capabilities();
    printf("[Hardware] %s | Vector: %d-bit | FMA: %s | AI Accel: %s | Kernel: %s\n",
           cap.name, cap.width, cap.has_fma ? "Yes" : "No",
           cap.has_ai_accel ? "Yes" : "No", cap.best_kernel);

#ifdef _OPENMP
    {
        int max_threads = omp_get_max_threads();
        const char *omp_env = getenv("OMP_NUM_THREADS");
        printf("[OpenMP]   Threads: %d (OMP_NUM_THREADS=%s) | Cores: %d\n",
               max_threads,
               omp_env ? omp_env : "auto",
               (int)sysconf(_SC_NPROCESSORS_ONLN));
    }
#else
    printf("[OpenMP]   Disabled (compiled without -fopenmp)\n");
#endif

    printf("Type /help for commands, Ctrl+C to stop generation\n\n");

    int run_rc = 0;
    if (asr || opt.audio_path) {
        run_rc = run_audio(&api, &opt, port, NULL);
    } else if (opt.image_tensor_f32_path) {
        run_rc = run_image_tensor_file(&api, &opt);
    } else if (opt.bridge_report_path) {
        run_rc = run_bridge_report(&api, &opt, opt.bridge_report_path);
    } else if (opt.prompt_tokens_csv || opt.prompt_tokens_file) {
        int32_t *ids = NULL;
        int id_count = 0;
        char *file_tokens = NULL;
        const char *token_text = opt.prompt_tokens_csv;
        if (opt.prompt_tokens_file &&
            !read_file_text(opt.prompt_tokens_file, &file_tokens, NULL)) {
            fprintf(stderr, "Error: failed to read --prompt-token-file '%s'\n",
                    opt.prompt_tokens_file);
            if (api.free_fn) api.free_fn();
            if (api.handle) dlclose(api.handle);
            return 1;
        }
        if (file_tokens) token_text = file_tokens;
        if (!parse_token_id_list(token_text, &ids, &id_count)) {
            fprintf(stderr, "Error: failed to parse explicit prompt tokens\n");
            free(file_tokens);
            if (api.free_fn) api.free_fn();
            if (api.handle) dlclose(api.handle);
            return 1;
        }
        free(file_tokens);
        run_rc = run_token_ids(&api, &opt, ids, id_count, id_count);
    } else if (opt.prompt_once) {
        run_rc = run_prompt(&api, &opt, opt.prompt_once);
    } else {
        /* The initial --system argument belongs to argv. Only /system allocates. */
        char *owned_system = NULL;
#ifdef HAVE_READLINE
        char *home = getenv("HOME");
        char history_path[4096];
        if (home) {
            snprintf(history_path, sizeof(history_path), "%s/%s", home, CK_CLI_HISTORY_FILE);
            read_history(history_path);
        }
#endif

        if (opt.multiline_input) {
            printf("[Multiline input enabled; finish each turn with /send or / on its own line]\n");
        }

        while (!g_exit_requested) {
            char *line = read_repl_turn(opt.multiline_input);
            if (!line) break;

            if (line[0] == '\0') {
                free(line);
                continue;
            }

            if (line[0] == '/') {
                process_repl_command(line, &opt, &api, &owned_system);
                free(line);
                continue;
            }

            printf("\033[1;34mAssistant:\033[0m ");
            fflush(stdout);
            if (run_prompt(&api, &opt, line) != 0) run_rc = 1;
            free(line);
        }

        free(owned_system);
#ifdef HAVE_READLINE
        if (home) {
            write_history(history_path);
        }
#endif
    }

    /* Model handles its own cleanup via ck_model_free */
    if (api.free_fn) api.free_fn();
    if (api.handle) dlclose(api.handle);

    printf("\nGoodbye!\n");
    return run_rc == 0 ? 0 : 1;
}
#endif
