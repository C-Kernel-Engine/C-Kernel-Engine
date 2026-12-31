#ifndef CK_SESSION_V8_H
#define CK_SESSION_V8_H

#include <stddef.h>
#include <stdint.h>

#include "ck_model_abi_v8.h"
#include "ck_serving_v8.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CK_SESSION_ABI_V8_VERSION UINT32_C(1)

typedef struct CKSessionV8 CKSessionV8;

/* v1 ownership and concurrency contract:
 * - The caller owns all request strings, output buffers, and callback user_data.
 *   Keep them alive until the synchronous call returns; the session retains none.
 * - A token callback runs synchronously inside generate. Its utf8_text pointer is
 *   borrowed only for that callback invocation. Copy it before returning if needed.
 * - The host must serialize encode, decode, format_chat, generate, and reset with
 *   one another. Current generated-model state is not certified for concurrent
 *   generation by separate sessions in one process.
 * - cancel may be called from another thread while generate runs. It requests a
 *   cooperative stop; only generate returning acknowledges that native work has
 *   finished. A slow kernel can delay that return. Do not release request buffers,
 *   callback user_data, or session storage on the strength of cancel returning.
 * - Quiesce all other callers before close; close is not a concurrent free API.
 *   The pointer returned by last_error is session-owned and becomes invalid after
 *   another session call or close.
 */

enum CKSessionStatusV8 {
    CK_SESSION_V8_OK = 0,
    CK_SESSION_V8_ERROR_INVALID_ARGUMENT = -1,
    CK_SESSION_V8_ERROR_ABI = -2,
    CK_SESSION_V8_ERROR_LOAD = -3,
    CK_SESSION_V8_ERROR_INIT = -4,
    CK_SESSION_V8_ERROR_CAPABILITY = -5,
    CK_SESSION_V8_ERROR_BUSY = -6,
    CK_SESSION_V8_ERROR_RUNTIME = -7,
    CK_SESSION_V8_ERROR_BUFFER_TOO_SMALL = -8,
    CK_SESSION_V8_ERROR_CANCELLED = -9
};

enum CKSessionStopReasonV8 {
    CK_SESSION_STOP_NONE = 0,
    CK_SESSION_STOP_EOS = 1,
    CK_SESSION_STOP_TOKEN_LIMIT = 2,
    CK_SESSION_STOP_CANCELLED = 3,
    CK_SESSION_STOP_CALLBACK = 4,
    CK_SESSION_STOP_RUNTIME_ERROR = 5
};

enum CKSessionRequestFlagsV8 {
    CK_SESSION_REQUEST_RAW_PROMPT = UINT32_C(1) << 0,
    CK_SESSION_REQUEST_IGNORE_EOS = UINT32_C(1) << 1,
    CK_SESSION_REQUEST_TIMESTAMPS = UINT32_C(1) << 2,
    /* Requests reset generated recurrent/KV state by default. Continuation
     * requires RAW_PROMPT, a completed prior forward or successful restore,
     * and a raw suffix whose exact token IDs are bound by the caller to the
     * saved prefix. Multi-token continuation additionally requires a loaded
     * provider that exports a checked append alignment and minimum prefix.
     * Existing position + suffix + output reservation must fit the context;
     * unsupported cuts and overflow are rejected before mutation. */
    CK_SESSION_REQUEST_CONTINUE_STATE = UINT32_C(1) << 3,
    /* Fail the request instead of silently truncating a prompt that does not
     * fit the remaining context budget. Serving layers set this so their
     * admission policy can never be bypassed by the native truncation
     * fallback. */
    CK_SESSION_REQUEST_REJECT_PROMPT_TRUNCATION = UINT32_C(1) << 4
};

typedef struct CKSessionConfigV8 {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *model_library_path;
    const char *weights_path;
    const char *manifest_path;
    int32_t context_length;
    int32_t num_threads;
    uint64_t required_capabilities;
    uint64_t reserved[8];
} CKSessionConfigV8;

typedef struct CKSessionGenerateRequestV8 {
    uint32_t struct_size;
    uint32_t abi_version;
    const char *system_text;
    const char *user_text;
    int32_t max_tokens;
    /* Sampling is a host policy applied after the generated model's mandatory
     * generation policy (for example Whisper timestamp masking). */
    float temperature;
    float top_p;
    uint32_t flags;
    uint32_t reserved0;
    uint64_t reserved[8];
} CKSessionGenerateRequestV8;

typedef struct CKSessionGenerateResultV8 {
    uint32_t struct_size;
    uint32_t abi_version;
    int32_t prompt_tokens;
    int32_t generated_tokens;
    int32_t stop_reason;
    int32_t reserved0;
    double prefill_time_ms;
    double decode_time_ms;
    uint64_t reserved[8];
} CKSessionGenerateResultV8;

/* Read-only progress for the current or most recently completed generate.
 * Safe to query from another thread while generate runs, like cancel. A
 * completed layer means all its generated prefill operations returned for
 * the current chunk; it is not a count of completed prompt tokens.
 * chunk_start_position identifies that chunk's absolute starting position.
 * Older model libraries may not publish layer progress, in which case
 * total_layers remains zero. */
enum CKSessionProgressPhaseV8 {
    CK_SESSION_PROGRESS_IDLE = 0,
    CK_SESSION_PROGRESS_PREFILL = 1,
    CK_SESSION_PROGRESS_DECODE = 2,
    CK_SESSION_PROGRESS_COMPLETE = 3
};

typedef struct CKSessionProgressV8 {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t request_serial;
    int32_t phase;
    int32_t completed_layers;
    int32_t total_layers;
    int32_t chunk_tokens;
    int32_t chunk_start_position;
} CKSessionProgressV8;

/* Return zero to continue generation. A non-zero result requests a clean stop. */
typedef int (*ck_session_token_callback_v8)(
    void *user_data,
    int32_t token_id,
    const char *utf8_text,
    size_t utf8_length,
    int32_t sequence_index);

uint32_t ck_session_v8_get_abi_version(void);

int ck_session_v8_open(
    const CKSessionConfigV8 *config,
    CKSessionV8 **session_out);

void ck_session_v8_close(CKSessionV8 *session);

int ck_session_v8_get_model_descriptor(
    const CKSessionV8 *session,
    CKModelRuntimeDescriptorV8 *descriptor,
    size_t descriptor_size);

/* Size-query convention: pass output=NULL/capacity=0 to receive the required
 * element or byte count. The returned count excludes a text NUL terminator. */
int ck_session_v8_encode(
    CKSessionV8 *session,
    const char *text,
    int32_t *output,
    int32_t capacity);

/* Optional complete tokenizer output into caller storage. A capability error
 * selects legacy admission. When the bounded tokenizer cannot supply a
 * complete result, the caller can use the size query to diagnose overflow. */
int ck_session_v8_encode_prompt_ids(
    CKSessionV8 *session,
    const char *text,
    int32_t *output,
    int32_t capacity);

/* Compatibility path for generated tokenizers with an independent full
 * count entry. Reject truncated results and models without that entry. */
int ck_session_v8_encode_counted(CKSessionV8 *session, const char *text,
                                  int32_t *output, int32_t capacity);

int ck_session_v8_decode(
    CKSessionV8 *session,
    const int32_t *tokens,
    int32_t token_count,
    char *output,
    int32_t capacity);

/* Stop IDs from the actually loaded generated model. NULL output queries the
 * count; a caller buffer smaller than that count is rejected. */
int ck_session_v8_get_stop_token_ids(
    CKSessionV8 *session, int32_t *output, int32_t capacity);

/* Immutable generated tool adapter, or NULL if absent or incompatible. */
const CKServingV1 *ck_session_v8_serving(CKSessionV8 *session);
const char *ck_session_v8_tool_protocol(CKSessionV8 *session);

/* Optional generated formatter. Turns alternate user/assistant and end
 * on a user. Size query excludes the trailing NUL. */
int ck_session_v8_format_turns(CKSessionV8 *session, const char *system,
                               const char *const *turns, int count, char *output, int capacity);

int ck_session_v8_format_chat(
    CKSessionV8 *session,
    const char *system_text,
    const char *user_text,
    char *output,
    int32_t capacity);

int ck_session_v8_generate(
    CKSessionV8 *session,
    const CKSessionGenerateRequestV8 *request,
    ck_session_token_callback_v8 callback,
    void *user_data,
    CKSessionGenerateResultV8 *result);

/* Same request and sampling contract as generate, with exact caller-supplied
 * prompt IDs. Requires RAW_PROMPT; IDs are copied before execution. This is
 * the continuation path when a rendered suffix is not independently
 * round-trippable through text tokenization. */
int ck_session_v8_generate_ids(
    CKSessionV8 *session,
    const CKSessionGenerateRequestV8 *request,
    const int32_t *prompt_ids, int32_t prompt_id_count,
    ck_session_token_callback_v8 callback,
    void *user_data,
    CKSessionGenerateResultV8 *result);

/* Optional serialized, exact-ID text path. Start with generation=position=0.
 * For strict extensions supply the last successful pair and CONTINUE_STATE.
 * Both fields are checked under the session lock before any suffix executes.
 * On success position counts evaluated IDs only. decode_rows counts prompt
 * rows run through decode to reach a legal append split (or the entire suffix
 * when the bundle has no certified batched append). Never persist this handle. */
typedef struct CKSessionResidentV8 {
    uint64_t generation;
    int32_t position;
    int32_t decode_rows;
    uint32_t slot;
} CKSessionResidentV8;

/* Reserve one or two additional generated sequence arenas once, before use.
 * Slot zero is the default arena. needed_bytes excludes that existing arena. */
int ck_session_v8_enable_resident_slots(CKSessionV8 *session, uint32_t slots,
                                         size_t budget, size_t *needed_bytes);

/* A rewind is only legal when the generated model explicitly supports it.
 * Keep the original ticket intact and supply the exact shared prefix length
 * plus at least one new ID. The caller owns exact ID and owner checks. */
int ck_session_v8_can_rewind_prefix(const CKSessionV8 *session);
int ck_session_v8_generate_prefix_ids(
    CKSessionV8 *session, const CKSessionGenerateRequestV8 *request,
    int32_t keep, const int32_t *suffix, int32_t count,
    ck_session_token_callback_v8 callback, void *user_data,
    CKSessionGenerateResultV8 *result, CKSessionResidentV8 *resident);

int ck_session_v8_generate_resident_ids(
    CKSessionV8 *session, const CKSessionGenerateRequestV8 *request,
    const int32_t *prompt_ids, int32_t prompt_id_count,
    ck_session_token_callback_v8 callback, void *user_data,
    CKSessionGenerateResultV8 *result, CKSessionResidentV8 *resident);

/* One already-preprocessed visual block between exact rendered token segments.
 * Buffers remain caller-owned and immutable until generate_visual returns.
 * prefix_float_count must equal prefix_tokens * prefix_width (including any
 * circuit-declared deep-stack slices). Grid dimensions describe merged visual
 * rows. text_position is explicit; no position policy is guessed here.
 * This is fresh-request execution, not append or a checkpoint-compatible path.
 * Upload decoding and encoder execution are separate from this session entry. */
typedef struct CKSessionVisualInputV8 {
    uint32_t struct_size;
    uint32_t abi_version;
    const int32_t *tokens_before;
    int32_t tokens_before_count;
    const float *prefix;
    uint64_t prefix_float_count;
    int32_t prefix_tokens;
    int32_t prefix_width;
    /* Positive dimensions for M-RoPE; both zero for a declared linear model.
     * For linear positions, text_position is tokens_before_count + prefix_tokens. */
    int32_t grid_x;
    int32_t grid_y;
    int32_t text_position;
    const int32_t *tokens_after;
    int32_t tokens_after_count;
} CKSessionVisualInputV8;

/* Requires a newly generated visual-width contract and segmented-grid entry.
 * RAW_PROMPT and a positive output budget are required. CONTINUE_STATE and
 * timestamps are rejected. Invalid inputs leave native state untouched;
 * failed/cancelled native execution resets state. HTTP capability stays off
 * until the encoder, upload and session path is independently certified. */
int ck_session_v8_generate_visual(CKSessionV8 *session,
    const CKSessionGenerateRequestV8 *request,
    const CKSessionVisualInputV8 *visual,
    ck_session_token_callback_v8 callback, void *user_data,
    CKSessionGenerateResultV8 *result);

/* Process exact token IDs to a completed, checkpointable prefill boundary.
 * The host owns the IDs and serializes this call with generate/save/restore.
 * A fresh call resets state; CONTINUE requires a successful prior prefill or
 * restore. The resulting position must satisfy the loaded provider's append
 * minimum and alignment. `reserved_tokens` covers the later suffix and output
 * budget. Every rejected argument leaves state untouched. A failed native
 * execution resets the affected state and clears checkpoint readiness.
 * This API emits no logits or sampled tokens. */
enum CKSessionPrefillFlagsV8 {
    CK_SESSION_PREFILL_CONTINUE_STATE = UINT32_C(1) << 0
};
int ck_session_v8_prefill_ids(CKSessionV8 *session,
                              const int32_t *tokens, int32_t token_count,
                              int32_t reserved_tokens, uint32_t flags);
int ck_session_v8_prefill_contract(CKSessionV8 *session,
                                   int32_t *minimum_prefix,
                                   int32_t *alignment,
                                   int32_t *row_group);

void ck_session_v8_cancel(CKSessionV8 *session);
int ck_session_v8_get_progress(CKSessionV8 *session, CKSessionProgressV8 *progress);
int ck_session_v8_reset(CKSessionV8 *session);
const char *ck_session_v8_last_error(const CKSessionV8 *session);

/* Checkpoint the default sequence at a completed forward boundary. These
 * calls serialize with generate/reset and return BUSY while either is active.
 * Storage is caller-owned and must meet the reported alignment and size.
 * A restore is valid only for the same loaded model instance. The caller must
 * bind the snapshot to exact rendered token IDs and execution policy; these
 * APIs do not save logits, sampler state or any HTTP request state. A failed
 * or cancelled forward must be reset before saving another checkpoint. */
int ck_session_v8_checkpoint_requirements(CKSessionV8 *session,
                                          size_t *bytes, size_t *alignment);
int ck_session_v8_checkpoint_save(CKSessionV8 *session,
                                  void *snapshot, size_t snapshot_bytes);
/* Restore the default sequence from a complete generated checkpoint and
 * issue a fresh resident ticket only if its evaluated cursor matches. */
int ck_session_v8_checkpoint_resume(CKSessionV8 *session, const void *snapshot,
                                    size_t bytes, int position, CKSessionResidentV8 *out);
int ck_session_v8_checkpoint_restore(CKSessionV8 *session,
                                     const void *snapshot,
                                     size_t snapshot_bytes);

/* Optional bounded two-slot decode mode. This mode owns the generated model
 * until close and is mutually exclusive with generate/reset. Both prompts are
 * prefilled independently using token IDs supplied by the caller. A step
 * advances each ready, uncancelled slot at most once; when both are eligible
 * it calls the generated two-row entry, otherwise ordinary single-row decode.
 * Cancellation is sampled at the next step boundary: a request made during a
 * native kernel can still allow that in-flight step to finish. On success,
 * advanced_mask identifies exactly which slots advanced. On a native error,
 * advancement is unknown and both slots are poisoned until individually reset.
 * All functions except request_cancel must
 * be serialized by the host; cancellation is thread-safe. This is a native
 * scheduling primitive, not an HTTP admission queue.
 * The legacy whole-prompt prefill is synchronous and has no ticket until it
 * returns. The staged decode-replay prefill below has a ticket before work.
 */
/* max_extra_bytes is a mandatory admission budget for two state arenas plus
 * the batch workspace. needed_bytes reports that requirement even when the
 * budget is too small; alignment padding is handled by the allocator. */
int ck_session_v8_batch2_enable(CKSessionV8 *session, size_t max_extra_bytes,
                                size_t *needed_bytes);
int ck_session_v8_batch2_prefill(CKSessionV8 *session, uint32_t slot,
                                const int32_t *tokens, int32_t count,
                                float *logits, uint64_t *ticket_out);
/* Staged prefill reserves a slot and publishes its ticket before model work.
 * Append replays at most count tokens through the generated single-token
 * decoder. The caller chooses a bounded count and may schedule another ready
 * slot between calls. Logits are scratch until the full prompt is consumed;
 * the slot becomes decode-eligible only after exactly total_tokens tokens.
 * Cancellation is observed between token calls, not inside a kernel. A
 * cancelled or failed partial prefill must be reset before slot reuse.
 * scratch_logits must point to vocab_size writable floats, remain valid for
 * the duration of the call, and not alias native model or sequence memory.
 * consumed_out is updated after each completed token; it is unchanged when
 * validation or a previously requested cancellation rejects the call.
 * Decode replay can differ numerically from the generated batched prefill
 * path; callers must certify their selected artifact before using this mode.
 * This ABI does not perform mixed prefill/decode projection batching. */
/* Suspend removes a completed lane from scheduling without copying or
 * resetting its arena. Resume requires its original ticket, actual evaluated
 * position and a strict extension. The caller verifies prompt identity.
 * Resume issues a new cancellation ticket. Reset discards a suspended lane. */
int ck_session_v8_batch2_suspend(CKSessionV8 *session, uint32_t slot,
                                 uint64_t ticket, int32_t position);
int ck_session_v8_batch2_resume(CKSessionV8 *session, uint32_t slot,
                                uint64_t previous_ticket, int32_t position,
                                int32_t new_total, uint64_t *ticket_out);
/* Caller verifies owner and exact token IDs. Position is the original
 * suspended boundary. Retain at least one ID and supply a nonempty suffix.
 * Shortening requires generated full-KV rewind, never recurrent truncation. */
int ck_session_v8_batch2_resume_prefix(CKSessionV8 *session, uint32_t slot,
                                uint64_t previous_ticket, int32_t position,
                                int32_t keep, int32_t new_total, uint64_t *ticket_out);
int ck_session_v8_batch2_prefill_begin(CKSessionV8 *session, uint32_t slot,
                                      int32_t total_tokens,
                                      uint64_t *ticket_out);
int ck_session_v8_batch2_prefill_append(CKSessionV8 *session, uint32_t slot,
                                       uint64_t ticket, const int32_t *tokens,
                                       int32_t count, float *scratch_logits,
                                       int32_t *consumed_out);
/* Opt-in map-resolved prefill arithmetic for a standalone staged row.
 * Requires an exported phase entry and ungrouped append contract; otherwise
 * returns CAPABILITY before changing either sequence. */
int ck_session_v8_batch2_prefill_append_phase(
    CKSessionV8 *session, uint32_t slot, uint64_t ticket,
    const int32_t *tokens, int32_t count, float *scratch_logits,
    int32_t *consumed_out);
/* Read-only loaded-model capability bits: 1 = standalone phase append,
 * 2 = phase-aware mixed row. Negative values are session errors. */
int ck_session_v8_batch2_phase_capabilities(CKSessionV8 *session);
int ck_session_v8_batch2_step(CKSessionV8 *session, const int32_t tokens[2],
                             float *const logits[2], uint32_t *advanced_mask);
/* Opt-in one-row mixed step: one ready decode slot and one staged prefill slot
 * enter the same generated batch2 call. prefill_slot identifies which token
 * comes from the staged prompt; tickets[slot] must match each live generation.
 * Both rows use their own sequence handle and current position. On success,
 * advanced_mask is 3 and consumed_out is the staged prompt's cumulative token
 * count. A pre-execution cancellation returns CANCELLED with no advancement.
 * A runtime error may leave advancement unknown and poisons both slots; reset
 * both before reuse. Cancellation during generated execution is acknowledged
 * only after that call returns, so successful work is reported before reset.
 * This is one prefill token plus one decode token, not a multi-row chunk. */
int ck_session_v8_batch2_mixed_step(CKSessionV8 *session,
                                    const int32_t tokens[2],
                                    const uint64_t tickets[2],
                                    uint32_t prefill_slot,
                                    float *const logits[2],
                                    uint32_t *advanced_mask,
                                    int32_t *consumed_out);
/* Separate opt-in semantics: the staged row uses the generated prefill-phase
 * local stages. An older model without the matching entry returns CAPABILITY
 * before either sequence advances. The decode-replay ABI above is unchanged. */
int ck_session_v8_batch2_mixed_step_prefill_phase(
    CKSessionV8 *session, const int32_t tokens[2],
    const uint64_t tickets[2], uint32_t prefill_slot,
    float *const logits[2], uint32_t *advanced_mask,
    int32_t *consumed_out);
int ck_session_v8_batch2_reset_slot(CKSessionV8 *session, uint32_t slot);
int ck_session_v8_batch2_position(CKSessionV8 *session, uint32_t slot,
                                 int32_t *position_out);
void ck_session_v8_batch2_request_cancel(CKSessionV8 *session, uint64_t ticket);

#ifdef __cplusplus
}
#endif

#endif
