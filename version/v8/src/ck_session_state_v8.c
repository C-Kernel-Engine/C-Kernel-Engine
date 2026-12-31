/* Checkpoints and two-slot execution share the session generation lock.
 * Use generated capabilities and handles for every model state transition.
 * Request scheduling and transport belong to callers of the session ABI.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdlib.h>
#include "ck_session_internal_v8.h"
#include "ck_session_batch_ticket_v8.h"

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

static int restore_checkpoint(CKSessionV8 *session,
                                     const void *snapshot,
                                     size_t snapshot_bytes, int expected, CKSessionResidentV8 *out) {
    if (!snapshot) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    int status = checkpoint_lock(session);
    if (status != CK_SESSION_V8_OK) return status;
    if (out && !session->api.get_active_tokens) {
        pthread_mutex_unlock(&session->generation_lock);
        return CK_SESSION_V8_ERROR_CAPABILITY;
    }
    uint64_t handle = session->api.sequence_default();
    status = handle && session->api.checkpoint_restore(
        handle, snapshot, snapshot_bytes) == 0
        ? CK_SESSION_V8_OK : CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    if (status == CK_SESSION_V8_OK) {
        session->resident_ticket[0] = 0;
        session->checkpoint_ready = 1;
        if (out && session->api.get_active_tokens() != expected) {
            session->checkpoint_ready = 0;
            status = CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
        } else if (out) {
            session->resident_ticket[0] = ++session->state_generation;
            *out = (CKSessionResidentV8){.generation=session->resident_ticket[0], .position=expected};
        }
    }
    pthread_mutex_unlock(&session->generation_lock);
    return status;
}

int ck_session_v8_checkpoint_restore(CKSessionV8 *session, const void *snapshot, size_t bytes) {
    return restore_checkpoint(session, snapshot, bytes, 0, NULL);
}

int ck_session_v8_checkpoint_resume(CKSessionV8 *session, const void *snapshot,
                                    size_t bytes, int position, CKSessionResidentV8 *out) {
    if (position <= 0 || !out) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    *out = (CKSessionResidentV8){0};
    return restore_checkpoint(session, snapshot, bytes, position, out);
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
