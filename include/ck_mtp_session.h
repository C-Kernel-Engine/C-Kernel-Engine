#ifndef CK_MTP_SESSION_H
#define CK_MTP_SESSION_H
#include <stddef.h>
#include <stdint.h>

/* Serialized draft-only session over two verified generated entries. The
 * owner keeps both arenas and libraries alive. Offsets come from the checked
 * execution bindings. No capability here implies target state checkpointing. */
enum {
    CK_MTP_DRAFT = 1,
    CK_MTP_GREEDY_VERIFY = 2,
    CK_MTP_DRAFT_TRANSACTION = 4
};

typedef struct {
    int (*draft)(uint8_t *, size_t, size_t);
    uint8_t *block, *verify;
    size_t block_bytes, verify_bytes, width, vocab, capacity, steps;
    size_t anchor, predecessor, feedback, candidate;
    size_t target, packet, accepted, bonus;
    /* Private state. Zero initialize, then modify only via the API. */
    size_t position, pending, verified;
} ck_mtp_session_v1;

unsigned ck_mtp_capabilities_v1(const ck_mtp_session_v1 *s);
int ck_mtp_advance_v1(ck_mtp_session_v1 *s, int32_t token, const float *hidden, size_t elements);
int ck_mtp_propose_v1(ck_mtp_session_v1 *s, int32_t token, const float *hidden, size_t elements,
                      size_t count);
/* On proposal, packet contains count followed by candidates. On verification
 * success packet[0..verified) contains accepted IDs and the correction/bonus.
 * Treat the packet as read-only until commit or cancel. */
int ck_mtp_verify_v1(ck_mtp_session_v1 *s, const uint16_t *target, size_t elements);
int ck_mtp_commit_v1(ck_mtp_session_v1 *s, size_t consumed, const float *rows, size_t elements);
void ck_mtp_cancel_v1(ck_mtp_session_v1 *s);
#endif
