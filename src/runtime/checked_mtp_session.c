/* The generated prefix library links this host. Proposals and verification
 * run through checked C entries. The caller decides how many tokens it consumed. */
#include "ck_mtp_session.h"
#include <string.h>

extern int ck_greedy_prefix(uint8_t *, size_t);

static int fits(size_t bytes, size_t offset, size_t count, size_t stride)
{
    return offset % stride == 0 && offset <= bytes && count <= (bytes - offset) / stride;
}

unsigned ck_mtp_capabilities_v1(const ck_mtp_session_v1 *s)
{
    if (!s || !s->draft || !s->block || !s->verify || s->block == s->verify ||
        (uintptr_t)s->block % 4 || (uintptr_t)s->verify % 4 ||
        !s->width || !s->vocab || s->vocab > INT32_MAX || !s->steps ||
        s->steps >= INT32_MAX / 2 || s->steps > s->capacity ||
        s->width > SIZE_MAX / sizeof(float) / s->steps ||
        s->vocab > SIZE_MAX / sizeof(uint16_t) / (s->steps + 1) ||
        !fits(s->block_bytes, s->anchor, 1, 4) ||
        !fits(s->block_bytes, s->candidate, 1, 4) ||
        !fits(s->block_bytes, s->predecessor, s->width, 4) ||
        !fits(s->block_bytes, s->feedback, s->width, 4) ||
        !fits(s->verify_bytes, s->target, s->vocab * (s->steps + 1), 2) ||
        !fits(s->verify_bytes, s->packet, s->steps + 1, 4) ||
        !fits(s->verify_bytes, s->accepted, 1, 4) || !fits(s->verify_bytes, s->bonus, 1, 4))
        return 0;
    return CK_MTP_DRAFT | CK_MTP_GREEDY_VERIFY | CK_MTP_DRAFT_TRANSACTION;
}

static int step(ck_mtp_session_v1 *s, size_t pos, int32_t token, const float *hidden)
{
    if (token < 0 || (size_t)token >= s->vocab || pos >= s->capacity || !hidden)
        return -1;
    memcpy(s->block + s->anchor, &token, sizeof(token));
    memmove(s->block + s->predecessor, hidden, s->width * sizeof(float));
    return s->draft(s->block, s->block_bytes, pos);
}

int ck_mtp_advance_v1(ck_mtp_session_v1 *s, int32_t token, const float *hidden, size_t elements)
{
    if (!ck_mtp_capabilities_v1(s) || s->pending || elements != s->width ||
        step(s, s->position, token, hidden))
        return -1;
    s->position++;
    return 0;
}

int ck_mtp_propose_v1(ck_mtp_session_v1 *s, int32_t token, const float *hidden,
                      size_t elements, size_t count)
{
    if (!ck_mtp_capabilities_v1(s) || s->pending || elements != s->width ||
        !count || count > s->steps || s->position > s->capacity - count)
        return -1;
    int32_t *packet = (int32_t *)(s->verify + s->packet);
    for (size_t i = 0; i < count; ++i) {
        if (step(s, s->position + i, token, hidden))
            return -1;
        memcpy(&token, s->block + s->candidate, sizeof(token));
        packet[i + 1] = token;
        hidden = (const float *)(s->block + s->feedback);
    }
    packet[0] = (int32_t)count;
    s->pending = count;
    return 0;
}

int ck_mtp_verify_v1(ck_mtp_session_v1 *s, const uint16_t *target, size_t elements)
{
    if (!ck_mtp_capabilities_v1(s) || !s->pending || s->pending > s->steps || s->verified ||
        !target || elements != (s->pending + 1) * s->vocab)
        return -1;
    memmove(s->verify + s->target, target, elements * sizeof(*target));
    if (ck_greedy_prefix(s->verify, s->verify_bytes))
        return -1;
    int32_t n = *(int32_t *)(s->verify + s->accepted);
    if (n < 0 || (size_t)n > s->pending)
        return -1;
    int32_t *packet = (int32_t *)(s->verify + s->packet);
    memmove(packet, packet + 1, (size_t)n * sizeof(*packet));
    memcpy(&packet[n], s->verify + s->bonus, sizeof(*packet));
    s->verified = (size_t)n + 1;
    return 0;
}

void ck_mtp_cancel_v1(ck_mtp_session_v1 *s)
{
    if (s)
        s->pending = s->verified = 0;
}

int ck_mtp_commit_v1(ck_mtp_session_v1 *s, size_t consumed, const float *rows, size_t elements)
{
    if (!ck_mtp_capabilities_v1(s) || !consumed || consumed > s->verified ||
        consumed - 1 > s->steps || s->position > s->capacity ||
        consumed > s->capacity - s->position || elements != (consumed - 1) * s->width ||
        (elements && !rows))
        return -1;
    /* The anchor already used an authoritative predecessor. Rebuild the
     * accepted input pairs, leaving the last consumed token as next anchor.
     * Publish the logical KV boundary only after every call succeeds. */
    const int32_t *packet = (const int32_t *)(s->verify + s->packet);
    for (size_t i = 1; i < consumed; ++i)
        if (step(s, s->position + i, packet[i - 1], rows + (i - 1) * s->width))
            return -1;
    s->position += consumed;
    ck_mtp_cancel_v1(s);
    return 0;
}
