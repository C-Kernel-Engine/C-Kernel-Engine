#include "ck_mtp_decode.h"
#include <stdlib.h>

static int run(const ck_mtp_decoder *d, size_t pos, int32_t token, const float *previous,
               int32_t *next, const float **feedback)
{
    *feedback = NULL;
    *next = -1;
    if (pos >= d->capacity || (size_t)token >= d->vocab ||
        d->step(d->context, pos, token, previous, next, feedback))
        return -1;
    return (size_t)*next < d->vocab && *feedback ? 0 : -1;
}

int ck_mtp_decode(const ck_mtp_decoder *t, const ck_mtp_decoder *d, int conditioned,
                  size_t depth, const int32_t *prompt, size_t length,
                  int32_t *output, size_t count, ck_mtp_stats *stats)
{
    if (!t || !t->step || !t->vocab || t->vocab > INT32_MAX || !t->width ||
        !prompt || !output || !stats || !length || !count || length > t->capacity ||
        count - 1 > t->capacity - length || depth > SIZE_MAX / sizeof(int32_t) ||
        (conditioned != 0 && conditioned != 1))
        return -1;
    const size_t shift = conditioned && depth ? 1 : 0;
    if (depth && (!d || !d->step || d->context == t->context || t->vocab != d->vocab ||
                  length <= shift || (conditioned && t->width != d->width) ||
                  d->capacity < length - shift + (count - 1)))
        return -1;
    for (size_t i = 0; i < length; ++i)
        if ((size_t)prompt[i] >= t->vocab)
            return -1;
    if (depth > count)
        depth = count;
    int32_t *packet = depth ? malloc(depth * sizeof(*packet)) : NULL;
    if (depth && !packet)
        return -1;
    ck_mtp_stats result = {0};
    const float *hidden = NULL, *feedback;
    int32_t anchor = prompt[length - 1], target_id, ignored;
    size_t pos = 0, written = 0;
    for (; pos < length - 1; ++pos) {
        if (depth && pos >= shift &&
            run(d, pos - shift, prompt[pos], conditioned ? hidden : NULL, &ignored, &feedback))
            goto fail;
        if (run(t, pos, prompt[pos], NULL, &target_id, &hidden))
            goto fail;
    }
    while (written < count) {
        const size_t n = depth < count - written ? depth : count - written;
        feedback = hidden;
        for (size_t i = 0; i < n; ++i) {
            if (run(d, pos + i - shift, i ? packet[i - 1] : anchor,
                    conditioned ? feedback : NULL, &packet[i], &feedback))
                goto fail;
            result.proposed++;
        }
        for (size_t i = 0; i <= n && written < count; ++i) {
            /* Rebuild accepted pairs with authoritative predecessors. On
             * mismatch only the processed prefix survives. Subsequent calls
             * overwrite stale draft rows before those rows can be read. */
            if (i && (conditioned || i == n) &&
                run(d, pos - shift, anchor, conditioned ? hidden : NULL, &ignored, &feedback))
                goto fail;
            if (run(t, pos++, anchor, NULL, &target_id, &hidden))
                goto fail;
            output[written++] = anchor = target_id;
            if (i == n) {
                if (n)
                    result.bonuses++;
            } else if (packet[i] == target_id) {
                result.accepted++;
            } else {
                result.corrections++;
                break;
            }
        }
    }
    *stats = result;
    free(packet);
    return 0;
fail:
    free(packet);
    return -1;
}
