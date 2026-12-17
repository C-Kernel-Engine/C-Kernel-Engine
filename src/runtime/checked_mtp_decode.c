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

int ck_mtp_decode_controlled(const ck_mtp_decoder *t, const ck_mtp_decoder *d, int conditioned,
                  size_t depth, const int32_t *prompt, size_t length,
                  int32_t *output, size_t count, ck_mtp_stats *stats, ck_mtp_verify verify, ck_mtp_control *control)
{
    if (!t || !t->step || !t->vocab || t->vocab > INT32_MAX || !t->width ||
        !prompt || !output || !stats || !length || !count || length > t->capacity ||
        count - 1 > t->capacity - length || depth > SIZE_MAX / sizeof(int32_t) ||
        (conditioned != 0 && conditioned != 1))
        return -1;
    const int adaptive = control && control->target_ns_per_token;
    if (adaptive && (!control->clock_ns || !depth || !verify)) return -1;
    if (control) {
        if (control->stop_count && !control->stop_ids) return -1;
        for (size_t i = 0; i < control->stop_count; ++i)
            if ((size_t)control->stop_ids[i] >= t->vocab) return -1;
    }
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
    int32_t *ids = NULL;
    float *states = NULL;
    /* Bound prompt workspace independently of sequence length. */
    const size_t prompt_chunk = length > 16 ? 16 : length - 1;
    if (verify && (depth || prompt_chunk)) {
        size_t rows = depth + (depth < count);
        if (rows < prompt_chunk) rows = prompt_chunk;
        if (rows > SIZE_MAX / sizeof(*ids) || t->width > SIZE_MAX / sizeof(float) / rows)
            goto fail;
        ids = malloc(rows * sizeof(*ids));
        states = malloc(rows * t->width * sizeof(*states));
        if (!ids || !states)
            goto fail;
    }
    ck_mtp_stats result = {0};
    const float *hidden = NULL, *feedback;
    int32_t anchor = prompt[length - 1], target_id, ignored;
    size_t pos = 0, written = 0;
    while (pos < length - 1) {
        size_t rows = length - 1 - pos;
        if (rows > prompt_chunk) rows = prompt_chunk;
        /* Consume the previous packet's last state before reusing states. */
        if (depth && pos >= shift &&
            run(d, pos - shift, prompt[pos], conditioned ? hidden : NULL, &ignored, &feedback))
            goto fail;
        if (verify && rows > 1) {
            if (verify(t->context, pos, prompt[pos], prompt + pos + 1, rows, ids, states))
                goto fail;
            for (size_t i = 0; i < rows; ++i) {
                if ((size_t)ids[i] >= t->vocab)
                    goto fail;
                if (depth && i && run(d, pos + i - shift, prompt[pos+i],
                                      conditioned ? hidden : NULL, &ignored, &feedback))
                    goto fail;
                hidden = states + i * t->width;
            }
            pos += rows;
        } else {
            if (run(t, pos, prompt[pos], NULL, &target_id, &hidden))
                goto fail;
            pos++;
        }
    }
    size_t window_start = 0, fallback = 0;
    uint64_t start_ns = adaptive ? control->clock_ns() : 0;
    int stopped = 0;
    while (written < count && !stopped) {
        const size_t n = depth < count - written ? depth : count - written;
        feedback = hidden;
        for (size_t i = 0; i < n; ++i) {
            if (run(d, pos + i - shift, i ? packet[i - 1] : anchor,
                    conditioned ? feedback : NULL, &packet[i], &feedback))
                goto fail;
            result.proposed++;
        }
        const size_t rows = n + (n < count - written);
        if (ids && depth) {
            if (verify(t->context, pos, anchor, packet, rows, ids, states))
                goto fail;
            for (size_t i = 0; i < rows; ++i)
                if ((size_t)ids[i] >= t->vocab)
                    goto fail;
        }
        for (size_t i = 0; i < rows; ++i) {
            /* Rebuild accepted pairs with authoritative predecessors. On
             * mismatch only the processed prefix survives. Subsequent calls
             * overwrite stale draft rows before those rows can be read. */
            if (i && (conditioned || i == n) &&
                run(d, pos - shift, anchor, conditioned ? hidden : NULL, &ignored, &feedback))
                goto fail;
            if (ids && depth) {
                target_id = ids[i];
                hidden = states + i * t->width;
            } else if (run(t, pos, anchor, NULL, &target_id, &hidden)) {
                goto fail;
            }
            pos++;
            output[written++] = anchor = target_id;
            if (control) {
                for (size_t j = 0; j < control->stop_count; ++j)
                    if (anchor == control->stop_ids[j]) stopped = 1;
            }
            if (adaptive && !depth) ++fallback;
            if (i == n) {
                if (n)
                    result.bonuses++;
            } else if (packet[i] == target_id) {
                result.accepted++;
            } else {
                result.corrections++;
                break;
            }
            if (stopped) break;
        }
        /* Depth only decreases, so a retired draft never needs its state
         * rebuilt. A rejected suffix costs time but earns no token credit. */
        if (adaptive && depth && !stopped && written < count && written - window_start >= 8) {
            uint64_t now = control->clock_ns();
            if (now < start_ns) goto fail;
            if ((now - start_ns) / (written - window_start) > control->target_ns_per_token)
                depth /= 2;
            window_start = written;
            start_ns = now;
        }
    }
    if (control) {
        control->emitted = written;
        control->final_depth = depth;
        control->fallback_tokens = fallback;
    }
    *stats = result;
    free(states);
    free(ids);
    free(packet);
    return 0;
fail:
    free(states);
    free(ids);
    free(packet);
    return -1;
}

int ck_mtp_decode_batch(const ck_mtp_decoder *t, const ck_mtp_decoder *d, int conditioned,
                        size_t depth, const int32_t *prompt, size_t length,
                        int32_t *output, size_t count, ck_mtp_stats *stats, ck_mtp_verify verify)
{
    return ck_mtp_decode_controlled(t, d, conditioned, depth, prompt, length, output, count,
                                    stats, verify, NULL);
}

int ck_mtp_decode(const ck_mtp_decoder *t, const ck_mtp_decoder *d, int conditioned,
                  size_t depth, const int32_t *prompt, size_t length,
                  int32_t *output, size_t count, ck_mtp_stats *stats)
{
    return ck_mtp_decode_batch(t, d, conditioned, depth, prompt, length, output, count, stats, NULL);
}
