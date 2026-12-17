#ifndef CK_MTP_DECODE_H
#define CK_MTP_DECODE_H

#include <stddef.h>
#include <stdint.h>

/* Single-sequence greedy replay. Both entries append at the supplied position,
 * read only the preceding KV prefix and permit overwriting uncommitted rows.
 * feedback remains valid until the next invocation of the same entry.
 * A conditioned draft consumes (previous target hidden, current token).
 * An independent assistant consumes the same token IDs as its target. */
typedef int (*ck_mtp_step)(void *context, size_t position, int32_t token,
                           const float *previous, int32_t *next, const float **feedback);

typedef struct {
    ck_mtp_step step;
    void *context;
    size_t capacity, vocab, width;
} ck_mtp_decoder;

typedef struct {
    size_t proposed, accepted, corrections, bonuses;
} ck_mtp_stats;

/* depth=0 runs the target alone. Output and stats are valid only on success.
 * Each call begins at position zero. The caller supplies disjoint buffers,
 * separate decoder state, and identical token semantics. */
int ck_mtp_decode(const ck_mtp_decoder *target, const ck_mtp_decoder *draft,
                  int conditioned, size_t depth, const int32_t *prompt, size_t length,
                  int32_t *output, size_t count, ck_mtp_stats *stats);
/* A verifier evaluates anchor followed by proposals[0..rows-2] in causal order.
 * It also processes prompt prefixes in packets of up to 16 rows, even at depth zero.
 * It writes rows IDs and rows * width feedback floats. Its KV storage must
 * allow overwrite of every row following the accepted prefix. */
typedef int (*ck_mtp_verify)(void *context, size_t position, int32_t anchor,
                             const int32_t *proposals, size_t rows,
                             int32_t *ids, float *feedback);

int ck_mtp_decode_batch(const ck_mtp_decoder *target, const ck_mtp_decoder *draft,
                        int conditioned, size_t depth, const int32_t *prompt, size_t length,
                        int32_t *output, size_t count, ck_mtp_stats *stats, ck_mtp_verify verify);

/* Optional per-request controls for greedy continuation. Stop IDs apply to
 * committed target IDs only. A nonzero target_ns_per_token enables a cost
 * comparison over windows of at least eight committed tokens, excluding
 * prefill. The caller supplies a monotonic clock and a matching baseline.
 * emitted includes the stop ID. Output fields are valid only on success. */
typedef struct {
    const int32_t *stop_ids;
    size_t stop_count;
    uint64_t target_ns_per_token;
    uint64_t (*clock_ns)(void);
    size_t emitted, final_depth, fallback_tokens;
} ck_mtp_control;

int ck_mtp_decode_controlled(const ck_mtp_decoder *target, const ck_mtp_decoder *draft,
                             int conditioned, size_t depth, const int32_t *prompt, size_t length,
                             int32_t *output, size_t count, ck_mtp_stats *stats,
                             ck_mtp_verify verify, ck_mtp_control *control);
#endif
