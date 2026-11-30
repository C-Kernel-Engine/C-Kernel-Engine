/* Greedy RNNT control over two checked generated entries. All model math
 * remains in the predictor and joint circuits. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef int (*ck_rnnt_entry_fn)(uint8_t *arena, size_t bytes);

typedef struct {
    ck_rnnt_entry_fn predictor, joint;
    uint8_t *predictor_arena, *joint_arena;
    size_t predictor_bytes, joint_bytes;
    int32_t *token;
    float *acoustic, *prediction;
    const float *predicted, *scores;
    float *const *state_in;
    const float *const *state_out;
    size_t acoustic_width, predictor_width, vocabulary, state_rows;
} ck_rnnt_bindings;

static int update_prediction(const ck_rnnt_bindings *b, int32_t token)
{
    *b->token = token;
    int status = b->predictor(b->predictor_arena, b->predictor_bytes);
    if (status != 0)
        return status;
    size_t bytes = b->predictor_width * sizeof(float);
    for (size_t i = 0; i < b->state_rows; ++i)
        memcpy(b->state_in[i], b->state_out[i], bytes);
    memcpy(b->prediction, b->predicted, bytes);
    return 0;
}

int ck_rnnt_greedy_decode_v8(const ck_rnnt_bindings *b, const float *frames,
                            size_t frame_count, int32_t blank, size_t max_symbols,
                            int32_t *events, size_t event_capacity,
                            int32_t *scratch, size_t scratch_capacity, size_t *written)
{
    if (!b || !frames || !frame_count || !max_symbols || !events || !scratch || !written ||
        !b->predictor || !b->joint || !b->predictor_arena || !b->joint_arena ||
        !b->predictor_bytes || !b->joint_bytes || !b->token || !b->acoustic ||
        !b->prediction || !b->predicted || !b->scores || !b->state_in || !b->state_out ||
        !b->acoustic_width || !b->predictor_width || !b->state_rows || !b->vocabulary ||
        b->vocabulary > INT32_MAX || blank < 0 || (size_t)blank >= b->vocabulary ||
        b->predictor_width > SIZE_MAX / sizeof(float) ||
        b->acoustic_width > SIZE_MAX / sizeof(float) / frame_count ||
        frame_count > (SIZE_MAX - 1) / max_symbols)
        return -1;
    size_t capacity = 1 + frame_count * max_symbols;
    if (capacity > event_capacity || capacity > scratch_capacity ||
        capacity > SIZE_MAX / sizeof(int32_t))
        return -1;
    size_t bytes = capacity * sizeof(int32_t);
    uintptr_t out = (uintptr_t)events, work = (uintptr_t)scratch;
    if (out > UINTPTR_MAX - bytes || work > UINTPTR_MAX - bytes ||
        (out < work + bytes && work < out + bytes))
        return -1;
    for (size_t i = 0; i < b->state_rows; ++i)
        if (!b->state_in[i] || !b->state_out[i])
            return -1;
    for (size_t i = 0; i < b->state_rows; ++i)
        memset(b->state_in[i], 0, b->predictor_width * sizeof(float));

    int status = update_prediction(b, blank);
    if (status != 0)
        return status;
    size_t count = 1;
    scratch[0] = blank;
    for (size_t frame = 0; frame < frame_count; ++frame) {
        memcpy(b->acoustic, frames + frame * b->acoustic_width, b->acoustic_width * sizeof(float));
        for (size_t symbol = 0; symbol < max_symbols; ++symbol) {
            status = b->joint(b->joint_arena, b->joint_bytes);
            if (status != 0)
                return status;
            int32_t best = 0;
            for (size_t id = 0; id < b->vocabulary; ++id) {
                if (!isfinite(b->scores[id])) return -1;
                if (b->scores[id] > b->scores[best]) best = (int32_t)id;
            }
            scratch[count++] = best;
            if (best == blank)
                break;
            if (frame + 1 == frame_count && symbol + 1 == max_symbols)
                break;
            status = update_prediction(b, best);
            if (status != 0)
                return status;
        }
    }
    memcpy(events, scratch, count * sizeof(int32_t));
    *written = count;
    return 0;
}
