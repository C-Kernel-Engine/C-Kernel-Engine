#include "ck_mtp_decode.h"
#include <assert.h>
#include <string.h>

typedef struct {
    int draft, mismatch, fail, conditioned;
    float row;
    int32_t cache[64];
} toy;

static int step(void *context, size_t pos, int32_t input, const float *previous,
                int32_t *next, const float **feedback)
{
    toy *s = context;
    if ((int)pos == s->fail)
        return -1;
    assert(pos < 64);
    int shift = s->draft && s->conditioned;
    assert(!!previous == shift);
    if (shift)
        assert(*previous == (float)pos || *previous == (float)pos + 100);
    s->cache[pos] = input;
    s->row = (float)(pos + shift + (s->draft ? 100 : 0));
    *feedback = &s->row;
    *next = (input + 1 + (s->draft && (int)pos + shift == s->mismatch)) % 19;
    return 0;
}

static int verify(void *context, size_t pos, int32_t anchor, const int32_t *packet,
                  size_t rows, int32_t *ids, float *states)
{
    toy *t = context;
    assert(rows > 0 && rows <= 16 && rows <= 64 - pos);
    for (size_t i = 0; i < rows; ++i) {
        const float *hidden;
        if (step(t, pos + i, i ? packet[i-1] : anchor, NULL, ids+i, &hidden))
            return -1;
        states[i*4] = *hidden;
    }
    if (t->fail == -2)
        ids[rows-1] = 19;
    return 0;
}

static uint64_t fake_time;

static uint64_t next_tick(void)
{
    return fake_time += 1000;
}

int main(void)
{
    toy target = {.fail = -1}, draft = {.draft = 1, .fail = -1};
    ck_mtp_decoder t = {step, &target, 16, 19, 4}, d = {step, &draft, 16, 19, 4};
    ck_mtp_stats stats;
    int32_t prompt[] = {6, 7, 8}, out[14], oracle[14];
    assert(!ck_mtp_decode(&t, NULL, 0, 0, prompt, 3, oracle, 14, &stats));
    for (int i = 0; i < 14; i++)
        assert(oracle[i] == (9 + i) % 19);
    for (int shift = 0; shift <= 1; ++shift) {
        draft.conditioned = shift;
        for (int depth = 1; depth <= 5; depth++) {
            for (int bad = -1; bad < 16; ++bad) {
                draft.mismatch = bad;
                memset(draft.cache, -1, sizeof(draft.cache));
                assert(!ck_mtp_decode(&t, &d, shift, depth, prompt, 3, out, 14, &stats));
                assert(!memcmp(oracle, out, sizeof(out)));
                ck_mtp_stats serial = stats;
                memset(target.cache, -1, sizeof(target.cache));
                memset(draft.cache, -1, sizeof(draft.cache));
                assert(!ck_mtp_decode_batch(&t, &d, shift, depth, prompt, 3, out, 14, &stats, verify));
                assert(!memcmp(oracle, out, sizeof(out)));
                assert(stats.accepted == serial.accepted && stats.corrections == serial.corrections &&
                       stats.bonuses == serial.bonuses && stats.proposed == serial.proposed);
                assert(stats.accepted + stats.corrections + stats.bonuses == 14);
                assert(stats.proposed >= stats.accepted + stats.corrections);
                if (bad == -1)
                    assert(!stats.corrections && stats.bonuses == 14u / (depth + 1));
                if (bad == 2)
                    assert(stats.corrections == 1);
                for (int i = shift; i < 16; i++)
                    assert(draft.cache[i - shift] == target.cache[i]);
            }
        }
    }
    assert(ck_mtp_decode(&t, &d, 1, 2, prompt, 1, out, 14, &stats));
    assert(ck_mtp_decode(&t, &d, 1, 2, prompt, 3, out, 15, &stats));
    assert(ck_mtp_decode(&t, &t, 0, 1, prompt, 3, out, 1, &stats));
    d.width++;
    assert(ck_mtp_decode(&t, &d, 1, 1, prompt, 3, out, 1, &stats));
    d.vocab++;
    assert(ck_mtp_decode(&t, &d, 0, 1, prompt, 3, out, 1, &stats));
    d.vocab--;
    draft.fail = 3;
    draft.conditioned = 0;
    assert(ck_mtp_decode(&t, &d, 0, 3, prompt, 3, out, 14, &stats));
    draft.fail = -1;
    target.fail = 4;
    assert(ck_mtp_decode(&t, &d, 0, 3, prompt, 3, out, 14, &stats));
    assert(ck_mtp_decode_batch(&t, &d, 0, 3, prompt, 3, out, 14, &stats, verify));
    target.fail = -2;
    assert(ck_mtp_decode_batch(&t, &d, 0, 3, prompt, 3, out, 14, &stats, verify));
    t.width = SIZE_MAX;
    assert(ck_mtp_decode_batch(&t, &d, 0, 3, prompt, 3, out, 14, &stats, verify));
    t.width = 4;
    target.fail = -1;
    t.capacity = d.capacity = 64;
    d.width = t.width;
    draft.conditioned = 1;
    int32_t long_prompt[35];
    for (int i = 0; i < 35; i++) long_prompt[i] = (i+6)%19;
    for (size_t len = 15; len <= 35; ++len) {
        for (size_t depth = 0; depth <= 4; depth++) {
            assert(!ck_mtp_decode(&t, &d, 1, depth, long_prompt, len, oracle, 14, &stats));
            assert(!ck_mtp_decode_batch(&t, &d, 1, depth, long_prompt, len, out, 14, &stats, verify));
            assert(!memcmp(oracle, out, sizeof(out)));
        }
    }
    int32_t stop[] = {4, 10};
    ck_mtp_control ctl = {.stop_ids=stop, .stop_count=2};
    for (int bad = 2; bad <= 5; ++bad) {
        draft.mismatch = bad;
        out[2] = -1;
        assert(!ck_mtp_decode_controlled(&t, &d, 1, 3, prompt, 3, out, 14, &stats, verify, &ctl));
        assert(ctl.emitted == 2 && out[0] == 9 && out[1] == 10 && out[2] == -1);
    }
    /* The draft alone predicts stop 10 at the first row. Only the target
     * can stop generation, so the correction must commit token 9 first. */
    draft.mismatch = 2;
    stop[0] = 9;
    assert(!ck_mtp_decode_controlled(&t, &d, 1, 3, prompt, 3, out, 14, &stats, verify, &ctl));
    assert(ctl.emitted == 1 && stats.corrections == 1);
    stop[0] = 19;
    assert(ck_mtp_decode_controlled(&t, &d, 1, 3, prompt, 3, out, 14, &stats, verify, &ctl));
    int32_t longer[36], baseline[36];
    assert(!ck_mtp_decode(&t, NULL, 0, 0, prompt, 3, baseline, 36, &stats));
    ctl = (ck_mtp_control){.target_ns_per_token=1, .clock_ns=next_tick};
    for (int bad = -1; bad < 21; ++bad) {
        draft.mismatch = bad;
        assert(!ck_mtp_decode_controlled(&t, &d, 1, 3, prompt, 3, longer, 36, &stats, verify, &ctl));
        assert(!memcmp(longer, baseline, sizeof(baseline)));
        assert(ctl.final_depth == 0 && ctl.fallback_tokens > 0 && ctl.emitted == 36);
        assert(ctl.fallback_tokens + stats.accepted + stats.corrections + stats.bonuses == 36);
    }
    ctl.target_ns_per_token = 2000;
    assert(!ck_mtp_decode_controlled(&t, &d, 1, 3, prompt, 3, longer, 36, &stats, verify, &ctl));
    assert(ctl.final_depth == 3 && !ctl.fallback_tokens);
    assert(!memcmp(longer, baseline, sizeof(baseline)));
    prompt[0] = -1;
    assert(ck_mtp_decode(&t, &d, 0, 3, prompt, 3, out, 1, &stats));
}
