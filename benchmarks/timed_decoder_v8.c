/* Native greedy replay for an already generated v8 text model. Link the
 * bundle's libmodel.so and ck_sampler_v8.c. No Python host needed.
 * Input is one whitespace-delimited sequence of decimal token IDs on stdin.
 * Emit calls and generated token IDs as TSV. Diagnostics go to stderr. */
#include "ck_sampler_v8.h"
#include <ctype.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern int ck_model_init(const char *weights);
extern void ck_model_free(void);
extern int ck_model_get_vocab_size(void);
extern int ck_model_get_context_window(void);
extern int ck_model_get_num_stop_tokens(void);
extern const int32_t *ck_model_get_stop_tokens(void);
extern int ck_model_embed_tokens(const int32_t *ids, int count);
extern int ck_model_decode(int32_t token, float *output);
extern int ck_model_decode_tokens(const int32_t *ids, int count, char *text, int capacity);
extern int ck_model_get_active_tokens(void);
extern int ck_model_get_logits_stride(void);
extern float *ck_model_get_logits(void);

static int positive(const char *s) {
    int n = 0;
    for (; *s; ++s) {
        const int d = *s - '0';
        if (d < 0 || d > 9 || n > (INT_MAX - d) / 10) return 0;
        n = 10 * n + d;
    }
    return n;
}

static int read_prompt(int32_t *ids, int capacity, int vocab) {
    int n = 0, c;
    while ((c = getchar()) != EOF) {
        if (isspace(c)) continue;
        if (n == capacity || !isdigit(c)) return -1;
        int value = 0;
        do {
            const int digit = c - '0';
            if (value > (INT_MAX - digit) / 10) return -1;
            value = 10 * value + digit;
            c = getchar();
        } while (c != EOF && isdigit(c));
        if (value >= vocab || (c != EOF && !isspace(c))) return -1;
        ids[n++] = value;
    }
    return ferror(stdin) ? -1 : n;
}

static int replay(int32_t *prompt, int n, int chunk, int vocab, int *tokens, int limit) {
    CKTimedDecoderV8 timer = {.remaining = n};
    const int nstops = ck_model_get_num_stop_tokens();
    const int32_t *stops = ck_model_get_stop_tokens();
    int written = 0, pos = 0;
    if (nstops < 0 || (nstops && !stops)) return -1;
    for (;;) {
        const int prefill = timer.remaining > 0;
        const int rows = prefill ? (timer.remaining < chunk ? timer.remaining : chunk) : 1;
        if (ck_timed_begin_v8(&timer, rows)) return -1;
        const int rc = prefill ? ck_model_embed_tokens(prompt + pos, rows)
                               : ck_model_decode(tokens[written - 1], NULL);
        const int phase = ck_timed_end_v8(&timer);
        pos += rows;
        if (rc || phase < 0 || ck_model_get_active_tokens() != pos) return -1;
        printf("%s\t%d\t%.9f\n", phase ? "decode" : "prefill", rows, timer.seconds);
        if (timer.remaining) continue;
        const int stride = ck_model_get_logits_stride();
        const float *logits = ck_model_get_logits();
        if (!logits || (stride && stride < vocab)) return -1;
        const float *last = logits + (size_t)(pos - 1) * (size_t)stride;
        const int more = ck_greedy_feed_v8(last, vocab, limit, stops, nstops, tokens, &written);
        if (more < 0) return -1;
        printf("token\t%d\n", tokens[written - 1]);
        if (!more) return fflush(stdout) || ferror(stdout) ? -1 : written;
    }
}

static int save_response(const char *path, const int *tokens, int count) {
    for (int size = 4096; ; size *= 2) {
        char *text = malloc((size_t)size);
        if (!text) return -1;
        const int len = ck_model_decode_tokens(tokens, count, text, size);
        if (len >= 0 && len < size - 1) {
            FILE *out = fopen(path, "wbx");
            int ok = out && fwrite(text, 1, (size_t)len, out) == (size_t)len;
            if (out && fclose(out)) ok = 0;
            free(text);
            return ok ? 0 : -1;
        }
        free(text);
        if (len < 0 || size > INT_MAX / 2) return -1;
    }
}

int main(int argc, char **argv) {
    if ((argc != 4 && argc != 5) || !positive(argv[2]) || !positive(argv[3])) {
        fprintf(stderr, "usage: %s weights.bump chunk_size max_tokens [response.txt] < prompt.ids\n", argv[0]);
        return 2;
    }
    const int chunk = positive(argv[2]), limit = positive(argv[3]);
    if (ck_model_init(argv[1])) return 1;
    const int context = ck_model_get_context_window(), vocab = ck_model_get_vocab_size();
    int result = 1;
    if (context > 0 && limit <= context && vocab > 0) {
        const int capacity = context - limit + 1;
        int32_t *prompt = calloc((size_t)capacity, sizeof(*prompt));
        int *tokens = calloc((size_t)limit, sizeof(*tokens));
        if (prompt && tokens) {
            const int n = read_prompt(prompt, capacity, vocab);
            const int count = n > 0 ? replay(prompt, n, chunk, vocab, tokens, limit) : -1;
            if (count > 0 && (argc == 4 || !save_response(argv[4], tokens, count))) result = 0;
        }
        free(tokens);
        free(prompt);
    }
    ck_model_free();
    if (result) fprintf(stderr, "invalid prompt, context budget, model step or response path\n");
    return result;
}
