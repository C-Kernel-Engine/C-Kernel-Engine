/* Harmony single-turn text framing. No user bytes can encode control ids. */
enum {
    RETURN_TOKEN = 200002, CHANNEL = 200005, START = 200006, END_MESSAGE = 200007,
    MESSAGE = 200008, CALL = 200012, FINAL = 17196, ASSISTANT = 173781
};
static int stopped(int token) {
    return token == RETURN_TOKEN || token == 199999 || token == CALL;
}
static int chat_prompt(const char *line, int *ids, int cap) {
    if (cap < 8) return -1;
    int n = 0;
    ids[n++] = START;
    int count = ck_rank_encode("system", ids + n, cap - n - 7);
    if (count < 1) return -1;
    n += count;
    ids[n++] = MESSAGE;
    count = ck_rank_encode("You are ChatGPT, a large language model trained by OpenAI.\n"
                           "Knowledge cutoff: 2024-06\n\nReasoning: low\n\n"
                           "# Valid channels: analysis, commentary, final. "
                           "Channel must be included for every message.", ids + n, cap - n - 6);
    if (count < 1) return -1;
    n += count;
    ids[n++] = END_MESSAGE;
    ids[n++] = START;
    count = ck_rank_encode("user", ids + n, cap - n - 4);
    if (count < 1) return -1;
    n += count;
    ids[n++] = MESSAGE;
    count = ck_rank_encode(line, ids + n, cap - n - 3);
    if (count < 1) return -1;
    n += count;
    ids[n++] = END_MESSAGE;
    ids[n++] = START;
    ids[n++] = ASSISTANT;
    return n;
}
static void generate(const char *line, int limit, int mtp, int harness, int raw) {
    int ids[4097];
    int n = raw ? ck_rank_encode(line, ids, base.capacity) : chat_prompt(line, ids, base.capacity);
    if (mtp || n <= 0 || (size_t)(n + limit - 1) > base.capacity)
        die("invalid prompt, mode or context length");
    memset(base.arena + base.start, 0, base.size - base.start);
    if (harness) printf("{\"prompt_tokens\":%d,\"tokens\":[", n);
    int visible = raw;
    for (int i = 0; i < n + limit - 1; ++i) {
        float *scores = step(&base, ids[i], i);
        if (i + 1 < n) continue;
        int next = ids[i+1] = argmax_f32(scores, VOCAB);
        if (next >= 200019) die("unassigned token");
        if (harness) printf("%s%d", i + 1 == n ? "" : ",", next);
        else if (next >= 199998) {
            visible = next == MESSAGE && i >= n+1 && ids[i-1] == CHANNEL && ids[i] == FINAL;
        } else if (visible) ck_rank_print(next);
        fflush(stdout);
        if (stopped(next)) break;
    }
    if (harness) printf("]}");
    puts("");
    fflush(stdout);
}
