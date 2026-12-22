/* The bundle supplies the BOS and ChatML controls separately from user bytes. */
static int stopped(int token) { return token == CHAT_END || token == CHAT_EOS; }
static int chat_prompt(const char *line, int *ids, int cap) {
    if (cap < 8)
        return -1;
    int n = 0;
    ids[n++] = CHAT_BOS;
    ids[n++] = CHAT_START;
    int k = ck_rank_encode("user\n", ids + n, cap - n);
    if (k < 1)
        return -1;
    n += k;
    k = ck_rank_encode(line, ids + n, cap - n);
    if (k < 1 || k > cap - n - 2)
        return -1;
    n += k;
    ids[n++] = CHAT_END;
    k = ck_rank_encode("\n", ids + n, cap - n);
    if (k < 1 || k > cap - n - 1)
        return -1;
    n += k;
    ids[n++] = CHAT_START;
    k = ck_rank_encode("assistant\n", ids + n, cap - n);
    return k < 1 ? -1 : n + k;
}
