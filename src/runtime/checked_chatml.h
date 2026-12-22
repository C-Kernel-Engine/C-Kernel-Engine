/* The bundle supplies the BOS and ChatML controls separately from user bytes. */
static int stopped(int token) { return token == CHAT_END || token == CHAT_EOS; }
static int chat_prompt(const char *line, int *ids, int cap) {
    if (cap < 8)
        return -1;
    int n = 0;
    ids[n++] = CHAT_BOS;
#ifdef CHAT_USER_PREFIX
    size_t bytes = strlen(line);
    if (!bytes || bytes > 1048576) return -1;
    char *text = malloc(bytes+sizeof(CHAT_USER_PREFIX)+sizeof(CHAT_ASSISTANT_SUFFIX));
    if (!text) return -1;
    memcpy(text, CHAT_USER_PREFIX, sizeof(CHAT_USER_PREFIX)-1);
    memcpy(text+sizeof(CHAT_USER_PREFIX)-1,line,bytes);
    memcpy(text+sizeof(CHAT_USER_PREFIX)-1+bytes,CHAT_ASSISTANT_SUFFIX,sizeof(CHAT_ASSISTANT_SUFFIX));
    int used=ck_rank_encode(text,ids+n,cap-n);
    free(text);
    return used<1?-1:n+used;
#else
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
#endif
}
