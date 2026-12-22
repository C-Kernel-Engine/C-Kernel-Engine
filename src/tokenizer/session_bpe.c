/* Checked session adapter for byte BPE with an explicit ordered merge table. */
#include "ck_rank_bpe.h"
#include "tokenizer/true_bpe.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef CK_ISOLATED_BPE
#include "isolated_spans.h"
#endif
static CKTrueBPE *codec;
static uint32_t count;
static struct piece {
    char *data;
    size_t length;
} *pieces;

static uint32_t word(FILE *f) {
    uint32_t n;
    if (fread(&n, sizeof n, 1, f) != 1)
        exit(2);
    return n;
}

static char *part(FILE *f, size_t *size) {
    size_t n = word(f);
    if (!n || n > 4096)
        exit(2);
    char *data = malloc(n + 1);
    if (!data || fread(data, 1, n, f) != n)
        exit(2);
    data[n] = 0;
    *size = n;
    return data;
}

void ck_rank_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || codec)
        exit(2);
    count = word(f);
    if (!count || count > 1048576)
        exit(2);
    pieces = calloc(count, sizeof *pieces);
    codec = ck_true_bpe_create();
    if (!pieces || !codec)
        exit(2);
    CKBPEConfig config = {.byte_fallback = true,
                          .space_prefix_style = CK_SPACE_PREFIX_GPT2,
                          .pretokenizer = CK_BPE_PRETOKENIZER_CL100K};
    ck_true_bpe_set_config(codec, &config);
    for (uint32_t i = 0; i < count; i++) {
        size_t n;
        char *name = part(f, &n);
        pieces[i].data = part(f, &pieces[i].length);
        uint32_t kind = word(f);
        if (strlen(name) != n || kind > 2 || (kind == 0 && ck_true_bpe_add_token(codec, name, i, 0)) ||
            (kind == 1 && ck_true_bpe_add_special_token(codec, name, i)))
            exit(2);
        free(name);
    }
    uint32_t merges = word(f);
    if (merges > 4194304)
        exit(2);
    for (uint32_t i = 0; i < merges; i++) {
        uint32_t a = word(f), b = word(f), c = word(f);
        if (a >= count || b >= count || c >= count || ck_true_bpe_add_merge(codec, a, b, c, i))
            exit(2);
    }
    if (fgetc(f) != EOF || ferror(f))
        exit(2);
    fclose(f);
}

int ck_rank_encode(const char *text, int *ids, int capacity) {
    if (!codec || !text || !ids || capacity <= 0)
        return -1;
    size_t n = strlen(text);
    if (n > 1048576)
        return -1;
    if (!n)
        return 0;
    /* Encode into the byte upper bound so a short caller buffer never truncates a prompt. */
    int32_t *raw = malloc(n * sizeof(*raw));
    if (!raw)
        return -1;
#ifdef CK_ISOLATED_BPE
    int size = encode_isolated(codec,text,(int)n,raw,(int)n);
#else
    int size = ck_true_bpe_encode(codec, text, (int)n, raw, (int)n);
#endif
    if (size < 0 || size > capacity)
        size = -1;
    else
        memcpy(ids, raw, (size_t)size * sizeof(*raw));
    free(raw);
    return size;
}
size_t ck_rank_length(int id) { return id >= 0 && (uint32_t)id < count ? pieces[id].length : 0; }
void ck_rank_print(int id) {
    size_t n = ck_rank_length(id);
    if (n)
        fwrite(pieces[id].data, 1, n, stdout);
}
