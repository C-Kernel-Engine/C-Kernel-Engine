/* Byte-rank BPE for Tekken v15 UTF-8 inputs. The first 1000 ids are reserved. */
#include "case_spans.h"
#include "ck_rank_bpe.h"
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { SIZE = 524288, FIRST = 1000, END = 262144 };
static int table[SIZE];
static struct {
    char *s;
    size_t n;
} vocab[END];
static unsigned slot(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++)
        h = (h ^ (unsigned char)s[i]) * 16777619u;
    for (unsigned j = h % SIZE;; j = (j + 1) % SIZE) {
        int t = table[j];
        if (!t || (vocab[t].n == n && !memcmp(vocab[t].s, s, n)))
            return j;
    }
}
void ck_rank_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        exit(2);
    }
    for (int t = 0; t < END; t++) {
        uint32_t n;
        if (fread(&n, 4, 1, f) != 1 || !n || n > 4096)
            exit(2);
        vocab[t].s = malloc(n);
        vocab[t].n = n;
        if (!vocab[t].s || fread(vocab[t].s, 1, n, f) != n)
            exit(2);
        if (t < FIRST)
            continue; // Control tokens are never merged from user text.
        unsigned j = slot(vocab[t].s, n);
        if (table[j])
            exit(2);
        table[j] = t;
    }
    fclose(f);
}
size_t ck_rank_length(int id) { return id >= 0 && id < END ? vocab[id].n : 0; }
void ck_rank_print(int id) {
    if (id >= 0 && id < END)
        fwrite(vocab[id].s, 1, vocab[id].n, stdout);
    else
        printf("<%d>", id);
}
static int piece(const char *s, int n, int *out, int cap) {
    if (n <= 0 || n > 4096)
        return -1;
    int offsets[4097];
    for (int i = 0; i <= n; i++)
        offsets[i] = i;
    while (n > 1) {
        int pos = -1, best = END;
        for (int j = 0; j < n - 1; j++) {
            int t = table[slot(s + offsets[j], offsets[j + 2] - offsets[j])];
            if (t && t < best) {
                best = t;
                pos = j;
            }
        }
        if (pos < 0)
            break;
        memmove(offsets + pos + 1, offsets + pos + 2, (n - pos - 1) * sizeof(int));
        n--;
    }
    if (n > cap)
        return -1;
    for (int i = 0; i < n; i++) {
        out[i] = table[slot(s + offsets[i], offsets[i + 1] - offsets[i])];
        if (!out[i])
            return -1;
    }
    return n;
}
int ck_rank_encode(const char *text, int *out, int cap) {
    if (!text || !out || cap < 0)
        return -1;
    size_t len = strlen(text);
    if (!len)
        return 0;
    if (len > INT_MAX || len > SIZE_MAX / sizeof(int32_t))
        return -1;
    int32_t *ends = malloc(len * sizeof(*ends));
    int count = ck_case_spans(text, (int)len, ends, CK_NUM_RIGHT_TRIPLES);
    int used = count < 0 ? -1 : 0, start = 0;
    for (int i = 0; i < count; ++i) {
        int n = piece(text + start, ends[i] - start, out + used, cap - used);
        if (n < 0) {
            used = -1;
            break;
        }
        used += n;
        start = ends[i];
    }
    free(ends);
    return used;
}
