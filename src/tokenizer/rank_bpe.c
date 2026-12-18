/* Byte-rank BPE for Tekken v15 ASCII inputs. The first 1000 ids are reserved. */
#include "ck_rank_bpe.h"
#include <ctype.h>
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
        if (t < FIRST) continue;  // Control tokens are never merged from user text.
        unsigned j = slot(vocab[t].s, n);
        if (table[j])
            exit(2);
        table[j] = t;
    }
    fclose(f);
}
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
    const unsigned char *p = (const unsigned char *)text;
    for (const unsigned char *q = p; *q; q++)
        if (*q > 127 || *q == '\r' || *q == '\n')
            return -1;
    int used = 0;
    while (*p) {
        const unsigned char *a = p;
        if (isdigit(*p)) {
            size_t n = 0;
            while (isdigit(p[n]))
                n++;
            p += 1 + (n - 1) % 3;
        } else if (isalpha(*p) || isalpha(p[1])) {
            if (!isalpha(*p))
                p++;
            const unsigned char *start = p;
            while (isupper(*p))
                p++;
            if (p - start > 1 && islower(*p))
                p--;
            else
                while (islower(*p))
                    p++;
        } else if (ispunct(*p) || (*p == ' ' && ispunct(p[1]))) {
            if (*p == ' ')
                p++;
            while (ispunct(*p))
                p++;
        } else if (isspace(*p)) {
            while (isspace(*p))
                p++;
            if (*p && p - a > 1)
                p--;
        } else
            return -1;
        int n = piece((const char *)a, p - a, out + used, cap - used);
        if (n < 0)
            return -1;
        used += n;
    }
    return used;
}
