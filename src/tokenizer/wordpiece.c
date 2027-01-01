/* Uncased BERT WordPiece. Unicode tables are exported with the model. */
#include "tokenizer/wordpiece.h"
#include "tokenizer/hash_table.h"
#include "tokenizer/utf8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

enum { WP_WORD, WP_SPACE, WP_DROP, WP_SINGLE };
#include "wordpiece_unicode.h"

enum { WP_LIMIT = 100, WP_BYTES = 4 * WP_LIMIT };
enum { WP_PAD, WP_UNK, WP_CLS, WP_SEP, WP_MASK, WP_COUNT };
static const char *const special[WP_COUNT] = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"};

struct CKWordPiece {
    CKTokenizerHashTable *vocab;
    int32_t special[WP_COUNT];
};

static int32_t lookup(const CKWordPiece *t, const char *key) {
    /* Store id + 1 so a vocabulary starting at zero is unambiguous. */
    uintptr_t value = (uintptr_t)ck_tokenizer_hash_table_lookup(t->vocab, key);
    return value ? (int32_t)(value - 1) : -1;
}

static int32_t next_scalar(const char **text) {
    const char *p = *text;
    int n = ck_utf8_char_length((unsigned char)*p);
    if (!n) return -1;
    for (int i = 1; i < n; i++)
        if (!ck_utf8_is_continuation((unsigned char)p[i])) return -1;
    static const int32_t minimum[] = {0, 0, 0x80, 0x800, 0x10000};
    int32_t cp = ck_utf8_next_char(text, &n);
    if (cp < minimum[n] || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return -1;
    return cp;
}

void ck_wordpiece_free(CKWordPiece *t) {
    if (!t) return;
    ck_tokenizer_hash_table_free(t->vocab, false);
    free(t);
}

CKWordPiece *ck_wordpiece_load(const char *path) {
    FILE *file = path ? fopen(path, "rb") : NULL;
    if (!file) return NULL;
    CKWordPiece *t = calloc(1, sizeof(*t));
    char *line = NULL;
    size_t size = 0;
    ssize_t n;
    if (!t || !(t->vocab = ck_tokenizer_hash_table_create(65536))) goto fail;
    while ((n = getline(&line, &size, file)) >= 0) {
        if (n && line[n - 1] == '\n') line[--n] = 0;
        if (n && line[n - 1] == '\r') line[--n] = 0;
        if (!n || n > WP_BYTES + 2 || memchr(line, 0, n) || strchr(line, '\r')) goto fail;
        for (const char *p = line; *p;)
            if (next_scalar(&p) < 0) goto fail;
        if (t->vocab->count >= INT32_MAX || lookup(t, line) >= 0 ||
            ck_tokenizer_hash_table_insert(t->vocab, line, (void *)(uintptr_t)(t->vocab->count + 1)))
            goto fail;
    }
    if (!feof(file) || ferror(file)) goto fail;
    for (int i = 0; i < WP_COUNT; i++) {
        t->special[i] = lookup(t, special[i]);
        if (t->special[i] < 0) goto fail;
    }
    fclose(file);
    free(line);
    return t;
fail:
    fclose(file);
    free(line);
    ck_wordpiece_free(t);
    return NULL;
}

static const WPRule *rule_for(uint32_t cp) {
    size_t lo = 0, hi = sizeof(wp_rules) / sizeof(wp_rules[0]);
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        const WPRule *rule = &wp_rules[mid];
        if (cp < rule->first) hi = mid;
        else if (cp > rule->last) lo = mid + 1;
        else return rule;
    }
    return NULL;
}

typedef struct {
    char bytes[WP_BYTES];
    int offsets[WP_LIMIT + 1];
    int length;
} Word;

static void append(Word *w, uint32_t cp) {
    /* Saturate at limit + 1. Even a very long word produces just one UNK. */
    if (w->length > WP_LIMIT) return;
    int i = w->length++;
    if (i < WP_LIMIT) {
        int pos = w->offsets[i];
        w->offsets[i + 1] = pos + ck_utf8_from_cp(cp, w->bytes + pos);
    }
}

/* Greedy longest-prefix matching on Unicode boundaries. If any suffix
 * fails, discard every preceding piece for this word. */
static int flush(const CKWordPiece *t, Word *w, int32_t *ids, int cap) {
    int n = w->length, count = 0;
    int32_t pieces[WP_LIMIT];
    w->length = 0;
    if (!n) return 0;
    if (cap < 1) return -1;
    if (n > WP_LIMIT) goto unknown;
    for (int start = 0; start < n;) {
        _Alignas(uint32_t) char key[WP_BYTES + 3] = "##";
        int prefix = start ? 2 : 0;
        int pos = w->offsets[start];
        memcpy(key + prefix, w->bytes + pos, w->offsets[n] - pos);
        int end = n;
        while (end > start) {
            key[prefix + w->offsets[end] - pos] = 0;
            pieces[count] = lookup(t, key);
            if (pieces[count] >= 0) break;
            end--;
        }
        if (end == start) goto unknown;
        count++;
        start = end;
    }
    if (count > cap) return -1;
    memcpy(ids, pieces, (size_t)count * sizeof(*pieces));
    return count;
unknown:
    ids[0] = t->special[WP_UNK];
    return 1;
}

int ck_wordpiece_encode(const CKWordPiece *t, const char *text, int32_t *ids, int capacity) {
    if (!t || !text || !ids || capacity < 2) return -1;
    Word word = {0};
    int used = 0;
    ids[used++] = t->special[WP_CLS];
    while (*text) {
        /* Added special tokens are case sensitive before normalization. */
        int mark = -1;
        if (*text == '[') {
            for (int i = 0; i < WP_COUNT; i++) {
                if (!strncmp(text, special[i], strlen(special[i]))) {
                    mark = i;
                    break;
                }
            }
        }
        int32_t cp = mark >= 0 ? 0 : next_scalar(&text);
        if (cp < 0) return -1;
        const WPRule *r = rule_for((uint32_t)cp);
        uint32_t kind = mark >= 0 ? WP_SINGLE : r ? r->kind : WP_WORD;
        if (kind == WP_DROP) continue;
        if (kind != WP_WORD) {
            int n = flush(t, &word, ids + used, capacity - used - 1);
            if (n < 0) return -1;
            used += n;
        }
        if (kind == WP_SPACE) continue;
        if (mark >= 0) {
            if (used >= capacity - 1) return -1;
            ids[used++] = t->special[mark];
            text += strlen(special[mark]);
            continue;
        }
        if (r && r->mapped[0]) {
            for (size_t i = 0; i < sizeof(r->mapped)/sizeof(r->mapped[0]) && r->mapped[i]; i++)
                append(&word, r->mapped[i]);
        } else append(&word, (uint32_t)cp);
        if (kind == WP_SINGLE) {
            int n = flush(t, &word, ids + used, capacity - used - 1);
            if (n < 0) return -1;
            used += n;
        }
    }
    int n = flush(t, &word, ids + used, capacity - used - 1);
    if (n < 0) return -1;
    ids[used + n] = t->special[WP_SEP];
    return used + n + 1;
}
