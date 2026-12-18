/* The HTTP host and standalone CLI consume the same data-only tokenizer plan. */
#include "ck_text_input_v8.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    const unsigned char *p, *end;
} Reader;

/* Unsigned little-endian fields are bounded by the caller before use. */
static int number(Reader *r, int limit) {
    if (r->end - r->p < 4) return -1;
    const unsigned char *p = r->p;
    r->p += 4;
    uint32_t n = p[0] | p[1]<<8 | p[2]<<16 | (uint32_t)p[3]<<24;
    return n <= (uint32_t)limit ? (int)n : -1;
}

static const char *string_field(Reader *r) {
    const unsigned char *start = r->p;
    const unsigned char *end = memchr(start, 0, r->end - start);
    if (!end || end - start > 65536) return NULL;
    r->p = end + 1;
    return (const char *)start;
}

void ck_text_close(CKTextPlan *plan) {
    if (plan->bpe) ck_true_bpe_free(plan->bpe);
    free(plan->reserved);
    *plan = (CKTextPlan){0};
}

int ck_text_open(CKTextPlan *plan, const unsigned char *data, size_t size,
                 const char *identity, int rows, int questions, int vocab) {
    if (!data || size > CK_TEXT_MAX_BYTES || size < 8 || memcmp(data, "CKTEXT01", 8) ||
        rows < 0 || rows > 512 || questions < 0 || questions > rows ||
        vocab < 1 || vocab > 1048576) return -1;
    Reader r = {data + 8, data + size};
    const char *id = string_field(&r);
    if (!id || strcmp(id, identity) || number(&r, 512) != rows ||
        number(&r, 512) != questions || number(&r, vocab) != vocab) return -1;
    CKTrueBPE *b = ck_true_bpe_create();
    if (!b) return -1;
    *plan = (CKTextPlan){.bpe=b, .rows=rows, .questions=questions};
    CKBPEConfig cfg = {false, false, true, CK_SPACE_PREFIX_GPT2, CK_BPE_PRETOKENIZER_CASE_SPLIT};
    ck_true_bpe_set_config(b, &cfg);
    for (int i=0; i<vocab; ++i) {
        const char *token = string_field(&r);
        if (!token || ck_true_bpe_add_token(b, token, i, 0)) goto fail;
    }
    int count = number(&r, 1048576);
    if (count < 0) goto fail;
    for (int i=0; i<count; ++i) {
        int a = number(&r, vocab-1);
        int c = number(&r, vocab-1);
        int merged = number(&r, vocab-1);
        if (a < 0 || c < 0 || merged < 0 || ck_true_bpe_add_merge(b,a,c,merged,i)) goto fail;
    }
    count = number(&r, vocab);
    if (count < 0) goto fail;
    if (count && !(plan->reserved = calloc(count, sizeof(int32_t)))) goto fail;
    for (int i=0; i<count; ++i) {
        int token = number(&r, vocab-1);
        int special = number(&r, 1);
        if (token < 0 || special < 0 ||
            ck_true_bpe_add_special_token(b, ck_true_bpe_id_to_token(b, token), token)) goto fail;
        if (special) plan->reserved[plan->reserved_count++] = token;
    }
    plan->prefix = string_field(&r);
    if (!plan->prefix) goto fail;
    int offset = 0;
    for (int q=0; q<questions; ++q) {
        int n = number(&r, rows-offset);
        if (n < 1) goto fail;
        plan->lengths[q] = n;
        for (int i=0; i<n; ++i) {
            int token = number(&r, vocab-1);
            if (token < 0) goto fail;
            plan->suffix[offset++] = token;
        }
    }
    if (r.p != r.end) goto fail;
    return 0;
fail:
    ck_text_close(plan);
    return -1;
}

/* The template ends the state with a quote, followed by a separate delimiter ID.
 * Escape exactly like the UTF-8 JSON string in the reference packer. */
static int state_tokens(const CKTextPlan *plan, const char *text, size_t n, int32_t *ids) {
    if (n > 65536 || memchr(text, 0, n)) return -1;
    CKTrueBPE *b = plan->bpe;
    const char *prefix = plan->prefix;
    size_t prefix_size = strlen(prefix);
    for (int i=0; i<plan->reserved_count; ++i)
        if (strstr(text, ck_true_bpe_id_to_token(b, plan->reserved[i]))) return -1;
    char *buf = malloc(prefix_size+6*n+2);
    if (!buf) return -1;
    memcpy(buf, prefix, prefix_size);
    char *p = buf+prefix_size;
    const char *esc = "\b\f\n\r\t\"\\", *hex = "0123456789abcdef";
    for (size_t i=0; i<n; ++i) {
        unsigned char c = text[i];
        const char *e = strchr(esc, c);
        if (e) {
            *p++ = '\\';
            *p++ = "bfnrt\"\\"[e-esc];
        } else if (c < 32) {
            memcpy(p, "\\u00", 4);
            p += 4;
            *p++ = hex[c>>4];
            *p++ = hex[c&15];
        } else *p++ = c;
    }
    *p++ = '"';
    *p = 0;
    int count = ck_true_bpe_encode(b, buf, (int)(p-buf), ids, 512);
    free(buf);
    return count;
}

/* Return row count or -1. Unused rows attend only to themselves. */
int ck_text_prepare(const CKTextPlan *plan, const char *text, size_t n,
                    int32_t *tokens, int32_t *positions, int32_t *ranges, int32_t *answers) {
    int rows = plan->rows, questions = plan->questions;
    if (!questions || !text) return -1;
    int32_t ids[512];
    int len = state_tokens(plan, text, n, ids);
    if (len < 1) return -1;
    const int32_t *lengths = plan->lengths, *suffix = plan->suffix;
    int end = 0, off = 0;
    for (int q=0; q<questions; ++q) {
        if (len + lengths[q] > rows - end) return -1;
        int start = end;
        memcpy(tokens+start, ids, len*sizeof(int32_t));
        memcpy(tokens+start+len, suffix+off, lengths[q]*sizeof(int32_t));
        off += lengths[q];
        end += len+lengths[q];
        answers[q] = end-1;
        for (int j=start; j<end; ++j) {
            positions[j] = j-start;
            ranges[4*j] = start;
            ranges[4*j+1] = ranges[4*j+2] = ranges[4*j+3] = end;
        }
    }
    for (int j=end; j<rows; ++j) {
        tokens[j] = positions[j] = 0;
        ranges[4*j] = j;
        ranges[4*j+1] = ranges[4*j+2] = ranges[4*j+3] = j+1;
    }
    return end;
}
