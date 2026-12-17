/* Compiled tokenizer assets and a fixed-schema string input. No text libraries. */
#include "tokenizer/true_bpe.h"
#include <stdlib.h>
#include <string.h>
#include "text_data.h"

#define COUNT(a) (sizeof(a)/sizeof((a)[0]))

CKTrueBPE *ck_text_open(void) {
    CKTrueBPE *b = ck_true_bpe_create();
    if (!b) return NULL;
    CKBPEConfig cfg = {false, false, true, CK_SPACE_PREFIX_GPT2, CK_BPE_PRETOKENIZER_CASE_SPLIT};
    ck_true_bpe_set_config(b, &cfg);
    if (ck_true_bpe_load_binary(b, COUNT(offsets), offsets, strings, COUNT(merges)/3, merges)) goto fail;
    for (size_t i=0; i<COUNT(added); ++i)
        if (ck_true_bpe_add_special_token(b, strings+offsets[added[i]], added[i])) goto fail;
    return b;
fail:
    ck_true_bpe_free(b);
    return NULL;
}

#ifdef DECISION
/* The template ends the state with a quote, followed by a separate delimiter ID.
 * Escape exactly like the UTF-8 JSON string in the reference packer. */
static int state_tokens(CKTrueBPE *b, const char *text, size_t n, int32_t *ids) {
    if (n > 65536 || memchr(text, 0, n)) return -1;
    for (size_t i=0; i<COUNT(reserved); ++i)
        if (strstr(text, strings+offsets[reserved[i]])) return -1;
    char *buf = malloc(sizeof(prefix)+6*n+1);
    if (!buf) return -1;
    memcpy(buf, prefix, sizeof(prefix)-1);
    char *p = buf+sizeof(prefix)-1;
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
int ck_text_prepare(CKTrueBPE *b, const char *text, size_t n, const char *build,
                    int rows, int questions, int32_t *tokens, int32_t *positions,
                    int32_t *ranges, int32_t *answers) {
    if (!b || !text || !build || strcmp(build, identity) || rows != PLAN_rows ||
        rows > 512 || questions != COUNT(lengths) || questions != PLAN_questions) return -1;
    int32_t ids[512];
    int len = state_tokens(b, text, n, ids);
    if (len < 1 || len*questions + COUNT(suffix) > (size_t)rows) return -1;
    int end = 0, off = 0;
    for (int q=0; q<questions; ++q) {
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
#endif
