#ifndef CK_TEXT_INPUT_V8_H
#define CK_TEXT_INPUT_V8_H

#include "tokenizer/true_bpe.h"

#define CK_TEXT_MAX_BYTES (64u * 1024u * 1024u)

typedef struct {
    CKTrueBPE *bpe;
    const char *prefix;
    int rows, questions, reserved_count;
    int32_t *reserved;
    int32_t lengths[512], suffix[512];
} CKTextPlan;

/* The caller keeps the immutable data alive until ck_text_close. */
int ck_text_open(CKTextPlan *, const unsigned char *, size_t, const char *, int, int, int);
void ck_text_close(CKTextPlan *);
int ck_text_prepare(const CKTextPlan *, const char *, size_t,
                    int32_t *, int32_t *, int32_t *, int32_t *);
#endif
