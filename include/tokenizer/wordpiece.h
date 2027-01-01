#ifndef CK_TOKENIZER_WORDPIECE_H
#define CK_TOKENIZER_WORDPIECE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CKWordPiece CKWordPiece;

/* Load a UTF-8 vocabulary, one token per line in token ID order.
 * For uncased BERT, ## continuation, 100 codepoints per word. */
CKWordPiece *ck_wordpiece_load(const char *vocab_path);
void ck_wordpiece_free(CKWordPiece *tokenizer);

/* Single sequence, no truncation or padding. Returns the number of IDs,
 * including CLS and SEP, or a negative value (discard ids) on invalid input
 * or insufficient capacity. May be called concurrently on the same handle. */
int ck_wordpiece_encode(const CKWordPiece *tokenizer, const char *text,
                        int32_t *ids, int capacity);

#ifdef __cplusplus
}
#endif
#endif
