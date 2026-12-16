#ifndef CK_TOKEN_DECODER_V8_H
#define CK_TOKEN_DECODER_V8_H

#include <stdint.h>

/* Reset-only token view of a generated decoder loaded by the native v8 host.
 * Zero-initialize before opening. Pass the active target as exclude when
 * opening an assistant so the same library cannot reset target state. */
typedef struct {
    void *handle;
    int (*decode)(int32_t, float *);
    void (*reset)(void);
    void (*release)(void);
    float *(*logits)(void);
    int (*position)(void);
    const int32_t *(*offsets)(void);
    const uint8_t *(*strings)(void);
    int (*bytes)(void);
    int vocab, capacity;
} CKTokenDecoderV8;

int ck_token_decoder_open_v8(CKTokenDecoderV8 *out, const char *library,
                             const char *weights, const CKTokenDecoderV8 *exclude);
void ck_token_decoder_close_v8(CKTokenDecoderV8 *decoder);

#endif
