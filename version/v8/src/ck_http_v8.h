#ifndef CK_HTTP_V8_H
#define CK_HTTP_V8_H
#include "ck_session_v8.h"

/* The caller owns the audio provider until the server returns. */
typedef int (*ck_transcribe_v8)(void *, const uint8_t *, size_t,
                                ck_session_token_callback_v8, void *, CKSessionGenerateResultV8 *);
typedef int (*ck_synthesize_v8)(void *, const char *, const char *);
int ck_http_tts_v8(void *package, ck_synthesize_v8 synthesize, int port);
int ck_http_v8(const CKSessionConfigV8 *config, int port);
int ck_http_asr_v8(void *pair, ck_transcribe_v8 transcribe, int port);
struct json_object;
typedef int (*ck_score_v8)(void *, struct json_object *, struct json_object **);
int ck_http_decision_v8(void *package, ck_score_v8 score, int port);
int ck_decision_host_v8(const char *dir, const char *request, int port);
#endif
