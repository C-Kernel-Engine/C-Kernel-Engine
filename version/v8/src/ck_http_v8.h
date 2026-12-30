#ifndef CK_HTTP_V8_H
#define CK_HTTP_V8_H
#include <stdatomic.h>
#include "ck_session_v8.h"

/* The caller owns the provider until the server returns. */
typedef struct { const char *name; void *pair; } CKASREntry;
typedef int (*ck_transcribe_v8)(void *, const uint8_t *, size_t, const char *, int *,
                                ck_session_token_callback_v8, void *, CKSessionGenerateResultV8 *);
typedef int (*ck_synthesize_v8)(void *, const char *, const char *, uint64_t, const atomic_int *);
typedef int (*ck_read_image_v8)(void *, const uint8_t *, size_t, char **);
int ck_http_reader_v8(void *reader, ck_read_image_v8 read_image, int port);
int ck_http_tts_v8(void *package, ck_synthesize_v8 synthesize, const char *identity, int port);
int ck_http_v8(const CKSessionConfigV8 *config, int port);
int ck_http_catalog_v8(const CKASREntry *models, size_t count, ck_transcribe_v8 callback, int port);
int ck_http_asr_v8(void *pair, ck_transcribe_v8 transcribe, int port);
struct json_object;
typedef int (*ck_score_v8)(void *, struct json_object *, struct json_object **);
int ck_http_decision_v8(void *package, ck_score_v8 score, int port);
typedef int (*ck_decision_entry_v8)(uint8_t *, size_t);
/* Takes a verified, open package fd. Caller owns the returned library handle. */
void *ck_load_decision_v8(int fd, const char **identity, ck_decision_entry_v8 *entry);
int ck_decision_host_v8(const char *dir, const char *request, int port);
#endif
