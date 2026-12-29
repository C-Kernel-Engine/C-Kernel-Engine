#ifndef CK_HTTP_V8_H
#define CK_HTTP_V8_H
#include "ck_session_v8.h"
#include <stdatomic.h>
#include "ck_worker_v8.h"

/* The caller owns the provider until the server returns. */
/* One PCM16 mono transport profile per worker. A catalog may contain
 * multiple pairs with the same input format and different prompt support. */
typedef struct {
    const char *family, *schema;
    unsigned sample_rate_hz, max_seconds, hint_bytes, hint_tokens;
    size_t max_upload_bytes;
} CKASRProfile;
typedef struct { const char *name; void *pair; int hints; } CKASREntry;
typedef int (*ck_transcribe_v8)(void *, const uint8_t *, size_t, const char *, int *, int,
                                ck_session_token_callback_v8, void *, CKSessionGenerateResultV8 *);
typedef int (*ck_synthesize_v8)(void *, const char *, const char *, uint64_t, const atomic_int *);
typedef int (*ck_read_image_v8)(void *, const uint8_t *, size_t, char **);
int ck_http_reader_v8(void *reader, ck_read_image_v8 read_image, int port);
int ck_http_tts_v8(void *package, ck_synthesize_v8 synthesize, int port);
int ck_http_v8(const CKSessionConfigV8 *config, int port);
int ck_http_asr_v8(const CKASRProfile *, void *pair, int hints, ck_transcribe_v8 transcribe, int port);
int ck_http_asr_route_v8(const CKASRProfile *, void *, int, ck_transcribe_v8, int, const CKWorkerRouteV8 *);
int ck_http_tts_route_v8(void *, ck_synthesize_v8, int, const CKWorkerRouteV8 *);
struct json_object;
typedef int (*ck_score_v8)(void *, struct json_object *, struct json_object **);
int ck_http_decision_v8(void *package, ck_score_v8 score, int port);
typedef int (*ck_decision_entry_v8)(uint8_t *, size_t);
/* Takes a verified, open package fd. Caller owns the returned library handle. */
void *ck_load_decision_v8(int fd, const char **identity, ck_decision_entry_v8 *entry);
int ck_decision_host_v8(const char *dir, const char *request, int port);
#endif
