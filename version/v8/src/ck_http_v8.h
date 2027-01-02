#ifndef CK_HTTP_V8_H
#define CK_HTTP_V8_H
#include <stdatomic.h>
#include "ck_session_v8.h"
#include <stdatomic.h>
#include "ck_worker_v8.h"

/* The caller owns the provider until the server returns. */
enum { CK_AUDIO_WAVE, CK_AUDIO_COMPRESSED, CK_AUDIO_PCM16 };
typedef struct { const char *name; void *pair; int hints; } CKASREntry;
typedef struct {
    const char *language;
    atomic_int cancel;
    struct CKWindowBatchV8 *batch;
    unsigned windows, handoffs;
    int more;
    void *state;
    void (*release)(void *);
    int count;
    int ids[4096], frames[4096];
} CKASRTrace;
struct json_object;
void ck_asr_trace_json(struct json_object *, const CKASRTrace *, unsigned);
typedef int (*ck_transcribe_v8)(void *, CKASRTrace *, const uint8_t *, size_t, const char *, int *, int, int,
                                ck_session_token_callback_v8, void *, CKSessionGenerateResultV8 *);
typedef int (*ck_synthesize_v8)(void *, const char *, const char *, uint64_t, const atomic_int *);
typedef int (*ck_read_image_v8)(void *, const uint8_t *, size_t, char **);
int ck_http_reader_v8(void *reader, ck_read_image_v8 read_image, int port);
int ck_http_v8(const CKSessionConfigV8 *config, int port);
int ck_http_catalog_v8(const CKWorkerRouteV8 *, const CKASREntry *, size_t, ck_transcribe_v8, int);
int ck_http_asr_route_v8(void *, int, ck_transcribe_v8, int, const CKWorkerRouteV8 *);
int ck_http_tts_route_v8(void *, ck_synthesize_v8, int, const CKWorkerRouteV8 *);
struct json_object;
typedef int (*ck_score_v8)(void *, struct json_object *, struct json_object **);
int ck_http_json_route_v8(void *, ck_score_v8, int, const CKWorkerRouteV8 *);
int ck_http_decision_v8(void *package, ck_score_v8 score, int port);
typedef int (*ck_decision_entry_v8)(uint8_t *, size_t);
/* Takes a verified, open package fd. Caller owns the returned library handle. */
void *ck_load_decision_v8(int fd, const char **identity, ck_decision_entry_v8 *entry);
int ck_decision_host_v8(const char *dir, const char *request, int port);
#endif
