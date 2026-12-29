#ifndef CK_WORKER_V8_H
#define CK_WORKER_V8_H
#include <stddef.h>

/* One POST operation per compiled speech service. Borrowed for the server lifetime. */
typedef struct {
    const char *path, *alias, *media;
    size_t max_bytes;
    unsigned sample_rate, max_frames, max_text_bytes;
} CKWorkerRouteV8;

typedef struct {
    CKWorkerRouteV8 route;
    const char *encoder_lib, *encoder_weights, *encoder_manifest;
    const char *decoder_lib, *decoder_weights, *decoder_manifest;
    const char *frontend, *lexicon, *bundle;
} CKWorkerPlanV8;

typedef int CKWorkerEntryV8(const CKWorkerPlanV8 *, const char *, int, int, char **);
CKWorkerEntryV8 ck_worker_audio_pair;
CKWorkerEntryV8 ck_worker_lexicon;
#endif
