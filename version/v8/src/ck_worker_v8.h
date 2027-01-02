#ifndef CK_WORKER_V8_H
#define CK_WORKER_V8_H
#include <stddef.h>
#include <stdint.h>

typedef int CKDecodeMonoV8(const uint8_t *, size_t, unsigned, unsigned, float **, int *, int *);
CKDecodeMonoV8 ck_mp3_mono;

typedef int CKExpandV8(const uint8_t *, float *, size_t);
typedef struct {
    CKExpandV8 *alaw, *mulaw;
    int (*mean)(const float *, const float *, float *, size_t);
    int (*encode)(const float *, uint8_t *, size_t, size_t);
} CKWaveBindingsV8;

#define CK_WAVE_BINDINGS {CK_AUDIO_ALAW_DECODE, CK_AUDIO_MULAW_DECODE, CK_AUDIO_STEREO_MEAN, CK_AUDIO_PCM16LE_ENCODE}

/* One POST operation per compiled speech service. Borrowed for the server lifetime. */
typedef struct {
    const char *path, *alias, *media;
    size_t max_bytes;
    unsigned sample_rate, max_frames, max_text_bytes;
    const char *stream, *bundle_identity, *release;
    const char *family, *schema;
    unsigned hint_bytes, hint_tokens, file_tokens, file_windows, stream_bytes;
    unsigned output_rate, frame_ms;
    const char *full_file, *http;
    unsigned file_bytes, file_frames, window_frames, timestamp_frames;
    int (*prefix)(const char *, const char *, uint32_t, int32_t *, int);
    int (*policy)(float *, int, const int32_t *, int, int, uint32_t);
    int resample_radius;
    const char *encoded_media, *pcm_media;
    int language_required, cancellable;
    unsigned pcm_sessions, idle_seconds;
    CKDecodeMonoV8 *decode_mono;
    CKWaveBindingsV8 codec;
} CKWorkerRouteV8;

typedef struct {
    CKWorkerRouteV8 route;
    const char *encoder_lib, *encoder_weights, *encoder_manifest;
    const char *decoder_lib, *decoder_weights, *decoder_manifest;
    const char *frontend, *lexicon, *bundle, *archive;
    const char *audio_resample, *audio_argmax;
    int portable_bf16, requires_avx2;
    int32_t prompt[64];
    int prompt_count;
} CKWorkerPlanV8;

typedef int CKWorkerEntryV8(const CKWorkerPlanV8 *, const char *, int, int, char **);
CKWorkerEntryV8 ck_worker_embeddings;
CKWorkerEntryV8 ck_worker_audio_pair;
CKWorkerEntryV8 ck_worker_audio_transducer;
CKWorkerEntryV8 ck_worker_audio_cross;
CKWorkerEntryV8 ck_worker_audio_cached;
CKWorkerEntryV8 ck_worker_audio_window;
CKWorkerEntryV8 ck_worker_lexicon;
#endif
