/* Exercise the real HTTP host with deterministic provider callbacks, no weights. */
#include "ck_http_v8.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int audio(void *p, CKASRTrace *trace, const uint8_t *bytes, size_t n,
                 const char *hint, int *count, int full, int format, ck_session_token_callback_v8 emit, void *out, CKSessionGenerateResultV8 *result) {
    (void)p;
    (void)trace; (void)full; (void)format;
    *count = *hint ? 1 : 0;
    if (n != 4 || memcmp(bytes, "w\0av", 4)) return CK_SESSION_V8_ERROR_INVALID_ARGUMENT;
    result->generated_tokens = 1;
    result->stop_reason = CK_SESSION_STOP_EOS;
    return emit(out, 1, "voice", 5, 0);
}

static int image(void *p, const uint8_t *bytes, size_t n, char **json) {
    (void)p;
    if (n != 3 || memcmp(bytes, "p\0m", 3)) return 400;
    *json = strdup("{\"text\":\"page\"}");
    return *json ? 200 : 500;
}

static int speech(void *p, const char *input, const char *path, uint64_t seed, const atomic_int *cancel) {
    (void)seed; (void)cancel;
    (void)p;
    if (strcmp(input, "hello") && strcmp(input, "hello.")) return 2;
    FILE *fp = fopen(path, "wb");
    if (!fp) return 1;
    /* WAV framing is covered by the generated package test. */
    const unsigned char bytes[46] = "RIFF\046\0\0\0WAVEfmt \020\0\0\0\1\0\1\0\300\135\0\0\200\273\0\0\2\0\020\0data\2";
    size_t n = fwrite(bytes, 1, sizeof(bytes), fp);
    return fclose(fp) || n != sizeof(bytes);
}

int main(int argc, char **argv) {
    if (argc != 6 || strcmp(argv[3], "--server") || strcmp(argv[4], "--port")) return 1;
    static const CKWorkerRouteV8 fixture = {
        .family="fixture", .schema="cke.fixture.capabilities.v1", .sample_rate=8000,
        .max_frames=40000, .hint_bytes=16, .hint_tokens=4, .max_bytes=81920,
        .path="/v1/audio/transcriptions", .alias="/audio/transcriptions", .media="audio/wav"
    };
    static const CKWorkerRouteV8 tts = {
        .family="fixture", .schema="cke.tts.capabilities.v1", .output_rate=24000,
        .max_bytes=65536, .max_text_bytes=1024, .stream_bytes=8192, .bundle_identity="fixture",
        .path="/v1/audio/speech", .stream="/audio/speech", .media="application/json"
    };
    int port = atoi(argv[5]);
    if (!strcmp(argv[1], "--reader")) return ck_http_reader_v8(NULL, image, port);
    if (!strcmp(argv[1], "--asr")) return ck_http_asr_route_v8(NULL, 1, audio, port, &fixture);
    if (!strcmp(argv[1], "--tts")) return ck_http_tts_route_v8(NULL, speech, port, &tts);
    return 1;
}
