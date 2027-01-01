#ifndef CK_MP3_OPS_V8_H
#define CK_MP3_OPS_V8_H
#include <stddef.h>

/* A generated worker supplies one immutable binding per decoder. */
typedef struct {
    int (*project)(const float *, size_t, const float *, size_t, float *, size_t);
    int (*overlap)(const float *, const float *, float *, size_t);
} CKMp3OpsV8;

extern const CKMp3OpsV8 ck_mp3_ops;
#endif
