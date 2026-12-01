#ifndef READBACK_H
#define READBACK_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Blocking POSIX adapter to the native Kokoro frontend. Supply trusted absolute
   executable and data paths and a new output filename. Returns zero on success,
   the native exit code on rejection, or -1 on launch/wait failure (see errno). */
int readback_wav(const char *frontend, const char *bundle, const char *lexicon,
                 const char *output, uint32_t seed, const char *text);
#ifdef __cplusplus
}
#endif
#endif
