#define _POSIX_C_SOURCE 200809L
#include "readback.h"
#include <errno.h>
#include <inttypes.h>
#include <spawn.h>
#include <stdio.h>
#include <sys/wait.h>

extern char **environ;

int readback_wav(const char *frontend, const char *bundle, const char *lexicon,
                 const char *output, uint32_t seed, const char *text) {
    if (!frontend || *frontend != '/' || !bundle || *bundle != '/' ||
        !lexicon || *lexicon != '/' || !output || *output != '/' ||
        !text || !*text) {
        errno = EINVAL;
        return -1;
    }
    char digits[11];
    snprintf(digits, sizeof(digits), "%" PRIu32, seed);
    char *args[] = {(char *)frontend, (char *)bundle, (char *)lexicon,
                    (char *)output, digits, (char *)text, NULL};
    pid_t child;
    int error = posix_spawn(&child, frontend, NULL, NULL, args, environ);
    if (error) {
        errno = error;
        return -1;
    }
    int status;
    while (waitpid(child, &status, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    errno = EINTR;
    return -1;
}
