/* Invoke a trusted local lexicon package with its existing identity checks.
 * One native child per utterance. No shell or Python frontend. */
#define _POSIX_C_SOURCE 200809L
#include <stdatomic.h>
#include <stdint.h>
#include <errno.h>
#include "../src/ck_worker_v8.h"
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

typedef struct {
    char frontend[4096], lexicon[4096], bundle[4096];
} LexiconPackage;

#ifdef CK_NATIVE_HTTP
#include "../src/ck_http_v8.h"
#endif

static int synthesize(void *context, const char *text, const char *output, uint64_t seed, const atomic_int *cancel) {
    LexiconPackage *pkg = context;
    if (!text || !*text || strlen(text) > 1024) return 2;
    char number[32];
    snprintf(number, sizeof number, "%llu", (unsigned long long)seed);
    char *argv[] = {pkg->frontend, pkg->bundle, pkg->lexicon, (char *)output, number, (char *)text, NULL};
    pid_t pid;
    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr)) return 1;
    int failed = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP) ||
                 posix_spawnattr_setpgroup(&attr, 0) ||
                 posix_spawn(&pid, pkg->frontend, NULL, &attr, argv, environ);
    posix_spawnattr_destroy(&attr);
    if (failed) return 1;
    struct timespec pause = {.tv_nsec = 50000000};
    int status = 0;
    for (int i = 0; i < 1200; i++) {
        pid_t result = waitpid(pid, &status, WNOHANG);
        if (result == pid) {
            if (!WIFEXITED(status)) return 1;
            return WEXITSTATUS(status);
        }
        if (result < 0 && errno != EINTR) return 1;
        if (cancel && atomic_load(cancel)) break;
        nanosleep(&pause, NULL);
    }
    kill(-pid, SIGKILL);
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return 1;
}

int ck_worker_lexicon(const CKWorkerPlanV8 *plan, const char *root, int port, int argc, char **argv) {
    LexiconPackage pkg;
    if (!*root ||
        snprintf(pkg.frontend, sizeof(pkg.frontend), "%s/%s", root, plan->frontend) >= (int)sizeof(pkg.frontend) ||
        snprintf(pkg.lexicon, sizeof(pkg.lexicon), "%s/%s", root, plan->lexicon) >= (int)sizeof(pkg.lexicon) ||
        snprintf(pkg.bundle, sizeof(pkg.bundle), "%s/%s", root, plan->bundle) >= (int)sizeof(pkg.bundle) ||
        access(pkg.frontend, X_OK) || access(pkg.lexicon, R_OK) || access(pkg.bundle, X_OK)) {
        fprintf(stderr, "Missing native speech frontend, lexicon or bundle\n");
        return 1;
    }
#ifdef CK_NATIVE_HTTP
    if (port) return plan->route.path ? ck_http_tts_route_v8(&pkg, synthesize, port, &plan->route)
                                      : ck_http_tts_v8(&pkg, synthesize, port);
#else
    if (port) {
        fprintf(stderr, "Build make ck-host-v8 for native HTTP.\n");
        return 1;
    }
#endif
    if (argc == 4 && !strcmp(argv[0], "--prompt") && !strcmp(argv[2], "--output"))
        return synthesize(&pkg, argv[1], argv[3], 42, NULL);
    if (argc != 2 || strcmp(argv[0], "--output-dir")) {
        fprintf(stderr, "Expected --prompt TEXT --output WAV or --output-dir DIR\n");
        return 2;
    }
    char *line = NULL;
    size_t size = 0;
    unsigned count = 0;
    int rc = 0;
    puts("Enter one utterance per line. /exit quits.");
    for (;;) {
        printf("Speech> ");
        fflush(stdout);
        ssize_t n = getline(&line, &size, stdin);
        if (n < 0) break;
        while (n && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (!n) continue;
        if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
        char path[4096];
        if (snprintf(path, sizeof(path), "%s/speech-%06u.wav", argv[1], ++count) >= (int)sizeof(path)) {
            rc = 1;
            break;
        }
        /* The native WAV writer exclusively creates the output. */
        if (synthesize(&pkg, line, path, 42, NULL)) {
            fprintf(stderr, "Synthesis failed for utterance %u\n", count);
            rc = 1;
        } else printf("Wrote %s\n", path);
    }
    free(line);
    return rc;
}


int ck_lexicon_host_v8(const char *root, int port, int argc, char **argv) {
    static const CKWorkerPlanV8 legacy = {
        .frontend = "frontend/native-kokoro-text", .lexicon = "frontend/us-gold.cklex", .bundle = "bundle"
    };
    return ck_worker_lexicon(&legacy, root, port, argc, argv);
}
