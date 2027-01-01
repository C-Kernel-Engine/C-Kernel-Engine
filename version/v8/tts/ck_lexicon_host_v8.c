/* Invoke a trusted local lexicon package with its existing identity checks.
 * One native child per utterance. No shell or Python frontend. */
#define _POSIX_C_SOURCE 200809L
#include <stdatomic.h>
#include <stdint.h>
#include <errno.h>
#include "../src/ck_worker_v8.h"
#include "../src/ck_service_defaults_v8.h"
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
    unsigned max_text_bytes;
} LexiconPackage;

#ifdef CK_NATIVE_HTTP
#include "../src/ck_http_v8.h"
#include <json-c/json.h>
#endif

static int synthesize(void *context, const char *text, const char *output, uint64_t seed, const atomic_int *cancel) {
    LexiconPackage *pkg = context;
    if (!text || !*text || strlen(text) > pkg->max_text_bytes) return 2;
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
    LexiconPackage pkg = { .max_text_bytes = plan->route.max_text_bytes };
    if (!*root ||
        snprintf(pkg.frontend, sizeof(pkg.frontend), "%s/%s", root, plan->frontend) >= (int)sizeof(pkg.frontend) ||
        snprintf(pkg.lexicon, sizeof(pkg.lexicon), "%s/%s", root, plan->lexicon) >= (int)sizeof(pkg.lexicon) ||
        snprintf(pkg.bundle, sizeof(pkg.bundle), "%s/%s", root, plan->bundle) >= (int)sizeof(pkg.bundle) ||
        access(pkg.frontend, X_OK) || access(pkg.lexicon, R_OK) || access(pkg.bundle, X_OK)) {
        fprintf(stderr, "Missing native speech frontend, lexicon or bundle\n");
        return 1;
    }
#ifdef CK_NATIVE_HTTP
    if (port) return ck_http_tts_route_v8(&pkg, synthesize, port, &plan->route);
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
    CKWorkerPlanV8 legacy = { .route = CK_DEFAULT_LEXICON, CK_DEFAULT_LEXICON_FILES };
#ifdef CK_NATIVE_HTTP
    /* Unbound packages have no compiler-verified identity. Only advertise
     * their local streaming route when the package supplies its digest. */
    if (port && legacy.route.stream) {
        char path[4160];
        int n = snprintf(path, sizeof path, "%s/%s/bundle_manifest.json", root, legacy.bundle);
        if (n < 0 || (size_t)n >= sizeof path) return 1;
        json_object *manifest = json_object_from_file(path);
        json_object *id = NULL;
        if (manifest && json_object_object_get_ex(manifest, "bundle_identity_sha256", &id) &&
            json_object_is_type(id, json_type_string) && json_object_get_string_len(id) == 64 &&
            strspn(json_object_get_string(id), "0123456789abcdef") == 64)
            legacy.route.bundle_identity = json_object_get_string(id);
        else
            legacy.route.stream = NULL;
        int rc = ck_worker_lexicon(&legacy, root, port, argc, argv);
        json_object_put(manifest);
        return rc;
    }
#endif
    return ck_worker_lexicon(&legacy, root, port, argc, argv);
}
