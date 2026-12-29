/* Native entry point for a compiler-bound, read-only Linux worker release. */
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

typedef struct { const char *path, *digest; } Asset;
typedef struct { int count; const char *args[4]; } Command;
#include "binding.h"

extern int ck_worker_host_main(int argc, char **argv);

static int verified(const char *path, const char *expected) {
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    unsigned char buffer[65536], digest[EVP_MAX_MD_SIZE];
    unsigned int length = 0;
    int ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), NULL);
    while (ok) {
        size_t n = fread(buffer, 1, sizeof buffer, file);
        if (!n) break;
        ok = EVP_DigestUpdate(ctx, buffer, n);
    }
    ok = ok && !ferror(file) && EVP_DigestFinal_ex(ctx, digest, &length) && length == 32;
    EVP_MD_CTX_free(ctx);
    fclose(file);
    if (!ok) return 0;
    char hex[65];
    for (unsigned i = 0; i < length; ++i)
        snprintf(hex + 2*i, 3, "%02x", digest[i]);
    return !strcmp(hex, expected);
}

static int allowed(int count, char **args) {
    for (const Command *c = commands; c->count; ++c) {
        if (c->count != count) continue;
        int i = 0;
        for (; i < count; ++i) {
            if (!strcmp(c->args[i], "*")) {
                if (!*args[i]) break;
            } else if (strcmp(c->args[i], args[i])) break;
        }
        if (i == count) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--capabilities"))
        return puts(manifest) < 0;
    int verify = argc == 2 && !strcmp(argv[1], "--verify");
    if (!verify && !allowed(argc - 1, argv + 1)) {
        fprintf(stderr, "Use --capabilities for supported worker commands\n");
        return 2;
    }
    char path[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", path, sizeof path);
    if (n <= 0 || n >= (ssize_t)sizeof path) return 1;
    path[n] = 0;
    char *base = strrchr(path, '/');
    if (!base) return 1;
    size_t prefix = (size_t)(base + 1 - path);
    for (const Asset *a = assets; a->path; ++a) {
        if (strlen(a->path) >= sizeof path - prefix) return 1;
        strcpy(path + prefix, a->path);
        if (!verified(path, a->digest)) {
            fprintf(stderr, "Worker integrity failure on %s\n", a->path);
            return 1;
        }
    }
    if (verify) return 0;
    if (sizeof "runtime" > sizeof path - prefix) return 1;
    strcpy(path + prefix, "runtime");
    char *args[8] = {argv[0], binding, path};
    int count = 3;
    if (strcmp(argv[1], "--repl"))
        for (int i = 1; i < argc; ++i) args[count++] = argv[i];
    return ck_worker_host_main(count, args);
}
