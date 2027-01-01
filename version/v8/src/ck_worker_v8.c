/* Native entry point for a compiler-bound, read-only Linux worker release. */
#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

typedef struct { const char *path, *digest; } Asset;
typedef struct { int count; const char *args[4]; } Command;
#include "ck_worker_v8.h"
#include "binding.h"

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
    int port = 0;
    if (!strcmp(argv[1], "--server")) {
        port = 8080;
        if (argc == 4) {
            port = 0;
            for (const char *p = argv[3]; *p; ++p) {
                if (*p < '0' || *p > '9') return 2;
                port = port * 10 + (*p - '0');
                if (port > 65535) return 2;
            }
            if (!port) return 2;
        }
    }
    return execute_worker(&plan, path, port, argc - 1, argv + 1);
}
