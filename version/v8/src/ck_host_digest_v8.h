#pragma once
#include <openssl/evp.h>

static int host_file_sha256(int fd, char hex[65]) {
    unsigned char block[65536], hash[32];
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    int ok = ctx && EVP_DigestInit_ex(ctx, EVP_sha256(), NULL);
    ssize_t n = -1;
    while (ok && (n = read(fd, block, sizeof(block))) > 0)
        ok = EVP_DigestUpdate(ctx, block, (size_t)n);
    ok = ok && n == 0 && EVP_DigestFinal_ex(ctx, hash, NULL);
    EVP_MD_CTX_free(ctx);
    if (!ok) return 0;
    for (int i = 0; i < 32; i++) snprintf(hex+2*i, 3, "%02x", hash[i]);
    return 1;
}
