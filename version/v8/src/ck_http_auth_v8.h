/* Internal admission for the loopback HTTP worker. Read one bounded snapshot
 * per request so atomic replacement never changes an in-flight principal. */
#include <strings.h>

typedef struct { char id[33]; } Principal;

static int same_principal(Principal a, Principal b) {
    return !strcmp(a.id, b.id);
}

#ifdef CK_NATIVE_AUTH
#include <openssl/crypto.h>
#include <openssl/sha.h>
typedef struct {
    unsigned count;
    const char *value;
} Bearer;

static enum MHD_Result collect_auth(void *ctx, enum MHD_ValueKind kind,
                                    const char *key, const char *value) {
    (void)kind;
    Bearer *auth = ctx;
    if (key && !strcasecmp(key, "Authorization")) {
        ++auth->count;
        auth->value = value;
    }
    return MHD_YES;
}

/* Exactly 32 hex principal characters, a space, 64 hex digest characters
 * and LF. Reject ambiguous keys, partial files and unexpected permissions. */
static int authorize(struct MHD_Connection *c, const char *path, Principal *p) {
    Bearer auth = {0};
    MHD_get_connection_values(c, MHD_HEADER_KIND, collect_auth, &auth);
    const char *hex = "0123456789abcdef";
    if (auth.count != 1 || !auth.value || strncasecmp(auth.value, "Bearer ", 7) ||
        strlen(auth.value + 7) != 64 || strspn(auth.value + 7, hex) != 64) return 0;
    unsigned char hash[SHA256_DIGEST_LENGTH];
    if (!SHA256((const unsigned char *)auth.value + 7, 64, hash)) return 0;
    char digest[64];
    for (size_t i = 0; i < sizeof hash; ++i) {
        digest[2*i] = hex[hash[i] >> 4];
        digest[2*i+1] = hex[hash[i] & 15];
    }
    if (*path != '/') return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    struct stat st;
    enum { RECORD = 98, MAX_RECORDS = 128 };
    char data[RECORD * MAX_RECORDS + 1];
    ssize_t n = -1;
    if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
        !(st.st_mode & 077) && st.st_size > 0 && st.st_size < (off_t)sizeof data)
        n = read(fd, data, sizeof data);
    close(fd);
    if (n <= 0 || n != st.st_size || n % RECORD) return 0;
    data[n] = 0;
    int matches = 0;
    for (char *row = data; row < data+n; row += RECORD) {
        if (row[32] != ' ' || row[97] != '\n' || strspn(row, hex) != 32 ||
            strspn(row+33, hex) != 64) return 0;
        if (!CRYPTO_memcmp(row+33, digest, sizeof digest)) {
            memcpy(p->id, row, 32);
            p->id[32] = 0;
            ++matches;
        }
    }
    return matches == 1;
}
#else
static int authorize(struct MHD_Connection *c, const char *path, Principal *p) {
    (void)c;
    (void)path;
    (void)p;
    return 0;
}
#endif
