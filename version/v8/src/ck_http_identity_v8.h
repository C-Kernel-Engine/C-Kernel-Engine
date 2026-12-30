/* Optional Linux native text measurements. The trusted bundle must remain
 * immutable. Capture file metadata before session initialization and verify
 * it after hashing, including the executable mappings selected by ld.so. */
#if defined(CK_NATIVE_AUTH) && defined(__linux__)
#include <openssl/rand.h>
#include <sys/sysmacros.h>
#include <limits.h>
#include "ck_host_digest_v8.h"

static const char *const measured_names[] = {
    "libmodel.so", "libckernel_engine.so", "libckernel_tokenizer.so",
    "weights.bump", "weights_manifest.map", "tokenizer.json", NULL
};
enum { MEASURED_COUNT = sizeof(measured_names) / sizeof(*measured_names) };
typedef struct {
    struct stat before[MEASURED_COUNT];
    char path[MEASURED_COUNT][PATH_MAX];
} NativeFiles;

static int snapshot_files(NativeFiles *files, const CKSessionConfigV8 *config) {
    const char *lib = config->model_library_path;
    const char *slash = strrchr(lib, '/');
    if (!slash || slash - lib >= PATH_MAX) return 0;
    for (int i = 0; i < MEASURED_COUNT; ++i) {
        char *p = files->path[i];
        if (!measured_names[i]) strcpy(p, "/proc/self/exe");
        else if (snprintf(p, PATH_MAX, "%.*s/%s", (int)(slash-lib), lib, measured_names[i]) >= PATH_MAX)
            return 0;
        if (stat(p, &files->before[i]) || !S_ISREG(files->before[i].st_mode)) return 0;
    }
    return !strcmp(files->path[0], lib) && !strcmp(files->path[3], config->weights_path) &&
           !strcmp(files->path[4], config->manifest_path);
}

static int unchanged(const struct stat *a, const struct stat *b) {
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size &&
           a->st_ctim.tv_sec == b->st_ctim.tv_sec && a->st_ctim.tv_nsec == b->st_ctim.tv_nsec;
}

static int mapped_libraries(const NativeFiles *files) {
    FILE *maps = fopen("/proc/self/maps", "r");
    if (!maps) return 0;
    unsigned found = 0;
    char *line = NULL;
    size_t size = 0;
    while (getline(&line, &size, maps) > 0) {
        unsigned maj, min;
        unsigned long long inode;
        char mode[5];
        int start = 0;
        if (sscanf(line, "%*s %4s %*s %x:%x %llu %n", mode, &maj, &min, &inode, &start) != 4 ||
            !start || !strchr(mode, 'x')) continue;
        char *name = strrchr(line + start, '/');
        if (!name) continue;
        ++name;
        name[strcspn(name, "\n")] = 0;
        for (int i = 0; i < 3; ++i) {
            const struct stat *st = files->before + i;
            if (strcmp(name, measured_names[i])) continue;
            if (st->st_dev != makedev(maj, min) || st->st_ino != inode) goto fail;
            found |= 1u << i;
        }
    }
    if (ferror(maps)) goto fail;
    free(line);
    fclose(maps);
    return found == 7;
fail:
    free(line);
    fclose(maps);
    return 0;
}

static int measure_native(const NativeFiles *files, Host *host, const CKSessionConfigV8 *config) {
    CKModelRuntimeDescriptorV8 descriptor = {0};
    unsigned char random[16], digest[32];
    char instance[33], hex[MEASURED_COUNT][65], identity[65];
    if (!mapped_libraries(files) || RAND_bytes(random, sizeof random) != 1 ||
        ck_session_v8_get_model_descriptor(host->session, &descriptor, sizeof descriptor)) return 0;
    int context = config->context_length > 0 ? config->context_length : descriptor.context_length;
    if (context <= 0) return 0;
    for (int i = 0; i < 16; ++i) snprintf(instance+2*i, 3, "%02x", random[i]);
    for (int i = 0; i < MEASURED_COUNT; ++i) {
        struct stat st;
        int fd = open(files->path[i], O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return 0;
        int ok = !fstat(fd, &st) && unchanged(files->before+i, &st) && host_file_sha256(fd, hex[i]);
        close(fd);
        if (!ok) return 0;
    }
    /* Match compact JSON with asset keys in measured_names order. The host
     * executable is a separate pin because it contains the session code. */
    json_object *assets = json_object_new_object();
    for (int i = 0; i < MEASURED_COUNT; ++i) {
        struct stat st;
        if (stat(files->path[i], &st) || !unchanged(files->before+i, &st)) {
            json_object_put(assets);
            return 0;
        }
        if (measured_names[i]) json_object_object_add(assets, measured_names[i], json_object_new_string(hex[i]));
    }
    const char *payload = json_object_to_json_string_ext(assets, JSON_C_TO_STRING_PLAIN);
    if (!payload || !SHA256((const unsigned char *)payload, strlen(payload), digest)) {
        json_object_put(assets);
        return 0;
    }
    for (int i = 0; i < 32; ++i) snprintf(identity+2*i, 3, "%02x", digest[i]);
    int n = snprintf(host->identity, sizeof host->identity,
        "{\"schema\":\"cke.loaded_serving_identity.v1\",\"model\":\"local\","
        "\"identity_method\":\"native_ordered_assets_v1\",\"session_artifact\":\"ck-host-v8\","
        "\"server_instance_id\":\"%s\",\"serving_identity\":\"%s\","
        "\"session_library_sha256\":\"%s\",\"assets_sha256\":%s,"
        "\"effective_serving\":{\"schema\":\"cke.effective_serving.v1\","
        "\"configured_mode\":\"%s\",\"active_context_limit\":%d,\"default_max_output_tokens\":64,"
        "\"output_protocol\":null,\"stop_on_text\":[],\"stop_at_eos\":true,"
        "\"queue_depth\":%u,\"resident_slots\":%d,\"batch_schedule\":%d}}",
        instance, identity, hex[MEASURED_COUNT-1], payload, host->text.raw ? "raw" : "templated",
        context, host->admission.capacity, host->text.resident ? host->text.slots : 0,
        host->text.batch ? (int)host->text.batch->schedule : -1);
    json_object_put(assets);
    return n > 0 && (size_t)n < sizeof host->identity;
}
#else
typedef struct { int unavailable; } NativeFiles;
static int snapshot_files(NativeFiles *files, const CKSessionConfigV8 *config) {
    (void)files; (void)config;
    return 0;
}
static int measure_native(const NativeFiles *files, Host *host, const CKSessionConfigV8 *config) {
    (void)files; (void)host; (void)config;
    return 0;
}
#endif
