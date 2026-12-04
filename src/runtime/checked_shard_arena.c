#define _GNU_SOURCE
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct ck_arena_shard {
    int fd;
    size_t offset;
    size_t payload_end;
};

/* Map only inside a range we reserved. A final partial page is copied so
 * activations can start immediately after the aligned weight payload. */
void *ck_map_shard_arena(size_t size, const struct ck_arena_shard *shards, size_t count)
{
    const long page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || !size || !count || !shards) {
        errno = EINVAL;
        return NULL;
    }
    const size_t page = (size_t)page_size;
    size_t prev = 0;
    for (size_t i = 0; i < count; ++i) {
        const struct ck_arena_shard *s = &shards[i];
        if (!s->payload_end || s->offset % page || s->offset < prev || s->offset >= size ||
            s->payload_end > size - s->offset) {
            errno = EINVAL;
            return NULL;
        }
        struct stat st;
        if (fstat(s->fd, &st)) return NULL;
        if (!S_ISREG(st.st_mode) || st.st_size < 0 || (uintmax_t)st.st_size < s->payload_end) {
            errno = EINVAL;
            return NULL;
        }
        prev = s->offset + s->payload_end;
    }
    unsigned char *arena = mmap(NULL, size, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) return NULL;
    for (size_t i = 0; i < count; ++i) {
        const struct ck_arena_shard *s = &shards[i];
        const size_t whole = s->payload_end - s->payload_end % page;
        if (whole && mmap(arena + s->offset, whole, PROT_READ,
                          MAP_FIXED | MAP_PRIVATE, s->fd, 0) == MAP_FAILED)
            goto failed;
        for (size_t done = whole; done < s->payload_end;) {
            const ssize_t n = pread(s->fd, arena + s->offset + done,
                                    s->payload_end - done, (off_t)done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                if (!n) errno = EIO;
                goto failed;
            }
            done += (size_t)n;
        }
    }
    return arena;

failed: {
        const int saved = errno;
        munmap(arena, size);
        errno = saved;
        return NULL;
    }
}

int ck_unmap_shard_arena(void *arena, size_t size)
{
    return munmap(arena, size);
}
