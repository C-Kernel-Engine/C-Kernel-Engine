/* Build-time defines select the checked two-argument entry and its pinned identity. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern const char *ck_checked_bundle_build_identity(void);
extern int ENTRY(uint8_t *, size_t);

int main(void) {
    if (strcmp(ck_checked_bundle_build_identity(), EXPECTED_ID) != 0) return 1;
    uint8_t *arena = aligned_alloc(64, (ARENA_BYTES + 63u) & ~(size_t)63);
    if (!arena) return 2;
    int status = 3;
    if (fread(arena, 1, ARENA_BYTES, stdin) == ARENA_BYTES && getchar() == EOF &&
        ENTRY(arena, ARENA_BYTES) == 0 &&
        fwrite(arena, 1, ARENA_BYTES, stdout) == ARENA_BYTES && fflush(stdout) == 0)
        status = 0;
    free(arena);
    return status;
}
