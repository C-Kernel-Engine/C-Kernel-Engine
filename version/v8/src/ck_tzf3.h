#ifndef CK_TZF3_H
#define CK_TZF3_H
#include <stddef.h>
#include <stdint.h>

enum ck_tzf_storage { CK_TZF_FLOAT, CK_TZF_CODES, CK_TZF_ZERO, CK_TZF_I8 };
struct ck_tzf_binding {
    const char *key;
    size_t offset, bytes;
    enum ck_tzf_storage storage;
};
struct ck_tzf_piece {
    const uint8_t *data;
    size_t size;
};
/* Caller supplies a fresh arena and sorted, disjoint compiler bindings.
 * Vocabulary slices borrow the authenticated archive. Discard arena on error. */
int ck_tzf3_bind(const uint8_t *archive, size_t length,
                 const struct ck_tzf_binding *bindings, size_t count,
                 uint8_t *arena, size_t capacity,
                 struct ck_tzf_piece *pieces, size_t piece_count);
#endif
