/* Check the reader below the digest boundary, including every truncated prefix. */
#include "ck_tzf3.h"
#include <assert.h>

int main(void) {
    /* Shape [1,3], a single group, unused high nibble, FP32 scale 0.25. */
    uint8_t data[] = {
        'T','Z','F','3', 0,0,0,0, 0,0,0,0, 1,0,0,0,
        1,0,'w', 1,2, 1,0,0,0, 3,0,0,0, 4, 3,0,0,0, 0,0,
        0x80,0x7f,0,0, 0,0,0x80,0x3e, 1,0,0,0, 1,0,'x',
        0 /* trailing byte, outside the valid payload */
    };
    size_t n = sizeof(data) - 1;
    struct ck_tzf_binding b = {"w", 0, 12, CK_TZF_FLOAT};
    struct ck_tzf_piece piece;
    float arena[4] = {0, 0, 0, 42};
    #define LOAD(len) ck_tzf3_bind(data, (len), &b, 1, (uint8_t *)arena, 12, &piece, 1)
    assert(LOAD(n) == 0);
    assert(arena[0] == -2 && arena[1] == 0 && arena[2] == 1.75f);
    assert(piece.size == 1 && *piece.data == 'x');
    for (size_t i = 0; i < n; ++i) assert(LOAD(i) != 0);
    assert(LOAD(n + 1) != 0);
    data[3] = '7';
    assert(LOAD(n) != 0);
    data[3] = '3';
    data[7] = 128;
    assert(LOAD(n) != 0);
    data[7] = 0;
    data[42] = 0xc0;
    data[43] = 0x7f;
    assert(LOAD(n) != 0);
    data[42] = 0x80;
    data[43] = 0x3e;
    b.offset = 4;
    assert(LOAD(n) != 0);
    b.offset = 0;
    b.key = "absent";
    assert(LOAD(n) != 0);
    assert(arena[3] == 42);
    return 0;
}
