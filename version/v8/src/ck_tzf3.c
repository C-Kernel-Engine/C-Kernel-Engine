/* TZF3 checkpoint adapter. No inference or model-specific tensor names. */
#include "ck_tzf3.h"
#include "ckernel_quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *base;
    size_t size, pos;
    int error;
} Reader;

static const uint8_t *take(Reader *r, size_t n) {
    if (r->error || n > r->size - r->pos) {
        r->error = 1;
        return NULL;
    }
    const uint8_t *p = r->base + r->pos;
    r->pos += n;
    return p;
}

static uint32_t number(Reader *r, size_t n) {
    const uint8_t *p = take(r, n);
    uint32_t x = 0;
    if (p)
        for (size_t i = 0; i < n; ++i) x |= (uint32_t)p[i] << (8 * i);
    return x;
}

static struct ck_tzf_piece string(Reader *r) {
    size_t n = number(r, 2);
    return (struct ck_tzf_piece){take(r, n), n};
}

static int compare_key(const void *key, const void *item) {
    return strcmp(key, ((const struct ck_tzf_binding *)item)->key);
}

static float read_float(const uint8_t *p, int half) {
    if (half) return ck_fp16_to_fp32_soft(p[0] | (uint16_t)p[1] << 8);
    uint32_t bits = p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

typedef struct {
    const struct ck_tzf_binding *bindings;
    size_t count;
    uint8_t *arena, *seen;
} Targets;

static uint8_t *claim(Targets *t, const struct ck_tzf_binding *b,
                      enum ck_tzf_storage storage, size_t bytes) {
    if (!b || b->storage != storage || b->bytes != bytes || t->seen[b - t->bindings])
        return NULL;
    t->seen[b - t->bindings] = 1;
    return t->arena + b->offset;
}

static int tensor(Reader *r, Targets *t) {
    struct ck_tzf_piece name = string(r);
    char key[1032];
    if (!name.data || !name.size || name.size > 1024 ||
        memchr(name.data, 0, name.size) || memchr(name.data, ':', name.size)) return -1;
    memcpy(key, name.data, name.size);
    key[name.size] = 0;
    const struct ck_tzf_binding *dense = bsearch(key, t->bindings, t->count,
                                                sizeof(*dense), compare_key);
    unsigned tag = number(r, 1), rank = number(r, 1);
    if (tag > 1 || rank > 8) return -1;
    size_t n = 1, rows = 1;
    for (unsigned i = 0; i < rank; ++i) {
        size_t dim = number(r, 4);
        if (!dim || dim > (1u << 26) / n) return -1;
        if (!i) rows = dim;
        n *= dim;
    }
    if (!tag) {
        take(r, -r->pos & 3);
        const uint8_t *raw = take(r, n * 4);
        if (!raw) return -1;
        if (!dense) return 0;
        float *dst = (float *)claim(t, dense, CK_TZF_FLOAT, n * 4);
        if (!dst) return -1;
        for (size_t i = 0; i < n; ++i) {
            dst[i] = read_float(raw + i * 4, 0);
            if (!isfinite(dst[i])) return -1;
        }
        return 0;
    }
    unsigned bits = number(r, 1), group = number(r, 4), half = number(r, 1);
    if (!rank || (bits != 4 && bits != 8) || !group || group > 65536 || half > 1)
        return -1;
    size_t width = n / rows, stride = (width + group - 1) / group * group;
    if (stride > (1u << 28) / rows) return -1;
    size_t total = stride * rows, groups = total / group, step = half ? 2 : 4;
    size_t bytes = bits == 4 ? (total + 1) / 2 : total;
    take(r, -r->pos & 3);
    const uint8_t *codes = take(r, bytes);
    take(r, -r->pos & 3);
    const uint8_t *scales = take(r, groups * step);
    if (!codes || !scales) return -1;
    if (!dense) {
        /* The graph can omit entire tensors, never one half of a packed pair. */
        strcpy(key + name.size, ":codes");
        const struct ck_tzf_binding *packed = bsearch(key, t->bindings, t->count,
                                                     sizeof(*packed), compare_key);
        if (!packed) return 0;
        if (bits == 4 ? (rank != 2 || group != 64) : (group != width)) return -1;
        strcpy(key + name.size, ":scale");
        const struct ck_tzf_binding *scale = bsearch(key, t->bindings, t->count,
                                                    sizeof(*scale), compare_key);
        uint8_t *dst = claim(t, packed, bits == 4 ? CK_TZF_CODES : CK_TZF_I8, bytes);
        float *out = (float *)claim(t, scale, CK_TZF_FLOAT, groups * 4);
        if (!dst || !out) return -1;
        memcpy(dst, codes, bytes);
        for (size_t i = 0; i < groups; ++i) {
            out[i] = read_float(scales + i * step, half);
            if (!isfinite(out[i])) return -1;
        }
        return 0;
    }
    float *out = (float *)claim(t, dense, CK_TZF_FLOAT, n * 4);
    if (!out) return -1;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < width; ++col) {
            size_t i = row * stride + col;
            int q = bits == 8 ? (int8_t)codes[i]
                              : ((codes[i / 2] >> (4 * (i % 2))) & 15) - 8;
            float value = q * read_float(scales + i / group * step, half);
            if (!isfinite(value)) return -1;
            *out++ = value;
        }
    }
    return 0;
}

int ck_tzf3_bind(const uint8_t *archive, size_t length,
                 const struct ck_tzf_binding *bindings, size_t count,
                 uint8_t *arena, size_t capacity,
                 struct ck_tzf_piece *pieces, size_t piece_count) {
    if (!archive || length < 4 || length > (128u << 20) || memcmp(archive, "TZF3", 4) ||
        !bindings || !count || count > 131072 || !arena || !pieces ||
        !piece_count || piece_count > 65536) return -1;
    Reader r = {archive, length, 4, 0};
    for (int table = 0; table < 2; ++table) {
        size_t entries = number(&r, 4);
        if (entries > 65536) return -1;
        for (size_t i = 0; i < entries; ++i) {
            string(&r);
            if (table) string(&r); else take(&r, 4);
            if (r.error) return -1;
        }
    }
    size_t tensors = number(&r, 4);
    if (!tensors || tensors > 65536) return -1;
    Targets t = {bindings, count, arena, calloc(count, 1)};
    if (!t.seen) return -1;
    int status = -1;
    for (size_t i = 0; i < count; ++i) {
        const struct ck_tzf_binding *b = bindings + i;
        if (!b->key || (i && strcmp(b[-1].key, b->key) >= 0) || !b->bytes ||
            b->offset > capacity || b->bytes > capacity - b->offset ||
            ((uintptr_t)(arena + b->offset) & 3)) goto done;
        if (b->storage == CK_TZF_ZERO) {
            memset(arena + b->offset, 0, b->bytes);
            t.seen[i] = 1;
        }
    }
    for (size_t i = 0; i < tensors; ++i)
        if (tensor(&r, &t)) goto done;
    if (memchr(t.seen, 0, count) || number(&r, 4) != piece_count) goto done;
    for (size_t i = 0; i < piece_count; ++i) pieces[i] = string(&r);
    if (!r.error && r.pos == length) status = 0;
done:
    free(t.seen);
    return status;
}
