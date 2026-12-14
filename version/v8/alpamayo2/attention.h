#include "checked_parallel.h"
#include <math.h>
#include <string.h>

typedef struct {
    const float *q, *k, *v;
    float *out, *scores;
    int rows, prefix, dim, kv_heads, causal;
} Attention;

// Six independent queries share each packed 16-column tile. Accumulate
// over channels for QK and over visible keys for the weighted values.
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
enum { QUERY_TILE = 6, HEAD_SPACE = CAP * (QUERY_TILE + 2 * 128) };
_Static_assert(CAP % 16 == 0 && 16 * HEAD_SPACE <= MAX_PROMPT * 9216, "attention scratch");

static inline void multiply_tile(const float *x, int pitch, const float *w, int depth, float *out,
                                 int stride, int valid, int columns) {
    __m256 lo[QUERY_TILE], hi[QUERY_TILE];
    const float *row[QUERY_TILE];
    for (int r = 0; r < QUERY_TILE; r++) {
        lo[r] = hi[r] = _mm256_setzero_ps();
        row[r] = x + (r < valid ? r : 0) * pitch;
    }
    for (int j = 0; j < depth; j++) {
        __m256 a = _mm256_loadu_ps(w + 16 * j), b = _mm256_loadu_ps(w + 16 * j + 8);
#pragma GCC unroll 6
        for (int r = 0; r < QUERY_TILE; r++) {
            __m256 v = _mm256_set1_ps(row[r][j]);
            lo[r] = _mm256_fmadd_ps(v, a, lo[r]);
            hi[r] = _mm256_fmadd_ps(v, b, hi[r]);
        }
    }
    for (int r = 0; r < valid; r++) {
        _mm256_storeu_ps(out + r * stride, lo[r]);
        if (columns == 16)
            _mm256_storeu_ps(out + r * stride + 8, hi[r]);
    }
}

static void tiled_head(const Attention *a, int h) {
    const int d = a->dim, n = a->prefix + a->rows, stride = d * a->kv_heads,
              offset = h * a->kv_heads / 16 * d;
    const float scale = 1.f / sqrtf(d);
    // Each head owns a disjoint slice of the idle projection staging area.
    float *scores = a->scores + h * HEAD_SPACE, *keys = scores + QUERY_TILE * CAP,
          *values = keys + CAP * 128;
    for (int j = 0; j < n; j++) {
        const float *k = a->k + j * stride + offset, *v = a->v + j * stride + offset;
        float *panel = keys + (j / 16) * 16 * d + j % 16;
        for (int c = 0; c < d; c++)
            panel[c * 16] = k[c];
        for (int c = 0; c < d; c += 16) {
            float *dst = values + c * n + j * 16;
            if (c + 16 > d)
                memset(dst + 8, 0, 8 * sizeof(float));
            memcpy(dst, v + c, (c + 16 > d ? 8 : 16) * sizeof(float));
        }
    }
    // The final score tile may read padded keys, but only live scores
    // participate in the maximum and normalization.
    for (int j = n; j % 16; j++)
        for (int c = 0; c < d; c++)
            keys[(j / 16) * 16 * d + j % 16 + c * 16] = 0;
    for (int i = 0; i < a->rows; i += QUERY_TILE) {
        int valid = a->rows - i < QUERY_TILE ? a->rows - i : QUERY_TILE;
        int last = a->causal ? a->prefix + i + valid : n;
        for (int j = 0; j < last; j += 16)
            multiply_tile(a->q + (i * 16 + h) * d, 16 * d, keys + j * d, d, scores + j, CAP, valid,
                          16);
        for (int r = 0; r < valid; r++) {
            float *p = scores + r * CAP, peak = -INFINITY;
            int limit = a->causal ? a->prefix + i + r + 1 : n;
            for (int j = 0; j < limit; j++)
                if (p[j] > peak)
                    peak = p[j];
            double sum = 0;
            for (int j = 0; j < limit; j++)
                sum += (p[j] = expf((p[j] - peak) * scale));
            float inv = 1. / sum;
            for (int j = 0; j < limit; j++)
                p[j] *= inv;
            for (int j = limit; j < last; j++)
                p[j] = 0;
        }
        for (int c = 0; c < d; c += 16)
            multiply_tile(scores, CAP, values + c * n, last, a->out + (i * 16 + h) * d + c, 16 * d,
                          valid, c + 16 > d ? 8 : 16);
    }
}
#endif

static void heads(size_t begin, size_t end, void *opaque) {
    const Attention *a = opaque;
    const int d = a->dim, stride = d * a->kv_heads;
    const float scale = 1.f / sqrtf(d);
    for (size_t h = begin; h < end; h++) {
        int offset = h * a->kv_heads / 16 * d;
#if defined(__AVX2__) && defined(__FMA__)
        if (a->rows >= QUERY_TILE) {
            tiled_head(a, h);
            continue;
        }
#endif
        float *scores = a->scores + h * CAP;
        for (int i = 0; i < a->rows; i++) {
            int total = a->prefix + (a->causal ? i + 1 : a->rows);
            const float *q = a->q + (i * 16 + h) * d;
            float peak = -INFINITY;
            for (int j = 0; j < total; j++) {
                const float *k = a->k + j * stride + offset;
                float partial[8] = {0};
                for (int c = 0; c < d; c += 8)
                    for (int lane = 0; lane < 8; lane++)
                        partial[lane] += q[c + lane] * k[c + lane];
                float score = 0;
                for (int lane = 0; lane < 8; lane++)
                    score += partial[lane];
                scores[j] = score * scale;
                if (scores[j] > peak)
                    peak = scores[j];
            }
            double sum = 0;
            for (int j = 0; j < total; j++)
                sum += (scores[j] = expf(scores[j] - peak));
            float inv = 1. / sum;
            float values[128] = {0};
            for (int j = 0; j < total; j++) {
                const float *v = a->v + j * stride + offset;
                float weight = scores[j] * inv;
                for (int c = 0; c < d; c++)
                    values[c] += weight * v[c];
            }
            memcpy(a->out + (i * 16 + h) * d, values, d * sizeof(float));
        }
    }
}

static void attention(const float *q, const float *k, const float *v, float *out, float *scores,
                      int rows, int prefix, int dim, int kv_heads, int causal) {
    Attention a = {q, k, v, out, scores, rows, prefix, dim, kv_heads, causal};
    ck_checked_parallel_for(16, 1, heads, &a);
}
