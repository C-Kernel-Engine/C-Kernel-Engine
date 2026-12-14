// Scalar numerical reference for the generated, fixed-shape sparse decoder.
// Each thread owns disjoint output rows. No split reductions or fast math.
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  const void *data;
  const float *scale;
  size_t elements, blocks;
} Weight;

typedef int (*Sink)(int layer, int slot, const double *values, size_t count);
typedef struct {
  const Weight *w;
  double lut[256];
  double *dw;
  int layer;
  Sink sink;
  int pos;
  double *keys, *values, *scores;
} Run;

static double bf(const Weight *w, size_t i) {
  uint32_t bits = (uint32_t)((const uint16_t *)w->data)[i] << 16;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static double value(Run *r, const Weight *w, int i, int j, int cols) {
  size_t p = (size_t)i * cols + j;
  if (!w->scale)
    return bf(w, p);
  return r->lut[((const uint8_t *)w->data)[p]] *
         w->scale[(i / BLOCK) * (cols / BLOCK) + j / BLOCK];
}

static int finite_rows(const double *x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i]))
      return -2;
  return 0;
}

static int publish(Run *r, int id, size_t n) {
  if (finite_rows(r->dw, n))
    return -3;
  return r->sink(r->layer, id, r->dw, n);
}

// Fixed output ownership. Accumulate the quantized dot product per scale block.
static double decode_dot(Run *r, const Weight *w, int o, int n,
                         const double *x) {
  double s = 0;
  if (w->scale) {
    const uint8_t *row = (const uint8_t *)w->data + (size_t)o * n;
    const float *scale = w->scale + (o / BLOCK) * (n / BLOCK);
    for (int j = 0; j < n; j += BLOCK) {
      double part = 0;
      for (int i = 0; i < BLOCK; ++i)
        part += r->lut[row[j + i]] * x[j + i];
      s += part * scale[j / BLOCK];
    }
  } else {
    for (int i = 0; i < n; ++i)
      s += bf(w, (size_t)o * n + i) * x[i];
  }
  return s;
}

#ifdef CK_REPLAY_THREADPOOL
#include "ck_threadpool.h"
#endif
typedef struct {
  Run *r;
  const Weight *w;
  int rows, in, out;
  const double *x, *dy;
  double *y, *dx;
} MatrixJob;

// Own output rows for forward evaluation and input columns for reverse.
// No two workers accumulate into the same activation or parameter.
static void matrix_worker(int ith, int nth, void *opaque) {
  MatrixJob *job = opaque;
  Run *r = job->r;
  const Weight *w = job->w;
  int rows = job->rows, in = job->in, out = job->out;
  const double *x = job->x, *dy = job->dy;
  double *y = job->y, *dx = job->dx;
  int size = dy ? in : out;
  int first = (int)((int64_t)size * ith / nth),
      last = (int)((int64_t)size * (ith + 1) / nth);
  if (r->keys) {
    for (int o = first; o < last; ++o)
      y[o] = decode_dot(r, w, o, in, x);
    return;
  }
  if (!dy) {
    for (int o = first; o < last; ++o) {
      double sums[T] = {0};
      for (int i = 0; i < in; ++i) {
        double v = value(r, w, o, i, in);
        for (int t = 0; t < rows; ++t)
          sums[t] += x[t * in + i] * v;
      }
      for (int t = 0; t < rows; ++t)
        y[t * out + o] = sums[t];
    }
    return;
  }
  for (int base = first; base < last; base += 32) {
    for (int o = 0; o < out; ++o) {
      for (int i = base; i < base + 32 && i < last; ++i) {
        double v = value(r, w, o, i, in), g = 0;
        for (int t = 0; t < rows; ++t) {
          double d = dy[t * out + o];
          dx[t * in + i] += d * v;
          g += d * x[t * in + i];
        }
        r->dw[(size_t)o * in + i] = g;
      }
    }
  }
}

// Each invocation emits an additive contribution, including repeated experts.
static int linear(Run *r, int id, int rows, int in, int out, const double *x,
                  double *y, double *dx, const double *dy) {
  const Weight *w = r->w + id;

  MatrixJob job = {r, w, rows, in, out, x, dy, y, dx};
#ifdef CK_REPLAY_THREADPOOL
  if (in * out >= 160000)
    ck_threadpool_dispatch(ck_threadpool_global(), matrix_worker, &job);
  else
#endif
    matrix_worker(0, 1, &job);
  if (!dy)
    return finite_rows(y, rows * out);
  return publish(r, id, (size_t)in * out);
}

static int norm(Run *r, int id, int rows, int n, const double *x, double *y,
                double *dx, const double *dy) {
  const Weight *w = r->w + id;
  if (dy)
    memset(r->dw, 0, n * sizeof(double));
  for (int t = 0; t < rows; ++t) {
    double s = 0, dot = 0;
    for (int i = 0; i < n; ++i) {
      int j = t * n + i;
      s += x[j] * x[j];
      if (dy)
        dot += x[j] * dy[j] * bf(w, i);
    }
    double inv = 1 / sqrt(s / n + EPS);
    for (int i = 0; i < n; ++i) {
      int j = t * n + i;
      if (!dy)
        y[j] = x[j] * bf(w, i) * inv;
      else {
        dx[j] += inv * (dy[j] * bf(w, i) - x[j] * dot * inv * inv / n);
        r->dw[i] += dy[j] * x[j] * inv;
      }
    }
  }
  return dy ? publish(r, id, n) : finite_rows(y, rows * n);
}

static void rotate(const double *x, double *y, int heads, int local,
                   int reverse, int pos) {
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < heads; ++h)
      for (int i = 0; i < D / 2; ++i) {
        int j = (t * heads + h) * D + i, k = j + D / 2;
        double phase = local ? (t + pos) * pow(THETA, -2.0 * i / D) : 0;
        double c = cos(phase), s = sin(phase);
        if (reverse) {
          y[j] += c * x[j] + s * x[k];
          y[k] += c * x[k] - s * x[j];
        } else {
          y[j] = c * x[j] - s * x[k];
          y[k] = c * x[k] + s * x[j];
        }
      }
}

static void cached_attention(Run *r, int local, const double *q,
                             const double *k, const double *v, double *y) {
  int t = r->pos, first = local && t >= WINDOW ? t - WINDOW + 1 : 0;
  memcpy(r->keys + t * KV * D, k, KV * D * sizeof(double));
  memcpy(r->values + t * KV * D, v, KV * D * sizeof(double));
  for (int h = 0; h < H; ++h) {
    int group = h / (H / KV);
    double largest = -INFINITY, total = 0, scale = 1 / sqrt((double)D);
    for (int u = first; u <= t; ++u) {
      double s = 0;
      for (int i = 0; i < D; ++i)
        s += q[h * D + i] * r->keys[(u * KV + group) * D + i];
      r->scores[u] = s * scale;
      largest = fmax(largest, r->scores[u]);
    }
    for (int u = first; u <= t; ++u)
      total += (r->scores[u] = exp(r->scores[u] - largest));
    for (int u = first; u <= t; ++u) {
      double p = r->scores[u] / total;
      for (int i = 0; i < D; ++i)
        y[h * D + i] += p * r->values[(u * KV + group) * D + i];
    }
  }
}

static void attention(int local, const double *q, const double *k,
                      const double *v, double *y, double *dq, double *dk,
                      double *dv, const double *dy) {
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < H; ++h) {
      int a = (t * H + h) * D, group = h / (H / KV);
      int first = local && t >= WINDOW ? t - WINDOW + 1 : 0;
      double p[T], largest = -INFINITY, total = 0, scale = 1 / sqrt((double)D);
      for (int u = first; u <= t; ++u) {
        int b = (u * KV + group) * D;
        double dot = 0;
        for (int i = 0; i < D; ++i)
          dot += q[a + i] * k[b + i];
        p[u] = dot * scale;
        largest = fmax(largest, p[u]);
      }
      for (int u = first; u <= t; ++u)
        total += (p[u] = exp(p[u] - largest));
      for (int u = first; u <= t; ++u) {
        int b = (u * KV + group) * D;
        double prob = p[u] / total, dot = 0;
        for (int i = 0; i < D; ++i) {
          if (!dy)
            y[a + i] += prob * v[b + i];
          else {
            dv[b + i] += prob * dy[a + i];
            dot += dy[a + i] * (v[b + i] - y[a + i]);
          }
        }
        if (dy)
          for (int i = 0; i < D; ++i) {
            dq[a + i] += prob * dot * scale * k[b + i];
            dk[b + i] += prob * dot * scale * q[a + i];
          }
      }
    }
}

static double sigmoid(double x) { return 1 / (1 + exp(-x)); }

static inline int route(Run *r, int bias, const double *z, double *ids,
                        double *gates) {
  for (int t = 0; t < T; ++t) {
    double best[K];
    for (int j = 0; j < K; ++j)
      best[j] = -INFINITY;
    for (int e = 0; e < E; ++e) {
      double score = z[t * E + e] + (QWEN ? 0 : bf(r->w + bias, e));
      if (!isfinite(score))
        return -4;
      for (int j = 0; j < K; ++j)
        if (score > best[j]) {
          for (int l = K - 1; l > j; --l) {
            best[l] = best[l - 1];
            ids[t * K + l] = ids[t * K + l - 1];
          }
          ids[t * K + j] = e;
          best[j] = score;
          break;
        }
    }
    if (QWEN) {
      double sum = 0;
      for (int j = 0; j < K; j++)
        sum += (gates[t * K + j] = exp(best[j] - best[0]));
      for (int j = 0; j < K; j++)
        gates[t * K + j] /= sum;
    } else
      for (int j = 0; j < K; ++j)
        gates[t * K + j] = sigmoid(z[t * E + (int)ids[t * K + j]]);
  }
  return 0;
}

#define CHECK(expr)                                                            \
  do {                                                                         \
    int rc_ = (expr);                                                          \
    if (rc_)                                                                   \
      return rc_;                                                              \
  } while (0)
static int experts(Run *r, int base, const double *x, const double *ids,
                   const double *gates, double *y, double *dx, double *dz,
                   const double *dy) {
  for (int t = 0; t < T; ++t) {
    double mean = 0;
    for (int j = 0; j < K + !QWEN; ++j) {
      int expert = j == K ? E : (int)ids[t * K + j];
      if (expert < 0 || expert >= E + !QWEN)
        return -5;
      int id = base + 3 * expert;
      double p = j == K ? 1 : gates[t * K + j];
      double a[M], b[M], mid[M], result[N];
      CHECK(linear(r, id, 1, N, M, x + t * N, a, NULL, NULL));
      CHECK(linear(r, id + 1, 1, N, M, x + t * N, b, NULL, NULL));
      for (int i = 0; i < M; ++i)
        mid[i] = a[i] * sigmoid(a[i]) * b[i];
      CHECK(linear(r, id + 2, 1, M, N, mid, result, NULL, NULL));
      if (!dy) {
        for (int i = 0; i < N; ++i)
          y[t * N + i] += p * result[i];
        continue;
      }
      double da[M], db[M], dmid[M] = {0}, dout[N], dp = 0;
      for (int i = 0; i < N; ++i) {
        dout[i] = p * dy[t * N + i];
        dp += dy[t * N + i] * result[i];
      }
      if (QWEN) {
        mean += p * dp;
        dz[t * E + expert] += p * dp;
      } else if (j < K)
        dz[t * E + expert] += dp * p * (1 - p);
      CHECK(linear(r, id + 2, 1, M, N, mid, NULL, dmid, dout));
      for (int i = 0; i < M; ++i) {
        double s = sigmoid(a[i]);
        da[i] = dmid[i] * b[i] * s * (1 + a[i] * (1 - s));
        db[i] = dmid[i] * a[i] * s;
      }
      CHECK(linear(r, id, 1, N, M, x + t * N, NULL, dx + t * N, da));
      CHECK(linear(r, id + 1, 1, N, M, x + t * N, NULL, dx + t * N, db));
    }
    if (QWEN && dy)
      for (int j = 0; j < K; j++)
        dz[t * E + (int)ids[t * K + j]] -= gates[t * K + j] * mean;
  }
  return finite_rows(dy ? dx : y, T * N);
}
