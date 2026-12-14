#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef const uint16_t *BF;
typedef struct {
  BF data;
  const float *scale;
  size_t elements, blocks;
} Weight;
typedef struct {
  int next;
  double conv[36][3328][4], state[36][3072][128];
  double key[4][CONTEXT][512], value[4][CONTEXT][512], scores[CONTEXT];
} Cache;
static inline double bf(uint16_t a) {
  uint32_t u = (uint32_t)a << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static inline double silu(double x) { return x / (1 + exp(-x)); }
#ifdef CK_REPLAY_THREADPOOL
#include "ck_threadpool.h"
#endif
typedef struct {
  BF w;
  const double *x;
  double *y;
  int rows, n;
} Matvec;
static void mv_worker(int ith, int nth, void *opaque) {
  Matvec *job = opaque;
  BF w = job->w;
  const double *x = job->x;
  double *y = job->y;
  int rows = job->rows, n = job->n;
  for (int i = (int)((int64_t)rows * ith / nth);
       i < (int)((int64_t)rows * (ith + 1) / nth); i++) {
    double s = 0;
    for (int j = 0; j < n; j++)
      s += bf(w[i * n + j]) * x[j];
    y[i] = s;
  }
}
static void mv(BF w, const double *x, double *y, int rows, int n) {
  Matvec job = {w, x, y, rows, n};
#ifdef CK_REPLAY_THREADPOOL
  if (rows >= 512)
    ck_threadpool_dispatch(ck_threadpool_global(), mv_worker, &job);
  else
#endif
    mv_worker(0, 1, &job);
}
static void norm(BF w, double *x, double *y, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += x[i] * x[i];
  s = 1 / sqrt(s / n + 1e-5);
  for (int i = 0; i < n; i++)
    y[i] = x[i] * s * bf(w[i]);
}
static void mamba(const Weight *w, Cache *c, int m, double *x, double *y) {
  double z[6448], o[3072];
  mv(w[0].data, x, z, 6448, 1536);
  double *u = z + 3072, *b = u + 3072, *v = b + 128, *dt = v + 128;
  for (int i = 0; i < 3328; i++) {
    double *h = c->conv[m][i];
    memmove(h, h + 1, 3 * sizeof(double));
    h[3] = u[i];
    double a = bf(w[2].data[i]);
    for (int j = 0; j < 4; j++)
      a += bf(w[1].data[4 * i + j]) * h[j];
    u[i] = silu(a);
  }
  for (int head = 0; head < 48; head++) {
    double t = dt[head] + bf(w[4].data[head]);
    t = fmax(0, t) + log1p(exp(-fabs(t)));
    double decay = exp(-exp(bf(w[3].data[head])) * t);
    for (int i = head * 64; i < head * 64 + 64; i++) {
      double *state = c->state[m][i], sum = 0;
      for (int j = 0; j < 128; j++) {
        state[j] = decay * state[j] + t * b[j] * u[i];
        sum += state[j] * v[j];
      }
      o[i] = (sum + bf(w[5].data[head]) * u[i]) * silu(z[i]);
    }
  }
  norm(w[6].data, o, o, 3072);
  mv(w[7].data, o, y, 1536, 3072);
}
static void attn(const Weight *w, Cache *c, int a, int pos, double *x,
                 double *y) {
  double q[1536], o[1536] = {0};
  mv(w[0].data, x, q, 1536, 1536);
  mv(w[1].data, x, c->key[a][pos], 512, 1536);
  mv(w[2].data, x, c->value[a][pos], 512, 1536);
  for (int h = 0; h < 12; h++) {
    double max = -INFINITY, sum = 0;
    for (int j = 0; j <= pos; j++) {
      double s = 0;
      for (int i = 0; i < 128; i++)
        s += q[128 * h + i] * c->key[a][j][128 * (h / 3) + i];
      c->scores[j] = s / 128;
      max = fmax(max, s / 128);
    }
    for (int j = 0; j <= pos; j++)
      sum += (c->scores[j] = exp(c->scores[j] - max));
    for (int j = 0; j <= pos; j++)
      for (int i = 0; i < 128; i++)
        o[h * 128 + i] +=
            c->value[a][j][128 * (h / 3) + i] * c->scores[j] / sum;
  }
  mv(w[3].data, o, y, 1536, 1536);
}
static void mix(const Weight *w, double *x, double *y) {
  double r[64], p[6], total = 0, z[2048], out[1536];
  int ids[6];
  mv(w[0].data, x, r, 64, 1536);
  for (int k = 0; k < 6; k++) {
    int e = 0;
    for (int j = 1; j < 64; j++)
      if (r[j] > r[e])
        e = j;
    ids[k] = e;
    p[k] = r[e];
    r[e] = -INFINITY;
  }
  double peak = p[0];
  for (int k = 0; k < 6; k++)
    total += (p[k] = exp(p[k] - peak));
  memset(y, 0, 1536 * sizeof(double));
  for (int k = 0; k <= 6; k++) {
    int n = k == 6 ? 1024 : 512, e = k == 6 ? 0 : ids[k], slot = k == 6 ? 3 : 1;
    mv(w[slot].data + e * 2 * n * 1536, x, z, 2 * n, 1536);
    for (int j = 0; j < n; j++)
      z[j] = silu(z[j]) * z[n + j];
    mv(w[slot + 1].data + e * n * 1536, z, out, 1536, n);
    for (int j = 0; j < 1536; j++)
      y[j] += out[j] * (k == 6 ? 1 : p[k] / total);
  }
}
size_t ck_cache_bytes(void) { return sizeof(Cache); }
int ck_decode(const Weight *w, size_t count, int token, int pos, Cache *c,
              size_t bytes, double *logits, size_t capacity) {
  if (!w || count != sizeof(sizes) / sizeof(*sizes) || token < 0 ||
      token >= 100352 || pos < 0 || pos >= CONTEXT || !c ||
      bytes < sizeof(Cache) || pos != c->next || (logits && capacity < 100352))
    return 1;
  for (size_t i = 0; i < count; i++)
    if (!w[i].data || w[i].elements != sizes[i] || w[i].scale || w[i].blocks)
      return 2;
  double x[1536], u[1536], y[1536];
  for (int i = 0; i < 1536; i++)
    x[i] = bf(w[0].data[token * 1536 + i]) * 12;
  int s = 1, a = 0, m = 0;
  for (int l = 0; l < 40; l++) {
    norm(w[s++].data, x, u, 1536);
    if (attention[l]) {
      attn(w + s, c, a++, pos, u, y);
      s += 4;
    } else {
      mamba(w + s, c, m++, u, y);
      s += 8;
    }
    for (int i = 0; i < 1536; i++)
      x[i] += .22 * y[i];
    norm(w[s++].data, x, u, 1536);
    mix(w + s, u, y);
    s += 5;
    for (int i = 0; i < 1536; i++)
      x[i] += .22 * y[i];
  }
  if (logits) {
    norm(w[s].data, x, u, 1536);
    mv(w[0].data, u, logits, 100352, 1536);
    for (int i = 0; i < 100352; i++) {
      logits[i] /= 6;
      if (!isfinite(logits[i]))
        return 3;
    }
  }
  c->next++;
  return 0;
}
