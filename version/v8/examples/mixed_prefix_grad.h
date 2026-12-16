// Local adjoints for the 7 x 16 tutorial. No dispatch outside this geometry.
#include "ckernel_engine.h"
#include <math.h>
#include <string.h>
enum { T = 7, H = 4, D = 4, C = 16, V = 23 };
void gated_deltanet_autoregressive_forward_ref(const float *, const float *, const float *,
                                               const float *, const float *, const float *, float *,
                                               float *, int, int, float);
void gated_deltanet_autoregressive_backward_ref(const float *, const float *, const float *,
                                                const float *, const float *, const float *,
                                                const float *, const float *, const float *,
                                                float *, float *, float *, float *, float *,
                                                float *, int, int, float);

static void norm_grad(float *dy, float *x, float *w, float *dx, float *dw) {
    for (int r = 0; r < T; r++) {
        double sq = 0, dot = 0;
        for (int j = 0; j < C; j++) {
            sq += (double)x[j] * x[j];
            dot += (double)dy[j] * w[j] * x[j];
        }
        double inv = 1 / sqrt(sq / C + 1e-6);
        for (int j = 0; j < C; j++) {
            dx[j] += inv * (dy[j] * w[j] - x[j] * inv * inv * dot / C);
            dw[j] += dy[j] * x[j] * inv;
        }
        x += C;
        dx += C;
        dy += C;
    }
}

static void project_grad(float *dy, float *x, float *w, float *dx, float *dw, float *db, int k,
                         int n) {
    for (int t = 0; t < T; t++)
        for (int i = 0; i < n; i++) {
            float a = dy[t * n + i];
            if (db)
                db[i] += a;
            for (int j = 0; j < k; j++) {
                dx[t * k + j] += a * w[i * k + j];
                dw[i * k + j] += a * x[t * k + j];
            }
        }
}

static void add_grad(float *dy, float *da, float *db) {
    for (int j = 0; j < T * C; j++) {
        da[j] += dy[j];
        db[j] += dy[j];
    }
}

static void swiglu_grad(float *dy, float *gate, float *up, float *dg, float *du) {
    for (int i = 0; i < T * 32; i++) {
        float s = 1 / (1 + expf(-gate[i]));
        dg[i] += dy[i] * up[i] * s * (1 + gate[i] * (1 - s));
        du[i] += dy[i] * gate[i] * s;
    }
}

static void reorder_grad(float *dy, float *dx, int h, int inverse) {
    for (int t = 0; t < T; t++)
        for (int i = 0; i < h; i++)
            for (int j = 0; j < D; j++) {
                int a = (i * T + t) * D + j, b = (t * h + i) * D + j;
                if (inverse)
                    dx[a] += dy[b];
                else
                    dx[b] += dy[a];
            }
}

// Transpose of the split rotary transform. Forward rotates Q/K in place.
static void rotate_grad(float *dx, int h) {
    for (int i = 0; i < h; i++)
        for (int t = 0; t < T; t++)
            for (int j = 0; j < D / 2; j++) {
                float angle = t * powf(1000000.f, -2.f * j / D);
                float s = sinf(angle), c = cosf(angle);
                float *p = dx + (i * T + t) * D + j;
                float a = p[0], b = p[D / 2];
                p[0] = a * c + b * s;
                p[D / 2] = b * c - a * s;
            }
}

static void attention_grad(float *dy, float *q, float *k, float *v, float *dq, float *dk, float *dv,
                           int kv, int window) {
    // Recompute attention probabilities. Entries outside the window stay zero.
    float prob[H * T * T] = {0}, scores[H * T * T];
    for (int h = 0; h < H; h++)
        for (int t = 0; t < T; t++) {
            float *row = prob + (h * T + t) * T;
            int start = t + 1 > window ? t + 1 - window : 0;
            float mx = -INFINITY, total = 0;
            for (int s = start; s <= t; s++) {
                for (int j = 0; j < D; j++)
                    row[s] += q[(h * T + t) * D + j] * k[(h * kv / H * T + s) * D + j];
                row[s] /= sqrtf(D);
                mx = fmaxf(mx, row[s]);
            }
            for (int s = start; s <= t; s++) {
                row[s] = expf(row[s] - mx);
                total += row[s];
            }
            for (int s = start; s <= t; s++)
                row[s] /= total;
        }
    attention_backward_causal_head_major_gqa(dy, q, k, v, prob, dq, dk, dv, scores, H, kv, T, D, D,
                                             T);
}

static void delta_grad(float *dy, float *q, float *k, float *v, float *g, float *beta, float *dq,
                       float *dk, float *dv, float *dg, float *db) {
    float qn[T * C], kn[T * C], decay[T * H], states[T + 1][H * D * D] = {0}, scratch[C];
    double scale[2][T * H];
    for (int i = 0; i < T * H; i++) {
        decay[i] = -fmaxf(g[i], 0) - log1pf(expf(-fabsf(g[i])));
        for (int z = 0; z < 2; z++) {
            float *x = (z ? k : q) + i * D, *u = (z ? kn : qn) + i * D;
            double sq = 1e-6;
            for (int j = 0; j < D; j++)
                sq += (double)x[j] * x[j];
            scale[z][i] = 1 / sqrt(sq);
            for (int j = 0; j < D; j++)
                u[j] = x[j] * scale[z][i];
        }
    }
    for (int t = 0; t < T; t++)
        gated_deltanet_autoregressive_forward_ref(qn + t * C, kn + t * C, v + t * C, decay + t * H,
                                                  beta + t * H, states[t], states[t + 1], scratch,
                                                  H, D, 1e-6f);
    float ds[2][H * D * D] = {0};
    for (int t = T - 1; t >= 0; t--) {
        gated_deltanet_autoregressive_backward_ref(
            dy + t * C, ds[(t + 1) % 2], qn + t * C, kn + t * C, v + t * C, decay + t * H,
            beta + t * H, states[t], states[t + 1], dq + t * C, dk + t * C, dv + t * C, dg + t * H,
            db + t * H, ds[t % 2], H, D, 1e-6f);
    }
    for (int i = 0; i < T * H; i++) {
        dg[i] *= -1 / (1 + expf(-g[i]));
        for (int z = 0; z < 2; z++) {
            float *du = (z ? dk : dq) + i * D, *u = (z ? kn : qn) + i * D;
            double dot = 0;
            for (int j = 0; j < D; j++)
                dot += du[j] * u[j];
            for (int j = 0; j < D; j++)
                du[j] = scale[z][i] * (du[j] - dot * u[j]);
        }
    }
}
