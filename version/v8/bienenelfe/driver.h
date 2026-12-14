// The host owns all storage. Backward streams parameter contributions to a
// reducer so unselected experts need neither gradient storage nor optimizer
// slots.
typedef struct {
  Layer layers[L], adj;
  double final[T * N], dfinal[T * N], dlogits[T * V];
  double dw[MAX_COLS * N];
} Tape;

size_t ck_tape_bytes(int train) {
  return train ? sizeof(Tape) : offsetof(Tape, dfinal);
}

static int shape(const Weight *w, size_t n, int fp8) {
  if (!w->data || w->elements != n || !!w->scale != fp8 ||
      w->blocks != (fp8 ? n / (BLOCK * BLOCK) : 0))
    return -6;
  return 0;
}

static int validate(const Weight *w) {
  CHECK(shape(w, V * N, 0));
  CHECK(shape(w + 1, N, 0));
  CHECK(shape(w + 2, V * N, 0));
  if (QWEN && memcmp(w[0].data, w[2].data, (size_t)V * N * sizeof(uint16_t)))
    return -6;
  for (int l = 0; l < L; ++l) {
    const Weight *p = w + 3 + l * STRIDE;
    CHECK(shape(p, N, 0));
    CHECK(shape(p + 1, N, 0));
    CHECK(shape(p + 2, H * D * N, E != 0 && !QWEN));
    CHECK(shape(p + 3, KV * D * N, E != 0 && !QWEN));
    CHECK(shape(p + 4, KV * D * N, E != 0 && !QWEN));
    CHECK(shape(p + 5, H * D * N, E != 0 && !QWEN));
    if (E) {
      CHECK(shape(p + 6, D, 0));
      CHECK(shape(p + 7, D, 0));
      if (QWEN) {
        CHECK(shape(p + 8, E * N, 0));
      } else {
        CHECK(shape(p + 8, N, 0));
        CHECK(shape(p + 9, N, 0));
        CHECK(shape(p + 10, E * N, 0));
        CHECK(shape(p + 11, E, 0));
      }
    }
    for (int j = BASE; j < STRIDE; ++j)
      CHECK(shape(p + j, N * M, E != 0 && !QWEN));
  }
  return 0;
}

static void init(Run *r) {
  for (int i = 0; i < 256; ++i) {
    int exp = (i >> 3) & 15, m = i & 7;
    double f = exp ? ldexp(1 + m / 8.0, exp - 7) : ldexp(m, -9);
    r->lut[i] = (i & 127) == 127 ? NAN : (i & 128 ? -f : f);
  }
}

// Callback events: -1 layer output, -2 selected IDs, -3 input adjoint,
// -4 start reverse layer, -5 input embedding contributions in token order.
int ck_run(const Weight *weights, size_t count, const int32_t *tokens,
           const int32_t *targets, size_t rows, Tape *t, size_t bytes,
           double *logits, size_t capacity, double *loss, Sink sink) {
  int train = targets != NULL;
  if (!weights || count != 3 + L * STRIDE || rows != T || !tokens || !t ||
      bytes < ck_tape_bytes(train) || !logits || capacity < T * V ||
      (train && (!loss || !sink)))
    return -1;
  CHECK(validate(weights));
  for (int i = 0; i < T; ++i)
    if ((unsigned)tokens[i] >= V || (train && (unsigned)targets[i] >= V))
      return -1;
  Run r = {.w = weights, .sink = sink, .dw = train ? t->dw : NULL};
  init(&r);
  for (int l = 0; l < L; ++l) {
    r.layer = l;
    Layer *a = t->layers + l;
    memset(a, 0, sizeof(*a));
    if (l)
      memcpy(a->x, t->layers[l - 1].out, sizeof(a->x));
    else
      for (int i = 0; i < T * N; ++i)
        a->x[i] = bf(weights, tokens[i / N] * N + i % N);
    CHECK(block(&r, a, NULL));
    CHECK(finite_rows(a->out, T * N));
    if (sink) {
      CHECK(sink(l, -1, a->out, T * N));
      if (K)
        CHECK(sink(l, -2, a->ids, T * K));
    }
  }
  r.layer = L;
  CHECK(norm(&r, 1, T, N, t->layers[L - 1].out, t->final, NULL, NULL));
  CHECK(linear(&r, 2, T, N, V, t->final, logits, NULL, NULL));
  if (!train)
    return 0;
  *loss = 0;
  for (int i = 0; i < T; ++i) {
    double *z = logits + i * V, *dz = t->dlogits + i * V;
    double largest = -INFINITY, total = 0;
    for (int j = 0; j < V; ++j)
      largest = fmax(largest, z[j]);
    for (int j = 0; j < V; ++j)
      total += (dz[j] = exp(z[j] - largest));
    *loss += (log(total) + largest - z[targets[i]]) / T;
    for (int j = 0; j < V; ++j)
      dz[j] = (dz[j] / total - (j == targets[i])) / T;
  }
  if (!isfinite(*loss))
    return -7;
  CHECK(sink(L, -4, NULL, 0));
  memset(t->dfinal, 0, sizeof(t->dfinal));
  CHECK(linear(&r, 2, T, N, V, t->final, NULL, t->dfinal, t->dlogits));
  Layer *g = &t->adj;
  memset(g, 0, sizeof(*g));
  CHECK(norm(&r, 1, T, N, t->layers[L - 1].out, NULL, g->out, t->dfinal));
  for (int l = L - 1; l >= 0; --l) {
    r.layer = l;
    CHECK(sink(l, -4, NULL, 0));
    CHECK(block(&r, t->layers + l, g));
    CHECK(finite_rows(g->x, T * N));
    CHECK(sink(l, -3, g->x, T * N));
    if (l) {
      memcpy(g->out, g->x, sizeof(g->out));
      memset(g, 0, offsetof(Layer, out));
    }
  }
  return sink(0, -5, g->x, T * N);
}
