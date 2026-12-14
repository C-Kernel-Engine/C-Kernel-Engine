// Single-stream KV state. Local windows retain only their visible suffix
// logically. A failed step does not advance the caller's position; a retry
// overwrites the slot.
typedef struct {
  double k[L][CONTEXT][KV * D], v[L][CONTEXT][KV * D];
  double scores[CONTEXT];
  Layer layer;
  double final[N];
  int next;
} Cache;

size_t ck_cache_bytes(void) { return sizeof(Cache); }

int ck_decode(const Weight *w, size_t count, int token, int pos, Cache *cache,
              size_t bytes, double *logits, size_t capacity) {
  if (!w || count != 3 + L * STRIDE || !cache || bytes < sizeof(Cache) ||
      (unsigned)token >= V || (unsigned)pos >= CONTEXT || cache->next != pos ||
      (logits && capacity < V))
    return -1;
  if (!pos)
    CHECK(validate(w));
  Run r = {.w = w, .pos = pos, .scores = cache->scores};
  init(&r);
  Layer *a = &cache->layer;
  for (int i = 0; i < N; ++i)
    a->x[i] = bf(w, token * N + i);
  for (int l = 0; l < L; ++l) {
    r.layer = l;
    r.keys = &cache->k[l][0][0];
    r.values = &cache->v[l][0][0];
    memset(a->att, 0, sizeof(a->att));
    memset(a->mix, 0, sizeof(a->mix));
    CHECK(block(&r, a, NULL));
    CHECK(finite_rows(a->out, N));
    memcpy(a->x, a->out, sizeof(a->x));
  }
  if (logits) {
    CHECK(norm(&r, 1, 1, N, a->out, cache->final, NULL, NULL));
    CHECK(linear(&r, 2, 1, N, V, cache->final, logits, NULL, NULL));
  }
  ++cache->next;
  return 0;
}
