/* Fixed-shape CPU video host. All learned operations, guidance and Euler
 * integration run in the checked entries emitted by the v8 compiler. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <openssl/sha.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#include "tokenizer/tokenizer.h"

typedef struct {
  size_t offset, bytes;
} Span;
typedef struct {
  const char *path;
  size_t bytes;
  const char *sha;
} Asset;
typedef struct {
  const char *library, *symbol, *identity, *sha;
  size_t size;
  Span ids, buckets, text, latent, time_features, angles, unit, delta, guidance,
      negative, velocity, mean, std, output;
} Stage;
#include "bindings.h"

typedef struct {
  uint8_t *base;
  size_t bytes;
} Mapping;

static int directory;

static void fail(const char *reason) {
  fprintf(stderr, "ck-video: %s\n", reason);
  exit(1);
}

static int checked_open(const char *path, size_t expected, const char *sha) {
  int fd = openat(directory, path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  struct stat st;
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
      (expected && (size_t)st.st_size != expected))
    fail(path);
  uint8_t *p = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  uint8_t sum[SHA256_DIGEST_LENGTH];
  if (p == MAP_FAILED || !SHA256(p, st.st_size, sum))
    fail(path);
  munmap(p, st.st_size);
  char actual[65];
  for (size_t i = 0; i < sizeof(sum); i++)
    snprintf(actual + 2 * i, 3, "%02x", sum[i]);
  if (strcmp(actual, sha))
    fail("artifact checksum mismatch");
  return fd;
}

static Mapping map_asset(Asset a) {
  int fd = checked_open(a.path, a.bytes, a.sha);
  void *base = mmap(NULL, a.bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
  close(fd);
  if (base == MAP_FAILED)
    fail(a.path);
  return (Mapping){base, a.bytes};
}

static void *at(Mapping a, Span s) {
  if (!s.bytes || s.offset > a.bytes || s.bytes > a.bytes - s.offset)
    fail("invalid binding span");
  return a.base + s.offset;
}

static void put(Mapping a, Span s, const void *src, size_t bytes) {
  if (bytes != s.bytes)
    fail("binding size mismatch");
  memcpy(at(a, s), src, bytes);
}

static void bind_constant(Mapping a, Span dst, Mapping constants, Span src) {
  put(a, dst, at(constants, src), src.bytes);
}

typedef int (*Entry)(uint8_t *, size_t);
typedef const char *(*Identity)(void);
typedef struct {
  void *handle;
  int fd;
  Entry run;
  const Stage *stage;
} Library;

static Library load(const Stage *s) {
  int fd = checked_open(s->library, 0, s->sha);
  char path[64];
  snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib)
    fail(dlerror());
  Identity identity = (Identity)dlsym(lib, "ck_checked_bundle_build_identity");
  Entry run = (Entry)dlsym(lib, s->symbol);
  if (!identity || !run || strcmp(identity(), s->identity))
    fail("wrong entry identity");
  return (Library){lib, fd, run, s};
}

static void invoke(Library lib, Mapping a) {
  if (a.bytes < lib.stage->size || lib.run(a.base, lib.stage->size))
    fail(lib.stage->symbol);
}

static void release(Library lib) {
  dlclose(lib.handle);
  close(lib.fd);
}

static int tokenize(const char *prompt, int32_t *ids) {
  if (strlen(prompt) > 4096)
    fail("prompt exceeds 4096 bytes");
  Mapping v = map_asset(vocab_file);
  CKTokenizer *tok = ck_tokenizer_create_spm();
  if (!tok)
    fail("tokenizer allocation");
  size_t off = 0;
  for (int i = 0; i < VOCAB; i++) {
    uint32_t len;
    float score;
    memcpy(&len, at(v, (Span){off, 4}), 4);
    memcpy(&score, at(v, (Span){off + 4, 4}), 4);
    off += 8;
    if (len > 4096)
      fail("invalid token length");
    char token[4097];
    memcpy(token, at(v, (Span){off, len}), len);
    token[len] = 0;
    off += len;
    if (ck_tokenizer_add_token(tok, token, i, score))
      fail("invalid vocabulary");
  }
  ck_tokenizer_set_special_ids(tok, 2, -1, 1, 0, -1);
  ck_tokenizer_set_add_bos_eos(tok, false, true);
  int count = ck_tokenizer_encode(tok, prompt, -1, ids, 257);
  ck_tokenizer_free(tok);
  munmap(v.base, v.bytes);
  if (count < 1 || count > 256 || ids[count - 1] != 1)
    fail("invalid T5 sequence");
  return count;
}

static void encode(float *contexts[2], int32_t *ids) {
  Mapping a = map_asset(text_file);
  Mapping c = map_asset(constants_file);
  const Stage *stages[] = {&text0, &text1};
  for (int i = 0; i < 2; i++) {
    const Stage *s = stages[i];
    int32_t eos = 1, zero = 0;
    put(a, s->ids, i ? &eos : ids, i ? 4 : TOKENS * 4);
    if (i)
      put(a, s->buckets, &zero, 4);
    else
      bind_constant(a, s->buckets, c, c_buckets);
    Library lib = load(s);
    invoke(lib, a);
    contexts[i] = malloc(s->output.bytes);
    if (!contexts[i])
      fail("context allocation");
    memcpy(contexts[i], at(a, s->output), s->output.bytes);
    release(lib);
  }
  munmap(a.base, a.bytes);
  munmap(c.base, c.bytes);
}

static void sample(Mapping c, float *contexts[2]) {
  Mapping a = map_asset(flow_file);
  Library branches[] = {load(&flow0), load(&flow1)};
  for (int i = 0; i < STEPS; i++) {
    for (int j = 1; j >= 0; j--) {
      const Stage *s = branches[j].stage;
      put(a, s->text, contexts[j], j ? text1.output.bytes : text0.output.bytes);
      bind_constant(a, s->latent, c, c_noise);
      bind_constant(a, s->angles, c, c_positions);
      float *unit = at(a, s->unit);
      for (size_t z = 0; z < s->unit.bytes / 4; z++)
        unit[z] = 1.0f;
      bind_constant(a, s->time_features, c,
                    (Span){c_times.offset + i * 1024, 1024});
      if (j) {
        float zero = 0;
        put(a, s->delta, &zero, 4);
      } else {
        bind_constant(a, s->delta, c, (Span){c_deltas.offset + i * 4, 4});
        bind_constant(a, s->guidance, c, c_guidance);
      }
      invoke(branches[j], a);
      if (j) {
        /* The two variants reuse the same arena. Copy out the velocity
         * before populating any of the other variant's inputs. */
        if (s->velocity.bytes != flow0.negative.bytes)
          fail("velocity size");
        memmove(at(a, flow0.negative), at(a, s->velocity), s->velocity.bytes);
      } else
        bind_constant(c, c_noise, a, s->output);
    }
    fprintf(stderr, "flow %d/%d\n", i + 1, STEPS);
  }
  release(branches[0]);
  release(branches[1]);
  munmap(a.base, a.bytes);
}

static void big_endian(uint8_t *p, uint32_t x) {
  for (int i = 3; i >= 0; i--) {
    p[i] = x & 255;
    x >>= 8;
  }
}

static void chunk(FILE *file, const char *type, const uint8_t *data,
                  uint32_t n) {
  uint8_t b[4];
  big_endian(b, n);
  fwrite(b, 1, 4, file);
  fwrite(type, 1, 4, file);
  uLong crc = crc32(0, (const Bytef *)type, 4);
  if (n) {
    fwrite(data, 1, n, file);
    crc = crc32(crc, data, n);
  }
  big_endian(b, (uint32_t)crc);
  fwrite(b, 1, 4, file);
}

static void animation(FILE *file, const float *rgb) {
  const size_t stride = 1 + WIDTH * 3, bytes = HEIGHT * stride;
  uLongf capacity = compressBound(bytes);
  uint8_t *scan = calloc(1, bytes), *data = malloc(4 + capacity);
  if (!scan || !data)
    fail("frame allocation");
  fwrite("\211PNG\r\n\032\n", 1, 8, file);
  uint8_t header[13] = {0}, animation[8] = {0}, frame[26] = {0};
  big_endian(header, WIDTH);
  big_endian(header + 4, HEIGHT);
  header[8] = 8;
  header[9] = 2;
  chunk(file, "IHDR", header, 13);
  big_endian(animation, FRAMES);
  chunk(file, "acTL", animation, 8);
  uint32_t sequence = 0;
  for (int f = 0; f < FRAMES; f++) {
    big_endian(frame, sequence++);
    big_endian(frame + 4, WIDTH);
    big_endian(frame + 8, HEIGHT);
    frame[21] = 1;
    frame[23] = 10;
    chunk(file, "fcTL", frame, 26);
    for (size_t y = 0; y < HEIGHT; y++)
      for (size_t x = 1; x < stride; x++) {
        float value = *rgb++;
        if (!isfinite(value))
          fail("nonfinite RGB");
        float normalized = fminf(1, fmaxf(0, value * 0.5f + 0.5f));
        scan[y * stride + x] = (uint8_t)lrintf(normalized * 255);
      }
    uLongf n = capacity;
    if (compress2(data + 4, &n, scan, bytes, 1) != Z_OK || n > UINT32_MAX - 4)
      fail("frame compression");
    if (f == 0)
      chunk(file, "IDAT", data + 4, n);
    else {
      big_endian(data, sequence++);
      chunk(file, "fdAT", data, n + 4);
    }
  }
  chunk(file, "IEND", NULL, 0);
  free(scan);
  free(data);
  if (ferror(file) || fclose(file))
    fail("writing animation");
}

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4)
    fail(
        "usage: ck-video PROMPT NEW.png [NEW.rgb] or ck-video --tokens PROMPT");
  char path[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (n < 0 || n == (ssize_t)sizeof(path) - 1)
    fail("executable path");
  path[n] = 0;
  char *slash = strrchr(path, '/');
  if (!slash)
    fail("package path");
  *slash = 0;
  directory = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (directory < 0)
    fail("package directory");
  int32_t ids[257];
  if (!strcmp(argv[1], "--tokens")) {
    int count = tokenize(argv[2], ids);
    for (int i = 0; i < count; i++)
      printf("%d%c", ids[i], i + 1 == count ? '\n' : ' ');
    return 0;
  }
  int count = tokenize(argv[1], ids);
  if (count != TOKENS) {
    fprintf(stderr, "expected %d tokens including EOS, got %d\n", TOKENS,
            count);
    return 2;
  }
  if (!getenv("CK_BLAS_LIBRARY"))
    fail("set CK_BLAS_LIBRARY");
  if (access(argv[2], F_OK) == 0 || (argc == 4 && access(argv[3], F_OK) == 0))
    fail("output exists");
  float *contexts[2];
  encode(contexts, ids);
  Mapping c = map_asset(constants_file);
  sample(c, contexts);
  free(contexts[0]);
  free(contexts[1]);
  Mapping a = map_asset(decoder_file);
  bind_constant(a, decoder0.latent, c, c_noise);
  bind_constant(a, decoder0.mean, c, c_mean);
  bind_constant(a, decoder0.std, c, c_std);
  Library decoder = load(&decoder0);
  invoke(decoder, a);
  if (decoder0.output.bytes != 12ULL * HEIGHT * WIDTH * FRAMES)
    fail("RGB dimensions");
  float *rgb = at(a, decoder0.output);
  if (argc == 4) {
    FILE *raw = fopen(argv[3], "wbx");
    if (!raw ||
        fwrite(rgb, 1, decoder0.output.bytes, raw) != decoder0.output.bytes ||
        fclose(raw))
      fail("raw RGB write");
  }
  FILE *file = fopen(argv[2], "wbx");
  if (!file)
    fail("opening animation");
  animation(file, rgb);
  release(decoder);
  munmap(a.base, a.bytes);
  munmap(c.base, c.bytes);
  close(directory);
  return 0;
}
