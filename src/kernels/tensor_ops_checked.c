// Bounded contiguous tensor operations. All lengths are float element counts.
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define REQUIRE(x)                                                             \
  do {                                                                         \
    if (!(x))                                                                  \
      return -1;                                                               \
  } while (0)
#define VALID(p) ((p) && p##_n && p##_n <= INT32_MAX)
static int dimensions(size_t count, const size_t *dims, size_t rank) {
  for (size_t i = 0; i < rank; i++) {
    if (!dims[i] || count % dims[i])
      return 0;
    count /= dims[i];
  }
  return count == 1;
}
#define SHAPE(count, ...)                                                      \
  dimensions(count, (size_t[]){__VA_ARGS__},                                   \
             sizeof((size_t[]){__VA_ARGS__}) / sizeof(size_t))

int tensor_constant_f32_checked(const float *data, float *output, size_t data_n,
                                size_t output_n) {
  REQUIRE(VALID(data) && VALID(output) && data_n == output_n);
  memcpy(output, data, data_n * sizeof(float));
  return 0;
}
// Materialize an affine view. Zero strides broadcast a source dimension.
int tensor_expand_f32_checked(const float *a, float *output, size_t a_n,
                              size_t output_n, size_t rank, size_t offset,
                              size_t n0, size_t s0, size_t n1, size_t s1,
                              size_t n2, size_t s2, size_t n3, size_t s3,
                              size_t n4, size_t s4, size_t n5, size_t s5) {
  REQUIRE(VALID(a) && VALID(output) && rank && rank <= 6 && offset < a_n);
  const size_t n[] = {n0, n1, n2, n3, n4, n5}, s[] = {s0, s1, s2, s3, s4, s5};
  REQUIRE(dimensions(output_n, n, rank));
  size_t end = offset;
  for (size_t i = 0; i < rank; i++) {
    if (n[i] > 1)
      REQUIRE(s[i] <= (a_n - 1 - end) / (n[i] - 1));
    end += (n[i] - 1) * s[i];
  }
  const size_t run = n[rank - 1], step = s[rank - 1];
  for (size_t i = 0; i < output_n; i += run) {
    size_t src = offset, q = i / run;
    for (size_t j = rank - 1; j > 0; j--) {
      src += (q % n[j - 1]) * s[j - 1];
      q /= n[j - 1];
    }
    for (size_t j = 0; j < run; j++)
      output[i + j] = a[src + j * step];
  }
  return 0;
}
int tensor_unary_f32_checked(const float *a, float *output, size_t a_n,
                             size_t output_n, size_t kind) {
  REQUIRE(VALID(a) && VALID(output) && a_n == output_n);
  for (size_t i = 0; i < a_n; i++) {
    float x = a[i], v;
    switch (kind) {
    case 1:
      v = x * fminf(1, fmaxf(0, x / 6 + 0.5f));
      break;
    case 2:
      v = fmaxf(x, 0) + log1pf(expf(-fabsf(x)));
      break;
    case 3:
      v = 1 / (1 + expf(-x));
      break;
    case 4:
      v = fmaxf(x, 0);
      break;
    case 5:
      v = sqrtf(x);
      break;
    case 6:
      v = erff(x);
      break;
    case 7:
      v = sinf(x);
      break;
    case 8:
      v = cosf(x);
      break;
    case 9:
      v = fabsf(x);
      break;
    case 10:
      v = !x;
      break;
    case 11:
      v = truncf(x);
      break;
    case 12:
      v = x != 0;
      break;
    default:
      return -1;
    }
    output[i] = v;
  }
  return 0;
}
int tensor_binary_f32_checked(const float *a, const float *b, float *output,
                              size_t a_n, size_t b_n, size_t output_n,
                              size_t kind) {
  REQUIRE(VALID(a) && VALID(b) && VALID(output) && a_n == output_n &&
          b_n == output_n);
  for (size_t i = 0; i < a_n; i++) {
    float x = a[i], y = b[i], v;
    switch (kind) {
    case 1:
      v = x + y;
      break;
    case 2:
      v = x - y;
      break;
    case 3:
      v = x * y;
      break;
    case 4:
      v = x / y;
      break;
    case 5:
      v = fminf(x, y);
      break;
    case 6:
      v = fmaxf(x, y);
      break;
    case 7:
      v = x < y;
      break;
    case 8:
      v = powf(x, y);
      break;
    case 9:
      v = (!x) != (!y);
      break;
    case 10:
      v = x - floorf(x / y) * y;
      break;
    case 11:
      v = x == y;
      break;
    case 12:
      v = x && y;
      break;
    default:
      return -1;
    }
    output[i] = v;
  }
  return 0;
}
int tensor_select_f32_checked(const float *a, const float *b, const float *c,
                              float *output, size_t a_n, size_t b_n, size_t c_n,
                              size_t output_n) {
  REQUIRE(VALID(a) && VALID(b) && VALID(c) && VALID(output) &&
          a_n == output_n && b_n == output_n && c_n == output_n);
  for (size_t i = 0; i < a_n; i++)
    output[i] = a[i] ? b[i] : c[i];
  return 0;
}
int tensor_join_f32_checked(const float *a, const float *b, float *output,
                            size_t a_n, size_t b_n, size_t output_n,
                            size_t outer) {
  REQUIRE(VALID(a) && VALID(b) && VALID(output) && a_n + b_n == output_n &&
          outer && !(a_n % outer) && !(b_n % outer));
  size_t x = a_n / outer, y = b_n / outer;
  for (size_t i = 0; i < outer; i++) {
    memcpy(output + i * (x + y), a + i * x, x * sizeof(float));
    memcpy(output + i * (x + y) + x, b + i * y, y * sizeof(float));
  }
  return 0;
}
int tensor_axis_f32_checked(const float *a, float *output, size_t a_n,
                            size_t output_n, size_t outer, size_t width,
                            size_t inner, size_t kind) {
  REQUIRE(VALID(a) && VALID(output) && SHAPE(a_n, outer, width, inner) &&
          output_n == (kind >= 4 ? a_n : outer * inner) && kind >= 1 &&
          kind <= 5);
  for (size_t i = 0; i < outer; i++)
    for (size_t j = 0; j < inner; j++) {
      const float *row = a + i * width * inner + j;
      float sum = 0, ss = 0;
      size_t best = 0;
      for (size_t k = 0; k < width; k++) {
        float x = row[k * inner];
        sum += x;
        ss += x * x;
        if (x > row[best * inner])
          best = k;
      }
      if (kind <= 3)
        output[i * inner + j] = kind == 1   ? sum
                                : kind == 2 ? sum / width
                                            : (float)best;
      else {
        float *dst = output + i * width * inner + j;
        if (kind == 4) {
          sum = 0;
          for (size_t k = 0; k < width; k++) {
            dst[k * inner] = expf(row[k * inner] - row[best * inner]);
            sum += dst[k * inner];
          }
          for (size_t k = 0; k < width; k++)
            dst[k * inner] /= sum;
        } else {
          float mean = sum / width,
                inv = 1 / sqrtf(fmaxf(0, ss / width - mean * mean) + 1e-5f);
          for (size_t k = 0; k < width; k++)
            dst[k * inner] = (row[k * inner] - mean) * inv;
        }
      }
    }
  return 0;
}
int tensor_pick_f32_checked(const float *a, const float *b, float *output,
                            size_t a_n, size_t b_n, size_t output_n,
                            size_t outer, size_t width, size_t inner) {
  REQUIRE(VALID(a) && VALID(b) && VALID(output) &&
          SHAPE(a_n, outer, width, inner) &&
          SHAPE(output_n, outer, b_n, inner));
  for (size_t j = 0; j < b_n; j++)
    REQUIRE(isfinite(b[j]) && fabsf(b[j]) <= INT32_MAX - 128 &&
            b[j] == truncf(b[j]) && b[j] >= -(double)width &&
            b[j] < (double)width);
  for (size_t i = 0; i < outer; i++)
    for (size_t j = 0; j < b_n; j++) {
      size_t k = b[j] < 0 ? width - (size_t)(-b[j]) : (size_t)b[j];
      memcpy(output + (i * b_n + j) * inner, a + (i * width + k) * inner,
             inner * sizeof(float));
    }
  return 0;
}
int tensor_mm_f32_checked(const float *a, const float *b, float *output,
                          size_t a_n, size_t b_n, size_t output_n,
                          size_t batches, size_t rows, size_t width,
                          size_t cols) {
  REQUIRE(VALID(a) && VALID(b) && VALID(output) &&
          SHAPE(a_n, batches, rows, width) &&
          SHAPE(b_n, batches, width, cols) &&
          SHAPE(output_n, batches, rows, cols));
  memset(output, 0, output_n * sizeof(float));
  for (size_t i = 0; i < batches * rows; i++)
    for (size_t k = 0; k < width; k++) {
      const float x = a[i * width + k];
      const float *v = b + ((i / rows) * width + k) * cols;
      for (size_t j = 0; j < cols; j++)
        output[i * cols + j] += x * v[j];
    }
  return 0;
}
int tensor_pool_f32_checked(const float *a, float *output, size_t a_n,
                            size_t output_n, size_t window, size_t maximum) {
  REQUIRE(VALID(a) && VALID(output) && SHAPE(a_n, output_n, window) &&
          maximum <= 1);
  for (size_t i = 0; i < output_n; i++) {
    float v = maximum ? -INFINITY : 0;
    for (size_t j = 0; j < window; j++) {
      float x = a[i * window + j];
      v = maximum ? fmaxf(v, x) : v + x;
    }
    output[i] = maximum ? v : v / window;
  }
  return 0;
}
int tensor_conv_f32_checked(const float *a, const float *b, const float *c,
                            float *output, size_t a_n, size_t b_n, size_t c_n,
                            size_t output_n, size_t batch, size_t ic, size_t ih,
                            size_t iw, size_t oc, size_t kh, size_t kw,
                            size_t sy, size_t sx, size_t py, size_t px,
                            size_t groups) {
  REQUIRE(VALID(a) && VALID(b) && VALID(c) && VALID(output) &&
          SHAPE(a_n, batch, ic, ih, iw) && groups && !(ic % groups) &&
          !(oc % groups) && c_n == oc && SHAPE(b_n, oc, ic / groups, kh, kw));
  REQUIRE(sy && sx && py < kh && px < kw && ih + 2 * py >= kh &&
          iw + 2 * px >= kw);
  size_t oh = (ih + 2 * py - kh) / sy + 1, ow = (iw + 2 * px - kw) / sx + 1;
  REQUIRE(SHAPE(output_n, batch, oc, oh, ow));
  // A pointwise convolution on a single spatial site is a row projection.
  // Keep the bias-first, ascending-channel accumulation of the general path.
  if (groups == 1 && ih == 1 && iw == 1 && kh == 1 && kw == 1) {
    for (size_t n = 0; n < batch; ++n)
      for (size_t o = 0; o < oc; ++o) {
        float value = c[o];
        for (size_t k = 0; k < ic; ++k)
          value += a[n * ic + k] * b[o * ic + k];
        output[n * oc + o] = value;
      }
    return 0;
  }
  for (size_t n = 0; n < batch; n++)
    for (size_t o = 0; o < oc; o++) {
      float *dst = output + (n * oc + o) * oh * ow;
      for (size_t t = 0; t < oh * ow; t++)
        dst[t] = c[o];
      for (size_t k = 0; k < ic / groups; k++) {
        const float *plane =
            a + ((n * ic + (o / (oc / groups)) * (ic / groups) + k) * ih) * iw;
        const float *filter = b + (o * (ic / groups) + k) * kh * kw;
        if (kh == 1 && kw == 1 && sx == 1 && sy == 1) {
          for (size_t t = 0; t < oh * ow; t++)
            dst[t] += plane[t] * filter[0];
          continue;
        }
        for (size_t y = 0; y < oh; y++)
          for (size_t dy = 0; dy < kh; dy++) {
            size_t iy = y * sy + dy - py;
            if (iy >= ih)
              continue;
            for (size_t dx = 0; dx < kw; dx++) {
              float w = filter[dy * kw + dx];
              for (size_t x = 0; x < ow; x++) {
                size_t ix = x * sx + dx - px;
                if (ix < iw)
                  dst[y * ow + x] += plane[iy * iw + ix] * w;
              }
            }
          }
      }
    }
  return 0;
}
