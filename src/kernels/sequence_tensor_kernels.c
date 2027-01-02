/* Contiguous tensor primitives. Capacities are exact element counts. */
#include "checked_float_buffer.h"
#include <string.h>

/* Polynomial coefficients and reduction order adapted from dkaraush/tinyasr
 * c2e03f26442a, src/kernels.rs (Apache-2.0, third_party/tinyasr/LICENSE).
 * C implementation uses scalbnf/frexpf and checked contiguous storage.
 * These approximations are selected only by explicit numerical contracts. */
static inline float polyexp(float x) {
  float y = fmaxf(-126.f, fminf(126.f, x * 1.4426950408889634f)), e = floorf(y),
        f = y - e;
  float p =
      1.f + f * (0.6931472f +
                 f * (0.2402265f + f * (0.05550411f + f * (0.009618129f +
                                                           f * 0.001333355f))));
  return scalbnf(p, (int)e);
}
static inline float polylog(float x) {
  int e;
  float m = frexpf(x, &e);
  if (m < 0.7071067811865476f) {
    m *= 2;
    --e;
  }
  float f = (m - 1) / (m + 1), z = f * f;
  return e * 0.6931471805599453f +
         f * (2 + z * (0.6666667f +
                       z * (0.4f + z * (0.2857143f +
                                        z * (0.2222222f + z * 0.1818182f)))));
}
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      return -1;                                                               \
  } while (0)
#define READ(x)                                                                \
  (x##_n && x##_n <= INT32_MAX && ck_checked_region(x, x##_n) &&               \
   !ck_checked_overlap(output, output_n, x, x##_n) &&                          \
   ck_checked_finite(x, x##_n))
#define WRITE                                                                  \
  (output_n && output_n <= INT32_MAX && ck_checked_region(output, output_n))
#define DONE return ck_checked_finite(output, output_n) ? 0 : -2
static int matrix(size_t count, size_t rows, size_t cols) {
  return rows && cols && count / cols == rows && count % cols == 0;
}

int tensor_swoosh_f32_checked(const float *a, float *output, size_t a_n,
                              size_t output_n, size_t shift) {
  CHECK(WRITE && READ(a) && output_n == a_n && (shift == 1 || shift == 4));
  const float offset = shift == 1 ? 0.3132617f : 0.035f;
  for (size_t i = 0; i < a_n; i++) {
    float v = a[i] - shift;
    output[i] = fmaxf(v, 0) + log1pf(expf(-fabsf(v))) - 0.08f * a[i] - offset;
  }
  DONE;
}

int tensor_biasnorm_f32_checked(const float *a, const float *bias,
                                const float *log_scale, float *output,
                                size_t a_n, size_t bias_n, size_t log_scale_n,
                                size_t output_n) {
  CHECK(WRITE && READ(a) && READ(bias) && READ(log_scale) && log_scale_n == 1 &&
        a_n == output_n && !(a_n % bias_n));
  float scale = expf(*log_scale);
  for (size_t i = 0; i < a_n; i += bias_n) {
    float sum = 0;
    for (size_t j = 0; j < bias_n; j++) {
      float v = a[i + j] - bias[j];
      sum += v * v;
    }
    CHECK(sum > 0 && isfinite(sum));
    float r = scale / sqrtf(sum * (1.f / bias_n));
    for (size_t j = 0; j < bias_n; j++)
      output[i + j] = a[i + j] * r;
  }
  DONE;
}

/* Offset-binary 4-bit weights, low nibble first. Zero padding in the last
 * group is ignored. One scale per output row and group of 64 columns. */
int tensor_group4_f32_checked(const float *a, const int8_t *codes,
                              const float *scale, const float *bias,
                              float *output, size_t a_n, size_t codes_n,
                              size_t scale_n, size_t bias_n, size_t output_n,
                              size_t width) {
  CHECK(WRITE && READ(a) && READ(scale) && READ(bias) && codes && width &&
        !(a_n % width) && matrix(output_n, a_n / width, bias_n));
  const size_t groups = (width + 63) / 64;
  CHECK(matrix(scale_n, bias_n, groups) && matrix(codes_n, scale_n, 32) &&
        codes_n <= INT32_MAX);
  CHECK((uintptr_t)codes <= UINTPTR_MAX - codes_n &&
        ((uintptr_t)codes + codes_n <= (uintptr_t)output ||
         (uintptr_t)(output + output_n) <= (uintptr_t)codes));
  /* Decode one small output-channel tile once for all time rows. Keeping
   * k as the outer reduction preserves the scalar accumulation order. */
  enum { LANES = 8 };
  const size_t rows = a_n / width;
  for (size_t first = 0; first < bias_n; first += LANES) {
    const size_t lanes = bias_n - first < LANES ? bias_n - first : LANES;
    for (size_t g = 0; g < groups; g++) {
      const size_t len = width - 64 * g < 64 ? width - 64 * g : 64;
      float tile[64][LANES];
      for (size_t j = 0; j < lanes; j++) {
        const size_t ix = (first + j) * groups + g;
        const uint8_t *w = (const uint8_t *)codes + ix * 32;
        for (size_t k = 0; k < len; k++) {
          int q = ((w[k / 2] >> (4 * (k % 2))) & 15) - 8;
          tile[k][j] = q * scale[ix];
        }
      }
      for (size_t r = 0; r < rows; r++) {
        float *dst = output + r * bias_n + first;
        const float *x = a + r * width + g * 64;
        float y[LANES];
        memcpy(y, g == 0 ? bias + first : dst, lanes * sizeof(float));
        if (lanes == LANES) {
          for (size_t k = 0; k < len; ++k)
            for (size_t j = 0; j < LANES; ++j)
              y[j] += x[k] * tile[k][j];
        } else {
          for (size_t k = 0; k < len; ++k)
            for (size_t j = 0; j < lanes; ++j)
              y[j] += x[k] * tile[k][j];
        }
        memcpy(dst, y, lanes * sizeof(float));
      }
    }
  }
  DONE;
}

/* Projected content and relative position logits, followed by row softmax. */
static int relative_probs(const float *a, const float *b, float *output,
                          size_t a_n, size_t b_n, size_t output_n, size_t rows,
                          size_t heads, size_t qdim, size_t pdim, size_t skip,
                          int polynomial) {
  CHECK(WRITE && READ(a) && READ(b) && rows && heads && qdim && pdim);
  CHECK(rows <= 32768 && heads <= 1024 && qdim <= 4096 && pdim <= 4096);
  size_t stride = heads * (2 * qdim + pdim);
  size_t keys = a_n / stride;
  CHECK(keys >= rows && keys <= 32768 && skip <= keys - rows &&
        matrix(output_n, heads * rows, keys) && matrix(a_n, keys, stride) &&
        matrix(b_n, keys + rows - 1, heads * pdim));
  for (size_t h = 0; h < heads; h++)
    for (size_t i = 0; i < rows; i++) {
      const float *q = a + (keys - rows + i) * stride;
      float *dst = output + (h * rows + i) * keys;
      float peak = -INFINITY;
      for (size_t j = 0; j < keys; j++) {
        const float *k = a + j * stride + (heads + h) * qdim;
        const float *pos = b + ((rows - 1 - i + j) * heads + h) * pdim;
        float v = 0;
        for (size_t l = 0; l < qdim; l++)
          v += q[h * qdim + l] * k[l];
        for (size_t l = 0; l < pdim; l++)
          v += q[2 * heads * qdim + h * pdim + l] * pos[l];
        if (j < skip)
          v = -1000.0f;
        dst[j] = v;
        peak = fmaxf(peak, v);
      }
      if (polynomial) {
        float sum = 0, part[8] = {0};
        for (size_t j = 0; j < keys; ++j)
          part[j % 8] += (dst[j] = polyexp(dst[j] - peak));
        for (int l = 0; l < 8; ++l)
          sum += part[l];
        float inverse = 1.f / sum;
        for (size_t j = 0; j < keys; ++j)
          dst[j] *= inverse;
        continue;
      }
      float sum = 0;
      for (size_t j = 0; j < keys; j++)
        sum += (dst[j] = expf(dst[j] - peak));
      for (size_t j = 0; j < keys; j++)
        dst[j] /= sum;
    }
  DONE;
}

int tensor_relative_probs_f32_checked(const float *a, const float *b,
                                      float *output, size_t a_n, size_t b_n,
                                      size_t output_n, size_t rows,
                                      size_t heads, size_t qdim, size_t pdim) {
  CHECK(rows && heads && qdim && pdim && rows <= 32768 && heads <= 1024 &&
        qdim <= 4096 && pdim <= 4096 &&
        matrix(a_n, rows * heads, 2 * qdim + pdim));
  return relative_probs(a, b, output, a_n, b_n, output_n, rows, heads, qdim,
                        pdim, 0, 0);
}

/* The query rows are the newest suffix. For the first few calls, the
 * prefix contains zero-filled cache slots which must receive no mass. */
int tensor_window_probs_f32_checked(const float *a, const float *b,
                                    const float *steps, float *output,
                                    size_t a_n, size_t b_n, size_t steps_n,
                                    size_t output_n, size_t rows, size_t heads,
                                    size_t qdim, size_t pdim) {
  CHECK(WRITE && READ(steps) && steps_n == 1 && steps[0] >= 0 &&
        steps[0] <= 32768 && steps[0] == truncf(steps[0]) && rows &&
        rows <= 32768 && heads && heads <= 1024 && qdim && qdim <= 4096 &&
        pdim && pdim <= 4096);
  size_t keys = a_n / (heads * (2 * qdim + pdim));
  size_t available = ((size_t)steps[0] + 1) * rows;
  return relative_probs(a, b, output, a_n, b_n, output_n, rows, heads, qdim,
                        pdim, keys > available ? keys - available : 0, 0);
}

int tensor_head_mix_f32_checked(const float *a, const float *b, float *output,
                                size_t a_n, size_t b_n, size_t output_n,
                                size_t rows, size_t heads) {
  CHECK(WRITE && READ(a) && READ(b) && rows && heads && !(output_n % rows) &&
        !(output_n / rows % heads));
  size_t d = output_n / rows / heads;
  size_t keys = a_n / (d * heads);
  CHECK(keys >= rows && !(a_n % (d * heads)) && !(b_n % rows) &&
        !(b_n / rows % keys) && b_n / rows / keys >= heads);
  for (size_t i = 0; i < rows; i++)
    for (size_t h = 0; h < heads; h++) {
      float *y = output + (i * heads + h) * d;
      memset(y, 0, d * sizeof(float));
      for (size_t j = 0; j < keys; j++) {
        float p = b[(h * rows + i) * keys + j];
        for (size_t l = 0; l < d; l++)
          y[l] += p * a[(j * heads + h) * d + l];
      }
    }
  DONE;
}

int tensor_split_gate_f32_checked(const float *a, float *output, size_t a_n,
                                  size_t output_n, size_t width, size_t parts) {
  CHECK(WRITE && READ(a) && width && (parts == 2 || parts == 3) &&
        !(output_n % width) && matrix(a_n, output_n, parts));
  for (size_t i = 0; i < output_n; i += width) {
    const float *p = a + i * parts;
    for (size_t j = 0; j < width; j++)
      output[i + j] = parts == 2 ? p[j] / (1 + expf(-p[width + j]))
                                 : tanhf(p[j]) * p[width + j];
  }
  DONE;
}

/* Two-sided gain adjusts the centered depthwise stream at both edges. */
int tensor_edge_conv_f32_checked(const float *a, const float *causal,
                                 const float *past_bias, const float *symmetric,
                                 const float *center_bias, const float *gain,
                                 float *output, size_t a_n, size_t causal_n,
                                 size_t past_bias_n, size_t symmetric_n,
                                 size_t center_bias_n, size_t gain_n,
                                 size_t output_n) {
  CHECK(WRITE && READ(a) && READ(causal) && READ(past_bias) &&
        READ(symmetric) && READ(center_bias) && READ(gain));
  size_t d = past_bias_n, t = output_n / d, k = symmetric_n / d, half = k / 2;
  CHECK((a_n == output_n || a_n == output_n + half * d) && !(output_n % d) &&
        d == center_bias_n && !(a_n % d) && k % 2 && !(symmetric_n % d) &&
        matrix(causal_n, d, half + 1) && matrix(gain_n, symmetric_n, 2));
  const float *current = a + (a_n - output_n);
  for (size_t i = 0; i < t; i++)
    for (size_t j = 0; j < d; j++) {
      float u = past_bias[j], v = center_bias[j], s = 1;
      for (size_t h = 0; h < k; h++) {
        if (i + h < half && a_n > output_n)
          u += a[(i + h) * d + j] * causal[j * (half + 1) + h];
        if (i + h < half || i + h - half >= t)
          continue;
        float x = current[(i + h - half) * d + j];
        if (h <= half)
          u += x * causal[j * (half + 1) + h];
        v += x * symmetric[j * k + h];
      }
      if (i < k)
        s += gain[j * k + i];
      if (i + k >= t)
        s += gain[(d + j) * k + i + k - t];
      output[i * d + j] = u + v * s;
    }
  DONE;
}

/* Row resize by strided copying, including zero extension of channels. */
int tensor_channel_copy_f32_checked(const float *a, float *output, size_t a_n,
                                    size_t output_n, size_t width,
                                    size_t target, size_t repeat) {
  CHECK(WRITE && READ(a) && width && target && repeat && !(a_n % width) &&
        !(output_n % target) &&
        (output_n / target - 1) / repeat + 1 == a_n / width);
  for (size_t i = 0; i < output_n / target; i++)
    for (size_t j = 0; j < target; j++)
      output[i * target + j] = j < width ? a[i / repeat * width + j] : 0;
  DONE;
}

int tensor_bypass_f32_checked(const float *a, const float *b,
                              const float *scale, float *output, size_t a_n,
                              size_t b_n, size_t scale_n, size_t output_n) {
  CHECK(WRITE && READ(a) && READ(b) && READ(scale) && a_n == output_n &&
        a_n == b_n && !(a_n % scale_n));
  for (size_t i = 0; i < a_n; i++)
    output[i] = a[i] + (b[i] - a[i]) * scale[i % scale_n];
  DONE;
}

int tensor_pool_logits_f32_checked(const float *a, const float *logits,
                                   float *output, size_t a_n, size_t logits_n,
                                   size_t output_n, size_t width) {
  CHECK(WRITE && READ(a) && READ(logits) && width && !(a_n % width) &&
        matrix(output_n, (a_n / width - 1) / logits_n + 1, width));
  float m = logits[0], sum = 0;
  for (size_t i = 1; i < logits_n; i++)
    m = fmaxf(m, logits[i]);
  for (size_t i = 0; i < logits_n; i++)
    sum += expf(logits[i] - m);
  memset(output, 0, sizeof(float) * output_n);
  for (size_t i = 0; i < output_n / width; i++)
    for (size_t j = 0; j < logits_n; j++) {
      float w = expf(logits[j] - m) / sum;
      size_t row = i * logits_n + j;
      if (row >= a_n / width)
        row = a_n / width - 1;
      for (size_t h = 0; h < width; h++)
        output[i * width + h] += w * a[row * width + h];
    }
  DONE;
}

int tensor_log_position_f32_checked(float *output, size_t output_n,
                                    size_t width) {
  CHECK(WRITE && width >= 2 && !(width % 2) && !(output_n % width) &&
        (output_n / width) % 2);
  size_t n = output_n / width;
  float root = sqrtf(width);
  for (size_t i = 0; i < n; i++) {
    float v = (float)i - (float)(n / 2);
    float x = copysignf(root * (logf(fabsf(v) + root) - logf(root)), v);
    /* Keep the ratio in FP32. Some libm atanf implementations differ by
     * one ulp, enough to move a later quantized transducer emission. */
    float ratio = x / (width / 6.283185307179586f);
    float angle = (float)atan((double)ratio);
    for (size_t j = 0; j < width / 2; j++) {
      output[i * width + 2 * j] = cosf(angle * (j + 1));
      output[i * width + 2 * j + 1] = sinf(angle * (j + 1));
    }
    output[(i + 1) * width - 1] = 1;
  }
  DONE;
}

/* One bounded RNN-T state transition. State holds context, blank flag and
 * a fixed trace of per-frame symbol slots. A blank freezes the context for
 * subsequent slots of this frame. No decoding loop lives in the provider. */
int tensor_transducer_step_f32_checked(const float *a, const float *b,
                                       float *output, size_t a_n, size_t b_n,
                                       size_t output_n, size_t context,
                                       size_t symbols, size_t index,
                                       size_t vocabulary) {
  CHECK(WRITE && READ(a) && READ(b) && a_n == output_n && b_n == 1);
  CHECK(context && context < a_n && symbols && index < a_n - context - 1 &&
        vocabulary && vocabulary <= 16777216);
  CHECK(b[0] >= 0 && b[0] < vocabulary && b[0] == truncf(b[0]));
  CHECK(a[context] == 0 || a[context] == 1);
  for (size_t k = 0; k < context; k++)
    CHECK(a[k] >= 0 && a[k] < vocabulary && a[k] == truncf(a[k]));
  float token = (index % symbols && a[context] != 0) ? 0 : b[0];
  memcpy(output, a, a_n * sizeof(float));
  if (token != 0) {
    memcpy(output, a + 1, (context - 1) * sizeof(float));
    output[context - 1] = token;
  }
  output[context] = token == 0;
  output[context + 1 + index] = token;
  DONE;
}

int tensor_tanh_f32_checked(const float *a, float *output, size_t a_n,
                            size_t output_n) {
  CHECK(WRITE && READ(a) && output_n == a_n);
  for (size_t i = 0; i < a_n; i++)
    output[i] = tanhf(a[i]);
  DONE;
}

/* Symmetric per-row/group activation quantization. Products and sums inside
 * a group are exact signed integers; only rescaling and merging use FP32. */
static int quantized_rows(const float *a, const int8_t *codes,
                          const float *scale, const float *bias, float *output,
                          size_t a_n, size_t codes_n, size_t scale_n,
                          size_t bias_n, size_t output_n, size_t width,
                          int packed) {
  CHECK(WRITE && READ(a) && READ(scale) && READ(bias) && codes && width &&
        !(a_n % width) && matrix(output_n, a_n / width, bias_n));
  size_t group = packed ? 64 : width;
  CHECK(group <= 4096 && !(width % group));
  size_t groups = width / group;
  CHECK(matrix(scale_n, bias_n, groups) &&
        matrix(codes_n, scale_n, packed ? 32 : group) && codes_n <= INT32_MAX);
  CHECK((uintptr_t)codes <= UINTPTR_MAX - codes_n &&
        ((uintptr_t)codes + codes_n <= (uintptr_t)output ||
         (uintptr_t)(output + output_n) <= (uintptr_t)codes));
  int8_t q[4096];
  for (size_t row = 0; row < a_n / width; ++row) {
    float *dst = output + row * bias_n;
    memset(dst, 0, bias_n * sizeof(float));
    for (size_t g = 0; g < groups; ++g) {
      const float *x = a + row * width + g * group;
      float peak = 0;
      for (size_t k = 0; k < group; k++)
        peak = fmaxf(peak, fabsf(x[k]));
      if (!peak)
        continue;
      float inv = 127.0f / peak;
      CHECK(isfinite(inv));
      for (size_t k = 0; k < group; k++) {
        float z = x[k] * inv;
        q[k] = (int8_t)(z + copysignf(0.5f, z));
      }
      float factor = peak / 127.0f;
      for (size_t j = 0; j < bias_n; j++) {
        size_t ix = j * groups + g;
        int32_t dot = 0;
        if (packed) {
          const uint8_t *w = (const uint8_t *)codes + ix * 32;
          for (size_t k = 0; k < 32; k++)
            dot +=
                ((w[k] & 15) - 8) * q[2 * k] + ((w[k] >> 4) - 8) * q[2 * k + 1];
        } else {
          const int8_t *w = codes + ix * group;
          for (size_t k = 0; k < group; k++)
            dot += w[k] * q[k];
        }
        dst[j] += dot * (factor * scale[ix]);
      }
    }
    for (size_t j = 0; j < bias_n; j++)
      dst[j] += bias[j];
  }
  DONE;
}

int tensor_q4_a8_f32_checked(const float *a, const int8_t *codes,
                             const float *scale, const float *bias,
                             float *output, size_t a_n, size_t codes_n,
                             size_t scale_n, size_t bias_n, size_t output_n,
                             size_t width) {
  /* Incomplete groups use the declared full-precision activation policy. */
  if (width % 64)
    return tensor_group4_f32_checked(a, codes, scale, bias, output, a_n,
                                     codes_n, scale_n, bias_n, output_n, width);
  return quantized_rows(a, codes, scale, bias, output, a_n, codes_n, scale_n,
                        bias_n, output_n, width, 1);
}

int tensor_q8_a8_f32_checked(const float *a, const int8_t *codes,
                             const float *scale, const float *bias,
                             float *output, size_t a_n, size_t codes_n,
                             size_t scale_n, size_t bias_n, size_t output_n,
                             size_t width) {
  return quantized_rows(a, codes, scale, bias, output, a_n, codes_n, scale_n,
                        bias_n, output_n, width, 0);
}

int tensor_swoosh_poly_f32_checked(const float *a, float *output, size_t a_n,
                                   size_t output_n, size_t shift) {
  CHECK(WRITE && READ(a) && output_n == a_n && (shift == 1 || shift == 4));
  const float offset = shift == 1 ? 0.3132617f : 0.035f;
  for (size_t i = 0; i < a_n; i++) {
    float v = a[i] - shift;
    output[i] =
        fmaxf(v, 0) + polylog(1.f + polyexp(-fabsf(v))) - 0.08f * a[i] - offset;
  }
  DONE;
}

int tensor_biasnorm_poly_f32_checked(const float *a, const float *bias,
                                     const float *log_scale, float *output,
                                     size_t a_n, size_t bias_n,
                                     size_t log_scale_n, size_t output_n) {
  CHECK(WRITE && READ(a) && READ(bias) && READ(log_scale) && log_scale_n == 1 &&
        a_n == output_n && !(a_n % bias_n));
  float scale = polyexp(*log_scale);
  for (size_t i = 0; i < a_n; i += bias_n) {
    float sum = 0, part[8] = {0};
    for (size_t j = 0; j < bias_n; j++) {
      float v = a[i + j] - bias[j];
      part[j % 8] += v * v;
    }
    for (int j = 0; j < 8; j++)
      sum += part[j];
    CHECK(sum > 0 && isfinite(sum));
    float r = scale / sqrtf(sum * (1.f / bias_n));
    for (size_t j = 0; j < bias_n; j++)
      output[i + j] = a[i + j] * r;
  }
  DONE;
}

int tensor_split_gate_poly_f32_checked(const float *a, float *output,
                                       size_t a_n, size_t output_n,
                                       size_t width, size_t parts) {
  CHECK(WRITE && READ(a) && width && (parts == 2 || parts == 3) &&
        !(output_n % width) && matrix(a_n, output_n, parts));
  for (size_t i = 0; i < output_n; i += width) {
    const float *p = a + i * parts;
    for (size_t j = 0; j < width; j++)
      output[i + j] =
          parts == 2 ? p[j] * (1.f / (1.f + polyexp(-p[width + j])))
                     : (1.f - 2.f / (1.f + polyexp(2 * p[j]))) * p[width + j];
  }
  DONE;
}

int tensor_pool_logits_poly_f32_checked(const float *a, const float *logits,
                                        float *output, size_t a_n,
                                        size_t logits_n, size_t output_n,
                                        size_t width) {
  CHECK(WRITE && READ(a) && READ(logits) && width && !(a_n % width) &&
        matrix(output_n, (a_n / width - 1) / logits_n + 1, width));
  float m = logits[0], sum = 0;
  for (size_t i = 1; i < logits_n; i++)
    m = fmaxf(m, logits[i]);
  for (size_t i = 0; i < logits_n; i++)
    sum += polyexp(logits[i] - m);
  memset(output, 0, sizeof(float) * output_n);
  for (size_t i = 0; i < output_n / width; i++)
    for (size_t j = 0; j < logits_n; j++) {
      float w = polyexp(logits[j] - m) / sum;
      size_t row = i * logits_n + j;
      if (row >= a_n / width)
        row = a_n / width - 1;
      for (size_t h = 0; h < width; h++)
        output[i * width + h] += w * a[row * width + h];
    }
  DONE;
}

int tensor_tanh_poly_f32_checked(const float *a, float *output, size_t a_n,
                                 size_t output_n) {
  CHECK(WRITE && READ(a) && output_n == a_n);
  for (size_t i = 0; i < a_n; i++)
    output[i] = 1.f - 2.f / (1.f + polyexp(2 * a[i]));
  DONE;
}

int tensor_window_probs_poly_f32_checked(const float *a, const float *b,
                                         const float *steps, float *output,
                                         size_t a_n, size_t b_n, size_t steps_n,
                                         size_t output_n, size_t rows,
                                         size_t heads, size_t qdim,
                                         size_t pdim) {
  CHECK(WRITE && READ(steps) && steps_n == 1 && steps[0] >= 0 &&
        steps[0] <= 32768 && steps[0] == truncf(steps[0]) && rows &&
        rows <= 32768 && heads && heads <= 1024 && qdim && qdim <= 4096 &&
        pdim && pdim <= 4096);
  size_t keys = a_n / (heads * (2 * qdim + pdim));
  size_t available = ((size_t)steps[0] + 1) * rows;
  return relative_probs(a, b, output, a_n, b_n, output_n, rows, heads, qdim,
                        pdim, keys > available ? keys - available : 0, 1);
}
